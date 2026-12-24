import hashlib
import io
import json
import os
import random
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from vision_lens import look
from vision_lens import workbench as wb
from vision_lens.pack import prepare
from vision_lens.workbench import Workbench, fits_budget, load_source, normalize_path, tile_boxes, union_area

ROOT = Path(__file__).resolve().parents[1]


def content(img, meta):
    return img.crop(meta["content_box"])


@pytest.fixture
def source(tmp_path):
    # Distinct pixel values catch coordinate offsets, channel swaps and resampling.
    img = Image.new("RGBA", (1301, 801))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 1300, 800), fill=(12, 24, 36, 255))
    for x, y in [(0, 0), (639, 639), (640, 640), (1300, 800)]:
        d.point((x, y), fill=(231, 47, 83, 255))
    p = tmp_path / "source.png"
    img.save(p)
    return p


def compare(b, one, two, **kw):
    """(first picture or None, numbers) of a comparison."""
    blocks, meta = look.compare(b, one, two, **kw)
    pictures = [x for x in blocks if x["type"] == "image"]
    return (Image.open(io.BytesIO(pictures[0]["data"])).convert("RGB") if pictures else None), meta


def panel_scale(meta):
    l, t, r, b = meta["panel_boxes"]["changes"]
    return (r - l) / (meta["box"][2] - meta["box"][0]), (b - t) / (meta["box"][3] - meta["box"][1])


def noise(w, h, seed=1):
    return Image.frombytes("RGB", (w, h), random.Random(seed).randbytes(w * h * 3))


def png16_rgb(path, w, h, value):
    """Hand-built 16-bit RGB PNG (Pillow cannot write one)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    row = b"\x00" + b"".join(struct.pack(">HHH", *value) for _ in range(w))
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
    raw += chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")
    path.write_bytes(raw)
    return path


# ---------------------------------------------------------------- tiling and budget

def test_every_pixel_covered_and_tiles_fit_budget_natively():
    for size in [(1, 1), (641, 479), (3840, 2160), (1, 9000), (5000, 4000), (20000, 1000)]:
        for side in (128, 333, 640, 960):
            if -(-size[0] // side) * -(-size[1] // side) > 256:
                with pytest.raises(ValueError, match="larger tile"):
                    tile_boxes(size, side)
                continue
            tiles = tile_boxes(size, side)
            assert union_area([t["core"] for t in tiles]) == size[0] * size[1]
            assert union_area([t["box"] for t in tiles]) == size[0] * size[1]
            for t in tiles:
                l, tp, r, b = t["box"]
                assert 0 <= l < r <= size[0] and 0 <= tp < b <= size[1]
                lm, tm = wb.ruler_margins(t["box"])
                assert wb.choose_scale(r - l, b - tp, lm, tm, None)[0] >= 1


def test_tile_side_and_extreme_aspect_rejected_clearly():
    for bad in (127, 961, 1024, 640.0, True):
        with pytest.raises(ValueError, match="128..960"):
            tile_boxes((100, 100), bad)
    with pytest.raises(ValueError, match="aspect ratio too extreme"):
        tile_boxes((1, 300_000), 640)


def test_outputs_never_exceed_model_budget_or_byte_limit(tmp_path):
    p = tmp_path / "n.png"
    noise(2600, 1700).save(p)
    b = Workbench(); sid = b.open(p)["session"]
    rng = random.Random(7)
    requests = [dict(), dict(zoom=16), dict(zoom=0.05), dict(box=[0, 0, 2600, 1700], zoom=8)]
    for _ in range(60):
        l, t = rng.randrange(0, 2590), rng.randrange(0, 1690)
        r, bt = rng.randrange(l + 1, 2601), rng.randrange(t + 1, 1701)
        requests.append(dict(box=[l, t, r, bt], zoom=rng.choice([None, 0.3, 1, 2.5, 4, 16]), ruler=rng.random() < .8))
    for kwargs in requests:
        img, meta, data, fmt = b.view(sid, **kwargs)
        assert fits_budget(*img.size), (kwargs, img.size)
        assert len(data) <= wb.MAX_ENCODED_BYTES
        assert meta["lossless"] and fmt == "png"
        sx, sy = meta["scale_xy"]
        if min(sx, sy) >= 1:
            assert sx == sy == int(sx)  # integer zoom: uniform pixel blocks
    for tile in b.get(sid).tiles:
        assert b.view(sid, tile_id=tile["id"])[1]["detail_eligible"]
    _, meta, *_ = b.view(sid, zoom=4)
    assert meta["scale_xy"][0] < 1 and not meta["detail_eligible"] and "not native" in meta["zoom_note"]


def test_worst_case_noise_at_full_budget_stays_lossless_and_small_enough(tmp_path):
    p = tmp_path / "n.png"
    noise(1500, 760).save(p)
    b = Workbench(); sid = b.open(p)["session"]
    img, meta, data, fmt = b.view(sid, ruler=False)
    assert img.size == (1500, 760) and fmt == "png" and len(data) <= wb.MAX_ENCODED_BYTES
    assert Image.open(io.BytesIO(data)).tobytes() == img.tobytes()


def test_encode_falls_back_to_reported_lossy_only_when_needed(monkeypatch):
    smooth = Image.linear_gradient("L").resize((600, 600)).convert("RGB")
    grain = Image.blend(smooth, noise(600, 600), 0.04)
    png = len(wb.png_bytes(grain, 9))
    jpg = io.BytesIO(); grain.save(jpg, format="JPEG", quality=95, subsampling=0)
    assert jpg.tell() < png
    monkeypatch.setattr(wb, "MAX_ENCODED_BYTES", jpg.tell() + 10)
    data, fmt, lossless = wb.encode(grain)
    assert fmt == "jpeg" and not lossless and len(data) <= jpg.tell() + 10
    monkeypatch.setattr(wb, "MAX_ENCODED_BYTES", 100)
    with pytest.raises(ValueError, match="smaller box"):
        wb.encode(grain)


def test_auto_zoom_magnifies_small_regions_with_integer_blocks(source):
    b = Workbench(); sid = b.open(source)["session"]
    img, meta, *_ = b.view(sid, box=[639, 639, 642, 642])
    assert meta["scale_xy"] == [16, 16] and meta["detail_eligible"]
    crop = content(img, meta)
    assert crop.size == (48, 48)
    assert crop.getpixel((0, 0)) == (231, 47, 83) and crop.getpixel((16, 16)) == (231, 47, 83)
    assert crop.getpixel((40, 40)) == (12, 24, 36) and crop.getpixel((15, 15)) == (231, 47, 83)
    _, meta, *_ = b.view(sid, box=[0, 0, 300, 100])
    assert meta["scale_xy"] == [2, 2]
    _, meta, *_ = b.view(sid, box=[0, 0, 300, 100], zoom=2.7)
    assert meta["scale_xy"] == [2, 2] and "integer" in meta["zoom_note"]
    _, meta, *_ = b.view(sid, box=[0, 0, 1000, 700], zoom=4)
    assert meta["scale_xy"] == [1, 1] and "capped to 1" in meta["zoom_note"]
    _, meta, *_ = b.view(sid, zoom=4)
    assert meta["scale_xy"] == [1, 1] and meta["detail_eligible"]


def test_exact_clean_pixels_and_ledger(source):
    original = source.read_bytes()
    b = Workbench(); info = b.open(source); sid = info["session"]
    for tile in info["tiles"]:
        img, meta, *_ = b.view(sid, tile_id=tile["id"])
        with Image.open(source) as src:
            expected = src.convert("RGB").crop(tile["box"])
            got = content(img, meta)
            assert meta["scale_xy"][0] == int(meta["scale_xy"][0]) >= 1
            assert got.tobytes() == expected.resize(got.size, Image.Resampling.NEAREST).tobytes()
    _, v, *_ = b.view(sid, box=[639, 639, 642, 642], zoom=2)
    assert b.report(sid)["coverage"]["observed_views"] == 0
    result = b.note(sid, v["id"], "Two red boundary pixels; rest dark.",
                    [{"box": [640, 640, 641, 641], "text": "red pixel", "confidence": "certain"}])
    assert result["coverage"]["detail_observed_fraction"] == 9 / (1301 * 801)
    assert result["findings_recorded"] == 1 and "findings" not in result
    assert b.report(sid)["findings"][0]["box"] == [640, 640, 641, 641]
    assert source.read_bytes() == original


def test_only_observed_clean_native_lossless_views_count(source):
    b = Workbench(); sid = b.open(source)["session"]
    for kwargs in ({"enhance": "brighten"}, {"marks": [[0, 0, 5, 5]]}, {"zoom": .5}, {"enhance": "invert"}):
        _, v, *_ = b.view(sid, **kwargs)
        assert not v["detail_eligible"]
        assert not b.note(sid, v["id"], "Checked this aid.")["counts_for_detail"]
    assert b.report(sid)["coverage"]["detail_observed_fraction"] == 0
    for tile in b.get(sid).tiles:
        _, v, *_ = b.view(sid, tile_id=tile["id"])
        b.note(sid, v["id"], "Observed clean tile including borders.")
    r = b.report(sid)
    assert r["coverage"]["detail_observed_fraction"] == 1 and r["coverage"]["pending_tiles"] == []


def test_invalid_inputs_rejected_with_actionable_messages(source):
    b = Workbench(); sid = b.open(source)["session"]
    for box in ([2, 2, 1, 1], [0., 0, 2, 2], [0, 0, 1], "0,0,1,1", [True, 0, 1, 1], [5000, 5000, 5001, 5001],
                [-9, -9, 0, 4]):
        with pytest.raises(ValueError, match="box"):
            b.view(sid, box=box)
    for box, inside in (([-1, 0, 4, 4], [0, 0, 4, 4]), ([0, 0, 2000, 4], [0, 0, 1301, 4]),
                        ([1290, 795, 1310, 805], [1290, 795, 1301, 801])):
        _, meta, *_ = b.view(sid, box=box)  # overshooting the edge is clipped and reported, never silent
        assert meta["box"] == inside and meta["requested_box"] == box and meta["box_note"] == "clipped to the image"
    for zoom in (float("nan"), 0, -1, 17, True, "2"):
        with pytest.raises(ValueError, match="zoom"):
            b.view(sid, zoom=zoom)
    with pytest.raises(ValueError, match="r0c0"):
        b.view(sid, tile_id="absent")
    with pytest.raises(ValueError, match="one of tile_id, box or cells"):
        b.view(sid, tile_id="r0c0", box=[0, 0, 2, 2])
    with pytest.raises(ValueError, match="enhance"):
        b.view(sid, enhance="sharpen")
    with pytest.raises(ValueError, match="not delivered"):
        b.note(sid, "v900", "I saw it")
    with pytest.raises(ValueError, match="unknown session"):
        b.view("nope")
    _, v, *_ = b.view(sid, box=[0, 0, 100, 100])
    with pytest.raises(ValueError, match="does not overlap.*space='view'"):
        b.note(sid, v["id"], "Outside", [{"box": [200, 200, 202, 202], "text": "outside", "confidence": "certain"}])
    for bad, msg in [({"text": "x", "confidence": "certain"}, "needs a box"),
                     ({"box": [0, 0, 1, 1], "text": "x", "confidence": "sure"}, "confidence"),
                     ({"box": [0, 0, 1, 1], "text": " ", "confidence": "likely"}, "text"),
                     ({"box": [0, 0, 1, 1], "text": "x", "confidence": "likely", "severity": 3}, "unknown fields"),
                     ({"box": [0, 0, 1, 1], "text": "x", "confidence": "likely", "space": "screen"}, "space"),
                     ("loose text", "must be an object")]:
        with pytest.raises(ValueError, match=msg):
            b.note(sid, v["id"], "obs", [bad])
    with pytest.raises(ValueError, match="observation"):
        b.note(sid, v["id"], "   ")


def test_view_space_findings_convert_through_rulers_and_zoom(source):
    b = Workbench(); sid = b.open(source)["session"]
    img, v, *_ = b.view(sid, box=[630, 630, 650, 650], zoom=8)
    cl, ct = v["content_box"][:2]
    # The red pixel (640,640) is displayed at content offset (80..88, 80..88).
    result = b.note(sid, v["id"], "red pixel", [{"box": [cl + 80, ct + 80, cl + 88, ct + 88], "text": "red",
                                                "confidence": "certain", "space": "view"}])
    assert result["findings_recorded"] == 1
    assert b.report(sid)["findings"][0]["box"] == [640, 640, 641, 641]
    with pytest.raises(ValueError, match="ruler margins"):
        b.note(sid, v["id"], "ruler", [{"box": [0, 0, 5, 5], "text": "r", "confidence": "likely", "space": "view"}])


def test_notes_append_and_are_bounded(source):
    b = Workbench(); sid = b.open(source)["session"]
    _, v, *_ = b.view(sid, tile_id="r0c0")
    b.note(sid, v["id"], "first look", [{"box": [0, 0, 1, 1], "text": "red", "confidence": "certain"}])
    second = b.note(sid, v["id"], "second look after zoom")
    assert second["notes_on_view"] == 2
    report = b.report(sid)
    assert len(report["findings"]) == 1 and "first look" in report["handoff_markdown"]
    for n in range(wb.MAX_NOTES_PER_VIEW - 2):
        b.note(sid, v["id"], f"look {n}")
    with pytest.raises(ValueError, match="notes already recorded"):
        b.note(sid, v["id"], "one too many")


def test_highlights_number_edges_and_report_outside_marks(tmp_path):
    p = tmp_path / "s.png"; Image.new("RGB", (100, 100), (10, 20, 30)).save(p)
    b = Workbench(); sid = b.open(p)["session"]
    marked, meta, *_ = b.view(sid, marks=[[99, 99, 100, 100]], ruler=False)
    corner = set(marked.crop((70, 70, marked.width, marked.height)).get_flattened_data())
    assert (255, 204, 0) in corner and (0, 0, 0) in corner  # black digit on a yellow tag, kept inside the canvas
    _, meta, *_ = b.view(sid, box=[0, 0, 10, 10], marks=[[50, 50, 60, 60], [0, 0, 2, 2]])
    assert meta["highlights_outside_view"] == [1] and not meta["detail_eligible"]
    with pytest.raises(ValueError, match="highlight 1"):
        b.view(sid, marks=[[0, 0, 200, 2]])


# ---------------------------------------------------------------- sessions

def test_ledger_survives_eviction_and_image_reloads(tmp_path, monkeypatch):
    monkeypatch.setattr(wb, "MAX_RESIDENT_PIXELS", 250_000)
    paths = []
    for i in range(4):
        p = tmp_path / f"f{i}.png"; Image.new("RGB", (400, 300), (i * 40, 10, 20)).save(p); paths.append(p)
    b = Workbench()
    ids = [b.open(p)["session"] for p in paths]
    _, v, *_ = b.view(ids[0], tile_id="r0c0")
    b.note(ids[0], v["id"], "first frame", [{"box": [1, 1, 2, 2], "text": "dark", "confidence": "likely"}])
    for sid in ids[1:]:
        b.view(sid)
    assert b.get(ids[0]).image is None  # evicted to bound memory
    assert b.report(ids[0])["findings"][0]["text"] == "dark"
    img, meta, *_ = b.view(ids[0], tile_id="r0c0")  # transparent reload
    assert content(img, meta).getpixel((0, 0)) == (0, 10, 20) and b.get(ids[0]).reloads >= 1
    listed = b.report()["sessions"]
    assert {s["session"] for s in listed} == set(ids)
    # A changed source is refused, but its notes stay reportable.
    for sid in ids[1:]:
        b.view(sid)
    Image.new("RGB", (400, 300), "white").save(paths[0])
    with pytest.raises(ValueError, match="changed on disk"):
        b.view(ids[0])
    assert b.report(ids[0])["coverage"]["observed_views"] == 1


def test_compare_pins_both_images_when_memory_is_tight(tmp_path, monkeypatch):
    monkeypatch.setattr(wb, "MAX_RESIDENT_PIXELS", 150_000)
    a = tmp_path / "a.png"; c = tmp_path / "c.png"
    Image.new("RGB", (400, 300), "black").save(a); Image.new("RGB", (400, 300), "white").save(c)
    b = Workbench(); s1 = b.open(a)["session"]; s2 = b.open(c)["session"]
    assert compare(b, s1, s2)[1]["changed_pixels"] == 120_000


def test_session_cap_drops_oldest_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(wb, "MAX_SESSIONS", 3)
    p = tmp_path / "s.png"; Image.new("RGB", (2, 2)).save(p)
    b = Workbench(); ids = [b.open(p)["session"] for _ in range(4)]
    assert len(b.sessions) == 3
    with pytest.raises(ValueError, match="unknown session"):
        b.report(ids[0])
    closed = b.close(ids[-1])
    assert "handoff_markdown" in closed and closed["closed"] == ids[-1]
    with pytest.raises(ValueError):
        b.view(ids[-1])


def test_maximum_tiles_plus_overview_can_complete(tmp_path):
    p = tmp_path / "s.png"; Image.new("RGB", (2048, 2048), (10, 20, 30)).save(p)
    b = Workbench(); sid = b.open(p, tile=128)["session"]
    assert len(b.get(sid).tiles) == 256
    b.view(sid)
    for tile in b.get(sid).tiles:
        _, v, *_ = b.view(sid, tile_id=tile["id"])
        b.note(sid, v["id"], "flat")
    r = b.report(sid)
    assert r["coverage"]["delivered_views"] == 257 and r["coverage"]["detail_observed_fraction"] == 1


def test_concurrent_calls_have_unique_receipts(source):
    from concurrent.futures import ThreadPoolExecutor
    b = Workbench(); sid = b.open(source)["session"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts = list(pool.map(lambda _: b.view(sid, box=[0, 0, 10, 10])[1]["id"], range(32)))
    assert len(set(receipts)) == 32


def test_report_markdown_escapes_and_lists_everything(source):
    b = Workbench(); sid = b.open(source, goal="Find | pipes\nand lines", frame_number=12, timestamp=0.48)["session"]
    _, v, *_ = b.view(sid, tile_id="r0c0")
    b.note(sid, v["id"], "obs with | pipe", [{"box": [0, 0, 1, 1], "text": "a|b\nc", "confidence": "uncertain"}])
    md = b.report(sid)["handoff_markdown"]
    assert "a\\|b\u21b5c" in md and "Find | pipes\u21b5and lines" in md and "number 12, PTS 0.48" in md
    assert "pending tiles: r0c1" in md and "SHA-256" in md


# ---------------------------------------------------------------- comparison

def test_comparison_alpha_exact_bbox_and_regions(tmp_path):
    a = tmp_path / "a.png"; z = tmp_path / "b.png"
    im = Image.new("RGBA", (100, 50), (23, 45, 67, 255)); im.save(a)
    im.putpixel((99, 49), (23, 45, 67, 0)); im.putpixel((3, 4), (99, 45, 67, 255)); im.save(z)
    b = Workbench(); s1 = b.open(a)["session"]; s2 = b.open(z)["session"]
    _, report, *_ = compare(b, s1, s2)
    assert report["changed_pixels"] == 2 and report["changed_box"] == [3, 4, 100, 50]
    assert sorted(r["box"] for r in report["changed_regions"]) == [[3, 4, 4, 5], [99, 49, 100, 50]]
    assert b.report(s1)["coverage"]["delivered_views"] == 0
    assert compare(b, s1, s1)[1]["changed_pixels"] == 0
    for bad in ([], [0, 0, 0, 0]):
        with pytest.raises(ValueError): compare(b, s1, s2, box=bad)
    for t in (-1, 255, 2.5):
        with pytest.raises(ValueError, match="threshold"): compare(b, s1, s2, threshold=t)
    img, report, *_ = compare(b, s1, s2, box=[97, 47, 100, 50])
    assert report["changed_box"] == [99, 49, 100, 50] and fits_budget(*img.size)


def test_one_pixel_change_stays_visible_in_downscaled_4k_comparison(tmp_path):
    a = tmp_path / "a.png"; z = tmp_path / "b.png"
    im = Image.new("RGB", (3840, 2160), (40, 40, 40)); im.save(a)
    im.putpixel((2001, 1501), (41, 80, 40)); im.save(z)
    b = Workbench(); s1 = b.open(a)["session"]; s2 = b.open(z)["session"]
    img, meta, *_ = compare(b, s1, s2)
    assert meta["panel_scale"] < 0.25 and fits_budget(*img.size)
    l, t, r, bt = meta["panel_boxes"]["changes"]
    sx, sy = panel_scale(meta)
    assert (255, 40, 40) in set(img.crop((l, t, r, bt)).get_flattened_data())
    # Panel edges map back exactly to the compared box edges on both axes.
    assert (r - l) / sx == pytest.approx(3840) and (bt - t) / sy == pytest.approx(2160)
    red = [(x, y) for y in range(t, bt) for x in range(l, r) if img.getpixel((x, y)) == (255, 40, 40)]
    assert any(abs((x - l) / sx - 2001) < 1 / sx + 1 and abs((y - t) / sy - 1501) < 1 / sy + 1 for x, y in red)
    img, meta, *_ = compare(b, s1, s2, box=[1900, 1400, 2100, 1600])
    l, t, r, bt = meta["panel_boxes"]["changes"]
    sx, sy = panel_scale(meta)
    red = [(x, y) for y in range(t, bt) for x in range(l, r) if img.getpixel((x, y)) == (255, 40, 40)]
    assert red and all(1900 + (x - l) / sx // 1 == 2001 and 1400 + (y - t) / sy // 1 == 1501 for x, y in red)
    assert meta["changed_regions"] == [{"box": [2001, 1501, 2002, 1502], "changed_pixels_in_box": 1}]
    assert (255, 40, 40) in set(img.get_flattened_data())


def test_comparison_size_mismatch_explains(tmp_path):
    a = tmp_path / "a.png"; z = tmp_path / "b.png"
    Image.new("RGB", (10, 10)).save(a); Image.new("RGB", (30, 11)).save(z)
    b = Workbench()
    with pytest.raises(ValueError, match="A is 10x10 and B is 30x11"):
        compare(b, b.open(a)["session"], b.open(z)["session"])


# ---------------------------------------------------------------- paths

def test_path_spellings_agents_send(tmp_path, monkeypatch):
    p = tmp_path / "dir with space" / "shot.png"; p.parent.mkdir(); Image.new("RGB", (4, 4), "red").save(p)
    posix = p.as_posix()
    spellings = [str(p), f'"{p}"', f"  '{p}' ", posix, p.as_uri()]
    if os.name == "nt":
        drive, rest = posix.split(":", 1)
        spellings += [f"/{drive.lower()}{rest}", f"/mnt/{drive.lower()}{rest}", "\\\\?\\" + str(p)]
    for s in spellings:
        img, info = load_source(s, require_absolute=True)
        assert Path(info["path"]) == p.resolve(), s
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="absolute path"):
        normalize_path("dir with space/shot.png", require_absolute=True)
    assert load_source("dir with space/shot.png")[1]["width"] == 4  # CLI resolves against its own cwd


def test_rejected_paths_say_why(tmp_path):
    for bad, msg in [("https://example.com/a.png", "never fetched"), ("data:image/png;base64,AAAA", "never fetched"),
                     ("\\\\server\\share\\a.png", "network"), ("//server/share/a.png", "network"),
                     ("file://server/share/a.png", "network"), ("", "empty"), ("   ", "empty")]:
        with pytest.raises(ValueError, match=msg):
            normalize_path(bad)
    if os.name == "nt":
        with pytest.raises(ValueError, match="network"):
            normalize_path("\\\\?\\UNC\\server\\share\\a.png")
    with pytest.raises(ValueError, match="no such file"):
        load_source(tmp_path / "missing.png")
    with pytest.raises(ValueError, match="directory"):
        load_source(tmp_path)
    empty = tmp_path / "empty.png"; empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_source(empty)
    with pytest.raises(ValueError, match="string"):
        normalize_path(42)


# ---------------------------------------------------------------- formats

@pytest.mark.parametrize("payload,expected", [
    (b"%PDF-1.7\n", "PDF document"), (b"<svg xmlns='http://www.w3.org/2000/svg'/>", "SVG"),
    (b"8BPS\x00\x01" + b"\x00" * 30, "Photoshop"), (b"v/1\x01" + b"\x00" * 30, "OpenEXR"),
    (b"#?RADIANCE\n", "Radiance"), (b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16, "video"),
    (b"\x1aE\xdf\xa3" + b"\x00" * 20, "WebM"), (b"not an image at all", "not a supported raster"),
])
def test_unsupported_files_name_the_conversion(tmp_path, payload, expected):
    p = tmp_path / "thing.bin"; p.write_bytes(payload)
    with pytest.raises(ValueError, match=expected) as err:
        load_source(p)
    assert "Supported: PNG" in str(err.value) and "BytesIO" not in str(err.value)


def test_eps_never_reaches_ghostscript(tmp_path):
    p = tmp_path / "drawing.eps"
    p.write_text("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 20 20\nshowpage\n")
    with pytest.raises(ValueError, match="not a supported raster"):
        load_source(p)


def test_truncated_png_is_reported_as_corrupt(tmp_path):
    p = tmp_path / "t.png"; noise(64, 64).save(p)
    p.write_bytes(p.read_bytes()[:400])
    with pytest.raises(ValueError, match="corrupt|truncated"):
        load_source(p)


@pytest.mark.parametrize("fmt,ext", [("TGA", "tga"), ("DDS", "dds"), ("ICO", "ico"), ("BMP", "bmp"), ("WEBP", "webp"),
                                     ("TIFF", "tif"), ("PPM", "ppm"), ("JPEG", "jpg"), ("QOI", "qoi"), ("AVIF", "avif")])
def test_common_raster_formats_open(tmp_path, fmt, ext):
    p = tmp_path / f"s.{ext}"
    try:
        Image.new("RGBA" if fmt in ("TGA", "ICO", "WEBP", "DDS", "QOI") else "RGB", (32, 32), (200, 10, 10, 255)).save(p)
    except (KeyError, OSError, ValueError):
        pytest.skip(f"Pillow build cannot write {fmt}")
    img, info = load_source(p)
    assert img.size == (32, 32) and info["format"].split(" ")[0] in (fmt, "MPO")
    r, g, bl, a = img.getpixel((16, 16))
    assert r > 150 and g < 60 and a == 255


def test_heif_opens_when_installed(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    p = tmp_path / "photo.heic"
    Image.new("RGB", (64, 48), (20, 160, 40)).save(p, quality=95)
    img, info = load_source(p)
    assert info["format"] == "HEIF" and img.size == (64, 48)
    assert img.getpixel((32, 24))[1] > 120


def test_icc_profile_reported(tmp_path):
    from PIL import ImageCms
    p = tmp_path / "icc.png"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    Image.new("RGB", (8, 8)).save(p, icc_profile=profile.tobytes())
    info = load_source(p)[1]
    assert "sRGB" in info["icc_profile"] and "not applied" in info["color_management"]


# ---------------------------------------------------------------- high-bit, pages, orientation

def test_high_bit_gray_reject_reduce_stretch(tmp_path):
    p = tmp_path / "height.png"
    im = Image.new("I;16", (4, 2), 1000); im.putpixel((0, 0), 40000); im.putpixel((1, 0), 2000); im.save(p)
    with pytest.raises(ValueError, match="high_bit='reduce'"):
        load_source(p)
    img, info = load_source(p, high_bit="reduce")
    assert img.getpixel((0, 0))[:3] == (156, 156, 156) and img.getpixel((2, 0))[0] == 3  # value >> 8
    assert info["display_conversion"]["source_value_range"] == [1000, 40000]
    img, info = load_source(p, high_bit="stretch")
    assert img.getpixel((0, 0))[0] == 255 and img.getpixel((2, 0))[0] == 0 and img.getpixel((1, 0))[0] == 7
    b = Workbench(); sid = b.open(p, high_bit="stretch")["session"]
    assert "stretch" in b.report(sid)["handoff_markdown"]


def test_high_bit_rgb_png_and_tiff(tmp_path):
    p = png16_rgb(tmp_path / "render16.png", 3, 2, (0xFF00, 0x8000, 0x0100))
    with pytest.raises(ValueError, match="16 bits"):
        load_source(p)
    img, info = load_source(p, high_bit="reduce")
    assert img.getpixel((1, 1)) == (255, 128, 1, 255) and info["bits_per_sample"] == 16
    with pytest.raises(ValueError, match="single-channel"):
        load_source(p, high_bit="stretch")
    # One RGB16 TIFF pixel. Pillow exposes mode RGB despite 16-bit samples.
    tags = [(256, 4, 1, 1), (257, 4, 1, 1), (258, 3, 3, 134), (259, 3, 1, 1), (262, 3, 1, 2), (273, 4, 1, 140),
            (277, 3, 1, 3), (278, 4, 1, 1), (279, 4, 1, 6), (284, 3, 1, 1)]
    raw = b"II" + struct.pack("<HIH", 42, 8, len(tags))
    raw += b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I", 0)
    raw += struct.pack("<HHHHHH", 16, 16, 16, 10000, 30000, 60000)
    t = tmp_path / "rgb16.tiff"; t.write_bytes(raw)
    with pytest.raises(ValueError, match="high-bit"):
        load_source(t)
    assert load_source(t, high_bit="reduce")[1]["bits_per_sample"] == 16


def test_float_and_nan_sources(tmp_path):
    p = tmp_path / "f.tif"
    im = Image.new("F", (3, 1), 0.25); im.putpixel((1, 0), 0.75); im.save(p)
    with pytest.raises(ValueError, match="stretch"):
        load_source(p, high_bit="reduce")
    img, info = load_source(p, high_bit="stretch")
    assert img.getpixel((1, 0))[0] == 255 and img.getpixel((0, 0))[0] == 0
    q = tmp_path / "nan.tif"
    im.putpixel((2, 0), float("nan")); im.save(q)
    with pytest.raises(ValueError, match="NaN"):
        load_source(q, high_bit="stretch")


def test_animated_pages_with_container_timing(tmp_path):
    frames = [Image.new("RGB", (8, 8), c) for c in ("red", "lime", "blue")]
    for ext in ("gif", "png", "webp"):
        p = tmp_path / f"anim.{ext}"
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=[100, 250, 400], loop=0,
                       **({"lossless": True} if ext == "webp" else {}))
        with pytest.raises(ValueError, match="page=0..2"):
            load_source(p)
        img, info = load_source(p, page=2)
        assert img.getpixel((4, 4))[2] > 200 and img.getpixel((4, 4))[0] < 40, ext
        assert info["pages"] == 3 and info["page"] == 2
        assert info["container_timing"]["start_ms"] == 350 and info["container_timing"]["duration_ms"] == 400
        with pytest.raises(ValueError, match="does not exist"):
            load_source(p, page=3)
    b = Workbench(); sid = b.open(tmp_path / "anim.gif", page=1)["session"]
    b.close(sid)


def test_mpo_opens_primary_image(tmp_path):
    p = tmp_path / "camera.mpo"
    Image.new("RGB", (16, 16), "red").save(p, "MPO", save_all=True, append_images=[Image.new("RGB", (16, 16), "blue")])
    img, info = load_source(p)
    assert info["page"] == 0 and info["pages"] == 2 and "primary" in info["page_note"]
    assert img.getpixel((8, 8))[0] > 200


def test_rotation_transparency_and_checker(tmp_path):
    p = tmp_path / "oriented.jpg"
    im = Image.new("RGB", (80, 40), "red"); exif = im.getexif(); exif[274] = 6
    im.save(p, exif=exif)
    img, info = load_source(p)
    assert img.size == (40, 80) and info["exif_orientation"] == 6 and info["stored_size"] == [80, 40]
    q = tmp_path / "transparent.png"
    Image.new("RGBA", (40, 40), (12, 34, 56, 0)).save(q)
    b = Workbench(); sid = b.open(q)["session"]
    for bg, px in (("white", (255, 255, 255)), ("black", (0, 0, 0))):
        img, meta, *_ = b.view(sid, background=bg)
        assert content(img, meta).getpixel((0, 0)) == px
    img, meta, *_ = b.view(sid, zoom=1)
    c = content(img, meta)
    assert c.getpixel((0, 0)) == (255, 255, 255) and c.getpixel((16, 0)) == (192, 192, 192)


def test_large_source_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(wb, "MAX_PIXELS", 1000)
    p = tmp_path / "big.png"; Image.new("RGB", (40, 40)).save(p)
    with pytest.raises(ValueError, match="megapixel|MP"):
        load_source(p)
    monkeypatch.setattr(wb, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="MB"):
        load_source(p)


# ---------------------------------------------------------------- pack and legacy CLI

def test_pack_fidelity_and_no_overwrite(source, tmp_path):
    directory = tmp_path / "pack"
    prepare(source, directory, "Read every border", frame_number=42, timestamp=1.25)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["frame"]["number"] == 42 and manifest["inspection_status"] == "prepared only; no views inspected"
    with Image.open(source) as original:
        for view in manifest["views"][1:]:
            with Image.open(directory / view["file"]) as crop:
                assert view["detail_eligible"]
                got = crop.crop(view["content_box"])
                expected = original.crop(view["box"]).convert("RGB").resize(got.size, Image.Resampling.NEAREST)
                assert got.tobytes() == expected.tobytes()
    assert "content_box" in (directory / "index.md").read_text()
    with pytest.raises(FileExistsError):
        prepare(source, directory)


def test_pack_page_and_high_bit(tmp_path):
    p = tmp_path / "anim.gif"
    Image.new("RGB", (8, 8), "red").save(p, save_all=True, append_images=[Image.new("RGB", (8, 8), "blue")])
    prepare(p, tmp_path / "pk", page=1)
    assert json.loads((tmp_path / "pk" / "manifest.json").read_text())["source"]["page"] == 1


def run_cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", *map(str, args)], capture_output=True,
                          text=True, cwd=ROOT)


def test_cli_errors_are_one_line_messages(tmp_path):
    pdf = tmp_path / "doc.pdf"; pdf.write_bytes(b"%PDF-1.4\n")
    for args in (["crop", pdf, 0, 0, 2, 2, "-o", tmp_path / "x.png"], ["prepare", pdf, "-o", tmp_path / "new"]):
        result = run_cli(*args)
        assert result.returncode != 0 and "Traceback" not in result.stderr and "PDF document" in result.stderr


def test_cli_legacy_crop_uses_oriented_pixels(tmp_path):
    p = tmp_path / "o.jpg"
    im = Image.new("RGB", (80, 40), "black"); im.paste((255, 0, 0), (0, 0, 10, 40))
    exif = im.getexif(); exif[274] = 6; im.save(p, exif=exif, quality=100)
    out = tmp_path / "crop.png"
    result = run_cli("crop", p, 0, 0, 40, 10, "-o", out, "--zoom", "1")
    assert result.returncode == 0, result.stderr
    assert "EXIF 6 applied" in result.stderr
    with Image.open(out) as crop:
        assert crop.size[0] > 40  # ruler margin + 40 oriented columns


# ---------------------------------------------------------------- review regressions (Sol, 2026-11-16)

def test_mixed_separator_unc_refused_before_any_filesystem_call(monkeypatch):
    if os.name != "nt":
        pytest.skip("Windows path semantics")

    def boom(*a, **k):
        raise AssertionError("filesystem touched")
    monkeypatch.setattr(Path, "stat", boom)
    monkeypatch.setattr(Path, "exists", boom)
    for spelling in ("/\\server\\share\\a.png", "\\\\/server/share/a.png", "\\\\server\\share\\a.png",
                     "//?/UNC/server/share/a.png", "\\/server/share/a.png"):
        with pytest.raises(ValueError, match="network"):
            load_source(spelling)


def corner_marked(w=60, h=30):
    im = Image.new("RGB", (w, h), (20, 20, 20))
    im.paste((255, 0, 0), (0, 0, 8, 8))
    im.paste((0, 255, 0), (w - 8, 0, w, 8))
    im.paste((0, 0, 255), (0, h - 8, 8, h))
    return im


@pytest.mark.parametrize("orientation", range(1, 9))
def test_every_exif_orientation_applied_exactly_once(tmp_path, orientation):
    raw = corner_marked()
    expected = raw.transpose(wb.TRANSPOSE[orientation]) if orientation in wb.TRANSPOSE else raw
    for name, kwargs in (("t.tif", {}), ("lzw.tif", {"compression": "tiff_lzw"}), ("p.png", {}),
                         ("j.jpg", {"quality": 100})):
        p = tmp_path / f"{orientation}-{name}"
        exif = raw.getexif()
        exif[274] = orientation
        raw.save(p, exif=exif, **kwargs)
        img, info = load_source(p)
        assert img.size == expected.size, (name, orientation)
        assert info["exif_orientation"] == orientation and info["stored_size"] == list(raw.size)
        got = img.convert("RGB")
        if name.endswith(".jpg"):
            for x, y in ((3, 3), (expected.width - 4, 3), (3, expected.height - 4),
                         (expected.width - 4, expected.height - 4)):
                a, b = got.getpixel((x, y)), expected.getpixel((x, y))
                assert max(abs(i - j) for i, j in zip(a, b)) < 40, (name, orientation, (x, y), a, b)
        else:
            assert got.tobytes() == expected.tobytes(), (name, orientation)


def test_high_bit_tiff_with_orientation_rotates_once(tmp_path):
    im = Image.new("I;16", (40, 20), 1000)
    for x in range(5):  # putpixel: Pillow's paste(int) into I;16 duplicates the low byte (0xEA60 -> 0x6060)
        for y in range(5):
            im.putpixel((x, y), 60000)
    exif = im.getexif()
    exif[274] = 6
    p = tmp_path / "h.tif"
    im.save(p, exif=exif)
    img, info = load_source(p, high_bit="reduce")
    assert img.size == (20, 40) and img.getpixel((19, 0))[0] == 60000 >> 8


def test_reduce_keeps_eight_most_significant_bits_at_boundaries(tmp_path):
    p = tmp_path / "edges.png"
    im = Image.new("I;16", (5, 1))
    for x, v in enumerate((0xFF00, 255, 65535, 256, 0)):
        im.putpixel((x, 0), v)
    im.save(p)
    img, info = load_source(p, high_bit="reduce")
    assert [img.getpixel((x, 0))[0] for x in range(5)] == [255, 0, 255, 1, 0]
    assert info["display_conversion"]["formula"] == "display = value >> 8"


def test_high_bit_heif_and_ppm_are_not_silently_reduced(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    h = pillow_heif.from_bytes(mode="RGB;16", size=(8, 8), data=bytes(range(256)) * 3)
    p = tmp_path / "hdr.heic"
    h.save(p, quality=-1)
    with pytest.raises(ValueError, match="10 bits"):
        load_source(p)
    img, info = load_source(p, high_bit="reduce")
    assert info["bits_per_sample"] == 10 and "pillow-heif" in info["display_conversion"]["formula"]
    rgb = tmp_path / "rgb16.ppm"
    rgb.write_bytes(b"P6 2 1 65535\n" + bytes([0xFF, 0, 0x80, 0, 1, 0] * 2))
    with pytest.raises(ValueError, match="16 bits"):
        load_source(rgb)
    assert "PPM" in load_source(rgb, high_bit="reduce")[1]["display_conversion"]["formula"]
    gray = tmp_path / "g10.pgm"
    gray.write_bytes(b"P5 2 1 1023\n" + (1023).to_bytes(2, "big") + (512).to_bytes(2, "big"))
    img, info = load_source(gray, high_bit="reduce")
    assert info["bits_per_sample"] == 10 and [img.getpixel((x, 0))[0] for x in range(2)] == [255, 128]
    conversion = info["display_conversion"]
    assert conversion["source_value_range"] == [512, 1023] and conversion["decoded_value_range"] == [32800, 65535]
    assert "0..1023" in conversion["formula"]
    long_header = tmp_path / "long.ppm"
    long_header.write_bytes(b"P6\n" + b" " * 4096 + b"1 1\n65535\n" + bytes.fromhex("ff0080000100"))
    with pytest.raises(ValueError, match="16 bits"):
        load_source(long_header)
    plain = tmp_path / "plain.ppm"
    plain.write_bytes(b"P3\n" + b" " * 4096 + b"1 1\n65535\n65280 32768 256\n")
    with pytest.raises(ValueError, match="16 bits"):
        load_source(plain)
    raw16 = tmp_path / "raw16.pgm"
    raw16.write_bytes(b"P5\n" + b" " * 4096 + b"1 1\n65535\n" + bytes.fromhex("8000"))
    img, info = load_source(raw16, high_bit="reduce")
    assert img.getpixel((0, 0))[0] == 128 and info["display_conversion"]["formula"] == "display = value >> 8"
    plain_gray = tmp_path / "plain10.pgm"
    plain_gray.write_bytes(b"P2\n2 1\n1023\n512 1023\n")
    img, info = load_source(plain_gray, high_bit="reduce")
    assert [img.getpixel((x, 0))[0] for x in range(2)] == [128, 255]
    assert info["display_conversion"]["source_value_range"] == [512, 1023]
    pfm = tmp_path / "f.pfm"
    pfm.write_bytes(b"Pf\n2 1\n-1.0\n" + struct.pack("<ff", 0.25, 0.75))
    with pytest.raises(ValueError, match="32 bits"):
        load_source(pfm)
    img, info = load_source(pfm, high_bit="stretch")
    assert info["bits_per_sample"] == 32 and info["display_conversion"]["source_bits"] == 32
    assert [img.getpixel((x, 0))[0] for x in range(2)] == [0, 255]


def box(kind, payload):
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def heif_bytes(bits=10, decoy=True, ispe=(80, 40), irot=None, version=0):
    """Minimal ISO-BMFF: ftyp, an optional free box holding a decoy pixi, meta(pitm, iprp(ipco, ipma))."""
    props = [box(b"ispe", b"\x00" * 4 + ispe[0].to_bytes(4, "big") + ispe[1].to_bytes(4, "big")),
             box(b"pixi", b"\x00" * 4 + bytes([3, bits, bits, bits])),
             box(b"av1C", bytes([0x81, 0x00, 0x40 if bits == 10 else 0x60 if bits == 12 else 0x00, 0x00]))]
    if irot is not None:
        props.append(box(b"irot", bytes([irot // 90])))
    ipco = box(b"ipco", b"".join(props))
    item = (1).to_bytes(2 if version == 0 else 4, "big")
    ipma = box(b"ipma", bytes([version, 0, 0, 0]) + (1).to_bytes(4, "big") + item + bytes([len(props)]) +
               bytes(0x80 | (i + 1) for i in range(len(props))))
    meta = box(b"meta", b"\x00" * 4 + box(b"pitm", b"\x00" * 4 + (1).to_bytes(2, "big")) + box(b"iprp", ipco + ipma))
    free = box(b"free", b"pixi\x00\x00\x00\x00\x03\x08\x08\x08") if decoy else b""
    return box(b"ftyp", b"avif\x00\x00\x00\x00mif1") + free + meta


def test_container_precision_parsers():
    props = wb.heif_primary_properties(heif_bytes(10))
    assert props == {"bits": 10, "ispe": [80, 40], "irot": None}  # the decoy pixi in a free box is ignored
    assert wb.heif_primary_properties(heif_bytes(12, irot=90))["bits"] == 12
    assert wb.heif_primary_properties(heif_bytes(8, decoy=False, version=1, irot=270))["irot"] == 270
    assert wb.heif_primary_properties(b"no boxes at all") is None
    assert wb.heif_primary_properties(heif_bytes(10)[:40]) is None  # truncated container


def grid_bytes(tile_bits=8, other_bits=10, link=True, pixi_payload=None, ipma_truncate=False):
    """Primary grid item 1 (ispe only) derived via iref dimg from item 2; unrelated item 3 has other precision."""
    def av1c(bits):
        return box(b"av1C", bytes([0x81, 0x00, 0x40 if bits == 10 else 0x60 if bits == 12 else 0x00, 0x00]))
    props = [box(b"ispe", b"\x00" * 4 + (64).to_bytes(4, "big") + (64).to_bytes(4, "big")), av1c(tile_bits),
             av1c(other_bits)]
    if pixi_payload is not None:
        props.append(box(b"pixi", pixi_payload))
    entries = [(1, [1] + ([4] if pixi_payload is not None else [])), (2, [2]), (3, [3])]
    body = b"".join(item.to_bytes(2, "big") + bytes([len(ix)]) + bytes(0x80 | i for i in ix) for item, ix in entries)
    ipma_payload = bytes([0, 0, 0, 0]) + len(entries).to_bytes(4, "big") + body
    if ipma_truncate:
        ipma_payload = ipma_payload[:-1]
    iprp = box(b"iprp", box(b"ipco", b"".join(props)) + box(b"ipma", ipma_payload))
    iref = box(b"iref", b"\x00" * 4 + box(b"dimg", (1).to_bytes(2, "big") + (1).to_bytes(2, "big") +
                                           (2).to_bytes(2, "big"))) if link else b""
    meta = box(b"meta", b"\x00" * 4 + box(b"pitm", b"\x00" * 4 + (1).to_bytes(2, "big")) + iref + iprp)
    return box(b"ftyp", b"avif\x00\x00\x00\x00mif1") + meta


def test_grid_precision_follows_dimg_and_malformed_fields_are_unknown():
    assert wb.heif_primary_properties(grid_bytes(8, 10))["bits"] == 8  # not the unrelated 10-bit item
    assert wb.heif_primary_properties(grid_bytes(10, 8))["bits"] == 10
    assert wb.heif_primary_properties(grid_bytes(8, 10, link=False))["bits"] is None  # unknown, not guessed
    assert wb.heif_primary_properties(grid_bytes(pixi_payload=b"\x00" * 4 + b"\x03\x08")) is None  # 3 channels, 1 given
    assert wb.heif_primary_properties(grid_bytes(ipma_truncate=True)) is None
    header = bytearray(148)
    header[:4] = b"DDS "
    header[84:88] = b"DX10"
    header[128:132] = (95).to_bytes(4, "little")
    assert wb._dds_bits(bytes(header)) == 16
    header[128:132] = (28).to_bytes(4, "little")
    assert wb._dds_bits(bytes(header)) == 8
    assert wb._ppm_maxval(b"P6\n# comment 999\n4 4\n# again\n1023\n") == 1023


def test_apng_fractional_delays_accumulate_exactly(tmp_path):
    frames = [Image.new("RGB", (4, 4), c) for c in ("red", "lime", "blue")]
    p = tmp_path / "a.png"
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=[1000 / 60] * 3)
    info = load_source(p, page=2)[1]
    assert info["container_timing"]["start_ms"] == pytest.approx(33.333, abs=0.001)
    assert info["container_timing"]["duration_ms"] == pytest.approx(16.667, abs=0.001)


def test_report_is_an_independent_snapshot(source):
    b = Workbench()
    sid = b.open(source)["session"]
    _, v, *_ = b.view(sid, tile_id="r0c0")
    before = b.report(sid, include_views=True)
    b.note(sid, v["id"], "later note", [{"box": [0, 0, 1, 1], "text": "x", "confidence": "likely"}])
    assert before["views"][0]["notes"] == [] and before["findings"] == []
    before["views"][0]["box"][0] = 999
    assert b.report(sid, include_views=True)["views"][0]["box"][0] == 0


def test_compare_releases_pins_after_success_and_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(wb, "MAX_RESIDENT_PIXELS", 150_000)
    a, c, d = tmp_path / "a.png", tmp_path / "c.png", tmp_path / "d.png"
    Image.new("RGB", (400, 300), "black").save(a)
    Image.new("RGB", (400, 300), "white").save(c)
    Image.new("RGB", (300, 400)).save(d)
    b = Workbench()
    s1, s2, s3 = (b.open(x)["session"] for x in (a, c, d))

    def resident():
        return sum(s.image.width * s.image.height for s in b.sessions.values() if s.image is not None)
    compare(b, s1, s2)
    assert resident() <= wb.MAX_RESIDENT_PIXELS
    for bad in (lambda: compare(b, s1, s3), lambda: compare(b, s1, s2, box=[0, 0, 0, 0])):
        with pytest.raises(ValueError):
            bad()
        assert resident() <= wb.MAX_RESIDENT_PIXELS


def test_every_long_tick_has_a_label(tmp_path):
    p = tmp_path / "s.png"
    noise(1400, 900).save(p)
    b = Workbench()
    info = b.open(p)
    img, meta, *_ = b.view(info["session"], tile_id="r1c1")  # origin 576 next to the 580 multiple
    cl, ct = meta["content_box"][:2]
    margin = img.crop((cl, 0, img.width, ct)).convert("L")
    long_ticks = [x for x in range(margin.width) if margin.getpixel((x, ct - 4)) > 200]
    assert long_ticks  # long ticks occupy rows ct-5..ct-1; short ones only ct-2..ct-1
    for x in long_ticks:  # label ink starts right of (or just left of) each long tick
        assert any(margin.getpixel((xx, yy)) > 200 for xx in range(max(0, x - 40), min(margin.width, x + 12))
                   for yy in range(0, ct - 8)), x


def test_ruler_ticks_sit_on_their_own_pixel_edges(tmp_path):
    p = tmp_path / "s.png"
    Image.new("RGB", (100, 100), (10, 10, 10)).save(p)
    b = Workbench()
    sid = b.open(p)["session"]
    img, meta, *_ = b.view(sid, box=[0, 0, 100, 100], zoom=1)
    cl, ct = meta["content_box"][:2]
    margin = img.crop((cl, 0, img.width, ct)).convert("L")
    # No tick for the excluded boundary 100: the last content column (source x 99) carries no tick mark.
    assert max(margin.getpixel((99, y)) for y in range(ct - 7, ct)) < 100
    assert max(margin.getpixel((50, y)) for y in range(ct - 7, ct)) > 200  # labelled major tick at source x = 50
    # y labels (every 20 rows here) are centred on their tick: the label for row 40 straddles output row ct + 40.
    left = img.crop((0, 0, cl, img.height)).convert("L")
    ink = [y for y in range(img.height) if max(left.getpixel((x, y)) for x in range(cl - 8)) > 200]
    near = [y for y in ink if abs(y - (ct + 40)) <= 7]
    assert near and min(near) < ct + 40 < max(near)
    origin = [y for y in ink if y <= ct + 7]  # the origin label (row 0) is centred on its tick at ct as well
    assert origin and min(origin) < ct < max(origin)
    # A tiny zoomed box still carries its absolute origin label.
    img, meta, *_ = b.view(sid, box=[7, 9, 9, 11])
    assert meta["scale_xy"] == [16, 16]
    top = img.crop((meta["content_box"][0], 0, img.width, meta["content_box"][1])).convert("L")
    assert max(top.get_flattened_data()) > 200


def test_channel_enhancement_separates_equal_brightness_colours(tmp_path):
    p = tmp_path / "yc.png"
    im = Image.new("RGB", (60, 20), (236, 228, 196))
    ImageDraw.Draw(im).rectangle((20, 5, 40, 15), fill=(255, 238, 0))
    im.save(p)
    b = Workbench()
    sid = b.open(p)["session"]

    def contrast(enhance):
        img, meta, *_ = b.view(sid, enhance=enhance, ruler=False)
        sx, sy = meta["scale_xy"]
        return abs(img.getpixel((5, 5))[0] - img.getpixel((int(30 * sx), int(10 * sy)))[0])
    assert contrast("grayscale") < 20 and contrast("blue") > 200
    for enhance in ("red", "green", "saturation"):
        assert not b.view(sid, enhance=enhance)[1]["detail_eligible"]


def test_cli_view_renders_requested_zoom_to_a_new_file(tmp_path):
    src = tmp_path / "s.png"
    im = Image.new("RGB", (50, 40), (10, 20, 30))
    im.putpixel((12, 7), (200, 100, 0))
    im.save(src)
    out = tmp_path / "v.png"
    result = run_cli("view", src, "-o", out, "--box", "10,5,14,9", "--enhance", "blue")
    assert result.returncode == 0, result.stderr
    meta = json.loads(result.stdout)
    assert meta["box"] == [10, 5, 14, 9] and meta["scale_xy"] == [16, 16] and meta["enhance"] == "blue"
    result = run_cli("view", src, "-o", out)
    assert result.returncode != 0 and "already exists" in result.stderr
    result = run_cli("view", src, "-o", tmp_path / "w.png", "--box", "1,2,3")
    assert result.returncode != 0 and "left,top,right,bottom" in result.stderr
    result = run_cli("view", src, "-o", tmp_path / "x.png", "--box", "0,0,60,10")  # overshoot: clipped, reported
    assert result.returncode == 0 and json.loads(result.stdout)["requested_box"] == [0, 0, 60, 10]
    result = run_cli("view", src, "-o", tmp_path / "y.png", "--box", "60,0,70,10")
    assert result.returncode != 0 and "does not overlap" in result.stderr and "Traceback" not in result.stderr


def test_report_is_compact_by_default_and_fits_inline_limits(tmp_path):
    p = tmp_path / "big.png"
    noise(3840, 2160).save(p)
    b = Workbench()
    sid = b.open(p)["session"]
    for t in b.get(sid).tiles:
        _, v, *_ = b.view(sid, tile_id=t["id"])
        b.note(sid, v["id"], "x" * 600, [{"box": [t["box"][0], t["box"][1], t["box"][0] + 5, t["box"][1] + 5],
                                          "text": "y" * 120, "confidence": "likely"}] * 2)
    compact = json.dumps(b.report(sid))
    full = json.dumps(b.report(sid, include_views=True))
    assert "views_omitted" in compact and len(compact) < 50_000 < len(full)  # Claude Code inlines up to 50k chars


@pytest.mark.parametrize("size", [(1, 1), (1, 20000), (20000, 1), (3, 5000)])
def test_thin_and_tiny_images_render_every_tile_natively_with_origin_labels(tmp_path, size):
    p = tmp_path / "thin.png"
    Image.new("RGB", size, (200, 50, 50)).save(p)
    b = Workbench()
    info = b.open(p)
    for tid in [None] + [t["id"] for t in info["tiles"]]:
        img, meta, *_ = b.view(info["session"], tile_id=tid)
        assert fits_budget(*img.size)
        if tid:
            assert meta["detail_eligible"]
        cl, ct, cr, cb = meta["content_box"]
        top = img.crop((cl, 0, img.width, ct)).convert("L")
        left = img.crop((0, ct, cl, img.height)).convert("L")
        assert max(top.get_flattened_data()) > 200 and max(left.get_flattened_data()) > 200, (tid, img.size)
        assert content(img, meta).getpixel((0, 0)) == (200, 50, 50)


def test_heif_orientation_provenance_and_stored_size(tmp_path):
    pytest.importorskip("pillow_heif")
    src = corner_marked(80, 40)
    exif = src.getexif()
    exif[274] = 6
    p = tmp_path / "o.heic"
    src.save(p, exif=exif, quality=95)
    img, info = load_source(p)
    # pillow-heif follows container transforms (none here) and moves EXIF orientation aside: reported, not reapplied.
    assert info["exif_orientation"] == 6 and "libheif" in info["orientation_applied"]
    assert info["stored_size"] == [80, 40] and img.size == (80, 40)


def test_avif_orientation_applied_once_and_unknown_depth_refused(tmp_path, monkeypatch):
    if "AVIF" not in wb.raster_formats():
        pytest.skip("no AVIF decoder")
    src = corner_marked(80, 40)
    exif = src.getexif()
    exif[274] = 6
    p = tmp_path / "o.avif"
    src.save(p, exif=exif, quality=95)
    img, info = load_source(p)
    assert img.size == (40, 80) and info["orientation_applied"] == "EXIF 6 applied" and info["stored_size"] == [80, 40]
    assert img.getpixel((35, 4))[0] > 150  # the red top-left marker is now top-right
    monkeypatch.setattr(wb, "heif_primary_properties", lambda raw: None)
    with pytest.raises(ValueError, match="could not be established"):
        load_source(p)
    assert load_source(p, high_bit="reduce")[1]["display_conversion"]["source_bits"] is None


def test_narrow_crop_at_four_digit_coordinate_keeps_origin_label(tmp_path):
    p = tmp_path / "wide.png"
    Image.new("RGB", (3000, 10), (40, 40, 40)).save(p)
    b = Workbench()
    sid = b.open(p)["session"]
    img, meta, *_ = b.view(sid, box=[2000, 0, 2001, 1])
    cl, ct = meta["content_box"][:2]
    top = img.crop((cl, 0, img.width, ct - 7)).convert("L")  # label rows above the ticks
    assert max(top.get_flattened_data()) > 200 and fits_budget(*img.size)


def test_concurrent_notes_and_reports_stay_consistent(source):
    from concurrent.futures import ThreadPoolExecutor
    b = Workbench()
    sid = b.open(source)["session"]
    ids = [b.view(sid, box=[i, i, i + 4, i + 4])[1]["id"] for i in range(16)]

    def note(i):
        b.note(sid, ids[i], f"view {i}", [{"box": [i, i, i + 1, i + 1], "text": "dot", "confidence": "likely"}])

    def report(_):
        r = b.report(sid, include_views=True)
        assert len(r["findings"]) == sum(len(n["findings"]) for v in r["views"] for n in v["notes"])
        assert r["coverage"]["observed_views"] == sum(1 for v in r["views"] if v["notes"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda k: note(k) if k < 16 else report(k), range(48)))
    assert len(b.report(sid)["findings"]) == 16


def test_cli_legacy_commands_select_pages_and_say_cli_flags(tmp_path):
    gif = tmp_path / "anim.gif"
    Image.new("RGB", (8, 8), "red").save(gif, save_all=True, append_images=[Image.new("RGB", (8, 8), "blue")])
    result = run_cli("crop", gif, 0, 0, 4, 4, "-o", tmp_path / "c.png", "--zoom", "1")
    assert result.returncode != 0 and "--page 0..1" in result.stderr and "page=" not in result.stderr
    result = run_cli("crop", gif, 0, 0, 4, 4, "-o", tmp_path / "c.png", "--zoom", "1", "--page", "1")
    assert result.returncode == 0, result.stderr
    f = tmp_path / "f.tif"
    Image.new("F", (4, 4), 0.5).save(f)
    result = run_cli("grid", f, "-o", tmp_path / "g.png")
    assert result.returncode != 0 and "--high-bit stretch" in result.stderr
    assert run_cli("grid", f, "-o", tmp_path / "g2.png", "--high-bit", "stretch").returncode == 0


def test_finding_past_its_view_is_clipped_and_keeps_the_requested_box(source):
    b = Workbench()
    sid = b.open(source)["session"]
    _, v, *_ = b.view(sid, box=[100, 100, 120, 140])
    result = b.note(sid, v["id"], "line continues below", [{"box": [110, 90, 111, 400], "text": "seam",
                                                            "confidence": "likely"}])
    assert result["clipped_findings"]["indices"] == [0]
    finding = b.report(sid)["findings"][0]
    assert finding["box"] == [110, 100, 111, 140] and finding["requested_box"] == [110, 90, 111, 400]
    assert "requested [110, 90, 111, 400]" in b.report(sid)["handoff_markdown"]
    assert "requested [110, 90, 111, 400]" in b.close(sid)["handoff_markdown"]


def test_multipage_heif_keeps_selected_image_orientation_and_primary_default(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    first, second = corner_marked(80, 40), corner_marked(60, 30).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    heif = pillow_heif.from_pillow(first)
    heif.add_from_pillow(second)
    exif = second.getexif()
    exif[274] = 6
    heif[1].info["exif"] = exif.tobytes()
    p = tmp_path / "two.heic"
    heif.save(p, quality=95, primary_index=1)
    # pillow-heif stores EXIF 6 as a container irot; libheif applies it once and the EXIF tag stays provenance.
    img, info = load_source(p)  # no page: the primary image, like MPO
    assert img.size == (30, 60) and "primary" in info["page_note"] and info["exif_orientation"] == 6
    assert info["stored_size"] == [60, 30] and "libheif" in info["orientation_applied"]
    img, info = load_source(p, page=1)
    assert img.size == (30, 60) and info["exif_orientation"] == 6 and info["stored_size"] == [60, 30]
    img, info = load_source(p, page=0)
    assert img.size == (80, 40) and info["stored_size"] is None  # non-primary: transform not parsed, not guessed


def test_bitonal_pnm_opens_by_default(tmp_path):
    for name, raw in (("p1.pbm", b"P1\n2 1\n0 1\n"), ("p4.pbm", b"P4\n2 1\n" + bytes([0b01000000]))):
        p = tmp_path / name
        p.write_bytes(raw)
        img, info = load_source(p)
        assert info["bits_per_sample"] == 1 and info["display_conversion"] is None
        assert img.getpixel((0, 0))[:3] == (255, 255, 255) and img.getpixel((1, 0))[:3] == (0, 0, 0)


def test_animated_avif_reports_container_timing(tmp_path):
    if "AVIF" not in wb.raster_formats():
        pytest.skip("no AVIF decoder")
    p = tmp_path / "anim.avif"
    frames = [Image.new("RGB", (16, 16), c) for c in ("red", "blue")]
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=[40, 120])
    for page, start, duration in ((0, 0, 40), (1, 40, 120)):
        info = load_source(p, page=page, high_bit="reduce")[1]
        assert info["container_timing"]["start_ms"] == start and info["container_timing"]["duration_ms"] == duration


def test_handoff_markdown_keeps_transcribed_text_inert_in_an_html_renderer(source):
    """Rendered with HTML and linkify enabled (skill markdown-export-raw-html): text stays visible, nothing activates."""
    from html.parser import HTMLParser
    markdown_it = pytest.importorskip("markdown_it")
    hostile = ["<player>", "<!-- hidden -->", "&copy;", "<img src=x onerror=alert(1)>", "[click](javascript:alert(1))",
               "![x](http://evil.example/x.png)", "https://evil.example/path", "**bold** _it_ `tick` ``two``", "a|b"]
    b = Workbench()
    sid = b.open(source, goal=" ".join(hostile))["session"]
    _, v, *_ = b.view(sid, tile_id="r0c0")
    for n, text in enumerate(hostile):
        b.note(sid, v["id"], text, [{"box": [n, n, n + 1, n + 1], "text": text, "confidence": "likely"}])
    md = b.report(sid)["handoff_markdown"]
    html = markdown_it.MarkdownIt("commonmark", {"html": True, "linkify": True}).enable(["table", "linkify"]).render(md)

    class Collect(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tags, self.text, self.attrs = [], [], []

        def handle_starttag(self, tag, attrs):
            self.tags.append(tag)
            self.attrs += attrs

        def handle_data(self, data):
            self.text.append(data)

        def handle_comment(self, data):
            self.tags.append("!--")
    c = Collect()
    c.feed(html)
    c.close()
    assert set(c.tags) <= {"h3", "ul", "li", "p", "code", "table", "thead", "tbody", "tr", "th", "td"}, set(c.tags)
    assert not c.attrs or all(k == "style" and "text-align" in (v or "") for k, v in c.attrs)
    visible = "".join(c.text)
    for text in hostile:
        assert text in visible, text


def test_frames_are_not_decoded_before_the_pixel_limit(tmp_path, monkeypatch):
    frames = [Image.new("RGB", (64, 64), c) for c in ("red", "blue")]
    for ext, kwargs in (("webp", {"lossless": True}), ("gif", {}), ("png", {})):
        p = tmp_path / f"anim.{ext}"
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=[40, 120], **kwargs)
        monkeypatch.setattr(wb, "MAX_PIXELS", 1000)
        loads = []
        original = Image.Image.load
        monkeypatch.setattr(Image.Image, "load", lambda self, *a, **k: loads.append(1) or original(self, *a, **k))
        from PIL import ImageFile
        monkeypatch.setattr(ImageFile.ImageFile, "load", lambda self, *a, **k: loads.append(1) or original(self, *a, **k))
        with pytest.raises(ValueError, match="MP"):
            load_source(p, page=1)
        assert loads == [], ext
        monkeypatch.undo()


def test_webp_and_avif_timing_use_the_decoder_timestamp(tmp_path, monkeypatch):
    frames = [Image.new("RGB", (8, 8), c) for c in ("red", "lime", "blue")]
    for ext, kwargs in (("webp", {"lossless": True}), ("avif", {})):
        if ext == "avif" and "AVIF" not in wb.raster_formats():
            continue
        p = tmp_path / f"t.{ext}"
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=[17, 33, 50], **kwargs)
        info = load_source(p, page=2, high_bit="reduce")[1]
        assert info["container_timing"]["start_ms"] == 50 and info["container_timing"]["duration_ms"] == 50
        assert "decoder" in info["container_timing"]["provenance"]


def test_bottom_labels_are_never_shifted_off_their_tick(tmp_path):
    p = tmp_path / "strip.png"
    Image.new("RGB", (1000, 21), (40, 40, 40)).save(p)
    b = Workbench()
    sid = b.open(p)["session"]
    img, meta, *_ = b.view(sid, zoom=1)
    cl, ct = meta["content_box"][:2]
    left = img.crop((0, 0, cl - 8, img.height)).convert("L")
    ink_rows = [y for y in range(img.height) if max(left.getpixel((x, y)) for x in range(left.width)) > 200]
    # Every label's ink is centred within 6 px of a labelled tick row (ct + 10 * k), never pulled toward another.
    ticks = [ct + 10 * k for k in range(3)]
    groups, current = [], [ink_rows[0]]
    for y in ink_rows[1:]:
        if y == current[-1] + 1:
            current.append(y)
        else:
            groups.append(current)
            current = [y]
    groups.append(current)
    for g in groups:
        centre = (g[0] + g[-1]) / 2
        assert min(abs(centre - t) for t in ticks) <= 1.5, (g, ticks)


def test_mixed_size_pages_open_the_small_page_and_refuse_the_large_one_before_decoding(tmp_path, monkeypatch):
    p = tmp_path / "mixed.tif"
    big, small = noise(300, 300), noise(40, 40, 2)
    big.save(p, save_all=True, append_images=[small], compression="tiff_lzw")
    monkeypatch.setattr(wb, "MAX_PIXELS", 5000)
    img, info = load_source(p, page=1)
    assert img.size == (40, 40) and info["page"] == 1
    from PIL import TiffImagePlugin
    calls = []
    original = TiffImagePlugin.TiffImageFile.load
    monkeypatch.setattr(TiffImagePlugin.TiffImageFile, "load", lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    with pytest.raises(ValueError, match="MP"):
        load_source(p, page=0)
    assert calls == []


def gif_bytes(frames):
    """Minimal GIF: 8x8 logical screen, 2-colour table, one descriptor per (w, h); pixel data is never decoded."""
    out = b"GIF89a" + (8).to_bytes(2, "little") * 2 + bytes([0x80, 0, 0]) + b"\x00\x00\x00\xff\xff\xff"
    for w, h in frames:
        out += b"\x2c" + bytes(4) + w.to_bytes(2, "little") + h.to_bytes(2, "little") + b"\x00" + b"\x02\x02\x4c\x01\x00"
    return out + b"\x3b"


def test_gif_canvas_growth_is_refused_before_frames_are_counted_or_decoded(tmp_path, monkeypatch):
    p = tmp_path / "grow.gif"
    p.write_bytes(gif_bytes([(8, 8), (200, 200), (8, 8)]))
    assert wb.gif_layout(p.read_bytes()) == (3, (200, 200))
    monkeypatch.setattr(wb, "MAX_PIXELS", 5000)
    from PIL import GifImagePlugin
    seeks = []
    original = GifImagePlugin.GifImageFile._seek
    monkeypatch.setattr(GifImagePlugin.GifImageFile, "_seek",
                        lambda self, frame, *a, **k: seeks.append(frame) or original(self, frame, *a, **k))
    with pytest.raises(ValueError, match="grow its canvas to 200x200"):
        load_source(p, page=2)
    assert [f for f in seeks if f > 0] == []  # only Pillow's own open-time read of frame 0
    assert wb.gif_layout(b"GIF89a" + bytes(7) + b"\x99\x3b") == (0, (0, 0))  # stray bytes skipped, like Pillow
    stray = tmp_path / "stray.gif"  # a NUL between records must not hide the oversized frame
    data = gif_bytes([(8, 8), (200, 200), (8, 8)])
    second = data.index(b"\x2c", 30)
    stray.write_bytes(data[:second] + b"\x00" + data[second:])
    with pytest.raises(ValueError, match="200x200"):
        load_source(stray, page=2)


def test_heif_page_size_checked_before_seek_allocates_it(tmp_path, monkeypatch):
    pillow_heif = pytest.importorskip("pillow_heif")
    heif = pillow_heif.from_pillow(Image.new("RGB", (64, 64), "red"))
    heif.add_from_pillow(Image.new("RGB", (120, 100), "blue"))
    p = tmp_path / "two.heic"
    heif.save(p, quality=90)
    monkeypatch.setattr(wb, "MAX_PIXELS", 5000)
    seeks = []
    from pillow_heif import as_plugin
    original = as_plugin._LibHeifImageFile.seek
    monkeypatch.setattr(as_plugin._LibHeifImageFile, "seek", lambda self, f: seeks.append(f) or original(self, f))
    with pytest.raises(ValueError, match="page 1 is 120x100"):
        load_source(p, page=1)
    assert seeks == []
    assert load_source(p, page=0)[0].size == (64, 64)


def test_markdown_keeps_literal_spacing_and_marks_line_breaks(tmp_path):
    from html.parser import HTMLParser
    markdown_it = pytest.importorskip("markdown_it")
    folder = tmp_path / "before  after"
    folder.mkdir()
    p = folder / "two  spaces.png"
    Image.new("RGB", (40, 40)).save(p)
    b = Workbench()
    sid = b.open(p)["session"]
    _, v, *_ = b.view(sid)
    texts = ["A  B", " lead", "trail ", "x|y", "line1\nline2", "`tick`"]
    for n, t in enumerate(texts):
        b.note(sid, v["id"], f"obs {n}", [{"box": [n, n, n + 1, n + 1], "text": t, "confidence": "likely"}])
    md = b.report(sid)["handoff_markdown"]
    html = markdown_it.MarkdownIt("commonmark", {"html": True, "linkify": True}).enable(["table", "linkify"]).render(md)

    class Cells(HTMLParser):
        def __init__(self):
            super().__init__()
            self.codes, self.depth, self.buf = [], 0, None

        def handle_starttag(self, tag, attrs):
            if tag == "code":
                self.buf = ""

        def handle_endtag(self, tag):
            if tag == "code":
                self.codes.append(self.buf)
                self.buf = None

        def handle_data(self, data):
            if self.buf is not None:
                self.buf += data
    c = Cells()
    c.feed(html)
    assert str(p.resolve()) in c.codes and "two  spaces.png" in c.codes
    for t in texts:
        assert t.replace("\n", "\u21b5") in c.codes, (t, c.codes)


def test_ruler_labels_keep_clear_of_their_ticks(tmp_path):
    p = tmp_path / "s.png"
    Image.new("RGB", (900, 600), (10, 10, 10)).save(p)
    b = Workbench()
    sid = b.open(p)["session"]
    img, meta, *_ = b.view(sid, box=[840, 540, 900, 600], zoom=4)
    cl, ct = meta["content_box"][:2]
    g = img.convert("L")
    # A 1 px gap of margin colour separates y-label ink from every tick, and x-label ink from the tick rows.
    for y in range(ct, img.height):
        assert g.getpixel((cl - 7, y)) < 60, y
    label_rows = [y for y in range(ct - 6) if max(g.getpixel((x, y)) for x in range(cl, img.width)) > 200]
    assert label_rows and max(label_rows) < ct - 6


def test_oversized_gif_refused_before_pillow_opens_it(tmp_path, monkeypatch):
    p = tmp_path / "dispose.gif"
    frames = [Image.new("P", (80, 80), i) for i in range(2)]
    frames[0].save(p, save_all=True, append_images=frames[1:], disposal=2)
    monkeypatch.setattr(wb, "MAX_PIXELS", 5000)
    opened = []
    original = Image.open
    monkeypatch.setattr(Image, "open", lambda *a, **k: opened.append(1) or original(*a, **k))
    with pytest.raises(ValueError, match="80x80"):
        load_source(p, page=0)
    assert opened == []


@pytest.mark.parametrize("corner", [(0, 0), (3839, 0), (0, 2159), (3839, 2159)])
def test_compare_changes_stay_visible_at_every_corner_and_tiny_box(tmp_path, corner):
    a, z = tmp_path / "a.png", tmp_path / "b.png"
    im = Image.new("RGB", (3840, 2160), (40, 40, 40))
    im.save(a)
    im.putpixel(corner, (200, 40, 40))
    im.save(z)
    b = Workbench()
    s1, s2 = b.open(a)["session"], b.open(z)["session"]
    for box in (None, [corner[0], corner[1], corner[0] + 1, corner[1] + 1]):
        img, meta, *_ = compare(b, s1, s2, box=box)
        l, t, r, bt = meta["panel_boxes"]["changes"]
        sx, sy = panel_scale(meta)
        ox, oy = (box or [0, 0])[:2]
        x = l + min(int((corner[0] - ox) * sx), r - l - 1)
        y = t + min(int((corner[1] - oy) * sy), bt - t - 1)
        assert img.getpixel((x, y)) == (255, 40, 40), (box, (x, y))
        assert fits_budget(*img.size)


def test_cli_view_is_bound_to_the_pack_source(tmp_path):
    src = tmp_path / "shot.png"
    Image.new("RGB", (60, 40), (10, 20, 30)).save(src)
    pack = tmp_path / "pack"
    prepare(src, pack)
    manifest = pack / "manifest.json"
    result = run_cli("view", "-o", tmp_path / "z1.png", "--manifest", manifest, "--box", "0,0,10,10")
    assert result.returncode == 0, result.stderr
    meta = json.loads(result.stdout)
    assert meta["source"]["sha256"] == json.loads(manifest.read_text())["source"]["sha256"]
    Image.new("RGB", (60, 40), (200, 20, 30)).save(src)  # the screenshot is replaced after the pack
    result = run_cli("view", "-o", tmp_path / "z2.png", "--manifest", manifest, "--box", "0,0,10,10")
    assert result.returncode != 0 and "changed since the pack was prepared" in result.stderr
    assert not (tmp_path / "z2.png").exists()
    result = run_cli("view", src, "-o", tmp_path / "z3.png", "--expect-sha256", "0" * 64)
    assert result.returncode != 0 and "changed since" in result.stderr


def test_cli_inspect_small_tile_values_terminate(tmp_path):
    src = tmp_path / "shot.png"
    Image.new("RGB", (300, 200), (10, 20, 30)).save(src)
    for tile in (1, 2, 3):
        result = subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", "inspect", str(src), "-o",
                                 str(tmp_path / f"i{tile}"), "--tile", str(tile)], capture_output=True, text=True,
                                cwd=ROOT, timeout=60)
        assert result.returncode == 0, result.stderr


def test_gif_shapes_pillow_reads_past_the_spec_are_refused_before_open(tmp_path, monkeypatch):
    base = gif_bytes([(80, 80)])
    empty_ext = base[:19] + b"\x21\xf9\x04\x08\x00\x00\x00\x00" + b"\x21\x01\x00\x01\x3b\x00" + base[19:]
    loop_missing = base[:19] + b"\x21\xff\x0bNETSCAPE2.0\x00" + base[19:]
    monkeypatch.setattr(wb, "MAX_PIXELS", 5000)
    opened = []
    original = Image.open
    monkeypatch.setattr(Image, "open", lambda *a, **k: opened.append(1) or original(*a, **k))
    for name, raw in (("empty-ext.gif", empty_ext), ("loop-missing.gif", loop_missing)):
        assert wb.gif_layout(raw) is None
        p = tmp_path / name
        p.write_bytes(raw)
        with pytest.raises(ValueError, match="malformed"):
            load_source(p)
    assert opened == []


def test_pillow_written_gifs_with_loops_comments_and_disposal_still_open(tmp_path):
    frames = [noise(20, 10, i).quantize(16) for i in range(3)]  # distinct frames: Pillow merges equal ones
    p = tmp_path / "ok.gif"
    frames[0].save(p, save_all=True, append_images=frames[1:], loop=0, duration=[50, 60, 70], disposal=2,
                   comment=b"made by test")
    assert wb.gif_layout(p.read_bytes()) == (3, (20, 10))
    assert load_source(p, page=2)[1]["container_timing"]["start_ms"] == 110


def test_cli_view_refuses_selection_that_conflicts_with_the_pack(tmp_path):
    src = tmp_path / "two.tif"
    noise(30, 20).save(src, save_all=True, append_images=[noise(30, 20, 5)])
    pack = tmp_path / "pack"
    prepare(src, pack, page=0)
    manifest = pack / "manifest.json"
    for extra, msg in ((["--page", "1"], "--page 1"), (["--expect-sha256", "f" * 64], "--expect-sha256")):
        out = tmp_path / f"z{len(extra[1])}.png"
        result = run_cli("view", "-o", out, "--manifest", manifest, *extra)
        assert result.returncode != 0 and msg in result.stderr and not out.exists()
    h = tmp_path / "h.png"
    Image.new("I;16", (8, 8), 40000).save(h)
    hpack = tmp_path / "hpack"
    prepare(h, hpack, high_bit="reduce")
    result = run_cli("view", "-o", tmp_path / "hz.png", "--manifest", hpack / "manifest.json", "--high-bit", "stretch")
    assert result.returncode != 0 and "--high-bit stretch" in result.stderr
    result = run_cli("view", "-o", tmp_path / "ok.png", "--manifest", hpack / "manifest.json")
    assert result.returncode == 0 and json.loads(result.stdout)["source"]["display_conversion"]["mode"] == "reduce"


def ico_with(payload, w=0, h=0):
    entry = bytes([w, h, 0, 0]) + (1).to_bytes(2, "little") + (32).to_bytes(2, "little")
    entry += len(payload).to_bytes(4, "little") + (22).to_bytes(4, "little")
    return b"\x00\x00\x01\x00" + (1).to_bytes(2, "little") + entry + payload


def test_ico_payload_size_and_precision_checked_before_pillow_decodes(tmp_path, monkeypatch):
    big = tmp_path / "big.png"
    Image.new("RGB", (80, 80), "red").save(big)
    ico = tmp_path / "big.ico"
    ico.write_bytes(ico_with(big.read_bytes(), 16, 16))  # directory claims 16x16; the payload is 80x80
    assert wb.ico_selected(ico.read_bytes())[:3] == (80, 80, 8)
    monkeypatch.setattr(wb, "MAX_PIXELS", 5000)
    opened = []
    original = Image.open
    monkeypatch.setattr(Image, "open", lambda *a, **k: opened.append(1) or original(*a, **k))
    with pytest.raises(ValueError, match="80x80"):
        load_source(ico)
    assert opened == []
    monkeypatch.undo()
    hi = tmp_path / "hi.ico"
    hi.write_bytes(ico_with(png16_rgb(tmp_path / "p16.png", 2, 1, (0xFF00, 0x8000, 0x0100)).read_bytes(), 2, 1))
    with pytest.raises(ValueError, match="16 bits"):
        load_source(hi)
    img, info = load_source(hi, high_bit="reduce")
    assert info["display_conversion"]["source_bits"] == 16 and info["format"] == "ICO (PNG payload)"
    assert wb.ico_selected(b"\x00\x00\x01\x00\x05\x00") is None
    bad = tmp_path / "bad.ico"
    bad.write_bytes(b"\x00\x00\x01\x00\x01\x00" + bytes(16))
    with pytest.raises(ValueError, match="malformed"):
        load_source(bad)


def test_only_preflighted_formats_decode_while_opening():
    """Size limits run before decoding. Every accepted format must open lazily, except ICO, whose payloads are
    measured by ico_layout before Pillow sees the file. A Pillow upgrade that changes this fails here."""
    eager = set()
    for fmt in wb.raster_formats():
        if fmt in ("DIB", "MPO"):
            continue
        buf = io.BytesIO()
        try:
            Image.new("RGB", (64, 48), "red").save(buf, fmt)
        except (KeyError, OSError, ValueError):
            continue
        buf.seek(0)
        with Image.open(buf) as im:
            if getattr(im, "_im", None) is not None:
                eager.add(fmt)
    assert eager <= {"ICO"}, eager


def ihdr(w, h, depth=8, colour=2):
    data = struct.pack(">IIBBBBB", w, h, depth, colour, 0, 0, 0)
    return struct.pack(">I", 13) + b"IHDR" + data + struct.pack(">I", zlib.crc32(b"IHDR" + data))


def test_duplicate_ihdr_cannot_hide_size_or_precision(tmp_path, monkeypatch):
    big = tmp_path / "big.png"
    Image.new("RGB", (80, 80), "red").save(big)
    crafted = big.read_bytes()[:8] + ihdr(8, 8) + big.read_bytes()[8:]  # Pillow keeps the later 80x80 IHDR
    ico = tmp_path / "dup.ico"
    ico.write_bytes(ico_with(crafted, 8, 8))
    assert wb.ico_selected(ico.read_bytes())[:2] == (80, 80)
    monkeypatch.setattr(wb, "MAX_PIXELS", 5000)
    opened = []
    original = Image.open
    monkeypatch.setattr(Image, "open", lambda *a, **k: opened.append(1) or original(*a, **k))
    with pytest.raises(ValueError, match="80x80"):
        load_source(ico)
    assert opened == []
    monkeypatch.undo()
    p16 = png16_rgb(tmp_path / "p16.png", 2, 1, (0xFF00, 0x8000, 0x0100)).read_bytes()
    hidden = p16[:8] + ihdr(2, 1, 8) + p16[8:]  # an RGB8 IHDR before the real RGB16 one
    for name, raw in (("hidden.png", hidden), ("hidden.ico", ico_with(hidden, 2, 1))):
        f = tmp_path / name
        f.write_bytes(raw)
        with pytest.raises(ValueError, match="16 bits"):
            load_source(f)


def test_legacy_core_header_bitmap_icon_opens(tmp_path):
    payload = struct.pack("<IHHHH", 12, 16, 32, 1, 1) + b"\x00\x00\x00\xff\xff\xff" + bytes(128)
    raw = b"\x00\x00\x01\x00\x01\x00" + struct.pack("<BBBBHHII", 16, 16, 2, 0, 1, 1, len(payload), 22) + payload
    p = tmp_path / "core.ico"
    p.write_bytes(raw)
    with Image.open(p) as direct:
        assert direct.size == (16, 16)
    img, info = load_source(p)
    assert img.size == (16, 16) and info["display_conversion"] is None


def test_ico_precision_follows_the_selected_entry(tmp_path):
    rgb8 = tmp_path / "e8.png"
    Image.new("RGB", (32, 32), "blue").save(rgb8)
    rgb16 = png16_rgb(tmp_path / "e16.png", 16, 16, (0xFF00, 0, 0)).read_bytes()
    a, b = rgb8.read_bytes(), rgb16
    entries = (struct.pack("<BBBBHHII", 32, 32, 0, 0, 1, 32, len(a), 6 + 32) +
               struct.pack("<BBBBHHII", 16, 16, 0, 0, 1, 48, len(b), 6 + 32 + len(a)))
    p = tmp_path / "mixed.ico"
    p.write_bytes(b"\x00\x00\x01\x00\x02\x00" + entries + a + b)
    img, info = load_source(p)  # Pillow selects the larger RGB8 entry: no conversion
    assert img.size == (32, 32) and info["bits_per_sample"] == 8 and info["display_conversion"] is None


@pytest.mark.parametrize("mode,bits,kwargs", [("1", 1, {}), ("P", 1, {"bits": 1}), ("P", 2, {"bits": 2}), ("P", 4, {"bits": 4}),
                                              ("L", 8, {}), ("RGB", 8, {})])
def test_png_sample_depth_reported_from_the_decoder(tmp_path, mode, bits, kwargs):
    p = tmp_path / f"d{bits}.png"
    im = Image.new(mode, (8, 8))
    if mode == "P":  # Pillow 13 writes the depth the palette needs, so give it 2**bits entries
        im.putpalette([v for i in range(2 ** bits) for v in (i * (255 // max(1, 2 ** bits - 1)), 0, 0)])
    im.save(p, **kwargs)
    info = load_source(p)[1]
    assert info["bits_per_sample"] == bits and info["display_conversion"] is None


def test_dds_wide_channel_masks_are_not_reduced_silently(tmp_path):
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x100F, 1, 1, 4, 0, 0)
    struct.pack_into("<II4sIIIII", hdr, 76, 32, 0x41, bytes(4), 32, 0x3FF00000, 0x000FFC00, 0x000003FF, 0xC0000000)
    struct.pack_into("<I", hdr, 108, 0x1000)
    p = tmp_path / "rgb10.dds"
    p.write_bytes(bytes(hdr) + struct.pack("<I", (512 << 20) | (256 << 10) | 1023 | (3 << 30)))
    with pytest.raises(ValueError, match="10 bits"):
        load_source(p)
    img, info = load_source(p, high_bit="reduce")
    assert info["bits_per_sample"] == 10 and "channel mask" in info["display_conversion"]["formula"]
    assert img.getpixel((0, 0)) == (127, 63, 255, 255)


def test_png_leading_chunk_cannot_hide_16_bit_samples(tmp_path):
    p16 = png16_rgb(tmp_path / "p16.png", 2, 1, (0xFF00, 0x8000, 0x0100)).read_bytes()
    text = b"Comment\x00x"
    chunk = struct.pack(">I", len(text)) + b"tEXt" + text + struct.pack(">I", zlib.crc32(b"tEXt" + text))
    p = tmp_path / "lead.png"
    p.write_bytes(p16[:8] + chunk + p16[8:])
    with pytest.raises(ValueError, match="16 bits"):
        load_source(p)


def test_bilevel_tiff_without_bits_per_sample_reports_one_bit(tmp_path):
    tags = [(256, 3, 1, 8), (257, 3, 1, 1), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 8 + 2 + 7 * 12 + 4),
            (278, 3, 1, 1), (279, 4, 1, 1)]
    raw = b"II" + struct.pack("<HI", 42, 8) + struct.pack("<H", len(tags))
    raw += b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I", 0) + bytes([0b10101010])
    p = tmp_path / "bilevel.tif"
    p.write_bytes(raw)
    img, info = load_source(p)
    assert info["bits_per_sample"] == 1 and img.size == (8, 1)


def test_cli_inspect_flags_magenta_without_numpy(tmp_path, monkeypatch):
    src = tmp_path / "magenta.png"
    im = Image.new("RGB", (300, 200), (10, 20, 30))
    im.paste((255, 0, 255), (40, 50, 60, 70))
    im.save(src)
    from vision_lens import lens
    monkeypatch.setitem(sys.modules, "numpy", None)  # import numpy now fails, as in a venv that lacks it
    monkeypatch.setitem(sys.modules, "scipy", None)
    assert lens.magenta_boxes(im) == [(40, 50, 59, 69)]
    code = ("import sys, runpy; sys.modules['numpy'] = None; sys.argv = ['vision-lens', 'diff', sys.argv[1], "
            "sys.argv[1], '-o', sys.argv[2]]; runpy.run_module('vision_lens.lens', run_name='__main__')")
    result = subprocess.run([sys.executable, "-B", "-c", code, str(src), str(tmp_path / "d.png")], capture_output=True,
                            text=True, cwd=tmp_path)
    assert result.returncode != 0 and "pip install --force-reinstall vision-lens" in result.stderr
    assert "Traceback" not in result.stderr


def test_magenta_components_are_exact_and_filtered_separately():
    from vision_lens import lens
    im = Image.new("RGB", (300, 200), (0, 0, 0))
    im.paste((255, 0, 255), (40, 50, 43, 52))  # 6 px
    im.paste((255, 0, 255), (44, 50, 47, 52))  # 6 px, one column apart: a separate component
    assert lens.magenta_boxes(im) == []
    im.paste((255, 0, 255), (43, 51, 44, 52))  # joins them: 13 px
    assert lens.magenta_boxes(im) == [(40, 50, 46, 51)]
    diag = Image.new("RGB", (40, 40), (0, 0, 0))
    for k in range(13):
        diag.putpixel((5 + k, 5 + k), (255, 0, 255))  # diagonal chain: 8-connected
    assert lens.magenta_boxes(diag) == [(5, 5, 17, 17)]
    two = Image.new("RGB", (100, 100), (0, 0, 0))
    two.paste((255, 0, 255), (10, 10, 20, 20))
    two.paste((255, 0, 255), (60, 70, 64, 74))  # 16 px
    assert lens.magenta_boxes(two) == [(10, 10, 19, 19), (60, 70, 63, 73)]



def png_with_trns(path, w, depth, colour, row, trns):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, 1, depth, colour, 0, 0, 0))
    raw += chunk(b"tRNS", trns) + chunk(b"IDAT", zlib.compress(b"\x00" + row)) + chunk(b"IEND", b"")
    path.write_bytes(raw)
    return path


def test_png_transparency_keys_apply_at_source_precision(tmp_path):
    g16 = png_with_trns(tmp_path / "g16.png", 3, 16, 0, struct.pack(">HHH", 128, 129, 32768), struct.pack(">H", 128))
    for mode in ("reduce", "stretch"):
        img, info = load_source(g16, high_bit=mode)
        assert [img.getpixel((x, 0))[3] for x in range(3)] == [0, 255, 255], mode  # only the keyed sample
    img, _ = load_source(g16, high_bit="reduce")
    assert [img.getpixel((x, 0))[0] for x in range(3)] == [0, 0, 128]
    g2 = png_with_trns(tmp_path / "g2.png", 4, 2, 0, bytes([0b00011011]), struct.pack(">H", 1))
    img, info = load_source(g2)
    assert info["bits_per_sample"] == 2 and [img.getpixel((x, 0))[3] for x in range(4)] == [255, 0, 255, 255]
    r16 = png_with_trns(tmp_path / "r16.png", 2, 16, 2, struct.pack(">HHHHHH", 256, 256, 256, 300, 300, 300),
                        struct.pack(">HHH", 256, 256, 256))
    with pytest.raises(ValueError, match="tRNS colour key"):
        load_source(r16, high_bit="reduce")
    b = Workbench()
    sid = b.open(g16, high_bit="reduce")["session"]
    img, meta, *_ = b.view(sid, background="white", ruler=False)
    assert content(img, meta).getpixel((0, 0)) == (255, 255, 255)  # the keyed pixel shows the background


@pytest.mark.parametrize("depth,row,width,key,alpha", [
    (1, b"\x40", 2, 1, [255, 0]), (1, b"\x40", 2, 0, [0, 255]),
    (2, bytes([0b00011011]), 4, 1, [255, 0, 255, 255]), (2, bytes([0b00011011]), 4, 3, [255, 255, 255, 0]),
    (4, bytes([0x0F, 0x50]), 4, 15, [255, 0, 255, 255]), (4, bytes([0x0F, 0x50]), 4, 0, [0, 255, 255, 0])])
def test_low_bit_gray_transparency_keys(tmp_path, depth, row, width, key, alpha):
    p = png_with_trns(tmp_path / f"g{depth}-{key}.png", width, depth, 0, row, struct.pack(">H", key))
    img, info = load_source(p)
    assert [img.getpixel((x, 0))[3] for x in range(width)] == alpha


def test_png_backed_ico_keeps_its_transparency_and_precision(tmp_path):
    src = Image.new("RGB", (32, 32), (0, 0, 255))
    src.paste((255, 0, 0), (0, 0, 16, 32))
    payload = tmp_path / "keyed.png"
    src.save(payload, transparency=(255, 0, 0))
    ico = tmp_path / "keyed.ico"
    ico.write_bytes(ico_with(payload.read_bytes(), 32, 32))
    img, info = load_source(ico)
    assert img.getpixel((4, 4))[3] == 0 and img.getpixel((24, 4))[3] == 255  # red keyed out, blue kept
    assert info["format"] == "ICO (PNG payload)" and info["sha256"] == hashlib.sha256(ico.read_bytes()).hexdigest()
    r16 = png_with_trns(tmp_path / "r16.png", 2, 16, 2, struct.pack(">HHHHHH", 256, 256, 256, 300, 300, 300),
                        struct.pack(">HHH", 256, 256, 256))
    keyed16 = tmp_path / "keyed16.ico"
    keyed16.write_bytes(ico_with(r16.read_bytes(), 2, 1))
    with pytest.raises(ValueError, match="tRNS colour key"):
        load_source(keyed16, high_bit="reduce")


def test_apng_over_frames_composite_alpha(tmp_path):
    p = tmp_path / "over.png"
    first, second = Image.new("RGBA", (1, 1), (0, 0, 0, 0)), Image.new("RGBA", (1, 1), (255, 0, 0, 128))
    first.save(p, save_all=True, append_images=[second], blend=[0, 1], disposal=[0, 0], duration=[50, 50])
    img, info = load_source(p, page=1)
    r, g, b, a = img.getpixel((0, 0))
    assert a == 128 and r == 255 and g == 0  # true OVER: not Pillow's interpolated 25%
    base = tmp_path / "over-blue.png"  # partial over partial: alpha = a1 + a0 * (1 - a1)
    Image.new("RGBA", (1, 1), (0, 0, 255, 128)).save(base, save_all=True, append_images=[second], blend=[0, 1],
                                                       disposal=[0, 0], duration=[50, 50])
    expected = Image.alpha_composite(Image.new("RGBA", (1, 1), (0, 0, 255, 128)), second).getpixel((0, 0))
    got = load_source(base, page=1)[0].getpixel((0, 0))
    assert max(abs(x - y) for x, y in zip(got, expected)) <= 1


def dds_rgba(alpha_mode_value, pixel):
    hdr = bytearray(148)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x100F, 1, 1, 4, 0, 0)
    struct.pack_into("<II4s", hdr, 76, 32, 0x4, b"DX10")
    struct.pack_into("<I", hdr, 108, 0x1000)
    struct.pack_into("<IIIII", hdr, 128, 28, 3, 0, 1, alpha_mode_value)  # R8G8B8A8_UNORM, TEXTURE2D
    return bytes(hdr) + bytes(pixel)


def test_dds_alpha_modes_are_honoured(tmp_path):
    for mode, pixel, expected, note in ((2, (128, 0, 0, 128), (255, 0, 0, 128), "premultiplied"),
                                        (3, (255, 0, 0, 0), (255, 0, 0, 255), "opaque"),
                                        (1, (255, 0, 0, 128), (255, 0, 0, 128), None)):
        p = tmp_path / f"m{mode}.dds"
        p.write_bytes(dds_rgba(mode, pixel))
        img, info = load_source(p)
        assert img.getpixel((0, 0)) == expected, mode
        assert (note in info["alpha_note"]) if note else info["alpha_note"] is None


def test_premultiplied_tga_is_shown_with_straight_alpha(tmp_path):
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 8)
    body = header + bytes([0, 0, 128, 128])  # BGRA: premultiplied half-transparent red
    extension = bytearray(495)
    struct.pack_into("<H", extension, 0, 495)
    extension[494] = 4  # attributes type 4: premultiplied
    footer = struct.pack("<II", len(body), 0) + b"TRUEVISION-XFILE.\x00"
    p = tmp_path / "pm.tga"
    p.write_bytes(body + bytes(extension) + footer)
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (255, 0, 0, 128) and info["alpha_note"].startswith("premultiplied")


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def apng(width, height, colour, frames, shared=b"", default=None, depth=8):
    """frames: (x, y, w, h, dispose, blend, raw rows incl. filter bytes)."""
    out = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, 0))
    out += png_chunk(b"acTL", struct.pack(">II", len(frames), 0)) + shared
    if default is not None:
        out += png_chunk(b"IDAT", zlib.compress(default))
    seq = 0
    for n, (x, y, w, h, dispose, blend, rows) in enumerate(frames):
        out += png_chunk(b"fcTL", struct.pack(">IIIIIHHBB", seq, w, h, x, y, 1, 10, dispose, blend))
        seq += 1
        if n == 0 and default is None:
            out += png_chunk(b"IDAT", zlib.compress(rows))
        else:
            out += png_chunk(b"fdAT", struct.pack(">I", seq) + zlib.compress(rows))
            seq += 1
    return out + png_chunk(b"IEND", b"")


def test_apng_compositor_follows_the_spec(tmp_path):
    def page(raw, n, name):
        p = tmp_path / name
        p.write_bytes(raw)
        return load_source(p, page=n)
    # Palette with partial alpha, OVER: blue 128 then red 128 composite like alpha_composite, not index blending.
    shared = png_chunk(b"PLTE", bytes([0, 0, 255, 255, 0, 0])) + png_chunk(b"tRNS", bytes([128, 128]))
    raw = apng(1, 1, 3, [(0, 0, 1, 1, 0, 0, b"\x00\x00"), (0, 0, 1, 1, 0, 1, b"\x00\x01")], shared)
    expected = Image.alpha_composite(Image.new("RGBA", (1, 1), (0, 0, 255, 128)),
                                     Image.new("RGBA", (1, 1), (255, 0, 0, 128))).getpixel((0, 0))
    got = page(raw, 1, "palette.png")[0].getpixel((0, 0))
    assert max(abs(a - b) for a, b in zip(got, expected)) <= 1, got
    # Keyed gray, OVER: a keyed (transparent) frame leaves the opaque white underneath.
    raw = apng(1, 1, 0, [(0, 0, 1, 1, 0, 0, b"\x00\xff"), (0, 0, 1, 1, 0, 1, b"\x00\x00")], png_chunk(b"tRNS", b"\x00\x00"))
    assert page(raw, 1, "gray.png")[0].getpixel((0, 0)) == (255, 255, 255, 255)
    # A separate default image is page 0 and is not part of the animation canvas.
    raw = apng(1, 1, 6, [(0, 0, 1, 1, 0, 1, b"\x00" + bytes([255, 0, 0, 128]))], default=b"\x00" + bytes([0, 0, 255, 255]))
    assert page(raw, 0, "default.png")[0].getpixel((0, 0)) == (0, 0, 255, 255)
    img, info = page(raw, 1, "default.png")
    assert img.getpixel((0, 0)) == (255, 0, 0, 128) and info["container_timing"]["start_ms"] == 0
    # BACKGROUND clears the previous region; PREVIOUS restores it.
    red, green, blue = (b"\x00" + bytes([255, 0, 0, 255]) * 2, b"\x00" + bytes([0, 255, 0, 255]),
                        b"\x00" + bytes([0, 0, 255, 255]))
    raw = apng(2, 1, 6, [(0, 0, 2, 1, 1, 0, red), (1, 0, 1, 1, 0, 1, green)])
    img = page(raw, 1, "background.png")[0]
    assert img.getpixel((0, 0)) == (0, 0, 0, 0) and img.getpixel((1, 0)) == (0, 255, 0, 255)
    raw = apng(2, 1, 6, [(0, 0, 2, 1, 0, 0, red), (0, 0, 1, 1, 2, 0, green), (1, 0, 1, 1, 0, 1, blue)])
    img, info = page(raw, 2, "previous.png")
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and img.getpixel((1, 0)) == (0, 0, 255, 255)
    assert info["container_timing"]["start_ms"] == 200 and info["container_timing"]["duration_ms"] == 100


def test_apng_size_bounded_before_pillow_opens_and_16_bit_refused(tmp_path, monkeypatch):
    rows = (b"\x00" + bytes(44)) * 11
    p = tmp_path / "big.png"
    p.write_bytes(apng(11, 11, 6, [(0, 0, 11, 11, 1, 0, rows), (0, 0, 11, 11, 0, 0, rows)]))
    monkeypatch.setattr(wb, "MAX_PIXELS", 100)
    opened = []
    original = Image.open
    monkeypatch.setattr(Image, "open", lambda *a, **k: opened.append(1) or original(*a, **k))
    with pytest.raises(ValueError, match="11x11"):
        load_source(p, page=1)
    assert opened == []
    monkeypatch.undo()
    deep = tmp_path / "deep.png"
    deep.write_bytes(apng(1, 1, 0, [(0, 0, 1, 1, 0, 0, b"\x00\x00\x00"), (0, 0, 1, 1, 0, 0, b"\x00\x00\x01")],
                          depth=16))
    with pytest.raises(ValueError, match="16-bit"):
        load_source(deep, page=1, high_bit="reduce")


def test_dds_custom_alpha_mode_is_not_opacity(tmp_path):
    p = tmp_path / "custom.dds"
    p.write_bytes(dds_rgba(4, (255, 0, 0, 0)))
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and "custom" in info["alpha_note"]


def apng_chunks(width, height, colour, frames, shared=(), shared_after_first_fctl=False, depth=8):
    """List of (kind, data) for an APNG; frames are (x, y, w, h, dispose, blend, rows)."""
    out = [(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, 0)),
           (b"acTL", struct.pack(">II", len(frames), 0))]
    if not shared_after_first_fctl:
        out += list(shared)
    seq = 0
    for n, (x, y, w, h, dispose, blend, rows) in enumerate(frames):
        out.append((b"fcTL", struct.pack(">IIIIIHHBB", seq, w, h, x, y, 1, 10, dispose, blend)))
        seq += 1
        if n == 0:
            if shared_after_first_fctl:
                out += list(shared)
            out.append((b"IDAT", zlib.compress(rows)))
        else:
            out.append((b"fdAT", struct.pack(">I", seq) + zlib.compress(rows)))
            seq += 1
    return out + [(b"IEND", b"")]


def assemble(chunks):
    return b"\x89PNG\r\n\x1a\n" + b"".join(png_chunk(k, d) for k, d in chunks)


def test_apng_frame_properties_after_the_first_fctl_still_apply(tmp_path):
    key = [(b"tRNS", b"\x00\x00")]
    p = tmp_path / "late-trns.png"
    p.write_bytes(assemble(apng_chunks(1, 1, 0, [(0, 0, 1, 1, 0, 0, b"\x00\xff"), (0, 0, 1, 1, 0, 1, b"\x00\x00")],
                                       key, shared_after_first_fctl=True)))
    assert load_source(p, page=1)[0].getpixel((0, 0)) == (255, 255, 255, 255)
    palette = [(b"PLTE", bytes([0, 0, 255, 255, 0, 0])), (b"tRNS", bytes([255, 255]))]
    q = tmp_path / "late-plte.png"
    q.write_bytes(assemble(apng_chunks(1, 1, 3, [(0, 0, 1, 1, 0, 0, b"\x00\x00"), (0, 0, 1, 1, 0, 0, b"\x00\x01")],
                                       palette, shared_after_first_fctl=True)))
    assert load_source(q, page=1)[0].getpixel((0, 0)) == (255, 0, 0, 255)


def test_damaged_apng_sequences_and_counts_are_refused(tmp_path):
    def frame(c):
        return (0, 0, 1, 1, 0, 0, b"\x00" + bytes(c))
    chunks = apng_chunks(1, 1, 2, [frame((255, 0, 0)), frame((0, 255, 0)), frame((0, 0, 255))])
    # chunks: IHDR, acTL, fcTL0, IDAT, fcTL1, fdAT2, fcTL3, fdAT4, IEND
    swapped = chunks[:4] + chunks[6:8] + chunks[4:6] + chunks[8:]
    missing = chunks[:4] + chunks[6:]
    short = [chunks[0], (b"acTL", struct.pack(">II", 3, 0))] + apng_chunks(
        1, 1, 2, [frame((255, 0, 0)), frame((0, 255, 0))])[2:]
    for name, data in (("swapped", swapped), ("missing", missing)):
        p = tmp_path / f"{name}.png"
        p.write_bytes(assemble(data))
        with pytest.raises(ValueError, match="sequence numbers"):
            load_source(p, page=1)
    p = tmp_path / "short.png"
    p.write_bytes(assemble(short))
    with pytest.raises(ValueError, match="declares 3 frames but contains 2"):
        load_source(p, page=1)


def test_ico_apng_payload_bounded_before_any_png_decoder(tmp_path, monkeypatch):
    from PIL import PngImagePlugin
    rows = (b"\x00" + bytes(44)) * 11
    payload = apng(11, 11, 6, [(0, 0, 11, 11, 1, 0, rows), (0, 0, 11, 11, 0, 0, rows)])
    ico = tmp_path / "anim.ico"
    ico.write_bytes(ico_with(payload, 11, 11))
    monkeypatch.setattr(wb, "MAX_PIXELS", 100)
    constructed = []
    original = PngImagePlugin.PngImageFile._open
    monkeypatch.setattr(PngImagePlugin.PngImageFile, "_open", lambda self: constructed.append(1) or original(self))
    with pytest.raises(ValueError, match="11x11"):
        load_source(ico)
    assert constructed == []


@pytest.mark.parametrize("attribute,pixel,expected,note", [
    (1, (0, 0, 255, 0), (255, 0, 0, 255), "undefined"), (2, (0, 0, 255, 0), (255, 0, 0, 255), "undefined"),
    (3, (0, 0, 255, 128), (255, 0, 0, 128), None), (4, (0, 0, 128, 128), (255, 0, 0, 128), "premultiplied")])
def test_tga_attribute_types(tmp_path, attribute, pixel, expected, note):
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 8)
    body = header + bytes(pixel)
    extension = bytearray(495)
    struct.pack_into("<H", extension, 0, 495)
    extension[494] = attribute
    p = tmp_path / f"a{attribute}.tga"
    p.write_bytes(body + bytes(extension) + struct.pack("<II", len(body), 0) + b"TRUEVISION-XFILE.\x00")
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == expected
    assert (note in info["alpha_note"]) if note else info["alpha_note"] is None


def tga(image_type, depth, descriptor, pixel, attribute=None):
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, image_type, 0, 0, 0, 0, 0, 1, 1, depth, descriptor)
    body = header + bytes(pixel)
    if attribute is None:
        return body
    extension = bytearray(495)
    struct.pack_into("<H", extension, 0, 495)
    extension[494] = attribute
    return body + bytes(extension) + struct.pack("<II", len(body), 0) + b"TRUEVISION-XFILE.\x00"


@pytest.mark.parametrize("name,raw,expected,note", [
    ("gray-attr0", tga(3, 16, 0, (128, 0), 0), (128, 128, 128, 255), "declares no alpha"),
    ("gray-attr3", tga(3, 16, 8, (128, 64), 3), (128, 128, 128, 64), None),
    ("gray-noext-0bits", tga(3, 16, 0, (128, 0)), (128, 128, 128, 255), "declares no alpha"),
    ("gray-noext-8bits", tga(3, 16, 8, (128, 64)), (128, 128, 128, 64), None),
    ("rgba-noext-0bits", tga(2, 32, 0, (0, 0, 255, 0)), (255, 0, 0, 255), "declares no alpha"),
    ("rgba-noext-8bits", tga(2, 32, 8, (0, 0, 255, 128)), (255, 0, 0, 128), None),
    ("rgba-attr0", tga(2, 32, 8, (0, 0, 255, 0), 0), (255, 0, 0, 255), None)])
def test_tga_alpha_follows_the_file_in_every_mode(tmp_path, name, raw, expected, note):
    p = tmp_path / f"{name}.tga"
    p.write_bytes(raw)
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == expected, name
    if note:
        assert note in info["alpha_note"]
    b = Workbench()
    sid = b.open(p)["session"]
    for background, base in (("black", 0), ("white", 255)):
        view, meta, *_ = b.view(sid, background=background, ruler=False)
        if expected[3] == 255:
            assert content(view, meta).getpixel((0, 0)) == expected[:3]


def test_tga_decoder_alpha_polarity_palettes_rle_and_orientation(tmp_path):
    def write(name, raw):
        p = tmp_path / name
        p.write_bytes(raw)
        return load_source(p)
    # Indexed, 16-bit palette entry with the alpha bit set, attribute type 0: opaque red.
    head = struct.pack("<BBBHHBHHHHBB", 0, 1, 1, 0, 1, 16, 0, 0, 1, 1, 8, 0)
    ext = bytearray(495)
    struct.pack_into("<H", ext, 0, 495)
    body = head + bytes([0x00, 0xFC]) + bytes([0])
    img, info = write("idx16.tga", body + bytes(ext) + struct.pack("<II", len(body), 0) + b"TRUEVISION-XFILE.\x00")
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and "declares no alpha" in info["alpha_note"]
    # 16-bit truecolour with declared 1-bit alpha (attribute 3): high bit set = opaque, raw and RLE.
    ext3 = bytearray(ext)
    ext3[494] = 3
    head = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 2, 1, 16, 1)
    raw_px = struct.pack("<HH", 0xFC00, 0x7C00)
    body = head + raw_px
    img, _ = write("t16.tga", body + bytes(ext3) + struct.pack("<II", len(body), 0) + b"TRUEVISION-XFILE.\x00")
    assert [img.getpixel((x, 0))[3] for x in range(2)] == [255, 0] and img.getpixel((0, 0))[:3] == (255, 0, 0)
    head_rle = struct.pack("<BBBHHBHHHHBB", 0, 0, 10, 0, 0, 0, 0, 0, 2, 1, 16, 1)
    body = head_rle + bytes([0x01]) + raw_px  # one raw packet of two pixels
    img, _ = write("t16rle.tga", body + bytes(ext3) + struct.pack("<II", len(body), 0) + b"TRUEVISION-XFILE.\x00")
    assert [img.getpixel((x, 0))[3] for x in range(2)] == [255, 0]
    # GIMP indexed alpha: 32-bit palette, descriptor alpha bits 0, no extension: palette alpha is real.
    head = struct.pack("<BBBHHBHHHHBB", 0, 1, 1, 0, 2, 32, 0, 0, 2, 1, 8, 0x20)
    raw = head + bytes([0, 0, 255, 255, 0, 0, 0, 0]) + bytes([0, 1]) + struct.pack("<II", 0, 0) + b"TRUEVISION-XFILE.\x00"
    img, _ = write("gimp.tga", raw)
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and img.getpixel((1, 0))[3] == 0
    # Orientation: bottom-left origin (default) puts the first stored row at the bottom; bit 4 mirrors.
    head = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 2, 2, 24, 0x10)
    rows = bytes([0, 0, 255, 0, 255, 0]) + bytes([255, 0, 0, 255, 255, 255])  # stored bottom row first
    img, _ = write("orient.tga", head + rows)
    assert img.getpixel((0, 1)) == (0, 255, 0, 255) and img.getpixel((1, 1)) == (255, 0, 0, 255)
    assert img.getpixel((0, 0)) == (255, 255, 255, 255) and img.getpixel((1, 0)) == (0, 0, 255, 255)


def test_tga_decoder_matches_pillow_on_ordinary_files(tmp_path):
    src = noise(37, 23).convert("RGBA")
    src.putalpha(Image.linear_gradient("L").resize((37, 23)))
    for name, kwargs in (("plain.tga", {}), ("rle.tga", {"compression": "tga_rle"})):
        p = tmp_path / name
        src.save(p, **kwargs)
        img, info = load_source(p)
        assert img.tobytes() == src.tobytes(), name
    gray = tmp_path / "gray.tga"
    src.convert("L").save(gray)
    assert load_source(gray)[0].convert("L").tobytes() == src.convert("L").tobytes()
    rgb = tmp_path / "rgb.tga"
    src.convert("RGB").save(rgb, compression="tga_rle")
    assert load_source(rgb)[0].convert("RGB").tobytes() == src.convert("RGB").tobytes()


def tga_file(tmp_path, name, image_type, depth, descriptor, pixels, w=1, h=1, cmap=None, attribute=None,
             extension_size=495):
    """A TGA built field by field. cmap = (first, entry_bits, table_bytes)."""
    first, bits, table = cmap if cmap else (0, 0, b"")
    entries = len(table) // ((bits + 7) // 8) if cmap else 0
    header = struct.pack("<BBBHHBHHHHBB", 0, 1 if cmap else 0, image_type, first, entries, bits, 0, 0, w, h, depth,
                         descriptor)
    body = header + table + bytes(pixels)
    if attribute is not None:
        ext = bytearray(495)
        struct.pack_into("<H", ext, 0, extension_size)
        ext[494] = attribute
        body = body + bytes(ext) + struct.pack("<II", len(body), 0) + b"TRUEVISION-XFILE.\x00"
    p = tmp_path / name
    p.write_bytes(body)
    return p


def test_tga_kinds_pillow_refuses_and_edge_semantics(tmp_path):
    # 15-bit truecolour: the top bit is not alpha, so a clear top bit is still opaque (Pillow refuses depth 15).
    p = tga_file(tmp_path, "t15.tga", 2, 15, 0, struct.pack("<H", 0x7C00))
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and info["bits_per_sample"] == 5 and info["alpha_note"] is None
    # 15-bit colour map: entries are opaque whatever the top bit says.
    p = tga_file(tmp_path, "p15.tga", 1, 8, 0, [0], cmap=(0, 15, struct.pack("<H", 0x03E0)))
    assert load_source(p)[0].getpixel((0, 0)) == (0, 255, 0, 255)
    # 16-bit indices, raw and RLE, with a colour map that starts at index 300.
    table = bytes([255, 0, 0, 0, 255, 0])  # entry 300 blue, 301 green (BGR)
    p = tga_file(tmp_path, "i16.tga", 1, 16, 0x20, struct.pack("<HH", 301, 300), w=2, cmap=(300, 24, table))
    img, info = load_source(p)
    assert [img.getpixel((x, 0)) for x in range(2)] == [(0, 255, 0, 255), (0, 0, 255, 255)]
    assert info["source_mode"] == "P"
    p = tga_file(tmp_path, "i16rle.tga", 9, 16, 0x20, bytes([0x81]) + struct.pack("<H", 301), w=2,
                 cmap=(300, 24, table))
    assert [load_source(p)[0].getpixel((x, 0)) for x in range(2)] == [(0, 255, 0, 255)] * 2
    # An index outside the colour map is damage, named with the valid range.
    p = tga_file(tmp_path, "bad.tga", 1, 8, 0, [5], cmap=(0, 24, bytes(6)))
    with pytest.raises(ValueError, match=r"colour index 5, outside its colour map \(indices 0..1\)"):
        load_source(p)
    # RLE colour-mapped with a 32-bit palette and premultiplied alpha (attribute 4).
    p = tga_file(tmp_path, "prem.tga", 9, 8, 0x28, bytes([0x81, 0]), w=2, cmap=(0, 32, bytes([0, 0, 64, 128])),
                 attribute=4)
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (128, 0, 0, 128) and "premultiplied" in info["alpha_note"]
    # A reserved attributes value or an extension that does not declare its size falls back to the descriptor.
    for name, kwargs in (("reserved.tga", {"attribute": 9}), ("size0.tga", {"attribute": 0, "extension_size": 0})):
        p = tga_file(tmp_path, name, 2, 32, 8, (0, 0, 255, 77), **kwargs)
        assert load_source(p)[0].getpixel((0, 0)) == (255, 0, 0, 77), name
    # Truncated pixel data and single-page rules give clear errors.
    p = tga_file(tmp_path, "short.tga", 2, 24, 0, b"\x00\x00", w=2)
    with pytest.raises(ValueError, match="needs 6 bytes but 2 remain"):
        load_source(p)
    p = tga_file(tmp_path, "one.tga", 2, 24, 0, b"\x00\x00\xff")
    assert load_source(p, page=0)[0].getpixel((0, 0)) == (255, 0, 0, 255)
    with pytest.raises(ValueError, match="page 1 does not exist"):
        load_source(p, page=1)
    # Not a TGA despite the name: still the ordinary unsupported-format message.
    p = tmp_path / "junk.tga"
    p.write_bytes(b"\x00\x07\x05" + bytes(40))
    with pytest.raises(ValueError, match="Supported:"):
        load_source(p)
    # The size limit applies before any pixel buffer exists.
    for depth in (24, 15):  # Pillow's open refuses the first, tga_decode the second (Pillow cannot open 15-bit)
        p = tga_file(tmp_path, f"huge{depth}.tga", 2, depth, 0, b"", w=65535, h=65535)
        with pytest.raises(ValueError, match="megapixels|65535x65535"):
            load_source(p)


def test_tga_one_bit_gray_and_identity_keys_match_other_formats(tmp_path):
    src = noise(29, 17).convert("1")
    p = tmp_path / "bw.tga"
    src.save(p)
    img, info = load_source(p)
    assert img.convert("1").tobytes() == src.tobytes() and info["bits_per_sample"] == 1
    png = tmp_path / "bw.png"
    src.save(png)
    assert set(info) == set(load_source(png)[1])
    for mode in ("P", "LA"):
        other = noise(31, 19).convert("RGB").convert(mode)
        q = tmp_path / f"{mode}.tga"
        other.save(q, compression="tga_rle")
        assert load_source(q)[0].tobytes() == other.convert("RGBA").tobytes(), mode


def test_tga_layouts_without_a_defined_reading_are_refused(tmp_path):
    p = tga_file(tmp_path, "interleaved.tga", 2, 24, 0x40, bytes(6), h=2)
    with pytest.raises(ValueError, match="interleaved TGA"):
        load_source(p)
    p = tga_file(tmp_path, "rle1.tga", 11, 1, 0x20, bytes([0x81, 0xF0]), w=16)
    with pytest.raises(ValueError, match="run-length-encoded 1-bit"):
        load_source(p)


def test_legacy_commands_keep_transparency(tmp_path, capsys):
    import numpy  # noqa: F401  (legacy numerical commands)
    lens = pytest.importorskip("vision_lens.lens")
    hidden = Image.new("RGBA", (40, 30), (255, 0, 255, 0))
    shown = Image.new("RGBA", (40, 30), (255, 0, 255, 255))
    a, b = tmp_path / "hidden.png", tmp_path / "shown.png"
    hidden.save(a)
    shown.save(b)
    lens.main(["inspect", str(a), "-o", str(tmp_path / "ia")])
    out = capsys.readouterr()
    assert "flags: none" in out.out and "checkerboard" in out.err
    tile = Image.open(tmp_path / "ia" / "tile_r0_c0.png").convert("RGB")
    assert tile.getpixel((5, 40)) in ((255, 255, 255), (192, 192, 192))
    lens.main(["inspect", str(b), "-o", str(tmp_path / "ib")])
    assert "pure-magenta pixels" in capsys.readouterr().out
    lens.main(["diff", str(a), str(b), "-o", str(tmp_path / "d.png")])
    assert "changed_fraction=1.000000" in capsys.readouterr().out
    # A sprite: hidden noise under alpha 0 around one opaque square; blobs finds only the square.
    sprite = noise(60, 50).convert("RGBA")
    sprite.putalpha(0)
    sprite.paste((10, 200, 10, 255), (20, 15, 40, 35))
    sp = tmp_path / "sprite.png"
    sprite.save(sp)
    lens.main(["blobs", str(sp), "-o", str(tmp_path / "b.png"), "--min-area", "50"])
    out = capsys.readouterr().out
    assert out.startswith("1 objects") and "bbox=(20,15)-(39,34)" in out
    lens.main(["blobs", str(sp), "-o", str(tmp_path / "b2.png"), "--bg", "0,0,0", "--min-area", "50"])
    assert capsys.readouterr().out.startswith("1 objects")
    lens.main(["ground", str(sp), "-o", str(tmp_path / "g.png"), "--x", "30"])
    out = capsys.readouterr().out
    assert "0-14 rgba_premultiplied(0, 0, 0, 0)" in out and "15-34 rgba_premultiplied(10, 200, 10, 255)" in out


def tga_h(kind, depth, descriptor=0, w=1, h=1, cmap=0, first=0, count=0, entry=0):
    """Round-18 reviewer constructors."""
    return struct.pack("<BBBHHBHHHHBB", 0, cmap, kind, first, count, entry, 0, 0, w, h, depth, descriptor)


def tga_ext(stamp=0, correction=0, scan=0, attribute=None):
    """A 495-byte TGA 2.0 extension block with optional table offsets."""
    block = bytearray(495)
    struct.pack_into("<H", block, 0, 495)
    struct.pack_into("<III", block, 482, correction, stamp, scan)
    if attribute is not None:
        block[494] = attribute
    return bytes(block)


def tga_footer(extension=0, developer=0):
    return struct.pack("<II", extension, developer) + b"TRUEVISION-XFILE.\x00"


@pytest.mark.parametrize("name,raw,reason", [
    ("missing-raw", tga_h(2, 24) + tga_footer(), "needs 3 bytes but 0 remain before the 2.0 footer"),
    ("missing-rle", tga_h(10, 24) + tga_footer(), "ends after 0 of 1 pixels"),
    ("overrun", tga_h(10, 24) + bytes.fromhex("01 00 00 ff 00 ff 00"), "covers 2 pixels but only 1 remain"),
    ("rle-cut", tga_h(10, 24, w=2) + bytes.fromhex("01 00 00 ff 00"), "inside its last packet"),
    ("ext-in-pixels", tga_h(2, 32, 0x28, w=124) + b"\xef\x01\xff\x00" + bytes(492) + tga_footer(18),
     "needs 496 bytes but 0 remain before the extension area"),
    ("ext-oversized", tga_h(2, 32, 8) + b"\x00\x00\xff\x00" + b"\xff\xff" + bytes(493) + tga_footer(22),
     "extension area at byte 22 (65535 bytes) lies outside"),
    ("ext-in-header", tga_h(2, 24) + b"\x00\x00\xff" + tga_footer(5), "outside the space"),
    ("ext-past-footer", tga_h(2, 24) + b"\x00\x00\xff" + tga_footer(4000), "outside the space"),
    ("palette-into-footer", tga_h(1, 8, cmap=1, count=40, entry=24) + bytes(10) + tga_footer(), "colour map"),
    ("dev-in-pixels", tga_h(2, 24, w=2) + bytes(6) + tga_footer(0, 20), "before the developer directory"),
    # Round 19: developer fields and extension tables are areas too.
    ("dev-field-as-pixels", tga_h(2, 24, 0x20) + b"\x00\x00\xff" + struct.pack("<HHII", 1, 1, 18, 3) +
     tga_footer(0, 21), "0 remain before the developer field 1"),
    ("dev-field-as-palette", tga_h(1, 8, 0x20, cmap=1, count=1, entry=24) + b"\x00\x00\xff" + b"\x00" +
     struct.pack("<HHII", 1, 1, 18, 3) + tga_footer(0, 22), "developer field 1 at byte 18 (3 bytes) lies outside"),
    ("dev-directory-overflow", tga_h(2, 24, 0x20) + b"\x00\x00\xff" + b"DEVDATA" + tga_footer(0, 21),
     "developer directory at byte 21 (177322 bytes)"),
    ("stamp-as-pixels", tga_h(2, 24, 0x20) + b"\x01\x01\x00\x00\xff" + tga_ext(stamp=18) + tga_footer(23),
     "0 remain before the postage stamp"),
    ("scan-table-as-pixels", tga_h(2, 24, 0x20) + bytes(4) + tga_ext(scan=18) + tga_footer(22),
     "0 remain before the scan-line table"),
    ("correction-past-footer", tga_h(2, 24, 0x20) + b"\x00\x00\xff" + tga_ext(correction=21) + tga_footer(21),
     "colour-correction table at byte 21 (2048 bytes) lies outside"),
    ("ext-over-dev-field", tga_h(2, 24, 0x20) + b"\x00\x00\xff" + tga_ext() + struct.pack("<HHII", 1, 1, 30, 4) +
     tga_footer(21, 516), "extension area (bytes 21..515) overlaps the developer field 1")])
def test_tga_file_areas_and_packets_are_validated(tmp_path, name, raw, reason):
    p = tmp_path / f"{name}.tga"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match="damaged") as caught:
        load_source(p)
    assert reason in str(caught.value), str(caught.value)


def test_tga_valid_areas_rows_and_footer_identification(tmp_path):
    # A literal packet may cross rows; pixels end exactly where the extension area begins.
    body = tga_h(10, 24, 0x20, w=2, h=2) + bytes([0x03]) + bytes.fromhex("0000ff 00ff00 ff0000 ffffff")
    ext = bytearray(495)
    struct.pack_into("<H", ext, 0, 495)
    p = tmp_path / "rows.tga"
    p.write_bytes(body + bytes(ext) + tga_footer(len(body)))
    img = load_source(p)[0]
    assert [img.getpixel(xy) for xy in ((0, 0), (1, 0), (0, 1), (1, 1))] == [
        (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (255, 255, 255, 255)]
    # A 15-bit TGA (Pillow cannot identify it) is recognised by its 2.0 footer without the suffix.
    for name in ("fifteen.bin", "fifteen"):
        q = tmp_path / name
        q.write_bytes(tga_h(2, 15, 0x20) + b"\x00\x7c" + tga_footer())
        assert load_source(q)[0].getpixel((0, 0)) == (255, 0, 0, 255), name
    # Real developer directories and extension tables after the pixels (round-19 valid companions).
    valid = {
        "dev.tga": tga_h(2, 24, 0x20) + b"\x00\x00\xff" + b"abc" + struct.pack("<HHII", 1, 1, 21, 3) +
        tga_footer(0, 24),
        "stamp.tga": tga_h(2, 24, 0x20) + b"\x00\x00\xff" + b"\x01\x01\x00\x00\xff" + tga_ext(stamp=21) +
        tga_footer(26),
        "tables.tga": tga_h(2, 24, 0x20) + b"\x00\x00\xff" + bytes(2048) + bytes(4) +
        tga_ext(correction=21, scan=2069) + struct.pack("<H", 0) + tga_footer(2073, 2568)}
    for name, raw in valid.items():
        q = tmp_path / name
        q.write_bytes(raw)
        assert load_source(q)[0].getpixel((0, 0)) == (255, 0, 0, 255), name


def test_tga_large_colour_maps_and_16_bit_indices(tmp_path):
    table = b"".join(bytes([k % 256, (k * 7) % 256, k // 256]) for k in range(700))  # BGR entries 0..699
    values = [0, 255, 256, 511, 512, 699]
    p = tmp_path / "big-map.tga"
    p.write_bytes(tga_h(1, 16, 0x20, w=len(values), cmap=1, count=700, entry=24) + table +
                  struct.pack(f"<{len(values)}H", *values))
    img = load_source(p)[0]
    assert [img.getpixel((x, 0)) for x in range(len(values))] == [(k // 256, (k * 7) % 256, k % 256, 255)
                                                                  for k in values]
    p = tmp_path / "offset-map.tga"
    p.write_bytes(tga_h(9, 16, 0x20, w=3, cmap=1, first=1000, count=2, entry=32) +
                  bytes([1, 2, 3, 40, 4, 5, 6, 50]) + bytes([0x82]) + struct.pack("<H", 1001))
    assert load_source(p)[0].getpixel((2, 0)) == (6, 5, 4, 50)


def test_legacy_outputs_never_replace_an_input(tmp_path):
    import hashlib as _hashlib
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "source.png"
    noise(48, 32).save(src)
    other = tmp_path / "other.png"
    noise(48, 32).save(other)
    digest = {p: _hashlib.sha256(p.read_bytes()).hexdigest() for p in (src, other)}
    link = tmp_path / "hardlink.png"
    os.link(src, link)
    spelled = str(src).upper() if os.name == "nt" else str(src)
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()
    inside = tiles_dir / "tile_r0_c0.png"
    noise(48, 32).save(inside)
    digest[inside] = _hashlib.sha256(inside.read_bytes()).hexdigest()
    cases = [["crop", str(src), "0", "0", "1", "1", "-o", str(src), "--zoom", "1"],
             ["crop", str(src), "0", "0", "1", "1", "-o", spelled],
             ["grid", str(src), "-o", str(link)],
             ["diff", str(src), str(other), "-o", str(other)],
             ["blobs", str(src), "--plate", str(other), "-o", str(other)],
             ["ground", str(src), "-o", str(src), "--x", "3"],
             ["tiles", str(inside), "-o", str(tiles_dir), "--rows", "1", "--cols", "2"],
             ["inspect", str(src), "-o", str(tmp_path)]]  # inspect writes tile_r0_c0.png ... not source.png
    for argv in cases[:-1]:
        with pytest.raises(SystemExit) as stop:
            lens.main(argv)
        assert "never writes its sources" in str(stop.value), argv
    assert not (tiles_dir / "tile_r0_c1.png").exists() and not (tiles_dir / "index.txt").exists()
    lens.main(["inspect", str(src), "-o", str(tmp_path / "fine")])  # ordinary use still works
    for p, h in digest.items():
        assert _hashlib.sha256(p.read_bytes()).hexdigest() == h, p
    renamed = tmp_path / "overview.png"
    os.replace(src, renamed)
    with pytest.raises(SystemExit) as stop:
        lens.main(["inspect", str(renamed), "-o", str(tmp_path)])
    assert "never writes its sources" in str(stop.value)
    assert not (tmp_path / "tile_r0_c0.png").exists()


@pytest.mark.parametrize("passes", [256, 0])
def test_tga_16_bit_indices_across_all_colour_map_blocks(tmp_path, monkeypatch, passes):
    monkeypatch.setattr(wb, "TGA_BLOCK_PASSES", passes)  # 256: one whole-image pass per block; 0: chunked lookup
    table = b"".join(bytes([k % 256, (k * 7) % 256, k // 256, 255 - k % 251]) for k in range(65535))
    values = list(range(0, 65535, 97)) + [65534]
    w, h = 26, len(values) // 26
    values = values[:w * h]
    for kind, orient in ((1, 0x20), (1, 0x00), (9, 0x20)):
        stored = values if orient & 0x20 else [v for y in reversed(range(h)) for v in values[y * w:(y + 1) * w]]
        if kind == 9:
            body = b"".join(bytes([0x80]) + struct.pack("<H", v) for v in stored)
        else:
            body = struct.pack(f"<{len(stored)}H", *stored)
        p = tmp_path / f"all-{kind}-{orient}.tga"
        p.write_bytes(tga_h(kind, 16, orient, w=w, h=h, cmap=1, count=65535, entry=32) + table + body)
        img = load_source(p)[0]
        for i in (0, 1, w, len(values) // 2, len(values) - 1):
            k = values[i]
            assert img.getpixel((i % w, i // w)) == (k // 256, (k * 7) % 256, k % 256, 255 - k % 251), (kind, orient, i)


def test_legacy_outputs_are_staged_published_and_conflict_checked(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "source.ppm"
    row = bytes.fromhex("ff0000") * 32 + bytes.fromhex("0000ff") * 32
    src.write_bytes(b"P6\n64 32\n255\n" + row * 32)
    # Round 20: two outputs hard-linked to one file each get their own content.
    out = tmp_path / "linked"
    out.mkdir()
    first, second = out / "tile_r0_c0.png", out / "tile_r0_c1.png"
    first.write_bytes(b"x")
    os.link(first, second)
    lens.main(["tiles", str(src), "-o", str(out), "--rows", "1", "--cols", "2", "--zoom", "1", "--overlap", "0"])
    assert Image.open(first).convert("RGB").getpixel((8, 40)) == (255, 0, 0)
    assert Image.open(second).convert("RGB").getpixel((8, 40)) == (0, 0, 255)
    assert not list(out.glob(".*vl-tmp*"))
    # A directory where an output belongs is refused before anything is written.
    clash = tmp_path / "clash"
    (clash / "tile_r0_c1.png").mkdir(parents=True)
    with pytest.raises(SystemExit) as stop:
        lens.main(["tiles", str(src), "-o", str(clash), "--rows", "1", "--cols", "2"])
    assert "is an existing directory" in str(stop.value)
    assert sorted(p.name for p in clash.iterdir()) == ["tile_r0_c1.png"]
    # A parent that is a file is refused.
    (tmp_path / "afile").write_bytes(b"x")
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(src), "0", "0", "2", "2", "-o", str(tmp_path / "afile" / "c.png")])
    assert "is a file, not a directory" in str(stop.value)
    # A write failure part-way publishes nothing and leaves no temporary files.
    keep = tmp_path / "keep"
    lens.main(["tiles", str(src), "-o", str(keep), "--rows", "1", "--cols", "2"])
    before = {p.name: p.read_bytes() for p in keep.iterdir()}
    calls = []
    original = Image.Image.save

    def flaky(self, fp, *args, **kwargs):
        calls.append(fp)
        if len(calls) == 2:
            raise OSError(28, "No space left on device", str(fp))
        return original(self, fp, *args, **kwargs)
    monkeypatch.setattr(Image.Image, "save", flaky)
    other = tmp_path / "other.ppm"
    other.write_bytes(b"P6\n64 32\n255\n" + bytes(64 * 32 * 3))
    with pytest.raises(SystemExit) as stop:
        lens.main(["tiles", str(other), "-o", str(keep), "--rows", "1", "--cols", "2"])
    assert "nothing was published" in str(stop.value)
    monkeypatch.setattr(Image.Image, "save", original)
    assert {p.name: p.read_bytes() for p in keep.iterdir()} == before


def test_cli_inspect_default_output_follows_the_resolved_source(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "source.ppm"
    data = b"P6\n8 4\n255\n" + bytes(range(96))
    src.write_bytes(data)
    spellings = [src.resolve().as_uri()]
    drive = str(src.resolve())
    if os.name == "nt" and drive[1] == ":":
        spellings.append("/" + drive[0].lower() + drive[2:].replace("\\", "/"))
    try:
        spellings.append("~/" + src.resolve().relative_to(Path.home().resolve()).as_posix())
    except ValueError:
        pass
    monkeypatch.chdir(tmp_path.parent)
    for spelling in spellings:
        target = tmp_path / "source-inspect"
        lens.main(["inspect", spelling])
        assert (target / "overview.png").is_file() and (target / "index.txt").is_file(), spelling
        for p in target.iterdir():
            p.unlink()
        target.rmdir()
    assert src.read_bytes() == data


def test_legacy_publication_is_all_or_nothing(tmp_path, monkeypatch, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "source.ppm"
    src.write_bytes(b"P6\n64 32\n255\n" + bytes.fromhex("ff0000") * 64 * 32)
    new = tmp_path / "new.ppm"
    new.write_bytes(b"P6\n64 32\n255\n" + bytes.fromhex("00ff00") * 64 * 32)
    out = tmp_path / "pack"
    lens.main(["inspect", str(src), "-o", str(out)])
    capsys.readouterr()
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    real_replace = os.replace
    calls = {"publish": 0}

    def failing(a, b, fail_restore=False):
        if ".vl-tmp" in str(a):
            calls["publish"] += 1
            if calls["publish"] == 2:  # the first output is already published when the second rename fails
                raise PermissionError(13, "Access is denied", str(b))
        if fail_restore and ".vl-old" in str(a):
            raise PermissionError(13, "Access is denied", str(b))
        return real_replace(a, b)
    monkeypatch.setattr(lens.os, "replace", failing)
    with pytest.raises(SystemExit) as stop:
        lens.main(["inspect", str(new), "-o", str(out)])
    assert "earlier outputs are unchanged" in str(stop.value)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before  # bytes restored, no temporaries or backups
    assert capsys.readouterr().out == ""  # nothing printed for outputs that were not published
    # When a restore fails too, the message names the output and where its previous version is.
    calls["publish"] = 0
    monkeypatch.setattr(lens.os, "replace", lambda a, b: failing(a, b, fail_restore=True))
    with pytest.raises(SystemExit) as stop:
        lens.main(["inspect", str(new), "-o", str(out)])
    assert "could not restore" in str(stop.value) and "previous version kept at" in str(stop.value)
    monkeypatch.setattr(lens.os, "replace", real_replace)
    assert not list(out.glob(".*vl-tmp*"))
    # A read-only output is refused before anything is written.
    ro = tmp_path / "ro"
    lens.main(["tiles", str(src), "-o", str(ro), "--rows", "1", "--cols", "2"])
    target = ro / "tile_r0_c1.png"
    os.chmod(target, 0o444)
    try:
        snapshot = {p.name: p.read_bytes() for p in ro.iterdir()}
        with pytest.raises(SystemExit) as stop:
            lens.main(["tiles", str(new), "-o", str(ro), "--rows", "1", "--cols", "2"])
        assert "is read-only" in str(stop.value)
        assert {p.name: p.read_bytes() for p in ro.iterdir()} == snapshot
    finally:
        os.chmod(target, 0o666)
    # Success prints after publication.
    capsys.readouterr()
    lens.main(["tiles", str(new), "-o", str(ro), "--rows", "1", "--cols", "2"])
    printed = capsys.readouterr().out
    assert str(ro / "tile_r0_c0.png") in printed and (ro / "tile_r0_c0.png").read_bytes() != snapshot["tile_r0_c0.png"]


def gray_tiff(path, bits, photo, values, sample_format=1):
    """Round-21 reviewer TIFF builder: one row of gray samples."""
    tags = [(256, 4, 1, len(values)), (257, 4, 1, 1), (258, 3, 1, bits), (259, 3, 1, 1), (262, 3, 1, photo),
            (273, 4, 1, 134), (277, 3, 1, 1), (278, 4, 1, 1), (279, 4, 1, len(values) * bits // 8),
            (339, 3, 1, sample_format)]
    raw = b"II" + struct.pack("<HIH", 42, 8, len(tags))
    raw += b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I", 0)
    code = {(16, 1): "H", (16, 2): "h", (32, 1): "I", (32, 2): "i"}[(bits, sample_format)]
    path.write_bytes(raw + struct.pack("<" + code * len(values), *values))
    return path


def test_tiff_high_bit_samples_keep_their_meaning(tmp_path):
    def row(p, how):
        img, info = load_source(p, high_bit=how)
        return [img.getpixel((x, 0))[0] for x in range(img.width)], info["display_conversion"]
    p = gray_tiff(tmp_path / "wiz16.tif", 16, 0, [0, 65535, 0x8000])
    pixels, receipt = row(p, "reduce")
    assert pixels == [255, 0, 127] and "WhiteIsZero" in receipt["formula"]
    assert row(p, "stretch")[0] == [255, 0, 127]
    assert row(gray_tiff(tmp_path / "biz16.tif", 16, 1, [0, 65535]), "reduce")[0] == [0, 255]
    pixels, receipt = row(gray_tiff(tmp_path / "u32.tif", 32, 1, [0, 0xFFFFFFFF, 0x80000000]), "stretch")
    assert pixels == [0, 255, 128] and receipt["source_value_range"] == [0, 4294967295]
    pixels, receipt = row(gray_tiff(tmp_path / "u32-top.tif", 32, 1, [4294967000, 4294967295]), "stretch")
    assert pixels == [0, 255] and receipt["source_value_range"] == [4294967000, 4294967295]
    assert "4294967000" in receipt["formula"]
    pixels, receipt = row(gray_tiff(tmp_path / "s16.tif", 16, 1, [-32768, 32767, 0], 2), "stretch")
    assert pixels == [0, 255, 128] and receipt["source_value_range"] == [-32768, 32767]
    with pytest.raises(ValueError, match="signed integer samples have no standard 8-bit reduction"):
        load_source(gray_tiff(tmp_path / "s16r.tif", 16, 1, [-5, 5], 2), high_bit="reduce")
    pixels, _ = row(gray_tiff(tmp_path / "s32.tif", 32, 1, [-2147483648, 2147483647], 2), "stretch")
    assert pixels == [0, 255]
    wiz8 = tmp_path / "wiz8.tif"  # 8-bit WhiteIsZero is inverted by Pillow; not twice
    raw = bytearray(gray_tiff(tmp_path / "tmp16.tif", 16, 0, [0]).read_bytes()[:134])
    struct.pack_into("<HHII", raw, 10 + 2 * 12, 258, 3, 1, 8)
    struct.pack_into("<HHII", raw, 10 + 8 * 12, 279, 4, 1, 2)
    wiz8.write_bytes(bytes(raw) + bytes([0, 255]))
    img = load_source(wiz8)[0]
    assert [img.getpixel((x, 0))[0] for x in range(1)] == [255]


def test_legacy_blobs_region_intersects_and_long_output_names(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "source.png"
    im = Image.new("RGB", (64, 32))
    im.paste((255, 0, 0), (15, 2, 19, 8))
    im.save(src)
    lens.main(["blobs", str(src), "-o", str(tmp_path / "b1.png"), "--bg", "0,0,0", "--min-area", "1",
               "--region=-10,0,20,10"])
    out = capsys.readouterr()
    assert out.out.startswith("0 objects in region 0,0,10,10") and "clipped to the image" in out.err
    with pytest.raises(SystemExit) as stop:
        lens.main(["blobs", str(src), "-o", str(tmp_path / "b2.png"), "--bg", "0,0,0", "--region=-20,0,10,10"])
    assert "outside" in str(stop.value)
    lens.main(["blobs", str(src), "-o", str(tmp_path / "b3.png"), "--bg", "0,0,0", "--min-area", "1",
               "--region=10,0,20,10"])
    assert "bbox=(15,2)-(18,7)" in capsys.readouterr().out
    if os.name == "nt":
        out = Path("\\\\?\\" + str(tmp_path.resolve())) / ("a" * 236 + ".png")
        Image.new("RGB", (2, 2), "red").save(out)  # a legal destination name
        lens.main(["crop", str(src), "0", "0", "2", "2", "-o", str(out)])
        with Image.open(out) as written:
            assert written.size != (2, 2)


def test_legacy_publication_reports_an_output_it_cannot_restore(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "a.ppm"
    src.write_bytes(b"P6\n64 32\n255\n" + bytes.fromhex("ff0000") * 64 * 32)
    other = tmp_path / "b.ppm"
    other.write_bytes(b"P6\n64 32\n255\n" + bytes.fromhex("0000ff") * 64 * 32)
    keep = tmp_path / "keep"
    lens.main(["tiles", str(src), "-o", str(keep), "--rows", "1", "--cols", "2"])
    first = (keep / "tile_r0_c0.png").read_bytes()
    original_replace = lens.os.replace

    def fail_second(a, b):  # round-21 reviewer injection: every rename onto the second tile fails
        if Path(b).name == "tile_r0_c1.png":
            raise PermissionError(13, "publication denied", str(b))
        return original_replace(a, b)
    monkeypatch.setattr(lens.os, "replace", fail_second)
    with pytest.raises(SystemExit) as stop:
        lens.main(["tiles", str(other), "-o", str(keep), "--rows", "1", "--cols", "2"])
    message = str(stop.value)
    assert "could not restore" in message and "tile_r0_c1.png" in message and "previous version kept at" in message
    assert (keep / "tile_r0_c0.png").read_bytes() == first  # the already-published first tile was rolled back


def test_legacy_staging_never_replaces_an_existing_file(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / ".vl-tmp-deadbeef.png"  # round 22: a source with the first staging name
    Image.new("RGB", (4, 4), "red").save(src)
    before = src.read_bytes()
    names = iter(["deadbeef", "cafebabe"])
    monkeypatch.setattr(lens.secrets, "token_hex", lambda n: next(names))
    lens.main(["crop", str(src), "0", "0", "1", "1", "-o", str(tmp_path / "crop.png")])
    assert src.read_bytes() == before and (tmp_path / "crop.png").is_file()
    # The backup name of a replaced output is reserved the same way.
    bystander = tmp_path / ".vl-old-deadbeef.png"
    bystander.write_bytes(b"unrelated")
    names = iter(["11111111", "deadbeef", "22222222"])
    monkeypatch.setattr(lens.secrets, "token_hex", lambda n: next(names))
    lens.main(["crop", str(src), "0", "0", "2", "2", "-o", str(tmp_path / "crop.png")])
    assert bystander.read_bytes() == b"unrelated" and src.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [".vl-old-deadbeef.png", ".vl-tmp-deadbeef.png", "crop.png"]


def test_signed_8_bit_tiff_samples(tmp_path):
    p = gray_tiff(tmp_path / "signed8.tif", 16, 1, [-128, 127, 0], 2)
    raw = bytearray(p.read_bytes()[:134])
    struct.pack_into("<I", raw, 10 + 2 * 12 + 8, 8)  # BitsPerSample
    struct.pack_into("<I", raw, 10 + 8 * 12 + 8, 3)  # StripByteCounts
    p.write_bytes(raw + struct.pack("<bbb", -128, 127, 0))
    with pytest.raises(ValueError, match="signed 8-bit samples"):
        load_source(p)
    with pytest.raises(ValueError, match="signed integer samples have no standard 8-bit reduction"):
        load_source(p, high_bit="reduce")
    image, info = load_source(p, high_bit="stretch")
    assert [image.getpixel((x, 0))[0] for x in range(3)] == [0, 255, 128]
    assert info["display_conversion"]["source_value_range"] == [-128, 127]


def test_apng_damaged_or_undefined_frame_controls_are_refused(tmp_path):
    frames = [(0, 0, 2, 1, 0, 0, b"\0" + bytes([255, 0, 0]) * 2), (0, 0, 1, 1, 0, 0, b"\0" + bytes([0, 255, 0]))]
    raw = bytearray(apng(2, 1, 2, frames))
    second = raw.index(b"fcTL", raw.index(b"fcTL") + 4)
    struct.pack_into(">I", raw, second + 4 + 12, 1)  # move x; keep the old CRC
    p = tmp_path / "damaged-control.png"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match="fcTL at byte .* fails its CRC check"):
        load_source(p, page=1)
    for name, change in (("blend2", (5, 2)), ("dispose3", (4, 3))):
        bad = list(frames[1])
        bad[change[0]] = change[1]
        q = tmp_path / f"{name}.png"
        q.write_bytes(apng(2, 1, 2, [frames[0], tuple(bad)]))
        with pytest.raises(ValueError, match="undefined dispose_op"):
            load_source(q, page=1)
    ok = tmp_path / "ok.png"
    ok.write_bytes(apng(2, 1, 2, frames))
    assert load_source(ok, page=1)[0].getpixel((0, 0)) == (0, 255, 0, 255)


def test_cmyk_and_lab_sources_say_how_colour_was_converted(tmp_path):
    for name, im in (("c.jpg", Image.new("CMYK", (2, 2), (0, 255, 255, 0))), ("c.tif", Image.new("CMYK", (2, 2), (0, 255, 255, 0))),
                     ("l.tif", Image.new("LAB", (2, 2), (128, 128, 128)))):
        p = tmp_path / name
        im.save(p)
        img, info = load_source(p)
        assert ("CMYK" in info["color_management"]) if name.startswith("c") else ("CIELAB" in info["color_management"])
    assert load_source(tmp_path / "c.tif")[0].getpixel((0, 0)) == (255, 0, 0, 255)


def test_backup_reservation_failure_rolls_back(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    old, new = tmp_path / "old.png", tmp_path / "new.png"
    Image.new("RGB", (64, 32), "red").save(old)
    Image.new("RGB", (64, 32), "blue").save(new)
    out = tmp_path / "tiles"
    args = ["-o", str(out), "--rows", "1", "--cols", "2"]
    lens.main(["tiles", str(old), *args])
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    (out / ".vl-old-deadbeef.png").write_bytes(b"bystander")
    # Three staging names, the first backup, then only colliding backup names (critic, 2026-11-17).
    names = iter(["11111111", "22222222", "33333333", "44444444"])
    monkeypatch.setattr(lens.secrets, "token_hex", lambda n: next(names, "deadbeef"))
    with pytest.raises(SystemExit) as stop:
        lens.main(["tiles", str(new), *args])
    assert "earlier outputs are unchanged" in str(stop.value)
    after = {p.name: p.read_bytes() for p in out.iterdir()}
    assert after.pop(".vl-old-deadbeef.png") == b"bystander" and after == before


def test_cmyk_receipt_matches_the_pixels(tmp_path):
    p = tmp_path / "ck.tif"
    Image.new("CMYK", (1, 1), (128, 0, 0, 128)).save(p)
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (63, 127, 127, 255)
    assert "(255 - C) * (255 - K) / 255" in info["color_management"]


def bmp_rle(tmp_path, name, bits, pixels, width, gap=0):
    palette = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)] + [(0, 0, 0)] * (12 if bits == 4 else 252)
    table = b"".join(bytes((b, g, r, 0)) for r, g, b in palette)
    offset = 14 + 40 + len(table) + gap
    header = struct.pack("<2sIHHI", b"BM", offset + len(pixels), 0, 0, offset)
    dib = struct.pack("<IiiHHIIiiII", 40, width, 1, 1, bits, 2 if bits == 4 else 1, len(pixels), 0, 0,
                      len(palette), 0)
    p = tmp_path / name
    p.write_bytes(header + dib + table + bytes(gap) + pixels)
    return p


def test_bmp_rle_absolute_runs_keep_every_pixel(tmp_path):
    rgb = [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)]
    for gap in (0, 1):  # pixel data at an even and an odd file offset
        p = bmp_rle(tmp_path, f"rle4-{gap}.bmp", 4, bytes.fromhex("00 03 12 30 00 00 00 01"), 3, gap)
        img = load_source(p)[0]
        assert [img.getpixel((x, 0)) for x in range(3)] == rgb, gap
        p = bmp_rle(tmp_path, f"rle8-{gap}.bmp", 8, bytes.fromhex("00 03 01 02 03 00 02 02 00 00 00 01"), 5, gap)
        img = load_source(p)[0]
        assert [img.getpixel((x, 0)) for x in range(5)] == rgb + [(0, 255, 0, 255)] * 2, gap


def test_qoi_index_after_an_initial_run(tmp_path):
    p = tmp_path / "initial-run.qoi"
    p.write_bytes(b"qoif" + struct.pack(">II", 2, 1) + bytes([4, 0]) + bytes([0xC0, 53]) + b"\0" * 7 + b"\1")
    img = load_source(p)[0]
    assert [img.getpixel((x, 0)) for x in range(2)] == [(0, 0, 0, 255), (0, 0, 0, 255)]
    src = noise(23, 17).convert("RGBA")
    src.putpixel((0, 0), (0, 0, 0, 0))
    q = tmp_path / "round.qoi"
    src.save(q)
    assert load_source(q)[0].tobytes() == src.tobytes()
    cut = tmp_path / "cut.qoi"
    cut.write_bytes(q.read_bytes()[:40])
    with pytest.raises(ValueError):
        load_source(cut)


def test_png_crc_and_one_frame_apng_validation(tmp_path):
    row = b"\0" + bytes([255, 0, 0, 255])
    bad_enum = tmp_path / "single-blend7.png"
    bad_enum.write_bytes(apng(1, 1, 6, [(0, 0, 1, 1, 0, 7, row)]))
    with pytest.raises(ValueError, match="undefined dispose_op"):
        load_source(bad_enum)
    raw = bytearray(apng(1, 1, 6, [(0, 0, 1, 1, 0, 0, row)]))
    at = raw.index(b"IDAT")
    raw[at + 4 + int.from_bytes(raw[at - 4:at], "big")] ^= 1  # damage the IDAT CRC
    bad_crc = tmp_path / "single-bad-crc.png"
    bad_crc.write_bytes(raw)
    with pytest.raises(ValueError, match="IDAT at byte .* fails its CRC check"):
        load_source(bad_crc)
    plain = tmp_path / "plain.png"
    Image.new("RGB", (3, 2), (9, 8, 7)).save(plain)
    data = bytearray(plain.read_bytes())
    at = data.index(b"IDAT")
    data[at + 4 + int.from_bytes(data[at - 4:at], "big")] ^= 1
    plain.write_bytes(data)
    with pytest.raises(ValueError, match="CRC"):
        load_source(plain)
    good = tmp_path / "single.png"
    good.write_bytes(apng(1, 1, 6, [(0, 0, 1, 1, 0, 0, row)]))
    img, info = load_source(good)
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and info["pages"] == 1


def test_staging_name_never_equals_a_planned_destination(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "source.png"
    Image.new("RGB", (4, 4), "red").save(src)
    out = tmp_path / ".vl-tmp-deadbeef.png"
    names = iter(["deadbeef", "cafebabe"])
    monkeypatch.setattr(lens.secrets, "token_hex", lambda n: next(names))
    lens.main(["crop", str(src), "0", "0", "1", "1", "-o", str(out)])
    assert out.is_file() and sorted(p.name for p in tmp_path.iterdir()) == [".vl-tmp-deadbeef.png", "source.png"]


def test_bmp_rle_end_of_bitmap_and_truncation(tmp_path):
    p = bmp_rle(tmp_path, "early-eob.bmp", 8, bytes.fromhex("01 01 00 01"), 4)  # one red pixel, then end of bitmap
    img = load_source(p)[0]
    assert [img.getpixel((x, 0)) for x in range(4)] == [(255, 0, 0, 255)] + [(0, 0, 0, 255)] * 3
    p = bmp_rle(tmp_path, "cut.bmp", 8, bytes.fromhex("00 05 01 02"), 5)
    with pytest.raises(ValueError, match="truncated|damaged"):
        load_source(p)


def bmp_rle_rows(tmp_path, name, bits, pixels, width, height):
    p = bmp_rle(tmp_path, name, bits, pixels, width)
    raw = bytearray(p.read_bytes())
    struct.pack_into("<i", raw, 22, height)  # bottom-up rows
    p.write_bytes(raw)
    return p


def test_bmp_rle_rows_deltas_and_bounds(tmp_path):
    red, green, black = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 0, 255)
    # Critic, 2026-11-17: an empty bottom row, then a red top row.
    img = load_source(bmp_rle_rows(tmp_path, "empty-row.bmp", 8, bytes.fromhex("00 00 04 01 00 00 00 01"), 4, 2))[0]
    assert [img.getpixel((x, 0)) for x in range(4)] == [red] * 4 and img.getpixel((0, 1)) == black
    # RLE4 over three rows with a delta that skips to the top row.
    img = load_source(bmp_rle_rows(tmp_path, "rle4-rows.bmp", 4, bytes.fromhex("04 12 00 00 00 02 01 01 02 22 00 01"),
                                   4, 3))[0]
    assert [img.getpixel((x, 2)) for x in range(4)] == [red, green, red, green]  # stored first = bottom
    assert img.getpixel((0, 1)) == black and [img.getpixel((x, 0)) for x in range(4)] == [black, green, green, black]
    for name, data, reason in (
            ("delta-out.bmp", "00 02 00 ff 00 01", "outside the 4x1 image"),
            ("run-past-row.bmp", "05 01 00 01", "past the 4-pixel row"),
            ("absolute-past-row.bmp", "00 05 01 01 01 01 01 00 00 01", "past the 4-pixel row")):
        with pytest.raises(ValueError, match=reason):
            load_source(bmp_rle(tmp_path, name, 8, bytes.fromhex(data), 4))


def test_pack_failure_leaves_nothing_and_can_be_retried(tmp_path, monkeypatch):
    src = tmp_path / "s.png"
    noise(700, 300).save(src)
    out = tmp_path / "pack"
    calls = []
    original = Workbench.view

    def flaky(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Workbench, "view", flaky)
    with pytest.raises(OSError, match="disk full"):
        prepare(src, out)
    assert not out.exists() and [p.name for p in tmp_path.iterdir()] == ["s.png"]
    monkeypatch.setattr(Workbench, "view", original)
    result = prepare(src, out)
    assert Path(result["index"]).is_file() and str(out) in Path(result["index"]).read_text(encoding="utf-8")


def test_qoi_payload_is_bounded_by_its_end_marker(tmp_path):
    head = b"qoif" + struct.pack(">II", 2, 1) + bytes([4, 0])
    end = b"\0" * 7 + b"\1"
    for name, body, reason in (
            ("short.qoi", bytes([0xFF, 255, 0, 0, 255]) + end, "ends before the image is complete"),
            ("no-end.qoi", bytes([0xFF, 255, 0, 0, 255]) * 2, "does not end with its end marker"),
            ("long-run.qoi", bytes([0xC2]) + end, "run of 3 pixels exceeds the 2"),
            ("extra.qoi", bytes([0xFF, 255, 0, 0, 255]) * 2 + bytes([0x00]) + end, "1 unused bytes")):
        p = tmp_path / name
        p.write_bytes(head + body)
        with pytest.raises(ValueError, match=reason):
            load_source(p)
    ok = tmp_path / "ok.qoi"
    ok.write_bytes(head + bytes([0xFF, 255, 0, 0, 255, 0xC0]) + end)
    assert [load_source(ok)[0].getpixel((x, 0)) for x in range(2)] == [(255, 0, 0, 255)] * 2


def test_extra_view_is_all_or_nothing(tmp_path, monkeypatch):
    from vision_lens import pack as pack_module
    from vision_lens.pack import render_view
    src = tmp_path / "s.png"
    noise(60, 40).save(src)
    out = tmp_path / "views" / "zoom.png"
    real_open = open

    class Failing:
        def __init__(self, path, mode, fail_on):
            self.handle, self.fail_on = real_open(path, mode), fail_on

        def write(self, data):
            self.handle.write(data[:10])
            if self.fail_on == "write":
                raise OSError("disk full")

        def close(self):
            self.handle.close()
            if self.fail_on == "close":
                raise OSError("close failed")

    for fail_on in ("write", "close"):
        monkeypatch.setattr(pack_module, "open", lambda p, m, f=fail_on: Failing(p, m, f), raising=False)
        with pytest.raises(OSError):
            render_view(src, out, box=[0, 0, 10, 10])
        assert not out.exists() and not list(out.parent.glob(".vl-view-*")), fail_on
    monkeypatch.delattr(pack_module, "open", raising=False)
    result = render_view(src, out, box=[0, 0, 10, 10])
    assert Path(result["file"]).is_file()
    with pytest.raises(FileExistsError):
        render_view(src, out, box=[0, 0, 10, 10])


def test_bmp_two_colour_palettes_keep_their_index_depth(tmp_path):
    expected = [(0, 0, 0, 255), (255, 255, 255, 255)]
    for compression, pixels in ((0, bytes.fromhex("00 01 00 00")), (1, bytes.fromhex("01 00 01 01 00 01"))):
        table = bytes.fromhex("00 00 00 00 ff ff ff 00")
        offset = 14 + 40 + len(table)
        dib = struct.pack("<IiiHHIIiiII", 40, 2, 1, 1, 8, compression, len(pixels), 0, 0, 2, 0)
        p = tmp_path / f"two-colours-{compression}.bmp"
        p.write_bytes(struct.pack("<2sIHHI", b"BM", offset + len(pixels), 0, 0, offset) + dib + table + pixels)
        img = load_source(p)[0]
        assert [img.getpixel((x, 0)) for x in range(2)] == expected, compression
        q = tmp_path / f"two-colours-{compression}.dib"
        q.write_bytes(dib + table + pixels)
        img = load_source(q)[0]
        assert [img.getpixel((x, 0)) for x in range(2)] == expected, ("dib", compression)
    # 4-bit indices with a 16-entry identity-gray table, and a true 1-bit image, unchanged in meaning.
    table = b"".join(bytes((i, i, i, 0)) for i in range(16))
    pixels = bytes.fromhex("0f 00 00 00")
    offset = 14 + 40 + len(table)
    dib = struct.pack("<IiiHHIIiiII", 40, 2, 1, 1, 4, 0, len(pixels), 0, 0, 16, 0)
    p = tmp_path / "gray4.bmp"
    p.write_bytes(struct.pack("<2sIHHI", b"BM", offset + len(pixels), 0, 0, offset) + dib + table + pixels)
    img = load_source(p)[0]
    assert [img.getpixel((x, 0)) for x in range(2)] == [(0, 0, 0, 255), (15, 15, 15, 255)]
    one = tmp_path / "one.bmp"
    Image.new("1", (9, 3), 1).save(one)
    assert load_source(one)[0].getpixel((8, 2)) == (255, 255, 255, 255)


def test_view_to_source_uses_exact_integer_ratios():
    receipt = {"content_box": [0, 0, 14, 14], "scale_xy": [14 / 100, 14 / 100], "box": [0, 0, 100, 100]}
    assert wb.view_to_source([7, 7, 14, 14], receipt) == [50, 50, 100, 100]
    receipt = {"content_box": [30, 19, 30 + 3 * 7, 19 + 3 * 5], "scale_xy": [3, 3], "box": [10, 20, 17, 25]}
    assert wb.view_to_source([33, 22, 36, 25], receipt) == [11, 21, 12, 22]


def test_png_truncation_missing_iend_and_unknown_critical_chunks(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGB", (2, 1), "red").save(base)
    raw = base.read_bytes()
    for name, data, reason in (
            ("missing-iend-crc.png", raw[:-1], "cut off|truncated"),
            ("missing-iend.png", raw[:-12], "without a complete IEND"),
            ("cut-ancillary.png", raw[:-12] + png_chunk(b"tEXt", b"k\0value")[:-3], "cut off"),
            ("unknown-critical.png", raw[:33] + png_chunk(b"VpAG", b"") + raw[33:], "unknown critical chunk 'VpAG'")):
        p = tmp_path / name
        p.write_bytes(data)
        with pytest.raises(ValueError, match=reason):
            load_source(p)
    ok = tmp_path / "ancillary.png"
    ok.write_bytes(raw[:33] + png_chunk(b"vpAG", b"") + raw[33:])
    assert load_source(ok)[0].getpixel((0, 0)) == (255, 0, 0, 255)
    row = b"\0" + bytes([255, 0, 0, 255])
    animated = apng(1, 1, 6, [(0, 0, 1, 1, 0, 0, row), (0, 0, 1, 1, 0, 0, row)])
    p = tmp_path / "apng-critical.png"
    p.write_bytes(animated[:33] + png_chunk(b"XyZw", b"") + animated[33:])
    with pytest.raises(ValueError, match="unknown critical chunk"):
        load_source(p, page=1)


def test_pack_staging_never_takes_the_destination_name(tmp_path, monkeypatch):
    from vision_lens import pack as pack_module
    src = tmp_path / "source.png"
    Image.new("RGB", (2, 2), "red").save(src)
    out = tmp_path / ".vl-pack-deadbeef"
    names = iter(["deadbeef", "cafebabe"])
    monkeypatch.setattr(pack_module.secrets, "token_hex", lambda n: "0123456789abcdef" if n == 8 else next(names))
    result = pack_module.prepare(src, out)
    assert Path(result["index"]).is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == [".vl-pack-deadbeef", "source.png"]


def test_ico_zero_alpha_uses_legacy_and_mask(tmp_path):
    def icon(name, pixels, and_rows):
        dib = struct.pack("<IiiHHIIiiII", 40, 2, 2, 1, 32, 0, 8, 0, 0, 0, 0)
        payload = dib + pixels + and_rows
        entry = struct.pack("<BBBBHHII", 2, 1, 0, 0, 1, 32, len(payload), 22)
        p = tmp_path / name
        p.write_bytes(b"\0\0\1\0\1\0" + entry + payload)
        return load_source(p)[0]
    red, blue, black = bytes.fromhex("0000ff00"), bytes.fromhex("ff000000"), bytes.fromhex("00000000")
    # 0RGB pixels; AND mask (bottom-up, rows padded to 32 bits): the second (black) pixel is transparent.
    img = icon("legacy.ico", red + black, bytes.fromhex("40000000"))
    assert [img.getpixel((x, 0)) for x in range(2)] == [(255, 0, 0, 255), (0, 0, 0, 0)]
    # Any nonzero alpha byte means the alpha channel is real, for the whole image.
    img = icon("mixed.ico", bytes.fromhex("0000ff80") + blue, bytes.fromhex("00000000"))
    assert [img.getpixel((x, 0))[3] for x in range(2)] == [128, 0]


def dds_masked(width, height, bitcount, masks, pfflags, rows, pitch=None):
    hdr = bytearray(128)
    hdr[:4] = b"DDS "
    flags = 0x100F if pitch is not None else 0x1007
    struct.pack_into("<7I", hdr, 4, 124, flags, height, width, pitch or 0, 0, 0)
    struct.pack_into("<II4sI", hdr, 76, 32, pfflags, bytes(4), bitcount)
    struct.pack_into(f"<{len(masks)}I", hdr, 92, *masks)
    struct.pack_into("<I", hdr, 108, 0x1000)
    return bytes(hdr) + rows


def test_dds_pitch_masks_and_variants(tmp_path):
    rgb = (0xFF0000, 0xFF00, 0xFF)
    cases = {
        "padded.dds": dds_masked(1, 2, 24, rgb, 0x40, bytes.fromhex("0000ff00 00ff0000"), pitch=4),
        "packed.dds": dds_masked(1, 2, 24, rgb, 0x40, bytes.fromhex("0000ff 00ff00"), pitch=3)}
    for name, raw in cases.items():
        p = tmp_path / name
        p.write_bytes(raw)
        img = load_source(p)[0]
        assert [img.getpixel((0, y)) for y in range(2)] == [(255, 0, 0, 255), (0, 255, 0, 255)], name
    # 16-bit 565 and 1555 masks use Pillow's scaling, int(v / max * 255).
    p = tmp_path / "565.dds"
    p.write_bytes(dds_masked(2, 1, 16, (0xF800, 0x07E0, 0x001F), 0x40, struct.pack("<HH", 0xF800, (3 << 11) | (40 << 5) | 7)))
    img = load_source(p)[0]
    assert img.getpixel((0, 0)) == (255, 0, 0, 255)
    assert img.getpixel((1, 0)) == (int(3 / 31 * 255), int(40 / 63 * 255), int(7 / 31 * 255), 255)
    p = tmp_path / "1555.dds"
    p.write_bytes(dds_masked(1, 1, 16, (0x7C00, 0x03E0, 0x001F, 0x8000), 0x41, struct.pack("<H", 0x7C00)))
    assert load_source(p)[0].getpixel((0, 0)) == (255, 0, 0, 0)
    # DX10 B8G8R8A8 (87) is decoded; an unsupported DX10 format is refused with the conversion to make.
    raw = bytearray(dds_rgba(1, (0, 0, 255, 255)))
    struct.pack_into("<I", raw, 128, 87)
    p = tmp_path / "bgra.dds"
    p.write_bytes(raw)
    assert load_source(p)[0].getpixel((0, 0)) == (255, 0, 0, 255)
    struct.pack_into("<I", raw, 128, 10)  # R16G16B16A16_FLOAT
    p = tmp_path / "half.dds"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match="unsupported DDS variant.*PNG") as caught:
        load_source(p)
    assert "corrupt" not in str(caught.value)
    # A DX10 R8G8B8A8 raw tile honours a padded pitch too.
    raw = bytearray(148)
    raw[:4] = b"DDS "
    struct.pack_into("<7I", raw, 4, 124, 0x100F, 2, 1, 8, 0, 0)
    struct.pack_into("<II4s", raw, 76, 32, 0x4, b"DX10")
    struct.pack_into("<I", raw, 108, 0x1000)
    struct.pack_into("<IIIII", raw, 128, 28, 3, 0, 1, 0)
    p = tmp_path / "rgba-padded.dds"
    p.write_bytes(bytes(raw) + bytes.fromhex("ff0000ff 00000000 00ff00ff 00000000"))
    img = load_source(p)[0]
    assert [img.getpixel((0, y)) for y in range(2)] == [(255, 0, 0, 255), (0, 255, 0, 255)]


def test_unsupported_dds_variant_is_one_cli_line(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    raw = bytearray(dds_rgba(1, (0, 0, 255, 255)))
    struct.pack_into("<I", raw, 128, 10)
    p = tmp_path / "half.dds"
    p.write_bytes(raw)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "unsupported DDS variant" in str(stop.value) and "\n" not in str(stop.value)


def test_extra_view_staging_excludes_destination(tmp_path, monkeypatch):
    from vision_lens import pack as pack_module
    src = tmp_path / "source.png"
    Image.new("RGB", (2, 2), "red").save(src)
    out = tmp_path / ".vl-view-deadbeef.png"
    names = iter(["deadbeef", "cafebabe"])
    monkeypatch.setattr(pack_module.secrets, "token_hex", lambda n: "0123456789abcdef" if n == 8 else next(names))
    result = pack_module.render_view(src, out, box=[0, 0, 2, 2])
    assert Path(result["file"]) == out and out.is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == [".vl-view-deadbeef.png", "source.png"]


def test_dds_luminance_layouts_follow_their_masks(tmp_path):
    p = tmp_path / "a4l4.dds"
    p.write_bytes(dds_masked(2, 1, 8, (0x0F, 0, 0, 0xF0), 0x20001, bytes.fromhex("f0 0f"), pitch=2))
    img = load_source(p)[0]
    assert [img.getpixel((x, 0)) for x in range(2)] == [(0, 0, 0, 255), (255, 255, 255, 0)]
    p = tmp_path / "a4l4-critic.dds"
    p.write_bytes(dds_masked(1, 1, 8, (0x0F, 0, 0, 0xF0), 0x20001, b"\x81", pitch=1))
    assert load_source(p)[0].getpixel((0, 0)) == (17, 17, 17, 136)
    p = tmp_path / "a8l8.dds"
    p.write_bytes(dds_masked(1, 1, 16, (0xFF, 0, 0, 0xFF00), 0x20001, bytes.fromhex("40 80"), pitch=2))
    assert load_source(p)[0].getpixel((0, 0)) == (64, 64, 64, 128)
    p = tmp_path / "l8.dds"
    p.write_bytes(dds_masked(1, 1, 8, (0xFF, 0, 0, 0), 0x20000, b"\x33", pitch=1))
    assert load_source(p)[0].getpixel((0, 0)) == (51, 51, 51, 255)


def ico_bmp(tmp_path, name, bits, width, height, palette, xor_rows, and_rows, size=None):
    dib = struct.pack("<IiiHHIIiiII", 40, width, height * 2, 1, bits, 0, 0, 0, 0, len(palette) // 4, 0)
    payload = dib + palette + xor_rows + and_rows
    entry = struct.pack("<BBBBHHII", width, height, len(palette) // 4, 0, 1, bits, size or len(payload), 22)
    p = tmp_path / name
    p.write_bytes(b"\0\0\1\0\1\0" + entry + payload)
    return p


def test_ico_xor_pixels_and_missing_masks_are_refused(tmp_path):
    black_white = bytes.fromhex("00000000 ffffff00")
    p = ico_bmp(tmp_path, "invert.ico", 1, 1, 1, black_white, bytes.fromhex("80000000"), bytes.fromhex("80000000"))
    with pytest.raises(ValueError, match=r"(?i)ICO.*XOR.*PNG"):
        load_source(p)
    p = ico_bmp(tmp_path, "transparent.ico", 1, 2, 1, black_white, bytes.fromhex("40000000"), bytes.fromhex("80000000"))
    img = load_source(p)[0]
    assert img.getpixel((0, 0))[3] == 0 and img.getpixel((1, 0)) == (255, 255, 255, 255)
    # A missing AND mask is never read from the colour bytes: shown opaque and reported.
    p = ico_bmp(tmp_path, "missing-mask.ico", 32, 1, 1, b"", bytes.fromhex("0000ff00"), b"")
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and "no AND mask" in info["alpha_note"]
    p = ico_bmp(tmp_path, "short-1bit.ico", 1, 1, 1, black_white, bytes.fromhex("80000000"), b"")
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (255, 255, 255, 255) and "no AND mask" in info["alpha_note"]
    p = ico_bmp(tmp_path, "legacy-xor.ico", 32, 1, 1, b"", bytes.fromhex("0000ff00"), bytes.fromhex("80000000"))
    with pytest.raises(ValueError, match="XOR"):
        load_source(p)


def test_ico_bmp_payloads_round_trip(tmp_path):
    src = noise(16, 16).convert("RGBA")
    alpha = Image.new("L", (16, 16), 255)
    alpha.paste(0, (0, 0, 5, 16))
    src.putalpha(alpha)
    src.paste((0, 0, 0, 0), (0, 0, 5, 16))  # transparent pixels are black, as AND-masked icons store them
    p = tmp_path / "bmp32.ico"
    src.save(p, sizes=[(16, 16)], bitmap_format="bmp")
    img, info = load_source(p)
    assert img.tobytes() == src.tobytes() and info["alpha_note"] is None
    for mode in ("P", "RGB", "1", "L"):  # Pillow writes these without AND masks: opaque, colours exact
        other = noise(16, 16).convert("RGB").convert(mode)
        q = tmp_path / f"bmp-{mode}.ico"
        other.save(q, sizes=[(16, 16)], bitmap_format="bmp")
        img, info = load_source(q)
        assert img.convert("RGB").tobytes() == other.convert("RGB").tobytes(), mode
        assert img.getchannel("A").getextrema() == (255, 255) and "no AND mask" in info["alpha_note"], mode


def core_icon(tmp_path, name, xor_rows, and_rows, width=16, height=16):
    core = struct.pack("<IHHHH", 12, width, height * 2, 1, 1)
    payload = core + bytes.fromhex("000000 ffffff") + xor_rows + and_rows
    p = tmp_path / name
    p.write_bytes(b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", width, height, 2, 0, 1, 1, len(payload), 22) + payload)
    return p


def test_core_header_icons_follow_the_same_mask_rules(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    rows = bytes.fromhex("ffff0000") * 16
    p = core_icon(tmp_path, "core-invert.ico", rows, rows)  # white under set AND bits: screen inversion
    with pytest.raises(ValueError, match="XOR.*PNG"):
        load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "2", "2", "-o", str(tmp_path / "c.png")])
    assert "XOR" in str(stop.value) and "\n" not in str(stop.value)
    # Black under set AND bits is ordinary transparency; clear AND bits are opaque.
    p = core_icon(tmp_path, "core-transparent.ico", bytes.fromhex("00ff0000") * 16, bytes.fromhex("ff000000") * 16)
    img = load_source(p)[0]
    assert img.getpixel((0, 0))[3] == 0 and img.getpixel((8, 0)) == (255, 255, 255, 255)
    p = core_icon(tmp_path, "core-opaque.ico", bytes.fromhex("80000000") * 16, bytes(4 * 16))
    img = load_source(p)[0]
    assert img.getpixel((0, 0)) == (255, 255, 255, 255) and img.getpixel((1, 0)) == (0, 0, 0, 255)


def test_core_ico_mask_rules_small_and_inverting(tmp_path):
    for side, invert in ((1, False), (8, True)):
        rows = bytes([128 if invert else 0, 0, 0, 0]) + bytes(4 * (side - 1))
        payload = struct.pack("<IHHHH", 12, side, side * 2, 1, 1) + bytes.fromhex("000000 ffffff") + rows + rows
        entry = struct.pack("<BBBBHHII", side, side, 2, 0, 1, 1, len(payload), 22)
        p = tmp_path / f"core-{side}.ico"
        p.write_bytes(b"\0\0\1\0\1\0" + entry + payload)
        if invert:
            with pytest.raises(ValueError, match=r"ICO.*XOR.*PNG"):
                load_source(p)
        else:
            assert load_source(p)[0].getpixel((0, 0)) == (0, 0, 0, 255)


@pytest.mark.parametrize("container", ["dib", "ico"])
def test_truecolour_optional_table_is_not_pixels(tmp_path, container):
    payload = struct.pack("<IiiHHIIiiII", 40, 1, 2 if container == "ico" else 1, 1, 24, 0, 0, 0, 0, 1, 0)
    payload += bytes(4) + bytes.fromhex("0000ff00")  # one optional table entry, then the red pixel + padding
    if container == "ico":
        payload += bytes(4)  # opaque AND-mask row
        payload = (b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", 1, 1, 0, 0, 1, 24, len(payload), 22) + payload)
    p = tmp_path / f"palette.{container}"
    p.write_bytes(payload)
    assert load_source(p)[0].getpixel((0, 0)) == (255, 0, 0, 255)
    # A BMP file keeps its explicit pixel offset authoritative.
    if container == "dib":
        dib = struct.pack("<IiiHHIIiiII", 40, 1, 1, 1, 24, 0, 0, 0, 0, 1, 0) + bytes(4) + bytes.fromhex("0000ff00")
        offset = 14 + 40 + 4
        q = tmp_path / "palette.bmp"
        q.write_bytes(struct.pack("<2sIHHI", b"BM", 14 + len(dib), 0, 0, offset) + dib)
        assert load_source(q)[0].getpixel((0, 0)) == (255, 0, 0, 255)


def test_gif_plain_text_is_not_silently_skipped(tmp_path):
    raw = (b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + bytes.fromhex("000000 ffffff") +
           bytes.fromhex("21f9040101000000") + b"\x21\x01\x0c" + struct.pack("<HHHHBBBB", 0, 0, 1, 1, 1, 1, 1, 0) +
           b"\x01A\x00" + bytes.fromhex("2c00000000010001000002024401003b"))
    p = tmp_path / "plain-text.gif"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match=r"(?i)GIF.*plain text.*PNG"):
        load_source(p)


def test_ico_bitfields_keep_declared_alpha(tmp_path):
    def icon(name, header_size, masks, pixel, and_row):
        dib = struct.pack("<IiiHHIIiiII", header_size, 1, 2, 1, 32, 3, 0, 0, 0, 0, 0)
        extra = struct.pack(f"<{len(masks)}I", *masks)
        payload = dib + extra + bytes.fromhex(pixel) + bytes.fromhex(and_row)
        p = tmp_path / name
        p.write_bytes(b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", 1, 1, 0, 0, 1, 32, len(payload), 22) + payload)
        return load_source(p)[0].getpixel((0, 0))
    # Critic, 2026-11-17: ABGR masks in a 56-byte header, translucent red.
    assert icon("abgr.ico", 56, (0xFF000000, 0x00FF0000, 0x0000FF00, 0x000000FF), "800000ff", "00000000") == \
        (255, 0, 0, 128)
    # BGRA masks with alpha behave like BI_RGB.
    assert icon("bgra.ico", 56, (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000), "0000ff80", "00000000") == \
        (255, 0, 0, 128)
    # RGB masks only (40-byte header + three masks): no alpha channel, so the AND mask decides.
    assert icon("rgb-masks.ico", 40, (0x00FF0000, 0x0000FF00, 0x000000FF), "0000ff7f", "00000000") == \
        (255, 0, 0, 255)
    assert icon("rgb-masks-cut.ico", 40, (0x00FF0000, 0x0000FF00, 0x000000FF), "00000000", "80000000")[3] == 0


@pytest.mark.parametrize("container", ["bmp", "dib"])
def test_bmp16_declared_alpha_is_preserved(tmp_path, container):
    header = bytearray(108)
    struct.pack_into("<IiiHHIIiiII", header, 0, 108, 2, 1, 1, 16, 3, 4, 0, 0, 0, 0)
    struct.pack_into("<5I", header, 40, 0x7C00, 0x03E0, 0x001F, 0x8000, 0x73524742)
    raw = bytes(header) + struct.pack("<HH", 0x7C00, 0xFC00)  # transparent red, then opaque red
    if container == "bmp":
        raw = struct.pack("<2sIHHI", b"BM", 14 + len(raw), 0, 0, 122) + raw
    p = tmp_path / f"alpha.{container}"
    p.write_bytes(raw)
    img = load_source(p)[0]
    assert [img.getpixel((x, 0)) for x in range(2)] == [(255, 0, 0, 0), (255, 0, 0, 255)]


def test_gif_uncovered_canvas_uses_background_index(tmp_path):
    raw = (b"GIF89a" + struct.pack("<HHBBB", 2, 1, 0x80, 1, 0) + bytes.fromhex("000000 ff0000") +
           bytes.fromhex("2c00000000010001000002024401003b"))
    p = tmp_path / "partial.gif"
    p.write_bytes(raw)
    img, info = load_source(p)
    assert img.getpixel((0, 0)) == (0, 0, 0, 255) and img.getpixel((1, 0)) == (255, 0, 0, 255)
    assert "background colour" in info["alpha_note"]


def test_gif_disposal_background_uses_global_palette(tmp_path):
    raw = (b"GIF89a" + struct.pack("<HHBBB", 2, 1, 0x80, 1, 0) + bytes.fromhex("000000 ff0000") +
           bytes.fromhex("21f9040801000000") + b"\x2c" + struct.pack("<HHHHB", 0, 0, 1, 1, 0x80) +
           bytes.fromhex("0000ff 00ff00") + bytes.fromhex("0202440100") +
           bytes.fromhex("21f9040401000000") + b"\x2c" + struct.pack("<HHHHB", 1, 0, 1, 1, 0) +
           bytes.fromhex("02024401003b"))
    p = tmp_path / "local-disposal.gif"
    p.write_bytes(raw)
    img = load_source(p, page=1)[0]
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and img.getpixel((1, 0)) == (0, 0, 0, 255)
    first = load_source(p, page=0)[0]
    assert first.getpixel((0, 0)) == (0, 0, 255, 255)


def test_gif_pages_match_pillow_on_ordinary_animations(tmp_path):
    frames = []
    for k, colour in enumerate(((200, 30, 30), (30, 200, 30), (30, 30, 200))):
        frame = Image.new("RGB", (20, 12), colour)
        ImageDraw.Draw(frame).rectangle((k * 4, 2, k * 4 + 5, 8), fill=(250, 250, 0))
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=16))
    p = tmp_path / "anim.gif"
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=[40, 70, 100], loop=0, disposal=1)
    for page in range(3):
        img, info = load_source(p, page=page)
        assert img.convert("RGB").tobytes() == frames[page].convert("RGB").tobytes(), page
    assert info["container_timing"]["start_ms"] == 110.0 and info["container_timing"]["duration_ms"] == 100.0


@pytest.mark.parametrize("container", ["bmp", "dib"])
@pytest.mark.parametrize("size,compression,masks,pixels,alphas", [
    (108, 3, (0x0F00, 0x00F0, 0x000F, 0xF000), (0x0F00, 0x8F00), (0, 136)),  # ARGB4444
    (40, 6, (0x7C00, 0x03E0, 0x001F, 0x8000), (0x7C00, 0xFC00), (0, 255))])  # BI_ALPHABITFIELDS
def test_bmp_alpha_layouts(tmp_path, container, size, compression, masks, pixels, alphas):
    header = bytearray(size)
    struct.pack_into("<IiiHHIIiiII", header, 0, size, 2, 1, 1, 16, compression, 4, 0, 0, 0, 0)
    if size == 40:
        header.extend(struct.pack("<4I", *masks))
    else:
        struct.pack_into("<4I", header, 40, *masks)
        struct.pack_into("<I", header, 56, 0x73524742)
    raw = bytes(header) + struct.pack("<2H", *pixels)
    if container == "bmp":
        raw = struct.pack("<2sIHHI", b"BM", 14 + len(raw), 0, 0, 14 + len(header)) + raw
    p = tmp_path / f"alpha.{container}"
    p.write_bytes(raw)
    img = load_source(p)[0]
    assert [img.getpixel((x, 0)) for x in range(2)] == [(255, 0, 0, a) for a in alphas]


def test_bmp_ten_bit_channels(tmp_path):
    header = bytearray(108)
    struct.pack_into("<IiiHHIIiiII", header, 0, 108, 1, 1, 1, 32, 3, 4, 0, 0, 0, 0)
    struct.pack_into("<4I", header, 40, 0x3FF00000, 0x000FFC00, 0x000003FF, 0xC0000000)
    raw = bytes(header) + struct.pack("<I", (1023 << 20) | (512 << 10) | 3 | (3 << 30))
    p = tmp_path / "ten.bmp"
    p.write_bytes(struct.pack("<2sIHHI", b"BM", 14 + len(raw), 0, 0, 14 + 108) + raw)
    r, g, b, a = load_source(p, high_bit="reduce")[0].getpixel((0, 0))
    assert (r, a) == (255, 255) and abs(g - 127) <= 1 and b == 0


def test_ico_pixels_must_be_inside_entry(tmp_path):
    dib = struct.pack("<IiiHHIIiiII", 40, 1, 2, 1, 32, 0, 4, 0, 0, 0, 0)
    entry = struct.pack("<BBBBHHII", 1, 1, 0, 0, 1, 32, len(dib), 22)
    p = tmp_path / "outside-entry.ico"
    p.write_bytes(b"\0\0\1\0\1\0" + entry + dib + bytes.fromhex("0000ffff"))
    with pytest.raises(ValueError, match="outside the entry"):
        load_source(p)
    png = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(png, "PNG")
    data = png.getvalue()
    entry = struct.pack("<BBBBHHII", 2, 2, 0, 0, 1, 32, len(data) - 12, 22)  # IEND outside the entry
    q = tmp_path / "png-outside.ico"
    q.write_bytes(b"\0\0\1\0\1\0" + entry + data)
    with pytest.raises(ValueError, match="IEND|truncated|cut off"):
        load_source(q)


def test_gif_input_dependent_timing_is_not_invented(tmp_path):
    image = bytes.fromhex("2c000000000100010000")
    raw = (b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + bytes.fromhex("000000 ffffff") +
           bytes.fromhex("21f9040200000000") + image + bytes.fromhex("0202440100") +
           bytes.fromhex("21f9040001000000") + image + bytes.fromhex("02024c01003b"))
    p = tmp_path / "interactive.gif"
    p.write_bytes(raw)
    first = load_source(p, page=0)[1]["container_timing"]
    assert first["start_ms"] == 0.0 and first["duration_ms"] is None and "user input" in first["provenance"]
    img, info = load_source(p, page=1)
    timing = info["container_timing"]
    assert timing["start_ms"] is None and timing["duration_ms"] == 10.0 and "user input" in timing["provenance"]
    assert img.getpixel((0, 0)) == (255, 255, 255, 255)


def test_tiny_legacy_crop_annotations_fit(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    source, target = tmp_path / "one.png", tmp_path / "crop.png"
    Image.new("RGB", (1, 1), "red").save(source)
    seen = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, **kwargs):
        seen.append((draw.textbbox(xy, text, font=kwargs.get("font"), anchor=kwargs.get("anchor")), draw._image.size))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    lens.main(["crop", str(source), "0", "0", "1", "1", "-o", str(target), "--zoom", "1"])
    assert len(seen) >= 3  # x label, y label, footer
    for (l, t, r, b), (w, h) in seen:
        assert 0 <= l < r <= w and 0 <= t < b <= h, ((l, t, r, b), (w, h))


def test_legacy_crop_always_labels_its_origin(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    source = tmp_path / "src.png"
    Image.new("RGB", (40, 30), (30, 60, 90)).save(source)
    texts = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, **kwargs):
        texts.append((str(text), draw.textbbox(xy, text, font=kwargs.get("font"), anchor=kwargs.get("anchor")),
                      draw._image.size))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    for args, origin in ((["9", "7", "3", "2", "--zoom", "4"], ("9", "7")), (["5", "5", "20", "15", "--zoom", "3"], ("5", "5"))):
        texts.clear()
        lens.main(["crop", str(source), *args, "-o", str(tmp_path / f"c{args[0]}.png")])
        labels = [t for t, _, _ in texts if not t.startswith("source x")]
        assert origin[0] in labels and origin[1] in labels, labels
        for _, (l, t, r, b), (w, h) in texts:
            assert 0 <= l < r <= w and 0 <= t < b <= h


@pytest.mark.parametrize("outside_entry", [False, True])
def test_ico_alphabitfields(tmp_path, outside_entry):
    dib = struct.pack("<IiiHHIIiiII", 40, 1, 2, 1, 32, 6, 4, 0, 0, 0, 0)
    dib += struct.pack("<4I", 0xFF000000, 0x00FF0000, 0x0000FF00, 0x000000FF)
    pixel = bytes.fromhex("800000ff")  # ABGR: red, alpha 128
    declared = len(dib) if outside_entry else len(dib) + len(pixel)
    entry = struct.pack("<BBBBHHII", 1, 1, 0, 0, 1, 32, declared, 22)
    p = tmp_path / "alphabitfields.ico"
    p.write_bytes(b"\0\0\1\0\1\0" + entry + dib + pixel)
    if outside_entry:
        with pytest.raises(ValueError, match="outside the entry"):
            load_source(p)
    else:
        assert load_source(p)[0].getpixel((0, 0)) == (255, 0, 0, 128)


def test_ico_rgb_only_fallback_keeps_and_mask(tmp_path):
    def icon(name, second):
        dib = struct.pack("<IiiHHIIiiII", 40, 2, 2, 1, 32, 3, 8, 0, 0, 0, 0)
        masks = struct.pack("<3I", 0xFF, 0xFF00, 0xFF0000)  # RGBX: outside Pillow's allowlist
        payload = dib + masks + struct.pack("<2I", 0x000000FF, second) + bytes.fromhex("40000000")
        p = tmp_path / name
        p.write_bytes(b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", 2, 1, 0, 0, 1, 32, len(payload), 22) + payload)
        return p
    img = load_source(icon("rgbx.ico", 0))[0]
    assert img.getpixel((0, 0)) == (255, 0, 0, 255) and img.getpixel((1, 0)) == (0, 0, 0, 0)
    with pytest.raises(ValueError, match="XOR"):
        load_source(icon("rgbx-xor.ico", 0x00FF00))


@pytest.mark.parametrize("container", ["bmp", "dib"])
def test_bmp_wide_channels_require_explicit_reduction(tmp_path, container):
    header = bytearray(108)
    struct.pack_into("<IiiHHIIiiII", header, 0, 108, 1, 1, 1, 32, 3, 4, 0, 0, 0, 0)
    struct.pack_into("<5I", header, 40, 0x3FF00000, 0x000FFC00, 0x000003FF, 0xC0000000, 0x73524742)
    raw = bytes(header) + struct.pack("<I", (1023 << 20) | (512 << 10) | 3 | (3 << 30))
    if container == "bmp":
        raw = struct.pack("<2sIHHI", b"BM", 14 + len(raw), 0, 0, 122) + raw
    p = tmp_path / f"wide.{container}"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match="10 bits"):
        load_source(p)
    _, info = load_source(p, high_bit="reduce")
    assert info["bits_per_sample"] == 10
    assert info["display_conversion"]["mode"] == "reduce" and info["display_conversion"]["source_bits"] == 10
    assert "int(value / max * 255)" in info["display_conversion"]["formula"]


def test_gif_handoff_preserves_input_dependent_timing(tmp_path):
    descriptor = bytes.fromhex("2c000000000100010000")
    raw = (b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + bytes.fromhex("000000 ffffff") +
           bytes.fromhex("21f904020a000000") + descriptor + bytes.fromhex("0202440100") +
           bytes.fromhex("21f9040001000000") + descriptor + bytes.fromhex("02024c01003b"))
    p = tmp_path / "interactive.gif"
    p.write_bytes(raw)
    bench = Workbench()
    md = bench.report(bench.open(p, page=0)["session"])["handoff_markdown"]
    assert "user input" in md.lower() and "lasts 100.0 ms" not in md and "at most 100.0 ms" in md
    md = bench.report(bench.open(p, page=1)["session"])["handoff_markdown"]
    assert "unknown time" in md


def test_bmp_embedded_png_has_actionable_refusal(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    stream = io.BytesIO()
    Image.new("RGB", (1, 1), "red").save(stream, "PNG")
    png = stream.getvalue()
    header = bytearray(108)
    struct.pack_into("<IiiHHIIiiII", header, 0, 108, 1, 1, 1, 0, 5, len(png), 0, 0, 0, 0)
    raw = bytes(header) + png
    p = tmp_path / "wrapped.bmp"
    p.write_bytes(struct.pack("<2sIHHI", b"BM", 14 + len(raw), 0, 0, 122) + raw)
    with pytest.raises(ValueError) as caught:
        load_source(p)
    message = str(caught.value).lower()
    assert "png" in message and "unsupported" in message and ("extract" in message or "convert" in message)
    assert "corrupt" not in message
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "BI_PNG" in str(stop.value) and "\n" not in str(stop.value)


@pytest.mark.parametrize("bits,compression,run", [(8, 1, "0101"), (4, 2, "0110")])
def test_ico_rle_payloads_are_refused(tmp_path, capsys, bits, compression, run):
    lens = pytest.importorskip("vision_lens.lens")
    rle = bytes.fromhex(run) + b"\0\1"
    dib = struct.pack("<IiiHHIIiiII", 40, 1, 2, 1, bits, compression, len(rle), 0, 0, 2, 0)
    palette = bytes.fromhex("00000000 0000ff00")
    cases = {"outside": (dib + palette, rle + bytes(4)),            # pixels outside the entry
             "inside": (dib + palette + rle + bytes(4), b""),       # a complete compressed icon
             "xor": (dib + palette + rle + bytes.fromhex("80000000"), b""),
             "mask-as-opcodes": (dib + palette + bytes.fromhex("0101") + bytes.fromhex("01010001"), b"")}
    for name, (declared, after) in cases.items():
        p = tmp_path / f"{name}.ico"
        p.write_bytes(b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", 1, 1, 2, 0, 1, bits, len(declared), 22) +
                      declared + after)
        with pytest.raises(ValueError, match="RLE-compressed|outside the entry"):
            load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(tmp_path / "inside.ico"), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "RLE-compressed" in str(stop.value) and "\n" not in str(stop.value)


def test_wide_masks_scale_exactly_or_are_refused(tmp_path):
    dib = struct.pack("<IiiHHIIiiII", 40, 1, 1, 1, 32, 3, 4, 0, 0, 0, 0)
    payload = dib + struct.pack("<3I", 0x3FFFFFFF, 0x40000000, 0x80000000) + struct.pack("<I", 0x3FFFFFFE)
    p = tmp_path / "wide30.bmp"
    p.write_bytes(struct.pack("<2sIHHI", b"BM", 14 + len(payload), 0, 0, 66) + payload)
    with pytest.raises(ValueError, match="wider than 16 bits"):
        load_source(p, high_bit="reduce")
    payload = dib + struct.pack("<3I", 0x0000FFFF, 0x00FF0000, 0xFF000000) + struct.pack("<I", 0x0000FFFE)
    p = tmp_path / "wide16.bmp"
    p.write_bytes(struct.pack("<2sIHHI", b"BM", 14 + len(payload), 0, 0, 66) + payload)
    assert load_source(p, high_bit="reduce")[0].getpixel((0, 0))[0] == 0xFFFE * 255 // 0xFFFF
    q = tmp_path / "wide30.dds"
    q.write_bytes(dds_masked(1, 1, 32, (0x3FFFFFFF, 0x40000000, 0x80000000), 0x40, struct.pack("<I", 0x3FFFFFFE)))
    with pytest.raises(ValueError, match="wider than 16 bits"):
        load_source(q, high_bit="reduce")


def test_pnm_inline_header_comment_ends_the_token(tmp_path):
    for name, raw, pixel in (("comment.ppm", b"P6\n1# width\n1\n255\n\xff\x00\x00", (255, 0, 0, 255)),
                             ("comment.pgm", b"P5 1#w\n1 #h\n255#max\n\x80", (128, 128, 128, 255)),
                             ("comment.pbm", b"P1\n1# w\n1\n1\n", (0, 0, 0, 255)),
                             ("plain.ppm", b"P3 1 1 255 # a\n255 0 0\n", (255, 0, 0, 255))):
        p = tmp_path / name
        p.write_bytes(raw)
        img, info = load_source(p)
        assert img.size == (1, 1) and img.getpixel((0, 0)) == pixel and info["format"] == "PPM", name


def test_ppm_stream_preserves_its_pages(tmp_path):
    head = b"P6\n1 1\n255\n"
    p = tmp_path / "two.ppm"
    p.write_bytes(head + b"\xff\x00\x00" + head + b"\x00\x00\xff")
    with pytest.raises(ValueError, match=r"page=0\.\.1"):
        load_source(p)
    first, info = load_source(p, page=0)
    second, other = load_source(p, page=1)
    assert first.getpixel((0, 0)) == (255, 0, 0, 255) and second.getpixel((0, 0)) == (0, 0, 255, 255)
    assert info["pages"] == other["pages"] == 2 and other["sha256"] == info["sha256"]
    plain = tmp_path / "two-plain.pgm"  # a plain image is the only one in its file: what follows is ignored
    plain.write_bytes(b"P2 2 1 255 10 20\nP2 1 1 255 200\n")
    img, info = load_source(plain)
    assert img.size == (2, 1) and img.getpixel((1, 0)) == (20, 20, 20, 255) and info["pages"] == 1
    with pytest.raises(ValueError, match="page 1 does not exist"):
        load_source(plain, page=1)
    with pytest.raises(ValueError, match="page 2 does not exist"):
        load_source(p, page=2)


def test_tiny_legacy_tile_heading_fits(tmp_path):
    from PIL import ImageFont
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "one.png"
    Image.new("RGB", (1, 1), "red").save(p)
    for command, extra in (("tiles", ["--rows", "1", "--cols", "1", "--zoom", "1"]), ("inspect", [])):
        out = tmp_path / command
        lens.main([command, str(p), "-o", str(out), *extra])
        with Image.open(out / "tile_r0_c0.png") as tile:
            zoom = 1 if command == "tiles" else 3
            label = f"tile_r0_c0   source 0,0-0,0   zoom {zoom}x"
            bounds = ImageDraw.Draw(tile).textbbox((8, 6), label, font=ImageFont.load_default(size=16))
            assert 0 <= bounds[0] < bounds[2] <= tile.width and 0 <= bounds[1] < bounds[3] <= 28, command
            assert tile.convert("RGB").getpixel((0, 28)) == (255, 0, 0), command


def test_wide_ico_receipt_describes_mask_scaling(tmp_path):
    header = bytearray(108)
    struct.pack_into("<IiiHHIIiiII", header, 0, 108, 1, 2, 1, 32, 3, 4, 0, 0, 0, 0)
    struct.pack_into("<5I", header, 40, 0x3FF00000, 0x000FFC00, 0x000003FF, 0xC0000000, 0x73524742)
    payload = bytes(header) + struct.pack("<I", (1023 << 20) | (512 << 10) | 3 | (3 << 30)) + bytes(4)
    p = tmp_path / "wide.ico"
    p.write_bytes(b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", 1, 1, 0, 0, 1, 32, len(payload), 22) + payload)
    img, info = load_source(p, high_bit="reduce")
    assert img.getpixel((0, 0))[1] == 127 and info["bits_per_sample"] == 10
    assert "int(value / max * 255)" in info["display_conversion"]["formula"]
    bench = Workbench()
    md = bench.report(bench.open(p, high_bit="reduce")["session"])["handoff_markdown"]
    assert "int(value / max * 255)" in md


def test_inspect_overview_of_a_tiny_image_fits_its_labels(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "one.png"
    Image.new("RGB", (1, 1), (220, 30, 30)).save(p)
    lens.main(["inspect", str(p), "-o", str(tmp_path / "out")])
    assert "enlarged 80x" in capsys.readouterr().out
    with Image.open(tmp_path / "out" / "overview.png") as overview:
        assert overview.size == (80, 80) and overview.convert("RGB").getpixel((79, 79)) == (220, 30, 30)


def test_legacy_outputs_respect_the_model_budget(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    big = tmp_path / "big.png"
    noise(1000, 1000).save(big)
    lens.main(["inspect", str(big), "-o", str(tmp_path / "ins")])
    capsys.readouterr()
    for tile in (tmp_path / "ins").glob("*.png"):
        with Image.open(tile) as im:
            assert wb.fits_budget(*im.size), (tile.name, im.size)
    four_k = tmp_path / "4k.png"
    Image.new("RGB", (3840, 2160), (20, 40, 60)).save(four_k)
    lens.main(["inspect", str(four_k), "-o", str(tmp_path / "ins4k")])
    assert "downscaled" in capsys.readouterr().out
    square = tmp_path / "square.png"
    Image.new("RGB", (3000, 3000), (60, 20, 40)).save(square)
    lens.main(["inspect", str(square), "-o", str(tmp_path / "sq")])
    assert "adjusted" in capsys.readouterr().out
    for folder in ("ins4k", "sq"):
        for tile in (tmp_path / folder).glob("*.png"):
            with Image.open(tile) as im:
                assert wb.fits_budget(*im.size), (folder, tile.name, im.size)
    huge = tmp_path / "huge.png"
    Image.new("RGB", (2000, 2000), (5, 5, 5)).save(huge)
    with pytest.raises(SystemExit) as stop:
        lens.main(["tiles", str(huge), "-o", str(tmp_path / "t"), "--rows", "1", "--cols", "1", "--zoom", "2"])
    assert "exceed the model image budget" in str(stop.value)
    lens.main(["tiles", str(big), "-o", str(tmp_path / "t2"), "--rows", "1", "--cols", "1", "--zoom", "2"])
    assert "adjusted to 1x1 at 1x" in capsys.readouterr().err
    lens.main(["crop", str(big), "0", "0", "400", "400", "-o", str(tmp_path / "c.png"), "--zoom", "3"])
    assert "lowered to 2x" in capsys.readouterr().err
    with Image.open(tmp_path / "c.png") as im:
        assert wb.fits_budget(*im.size)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(huge), "0", "0", "1500", "1500", "-o", str(tmp_path / "c2.png")])
    assert "smaller box" in str(stop.value)
    capsys.readouterr()
    lens.main(["grid", str(four_k), "-o", str(tmp_path / "g.png")])
    assert "drawn at scale" in capsys.readouterr().err
    with Image.open(tmp_path / "g.png") as im:
        assert wb.fits_budget(*im.size)


@pytest.mark.parametrize("tail", [b"ignored trailing text\n", b"P4\n1 1\n\x80"])
def test_plain_pbm_ignores_permitted_trailing_junk(tmp_path, tail):
    p = tmp_path / "plain.pbm"
    p.write_bytes(b"P1\n1 1\n0\n" + tail)
    img, info = load_source(p)
    assert img.size == (1, 1) and img.getpixel((0, 0)) == (255, 255, 255, 255) and info["pages"] == 1


@pytest.mark.parametrize("command,size", [("grid", (1, 1)), ("grid", (1000, 1)), ("grid", (1, 101)),
                                          ("grid", (101, 101)), ("inspect", (1000, 1)), ("inspect", (1, 1000)),
                                          ("inspect", (1, 1))])
def test_legacy_labels_fit_thin_sources(tmp_path, monkeypatch, command, size):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "source.png"
    Image.new("RGB", size, "red").save(p)
    seen = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, **kwargs):
        seen.append((draw.textbbox(xy, text, font=kwargs.get("font"), anchor=kwargs.get("anchor")), draw._image.size))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    out = tmp_path / ("grid.png" if command == "grid" else "inspect")
    lens.main([command, str(p), "-o", str(out)])
    assert seen
    for (l, t, r, b), (w, h) in seen:
        assert 0 <= l < r <= w and 0 <= t < b <= h, (command, size, (l, t, r, b), (w, h))


def test_default_legacy_tiles_handles_one_pixel_source(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "one.png"
    Image.new("RGB", (1, 1), "red").save(p)
    out = tmp_path / "tiles"
    lens.main(["tiles", str(p), "-o", str(out)])
    tiles = list(out.glob("tile_*.png"))
    assert tiles and (out / "index.txt").is_file()
    for path in tiles:
        with Image.open(path) as tile:
            assert tile.convert("RGB").getpixel((0, 28)) == (255, 0, 0)


def test_grid_keeps_edge_pixels_untinted(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "one.png"
    Image.new("RGB", (1, 1), (220, 30, 30)).save(p)
    lens.main(["grid", str(p), "-o", str(tmp_path / "g.png")])
    with Image.open(tmp_path / "g.png") as g:
        g = g.convert("RGB")
        assert (220, 30, 30) in [g.getpixel((x, y)) for x in range(g.width) for y in range(g.height)]


@pytest.mark.parametrize("raw,pixel", [
    (b"P2\n1 1\n255\n00000000000\n", (0, 0, 0, 255)),
    (b"P5\n00000000001 1\n255\n\xff", (255, 255, 255, 255)),
    (b"P3 1 1 00000000255 000000000255 0 0\n", (255, 0, 0, 255)),
    (b"P5\n" + b"0" * 4300 + b"1 1\n255\n\xff", (255, 255, 255, 255)),
    (b"P2\n1 1\n255\n" + b"0" * 4301 + b"\n", (0, 0, 0, 255))])
def test_pnm_accepts_leading_zero_decimal_tokens(tmp_path, raw, pixel):
    p = tmp_path / "leading-zero.pnm"
    p.write_bytes(raw)
    img, info = load_source(p)
    assert img.size == (1, 1) and img.getpixel((0, 0)) == pixel and info["pages"] == 1


def test_inspect_max_tiles_is_a_target_the_budget_overrides(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "big.png"
    Image.new("RGB", (2000, 2000), (10, 20, 30)).save(p)
    lens.main(["inspect", str(p), "-o", str(tmp_path / "out"), "--max-tiles", "1"])
    assert "adjusted" in capsys.readouterr().out
    tiles = list((tmp_path / "out").glob("tile_*.png"))
    assert len(tiles) > 1
    for t in tiles:
        with Image.open(t) as im:
            assert wb.fits_budget(*im.size)


def test_pnm_limits_apply_before_any_raster_work(tmp_path, monkeypatch, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    calls = []
    original = wb.pnm_canonical
    monkeypatch.setattr(wb, "pnm_canonical", lambda *a: calls.append(1) or original(*a))
    monkeypatch.setattr(wb, "MAX_PIXELS", 100)
    p = tmp_path / "big.pgm"
    p.write_bytes(b"P2\n11 10\n255\n" + b"255 " * 110)
    with pytest.raises(ValueError, match="11x10"):
        load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "11x10" in str(stop.value) and "\n" not in str(stop.value)
    assert calls == []
    monkeypatch.setattr(wb, "MAX_PAGES", 2)
    head = b"P5\n1 1\n255\n"
    q = tmp_path / "three.pgm"
    q.write_bytes((head + b"\x10") * 3)
    with pytest.raises(ValueError, match="more than 2 images"):
        load_source(q, page=0)
    assert calls == []


@pytest.mark.parametrize("raw", [b"P2\n1 1\n255\n-255\n", b"P3\n1 1\n255\n-255 0 0\n", b"P2\n2 1\n255\n12x34\n",
                                 b"P1\n2 1\n0 2\n"])
def test_plain_pnm_rejects_invalid_sample_syntax(tmp_path, raw):
    p = tmp_path / "invalid.pnm"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match="damaged|invalid|unreadable"):
        load_source(p)


def test_pnm_pixel_limit_precedes_normalization(tmp_path, monkeypatch):
    p = tmp_path / "oversize.pgm"
    p.write_bytes(b"P2\n2 1\n255\n42 42\n")
    monkeypatch.setattr(wb, "MAX_PIXELS", 1)
    monkeypatch.setattr(wb, "pnm_canonical", lambda *a, **k: pytest.fail("PNM normalization ran before the limit"))
    with pytest.raises(ValueError, match="limit"):
        load_source(p)


def test_plain_pnm_matches_its_binary_twin(tmp_path):
    src = noise(37, 23)
    for mode, ext in (("RGB", "ppm"), ("L", "pgm"), ("1", "pbm")):
        image = src.convert(mode)
        binary = tmp_path / f"b.{ext}"
        image.save(binary)
        plain = tmp_path / f"p.{ext}"
        values = list(image.convert("L" if mode == "1" else mode).get_flattened_data())
        if mode == "1":
            body = b" ".join(b"0" if v else b"1" for v in values)
            plain.write_bytes(b"P1\n37 23\n" + body + b"\n")
        elif mode == "L":
            plain.write_bytes(b"P2\n37 23\n255\n" + b" ".join(str(v).encode() for v in values) + b"\n")
        else:
            plain.write_bytes(b"P3\n37 23\n255\n" + b" ".join(str(c).encode() for v in values for c in v) + b"\n")
        assert load_source(plain)[0].tobytes() == load_source(binary)[0].tobytes(), mode
    sixteen = tmp_path / "p16.pgm"
    sixteen.write_bytes(b"P2\n2 1\n1000\n0 1000\n")
    img, info = load_source(sixteen, high_bit="reduce")
    assert [img.getpixel((x, 0))[0] for x in range(2)] == [0, 255] and info["bits_per_sample"] == 10
    over = tmp_path / "over.pgm"
    over.write_bytes(b"P2\n1 1\n100\n101\n")
    with pytest.raises(ValueError, match="above its maxval"):
        load_source(over)
    short = tmp_path / "short.pgm"
    short.write_bytes(b"P2\n2 2\n255\n1 2 3\n")
    with pytest.raises(ValueError, match="ends after 3 of its 4 samples"):
        load_source(short)


def test_plain_pnm_comments_everywhere(tmp_path):
    p = tmp_path / "comments.pgm"
    lines = [b"P2", b"# a", b"2 1 # b", b"255", b"#c", b"0 #d", b"#e", b"255 # f"]
    p.write_bytes(b"\n".join(lines) + b"\n")
    img = load_source(p)[0]
    assert [img.getpixel((x, 0))[0] for x in range(2)] == [0, 255]


@pytest.mark.parametrize("size", [(1, 7), (7, 1), (9, 2), (1, 1)])
def test_plain_pbm_tall_and_wide(tmp_path, size):
    w, h = size
    bits = [(x * 3 + y) % 2 for y in range(h) for x in range(w)]
    p = tmp_path / "pbm.pbm"
    p.write_bytes(f"P1\n{w} {h}\n".encode() + b"\n".join(str(b).encode() for b in bits) + b"\n")
    img = load_source(p)[0]
    assert [img.getpixel((i % w, i // w))[0] for i in range(w * h)] == [0 if b else 255 for b in bits]


def test_byte_limit_survives_stale_stat(tmp_path, monkeypatch):
    from types import SimpleNamespace
    p = tmp_path / "grew.pgm"
    p.write_bytes(b"P5\n1 1\n255\n\x80")  # 12 bytes
    real_stat = Path.stat
    stale = SimpleNamespace(st_mode=real_stat(p).st_mode, st_size=1)
    monkeypatch.setattr(Path, "stat", lambda self, *a, **k: stale if self.name == "grew.pgm" else real_stat(self, *a, **k))
    monkeypatch.setattr(wb, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="limit"):
        wb.load_source(p)


def test_huge_plain_sample_has_pnm_error(tmp_path):
    p = tmp_path / "huge-sample.pgm"
    p.write_bytes(b"P2\n1 1\n255\n" + b"9" * 4301 + b"\n")
    with pytest.raises(ValueError, match=r"PNM.*maxval.*re-export"):
        wb.load_source(p)


def test_pnm_small_maxval_matches_pillow_scaling(tmp_path):
    from PIL import Image as PILImage
    for maxval in (1, 15, 100, 254):
        values = bytes(range(0, maxval + 1)) + bytes([maxval])
        raw = f"P5\n{len(values)} 1\n{maxval}\n".encode() + values
        p = tmp_path / f"m{maxval}.pgm"
        p.write_bytes(raw)
        ours = load_source(p)[0]
        with PILImage.open(p) as im:
            theirs = im.convert("RGBA")
        assert ours.tobytes() == theirs.tobytes(), maxval
        plain = tmp_path / f"m{maxval}-plain.pgm"
        plain.write_bytes(f"P2\n{len(values)} 1\n{maxval}\n".encode() + b" ".join(str(v).encode() for v in values))
        assert load_source(plain)[0].tobytes() == theirs.tobytes(), maxval


def test_legacy_inspect_bounds_fragmented_magenta(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    row_a = b"\xff\x00\xff\x00\x00\x00" * 400
    row_b = b"\x00\x00\x00\xff\x00\xff" * 400
    p = tmp_path / "checker.png"
    Image.frombytes("RGB", (800, 800), (row_a + row_b) * 400).save(p)
    lens.main(["inspect", str(p), "-o", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "too fragmented" in out and "320000" in out
    solid = Image.new("RGB", (100, 60))
    solid.paste((255, 0, 255), (10, 10, 30, 25))
    q = tmp_path / "solid.png"
    solid.save(q)
    assert lens.magenta_boxes(Image.open(q)) == [(10, 10, 29, 24)]


def test_legacy_zoom_and_tile_counts_are_bounded(tmp_path, capsys):
    import time
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "s.png"
    noise(200, 100).save(p)
    started = time.perf_counter()
    lens.main(["crop", str(p), "0", "0", "10", "10", "-o", str(tmp_path / "c.png"), "--zoom", str(10 ** 12)])
    lens.main(["tiles", str(p), "-o", str(tmp_path / "t"), "--rows", "1", "--cols", "1", "--zoom", str(10 ** 12)])
    assert time.perf_counter() - started < 20
    for out in (tmp_path / "c.png", tmp_path / "t" / "tile_r0_c0.png"):
        with Image.open(out) as im:
            assert wb.fits_budget(*im.size)
    with pytest.raises(SystemExit) as stop:
        lens.main(["tiles", str(p), "-o", str(tmp_path / "many"), "--rows", "50", "--cols", "50"])
    assert "at most 256" in str(stop.value)


def test_binary_pnm_maxval_zero_is_a_clear_refusal(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "zero.pgm"
    p.write_bytes(b"P5\n1 1\n0\n\x00")
    with pytest.raises(ValueError, match="maxval 0 is invalid"):
        load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "maxval 0 is invalid" in str(stop.value) and not (tmp_path / "c.png").exists()


def test_view_metadata_cannot_change_attested_coverage(tmp_path):
    p = tmp_path / "source.png"
    Image.new("RGB", (10, 10), "red").save(p)
    bench = Workbench()
    opened = bench.open(p)
    sid = opened["session"]
    opened["source"]["width"] = 999
    opened["tiles"][0]["box"][:] = [0, 0, 1, 1]
    _, meta, *_ = bench.view(sid, box=[0, 0, 1, 1], zoom=1)
    meta["box"][:] = [0, 0, 10, 10]
    bench.note(sid, meta["id"], "One red source pixel.")
    report = bench.report(sid, include_views=True)
    assert report["views"][0]["box"] == [0, 0, 1, 1]
    assert report["coverage"]["detail_observed_fraction"] == 0.01
    again = bench.open(p)
    assert again["source"]["width"] == 10


@pytest.mark.parametrize("command", ["grid", "diff", "blobs", "ground"])
def test_legacy_map_outputs_fit_model_budget(tmp_path, capsys, command):
    lens = pytest.importorskip("vision_lens.lens")
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    base = Image.new("RGB", (3840, 2160), (10, 10, 10))
    base.save(a)
    changed = base.copy()
    changed.putpixel((3000, 1500), (250, 250, 250))
    changed.paste((200, 30, 30), (100, 100, 400, 400))
    changed.save(b)
    out = tmp_path / f"{command}.png"
    args = {"grid": ["grid", str(a), "-o", str(out)],
            "diff": ["diff", str(a), str(b), "-o", str(out)],
            "blobs": ["blobs", str(b), "-o", str(out), "--bg", "10,10,10", "--min-area", "100"],
            "ground": ["ground", str(b), "-o", str(out), "--x", "200,3000"]}[command]
    lens.main(args)
    captured = capsys.readouterr()
    assert "drawn at scale" in captured.err
    with Image.open(out) as im:
        assert wb.fits_budget(*im.size)
        if command == "diff":  # the 1 px change survives the downscale
            assert any(px == (255, 0, 0) for px in im.convert("RGB").crop((im.width * 3000 // 3840 - 3,
                       im.height * 1500 // 2160 - 3, im.width * 3000 // 3840 + 4, im.height * 1500 // 2160 + 4))
                       .get_flattened_data())


def test_inspect_tile_count_is_capped_before_planning(tmp_path, capsys, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "s.png"
    Image.new("RGB", (800, 800), (5, 5, 5)).save(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["inspect", str(p), "-o", str(tmp_path / "a"), "--tile", "1", "--max-tiles", str(10 ** 12)])
    assert "--max-tiles 1..256" in str(stop.value)
    outputs, resolved, realpath = 227, [], os.path.realpath         # 225 tiles, the overview and the index

    def counted(path, **kwargs):
        resolved.append(path)       # three times per output: planned, staged, its temporary file
        assert len(resolved) <= 4 * outputs, "each output is compared with every earlier one again, which takes minutes"
        return realpath(path, **kwargs)

    monkeypatch.setattr(os.path, "realpath", counted)
    lens.main(["inspect", str(p), "-o", str(tmp_path / "b"), "--tile", "1", "--max-tiles", "256"])
    assert len(list((tmp_path / "b").iterdir())) == outputs <= len(resolved)


@pytest.mark.parametrize("size", [(2_000_000, 1), (1, 2_000_000)])
def test_legacy_maps_fit_extreme_aspect_ratios(tmp_path, capsys, size):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "thin.png"
    Image.new("RGB", size, (0, 0, 0)).save(p)
    for command in (["diff", str(p), str(p), "-o", str(tmp_path / "d.png")],
                    ["grid", str(p), "-o", str(tmp_path / "g.png"), "--step", "100000"]):
        lens.main(command)
        with Image.open(command[command.index("-o") + 1]) as im:
            assert wb.fits_budget(*im.size), (command[0], size, im.size)


def test_legacy_mapping_matches_delivered_size(tmp_path, capsys):
    import re
    from fractions import Fraction
    lens = pytest.importorskip("vision_lens.lens")
    pattern = (r"source x = (\d+) \+ \(output x - (\d+)\) \* (\d+) / (\d+), "
               r"source y = (\d+) \+ \(output y - (\d+)\) \* (\d+) / (\d+)")
    for size in [(4000, 2), (2_100_000, 1)]:  # the second: 6-decimal scales were 936 source px off at the far edge
        source = tmp_path / f"thin{size[0]}.png"
        Image.new("RGB", size, "black").save(source)
        out = tmp_path / f"diff{size[0]}.png"
        lens.main(["diff", str(source), str(source), "-o", str(out)])
        x0, ox, w, cw, y0, oy, h, ch = map(int, re.search(pattern, capsys.readouterr().err).groups())
        with Image.open(out) as image:
            assert (cw, ch) == image.size and (x0, y0, ox, oy) == (0, 0, 0, 0)
            assert x0 + Fraction(image.width - ox) * w / cw == size[0]
            assert y0 + Fraction(image.height - oy) * h / ch == size[1]
    big = tmp_path / "big.png"
    Image.new("RGB", (4000, 300), "black").save(big)
    lens.main(["blobs", str(big), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--region", "100,50,3000,200"])
    x0, ox, w, cw, y0, oy, h, ch = map(int, re.search(pattern, capsys.readouterr().err).groups())
    assert (x0, y0, w, h, ox, oy) == (100, 50, 3000, 200, 0, 0)
    with Image.open(tmp_path / "b.png") as image:
        assert image.size == (cw, ch) and x0 + Fraction(cw) * w / cw == 3100


def test_blob_and_ground_labels_fit(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    seen = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, **kwargs):
        seen.append((draw.textbbox(xy, text, font=kwargs.get("font"), anchor=kwargs.get("anchor")), draw._image.size))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    corner = Image.new("RGB", (100, 100), "black")
    corner.paste("white", (98, 98, 100, 100))
    corner.save(tmp_path / "corner.png")
    lens.main(["blobs", str(tmp_path / "corner.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    strip = Image.new("RGB", (100, 8), "black")
    strip.paste("white", (0, 4, 100, 8))
    strip.save(tmp_path / "strip.png")
    lens.main(["ground", str(tmp_path / "strip.png"), "-o", str(tmp_path / "g.png"), "--x", "50"])
    assert len(seen) >= 2
    for (l, t, r, b), (w, h) in seen:
        assert 0 <= l < r <= w and 0 <= t < b <= h, ((l, t, r, b), (w, h))


def test_plain_pbm_zero_dimension_has_clear_error(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    source = tmp_path / "zero.pbm"
    source.write_bytes(b"P1\n0 1\n0\n")
    with pytest.raises(ValueError, match=r"PNM.*zero width or height.*re-export"):
        load_source(source)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(source), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "zero width or height" in str(stop.value) and "islice" not in str(stop.value)


@pytest.mark.parametrize("command", ["blobs", "ground"])
def test_blobs_and_ground_fit_extreme_aspect(tmp_path, command):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "wide.png"
    Image.new("RGB", (2_000_000, 1), (0, 0, 0)).save(p)
    out = tmp_path / f"{command}.png"
    args = ["blobs", str(p), "-o", str(out), "--bg", "0,0,0"] if command == "blobs" else \
        ["ground", str(p), "-o", str(out), "--x", "0,1999999"]
    lens.main(args)
    with Image.open(out) as im:
        assert wb.fits_budget(*im.size), im.size


@pytest.mark.parametrize("box", [(98, 98, 100, 100), (0, 0, 1, 1), (0, 0, 100, 1), (0, 0, 100, 100), (40, 40, 60, 70),
                                 (0, 50, 3, 53), (97, 0, 100, 100)])
def test_blob_marks_never_cover_the_object(tmp_path, monkeypatch, box):
    lens = pytest.importorskip("vision_lens.lens")
    seen = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, **kwargs):
        seen.append((draw.textbbox(xy, text, font=kwargs.get("font")), draw._image.size))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    source = Image.new("RGB", (100, 100), "black")
    source.paste((255, 255, 255), box)
    source.save(tmp_path / "s.png")
    lens.main(["blobs", str(tmp_path / "s.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    with Image.open(tmp_path / "b.png") as im:
        im = im.convert("RGB")
        assert im.width >= 100 and im.height >= 100 and wb.fits_budget(*im.size)
        assert all(im.getpixel((x, y)) == (255, 255, 255) for x in range(box[0], box[2]) for y in range(box[1], box[3]))
        if box == (40, 40, 60, 70):
            assert im.getpixel((39, 55)) == (255, 0, 255) and im.getpixel((60, 55)) == (255, 0, 255)
            assert im.getpixel((49, 71)) == (255, 255, 0)  # caret apex below bottom_xy (49, 69)
    assert len(seen) == 1
    for (l, t, r, b), (w, h) in seen:
        assert 0 <= l < r <= w and 0 <= t < b <= h
        assert not (l < box[2] and r > box[0] and t < box[3] and b > box[1]), ((l, t, r, b), box)


def _reference_ground_segments(col, tol, min_len=4):
    """The original quadratic merge, kept as the behavioural reference."""
    import numpy as np
    px = col.astype(float)
    jumps = np.linalg.norm(np.diff(px, axis=0), axis=1) >= tol
    starts = [0] + (np.flatnonzero(jumps) + 1).tolist()
    ends = starts[1:] + [len(px)]
    segs = [[s, e, px[s:e].sum(axis=0)] for s, e in zip(starts, ends)]
    while len(segs) > 1:
        short = [i for i, sg in enumerate(segs) if sg[1] - sg[0] < min_len]
        if not short:
            break
        i = min(short, key=lambda k: segs[k][1] - segs[k][0])
        mean = segs[i][2] / (segs[i][1] - segs[i][0])
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(segs)]
        j = min(near, key=lambda k: np.linalg.norm(segs[k][2] / (segs[k][1] - segs[k][0]) - mean))
        lo, hi = min(i, j), max(i, j)
        segs[lo] = [segs[lo][0], segs[hi][1], segs[lo][2] + segs[hi][2]]
        del segs[hi]
    return [(s, e - 1, tuple(int(round(v)) for v in total / (e - s))) for s, e, total in segs]


def test_ground_segments_match_reference_merge():
    import random

    import numpy as np
    lens = pytest.importorskip("vision_lens.lens")
    rng = random.Random(7)
    for case in range(400):
        n = rng.randint(1, 80)
        channels = rng.choice([3, 4])
        palette = [[rng.choice([0, 10, 128, 245, 255]) for _ in range(channels)] for _ in range(rng.randint(1, 5))]
        col = np.array([rng.choice(palette) for _ in range(n)], dtype=np.int16)
        tol = rng.choice([0, 1, 30, 60, 1000])
        min_len = rng.choice([1, 2, 4, 6])
        assert lens.ground_segments(col, tol, min_len) == _reference_ground_segments(col, tol, min_len), case


@pytest.mark.parametrize("band", [1, 4])
@pytest.mark.parametrize("tol", ["30", "0"])
def test_ground_alternating_tall_column_is_fast(tmp_path, capsys, tol, band):
    import time

    import numpy as np
    lens = pytest.importorskip("vision_lens.lens")
    rows = np.zeros((200_000, 1, 3), dtype=np.uint8)
    rows[(np.arange(200_000) // band) % 2 == 1] = 255  # 200,000 one-row runs, or 50,000 four-row bands
    Image.fromarray(rows).save(tmp_path / "alt.png")
    started = time.perf_counter()
    lens.main(["ground", str(tmp_path / "alt.png"), "-o", str(tmp_path / "g.png"), "--x", "0", "--tol", tol])
    assert time.perf_counter() - started < 30
    captured = capsys.readouterr()
    runs = captured.out.splitlines()[0].split(" | ")
    if band == 4:  # bands at least 4 rows long never merge: every boundary is listed, crowded labels are left out
        assert len(runs) == 50_000 and runs[1].startswith("4-7 ") and "boundary labels left out" in captured.err
    else:  # one-row runs merge, shortest and topmost first, into the closer neighbour (the original algorithm)
        assert runs == ["x=0: 0-199999 rgb(128, 128, 128)"]
    with Image.open(tmp_path / "g.png") as im:
        assert wb.fits_budget(*im.size)


def test_ground_run_cap_refuses_before_merging(tmp_path):
    import time

    import numpy as np
    lens = pytest.importorskip("vision_lens.lens")
    rows = np.zeros((lens.MAX_GROUND_RUNS + 1, 1, 3), dtype=np.uint8)
    rows[1::2] = 255
    Image.fromarray(rows).save(tmp_path / "alt.png")
    started = time.perf_counter()
    with pytest.raises(SystemExit) as stop:
        lens.main(["ground", str(tmp_path / "alt.png"), "-o", str(tmp_path / "g.png"), "--x", "0"])
    assert time.perf_counter() - started < 20
    assert "250001 colour runs" in str(stop.value) and "raise --tol" in str(stop.value)
    assert not (tmp_path / "g.png").exists()


def test_ground_limits_columns_and_total_runs(tmp_path):
    import numpy as np
    lens = pytest.importorskip("vision_lens.lens")
    rows = np.zeros((150_000, 2, 3), dtype=np.uint8)
    rows[1::2] = 255
    Image.fromarray(rows).save(tmp_path / "two.png")
    with pytest.raises(SystemExit) as stop:  # 150,000 runs each: allowed alone, refused together
        lens.main(["ground", str(tmp_path / "two.png"), "-o", str(tmp_path / "g.png"), "--x", "0,1"])
    assert "300000 colour runs" in str(stop.value) and "fewer columns" in str(stop.value)
    with pytest.raises(SystemExit) as stop:
        lens.main(["ground", str(tmp_path / "two.png"), "-o", str(tmp_path / "g.png"), "--x", ",".join(["0"] * 65)])
    assert "at most 64" in str(stop.value)
    assert not (tmp_path / "g.png").exists()


def test_ground_last_column_is_visible(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (10_000, 1), "black").save(tmp_path / "s.png")
    lens.main(["ground", str(tmp_path / "s.png"), "-o", str(tmp_path / "g.png"), "--x", "9999"])
    with Image.open(tmp_path / "g.png") as image:
        assert image.width == 1568 and image.convert("RGB").getpixel((1567, 0)) != (0, 0, 0)


def test_blob_marks_on_the_last_column_of_a_scaled_picture(tmp_path, capsys):
    import re
    lens = pytest.importorskip("vision_lens.lens")
    source = Image.new("RGB", (10_000, 40), "black")
    source.paste((255, 255, 255), (9999, 10, 10_000, 30))
    source.save(tmp_path / "s.png")
    lens.main(["blobs", str(tmp_path / "s.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    pw, ph = map(int, re.search(r"\* 10000 / (\d+), source y = 0 \+ \(output y - 0\) \* 40 / (\d+)",
                                capsys.readouterr().err).groups())
    top, bottom = lens.span(10, 29, ph, 40)
    assert lens.span(9999, 9999, pw, 10_000) == (pw - 1, pw - 1) and lens.cell(9999, pw, 10_000) == pw - 1
    with Image.open(tmp_path / "b.png") as image:
        image = image.convert("RGB")
        assert image.getpixel((pw, (top + bottom) // 2)) == (255, 0, 255)  # outline just right of the picture
        assert image.getpixel((pw - 1, bottom + 2)) == (255, 255, 0)  # caret apex under the last delivered column


def test_grid_ticks_are_bounded_before_planning(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (2_000_000, 1), "black").save(tmp_path / "wide.png")
    calls = []
    original = ImageDraw.ImageDraw.textlength

    def counted(draw, *args, **kwargs):
        calls.append(1)
        assert len(calls) < 10_000, "grid measured every source tick"
        return original(draw, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "textlength", counted)
    with pytest.raises(SystemExit) as stop:
        lens.main(["grid", str(tmp_path / "wide.png"), "-o", str(tmp_path / "g.png"), "--step", "1"])
    assert "use --step 1276 or more" in str(stop.value) and not calls
    lens.main(["grid", str(tmp_path / "wide.png"), "-o", str(tmp_path / "g.png"), "--step", "1276"])
    with Image.open(tmp_path / "g.png") as image:
        assert wb.fits_budget(*image.size)


def test_grid_last_line_inside_the_picture(tmp_path, capsys):
    import re
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (10_000, 2), "black").save(tmp_path / "s.png")
    lens.main(["grid", str(tmp_path / "s.png"), "-o", str(tmp_path / "g.png"), "--step", "9999"])
    left, cw, top = map(int, re.search(r"\(output x - (\d+)\) \* 10000 / (\d+), source y = 0 \+ \(output y - (\d+)\)",
                                       capsys.readouterr().err).groups())
    assert 9999 * cw // 10_000 == cw - 1
    with Image.open(tmp_path / "g.png") as image:
        assert image.convert("RGB").getpixel((left + cw - 1, top)) != (0, 0, 0)


@pytest.mark.parametrize("suffix", [".ico", ".jpg", ".bmp", ".PNG.txt"])
def test_legacy_outputs_are_png_only(tmp_path, suffix):
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (100, 100), "black").save(tmp_path / "s.png")
    out = tmp_path / f"d{suffix}"
    out.write_bytes(b"keep")
    with pytest.raises(SystemExit) as stop:
        lens.main(["diff", str(tmp_path / "s.png"), str(tmp_path / "s.png"), "-o", str(out)])
    assert "must be a .png file" in str(stop.value)
    assert out.read_bytes() == b"keep"
    lens.main(["diff", str(tmp_path / "s.png"), str(tmp_path / "s.png"), "-o", str(tmp_path / "d.PNG")])
    with Image.open(tmp_path / "d.PNG") as image:
        assert image.format == "PNG" and image.size == (100, 100)


def test_pack_view_file_name_matches_its_format(tmp_path):
    from vision_lens.pack import render_view
    Image.new("RGB", (20, 20), (9, 9, 9)).save(tmp_path / "s.png")
    result = render_view(tmp_path / "s.png", tmp_path / "v.jpg", box=[0, 0, 10, 10])
    assert result["file"].endswith("v.png") and Path(result["file"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not (tmp_path / "v.jpg").exists()


def test_canvas_extension_note_names_only_extended_sides():
    lens = pytest.importorskip("vision_lens.lens")
    assert lens.extension(40, 600, 41, 600) == "dark grey right of x=39"
    assert lens.extension(100, 8, 100, 17) == "dark grey below y=7"
    assert lens.extension(100, 100, 102, 106) == "dark grey right of x=99 and below y=99"


@pytest.mark.parametrize("size", [(200_000, 1), (4000, 20), (4000, 2)])
def test_inspect_overview_mapping_is_exact(tmp_path, capsys, size):
    import re
    from fractions import Fraction
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", size, "white").save(tmp_path / "s.png")
    lens.main(["inspect", str(tmp_path / "s.png"), "-o", str(tmp_path / "i")])
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("overview "))
    w, ow, h, oh = map(int, re.search(r"source x = output x \* (\d+) / (\d+), source y = output y \* (\d+) / (\d+)",
                                      line).groups())
    assert (w, h) == size and "label band below" in line
    assert Fraction(ow) * w / ow == size[0] and Fraction(oh) * h / oh == size[1]
    with Image.open(tmp_path / "i" / "overview.png") as image:
        image = image.convert("RGB")
        assert wb.fits_budget(*image.size) and image.width >= ow and image.height > oh
        assert image.getpixel((0, oh - 1)) == (255, 255, 255)  # last picture row
        assert image.getpixel((0, oh)) == (40, 40, 40)  # first label-band row


def test_index_txt_name_is_only_for_the_tile_index(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (20, 20), "black").save(tmp_path / "s.png")
    with pytest.raises(SystemExit) as stop:
        lens.main(["diff", str(tmp_path / "s.png"), str(tmp_path / "s.png"), "-o", str(tmp_path / "new" / "index.txt")])
    assert "must be a .png file" in str(stop.value) and not (tmp_path / "new").exists()
    lens.main(["inspect", str(tmp_path / "s.png"), "-o", str(tmp_path / "i")])
    assert (tmp_path / "i" / "index.txt").is_file()


def test_ground_labels_drawn_last_and_clear_of_marks(tmp_path, monkeypatch):
    import numpy as np
    lens = pytest.importorskip("vision_lens.lens")
    rows = np.zeros((600, 200, 3), dtype=np.uint8)
    rows[(np.arange(600) // 4) % 2 == 1] = 200
    Image.fromarray(rows).save(tmp_path / "bands.png")
    calls, boxes = [], []
    line, text = ImageDraw.ImageDraw.line, ImageDraw.ImageDraw.text

    def record_line(draw, *args, **kwargs):
        calls.append("line")
        return line(draw, *args, **kwargs)

    def record_text(draw, xy, words, **kwargs):
        calls.append("text")
        boxes.append(draw.textbbox(xy, words, font=kwargs.get("font")))
        return text(draw, xy, words, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "line", record_line)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    lens.main(["ground", str(tmp_path / "bands.png"), "-o", str(tmp_path / "g.png"), "--x", "20,40,150"])
    assert boxes and "line" not in calls[calls.index("text"):]  # no tick or marker drawn after the first label
    for l, t, r, b in boxes:
        assert not any(l - 2 <= px + 6 and r + 2 >= px - 6 for px in (20, 40, 150)), (l, r)
    for i, (l, t, r, b) in enumerate(boxes):  # chips (text box + 2) keep a 1 px gap
        for l2, t2, r2, b2 in boxes[i + 1:]:
            assert r + 2 < l2 - 3 or r2 + 2 < l - 3 or b + 2 < t2 - 3 or b2 + 2 < t - 3


def _blob_scene(tmp_path, size, boxes):
    source = Image.new("RGB", size, "black")
    for box in boxes:
        source.paste((255, 255, 255), box)
    source.save(tmp_path / "s.png")
    return source


def _run_blobs_capturing_labels(tmp_path, monkeypatch, lens):
    seen = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, **kwargs):
        seen.append(draw.textbbox(xy, text, font=kwargs.get("font")))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    lens.main(["blobs", str(tmp_path / "s.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", original)
    with Image.open(tmp_path / "b.png") as result:
        return result.convert("RGB"), seen


@pytest.mark.parametrize("scene", ["stacked", "ring", "crowded"])
def test_blob_marks_never_cover_any_object(tmp_path, monkeypatch, scene):
    import random

    import numpy as np
    lens = pytest.importorskip("vision_lens.lens")
    if scene == "stacked":  # the reviewer's fixture: the lower label and the upper caret used to cover the neighbour
        size, boxes = (100, 100), [(40, 40, 60, 50), (40, 55, 60, 65)]
    elif scene == "ring":
        size, boxes = (100, 100), [(20, 20, 80, 23), (20, 77, 80, 80), (20, 20, 23, 80), (77, 20, 80, 80), (48, 48, 52, 52)]
    else:
        rng = random.Random(3)
        size, boxes = (300, 200), []
        for _ in range(40):
            x, y = rng.randrange(0, 290), rng.randrange(0, 190)
            boxes.append((x, y, x + rng.randint(1, 10), y + rng.randint(1, 10)))
    source = _blob_scene(tmp_path, size, boxes)
    result, labels = _run_blobs_capturing_labels(tmp_path, monkeypatch, lens)
    fg = np.asarray(source)[..., 0] > 0
    picture = np.asarray(result)[:size[1], :size[0]]
    assert (picture[fg] == 255).all()  # every foreground pixel of every object is untouched
    chips = [(l - 2, t - 2, r + 2, b + 2) for l, t, r, b in labels]
    for i, (l, t, r, b) in enumerate(chips):  # each chip keeps a 1 px gap from foreground and from other chips
        assert not fg[max(t - 1, 0):min(b + 2, size[1]), max(l - 1, 0):min(r + 2, size[0])].any()
        for other in chips[i + 1:]:
            assert other[0] > r + 1 or other[2] < l - 1 or other[1] > b + 1 or other[3] < t - 1, ((l, t, r, b), other)


def test_blob_caret_footprint_is_reserved(tmp_path, monkeypatch):
    lens = pytest.importorskip("vision_lens.lens")
    _blob_scene(tmp_path, (100, 100), [(40, 40, 100, 41), (99, 40, 100, 50)])  # an L whose bottom-centre column is 99
    result, _ = _run_blobs_capturing_labels(tmp_path, monkeypatch, lens)
    assert result.width >= 102 and result.getpixel((101, 55)) == (255, 255, 0)


def test_pool_any_matches_brute_force():
    import random

    import numpy as np
    lens = pytest.importorskip("vision_lens.lens")
    rng = random.Random(11)
    for _ in range(200):
        h, w = rng.randint(1, 40), rng.randint(1, 40)
        oh, ow = rng.randint(1, h), rng.randint(1, w)
        mask = np.array([[rng.random() < 0.05 for _ in range(w)] for _ in range(h)])
        expected = np.zeros((oh, ow), dtype=bool)
        for y, x in zip(*np.nonzero(mask)):  # delivered pixels whose span [p*n/m, (p+1)*n/m) overlaps [x, x+1)
            for q in range(oh):
                if q * h < (y + 1) * oh and (q + 1) * h > y * oh:
                    for p in range(ow):
                        if p * w < (x + 1) * ow and (p + 1) * w > x * ow:
                            expected[q, p] = True
        assert (lens.pool_any(mask, ow, oh) == expected).all(), (w, h, ow, oh)


def test_image_output_named_index_txt_is_refused(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (20, 20), "black").save(tmp_path / "s.png")
    target = tmp_path / "index.txt"
    target.write_bytes(b"keep")
    with pytest.raises(SystemExit) as stop:
        lens.main(["diff", str(tmp_path / "s.png"), str(tmp_path / "s.png"), "-o", str(target)])
    assert "must be a .png file" in str(stop.value) and target.read_bytes() == b"keep"


def test_tiff_page_limit_stops_the_directory_walk(tmp_path, monkeypatch):
    from PIL import TiffImagePlugin
    p = tmp_path / "pages.tif"
    frames = [Image.new("L", (1, 1), n) for n in range(4)]
    frames[0].save(p, save_all=True, append_images=frames[1:])
    monkeypatch.setattr(wb, "MAX_PAGES", 2)
    visited = []
    original = TiffImagePlugin.TiffImageFile._seek

    def track(self, frame):
        visited.append(frame)
        return original(self, frame)
    monkeypatch.setattr(TiffImagePlugin.TiffImageFile, "_seek", track)
    with pytest.raises(ValueError, match="more than 2 frames; at most 2"):
        load_source(p, page=0)
    assert max(visited) <= 2
    monkeypatch.setattr(wb, "MAX_PAGES", 4)
    img, info = load_source(p, page=3)
    assert info["pages"] == 4 and img.getpixel((0, 0))[0] == 3


def test_inspect_overview_labels_never_overlap(tmp_path, monkeypatch, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (100_000, 1), "white").save(tmp_path / "strip.png")
    boxes = []
    original = lens.label

    def record(draw, xy, text, fnt, **kwargs):
        if text.startswith("r") and "_c" in text:
            l, t, r, b = draw.textbbox(xy, text, font=fnt)
            boxes.append((l - 2, t - 2, r + 2, b + 2))
        return original(draw, xy, text, fnt, **kwargs)
    monkeypatch.setattr(lens, "label", record)
    lens.main(["inspect", str(tmp_path / "strip.png"), "-o", str(tmp_path / "i")])
    out = capsys.readouterr().out
    tiles = sum(1 for line in out.splitlines() if line.startswith("tile "))
    assert boxes and tiles > len(boxes) and "cell labels left out" in out
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[2] + 1 < b[0] or b[2] + 1 < a[0] or a[3] + 1 < b[1] or b[3] + 1 < a[1], (a, b)


def test_compare_region_numbers_never_overlap(monkeypatch):
    a = Image.new("RGBA", (64, 64), "black")
    b = a.copy()
    mask = Image.new("L", a.size, 0)
    for point in ((10, 10), (10, 12)):
        b.putpixel(point, (255, 255, 255, 255))
        mask.putpixel(point, 255)
    regions, total, _ = wb.changed_regions(mask, (0, 0))
    assert total == 2
    tags = []
    original = ImageDraw.ImageDraw.text

    def record(draw, xy, text, **kwargs):
        if text.isdigit():
            l, t, r, bottom = draw.textbbox(xy, text, font=kwargs.get("font"))
            tags.append((l - 2, t - 2, r + 2, bottom + 2))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    image, scale, layout, boxes, untagged = wb.compare_canvas(a, b, mask, regions, [0, 0, 64, 64])
    assert len(tags) + len(untagged) == 2
    for i, p in enumerate(tags):
        for q in tags[i + 1:]:
            assert p[2] + 1 < q[0] or q[2] + 1 < p[0] or p[3] + 1 < q[1] or q[3] + 1 < p[1], (p, q)


def test_blob_labels_keep_clear_of_other_objects_marks(tmp_path, monkeypatch):
    import random
    lens = pytest.importorskip("vision_lens.lens")
    rng = random.Random(3)
    boxes = []
    for _ in range(40):
        x, y = rng.randrange(0, 290), rng.randrange(0, 190)
        boxes.append((x, y, x + rng.randint(1, 10), y + rng.randint(1, 10)))
    _blob_scene(tmp_path, (300, 200), boxes)
    frames, carets, chips = [], [], []
    rectangle, polygon, text = ImageDraw.ImageDraw.rectangle, ImageDraw.ImageDraw.polygon, ImageDraw.ImageDraw.text

    def record_rectangle(draw, xy, *args, **kwargs):
        if kwargs.get("outline") is not None and kwargs.get("fill") is None:
            frames.append(tuple(xy))
        return rectangle(draw, xy, *args, **kwargs)

    def record_polygon(draw, xy, *args, **kwargs):
        xs, ys = [p[0] for p in xy], [p[1] for p in xy]
        carets.append((min(xs), min(ys), max(xs), max(ys)))
        return polygon(draw, xy, *args, **kwargs)

    def record_text(draw, xy, words, **kwargs):
        l, t, r, b = draw.textbbox(xy, words, font=kwargs.get("font"))
        chips.append((l - 2, t - 2, r + 2, b + 2))
        return text(draw, xy, words, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", record_rectangle)
    monkeypatch.setattr(ImageDraw.ImageDraw, "polygon", record_polygon)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    lens.main(["blobs", str(tmp_path / "s.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    assert chips and frames and carets
    for chip in chips:
        for caret in carets:
            assert not lens.near(chip, caret), (chip, caret)
        for fx0, fy0, fx1, fy1 in frames:  # a chip may sit inside a large outline, never on or against its lines
            inside = chip[0] > fx0 + 1 and chip[2] < fx1 - 1 and chip[1] > fy0 + 1 and chip[3] < fy1 - 1
            assert inside or not lens.near(chip, (fx0, fy0, fx1, fy1)), (chip, (fx0, fy0, fx1, fy1))


def _tiff_with_dangling_next(tmp_path):
    import struct
    p = tmp_path / "bad-next.tif"
    Image.new("L", (1, 1)).save(p)
    raw = bytearray(p.read_bytes())
    assert raw[:2] == b"II"
    ifd = struct.unpack_from("<I", raw, 4)[0]
    entries = struct.unpack_from("<H", raw, ifd)[0]
    struct.pack_into("<I", raw, ifd + 2 + 12 * entries, len(raw) + 32)
    p.write_bytes(raw)
    return p


def test_damaged_tiff_directory_is_a_clear_refusal(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    p = _tiff_with_dangling_next(tmp_path)
    with pytest.raises(ValueError, match=r"TIFF directory 1 is damaged.*re-export"):
        wb.load_source(p, page=0)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "TIFF directory 1 is damaged" in str(stop.value)
    assert "Traceback" not in capsys.readouterr().err


def test_highlight_numbers_never_overlap(monkeypatch):
    image = Image.new("RGBA", (100, 100), "black")
    tags = []
    original = ImageDraw.ImageDraw.text

    def record(draw, xy, text, **kwargs):
        if text.isdigit() and kwargs.get("fill") == "black":
            l, t, r, b = draw.textbbox(xy, text, font=kwargs.get("font"))
            tags.append((l - 2, t - 2, r + 2, b + 2))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    marks = [[10, 10, 11, 11], [10, 12, 11, 13], [40, 40, 60, 60], [45, 45, 50, 50]]
    result, geometry = wb.render(image, [0, 0, 100, 100], zoom=1, ruler=False, marks=marks)
    assert len(tags) + len(geometry["highlights_untagged"]) == len(marks)
    for i, p in enumerate(tags):
        for q in tags[i + 1:]:
            assert p[2] + 1 < q[0] or q[2] + 1 < p[0] or p[3] + 1 < q[1] or q[3] + 1 < p[1], (p, q)


def test_pack_index_keeps_caller_text_inert(tmp_path, source):
    from html.parser import HTMLParser

    from vision_lens.pack import prepare
    markdown_it = pytest.importorskip("markdown_it")
    hostile = "<img src=x onerror=alert(1)> <!-- hidden --> [click](javascript:alert(1)) **bold**"
    prepare(source, tmp_path / "pack", goal=hostile)
    md = (tmp_path / "pack" / "index.md").read_text(encoding="utf-8")
    html = markdown_it.MarkdownIt("commonmark", {"html": True, "linkify": True}).enable(["table", "linkify"]).render(md)

    class Collect(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tags, self.text, self.attrs = [], [], []

        def handle_starttag(self, tag, attrs):
            self.tags.append(tag)
            self.attrs += attrs

        def handle_data(self, data):
            self.text.append(data)

        def handle_comment(self, data):
            self.tags.append("!--")
    c = Collect()
    c.feed(html)
    c.close()
    assert set(c.tags) <= {"h1", "p", "ul", "li", "code"}, set(c.tags)
    assert not c.attrs
    assert hostile in "".join(c.text)


def test_legacy_crop_never_exceeds_the_budget_after_labels(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    src = tmp_path / "wide.png"
    Image.new("RGB", (1_001_508, 1), "black").save(src)
    out = tmp_path / "crop.png"
    with pytest.raises(SystemExit) as stop:  # 1508 px plus rulers and labels cannot fit: refused, nothing written
        lens.main(["crop", str(src), "1000000", "0", "1508", "1", "--zoom", "1", "-o", str(out)])
    assert "exceeds the model image budget" in str(stop.value) and not out.exists()
    lens.main(["crop", str(src), "1000000", "0", "1400", "1", "--zoom", "1", "-o", str(out)])
    with Image.open(out) as im:
        assert wb.fits_budget(*im.size)
    lens.main(["crop", str(src), "1000000", "0", "700", "1", "--zoom", "8", "-o", str(tmp_path / "z.png")])
    with Image.open(tmp_path / "z.png") as im:
        assert wb.fits_budget(*im.size)


@pytest.mark.parametrize("kind", ["array", "dx10-cube", "cubemap", "volume", "3d"])
def test_dds_with_several_surfaces_is_refused(tmp_path, kind):
    lens = pytest.importorskip("vision_lens.lens")
    raw = bytearray(dds_rgba(1, (255, 0, 0, 255)))
    if kind == "array":
        struct.pack_into("<I", raw, 108, 0x1008)  # TEXTURE | COMPLEX
        struct.pack_into("<I", raw, 140, 2)  # DX10 arraySize
        raw.extend(bytes((0, 0, 255, 255)))
    elif kind == "dx10-cube":
        struct.pack_into("<I", raw, 136, 0x4)  # DX10 miscFlag TEXTURECUBE
    elif kind == "cubemap":
        struct.pack_into("<I", raw, 112, 0x200 | 0xFC00)  # caps2 CUBEMAP with all faces
    elif kind == "volume":
        struct.pack_into("<I", raw, 8, 0x100F | 0x800000)  # flags DEPTH
        struct.pack_into("<I", raw, 24, 4)  # depth
        struct.pack_into("<I", raw, 112, 0x200000)  # caps2 VOLUME
    else:
        struct.pack_into("<I", raw, 132, 4)  # DX10 TEXTURE3D
    p = tmp_path / f"{kind}.dds"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match=r"one 2D surface.*export the surface you need to PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "one 2D surface" in str(stop.value)
    single = tmp_path / "single.dds"
    single.write_bytes(dds_rgba(1, (255, 0, 0, 255)))
    assert wb.load_source(single)[0].getpixel((0, 0)) == (255, 0, 0, 255)


@pytest.mark.parametrize("mark,pixels", [
    ([99, 99, 100, 100], [(9, 9)]), ([0, 0, 1, 1], [(0, 0)]), ([99, 0, 100, 1], [(9, 0)]), ([0, 99, 1, 100], [(0, 9)]),
    ([50, 0, 51, 100], [(5, 0), (5, 9)]), ([0, 37, 100, 38], [(0, 3), (9, 3)])])
def test_downscaled_highlights_always_mark_a_pixel(mark, pixels):
    out, geometry = wb.render(Image.new("RGBA", (100, 100), "black"), [0, 0, 100, 100], zoom=0.1, ruler=False,
                              marks=[mark])
    assert out.size == (10, 10) and geometry["highlights_outside_view"] == []
    for xy in pixels:
        assert out.convert("RGB").getpixel(xy) == (255, 204, 0), (mark, xy)


def test_tiny_compare_keeps_every_heading_whole():
    a = Image.new("RGBA", (1, 1), "black")
    image, _, layout, panels, _ = wb.compare_canvas(a, a, Image.new("L", a.size, 0), [], [0, 0, 1, 1])
    assert wb.fits_budget(*image.size)
    d = ImageDraw.Draw(image)
    keys = ("a", "b", "changes")
    for i, (key, heading) in enumerate(zip(keys, wb.COMPARE_HEADINGS)):
        right = d.textbbox((panels[key][0] + 3, 3), heading, font=wb.font(11))[2]
        limit = panels[keys[i + 1]][0] if layout == "row" and i < 2 else image.width
        assert right <= limit, (heading, right, limit)


@pytest.mark.parametrize("mode", ["I;16B", "I;16"])
def test_tiff_white_is_zero_16bit_both_byte_orders(tmp_path, mode):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / f"wiz-{mode.replace(';', '')}.tif"
    raw = b"\x00\x00\xff\xff" if mode == "I;16B" else b"\x00\x00\xff\xff"
    Image.frombytes(mode, (2, 1), raw).save(p, compression="raw", tiffinfo={262: 0})
    image, info = wb.load_source(p, high_bit="reduce")
    assert [image.getpixel((x, 0))[0] for x in range(2)] == [255, 0]
    assert info["bits_per_sample"] == 16 and "WhiteIsZero" in info["display_conversion"]["formula"]
    lens.main(["crop", str(p), "0", "0", "2", "1", "--high-bit", "reduce", "-o", str(tmp_path / "c.png")])


def gray24_tiff(kind):
    """A 2x1 24-bit grayscale strip (a valid TIFF layout Pillow has no mode for) as classic TIFF in either byte
    order, or as BigTIFF."""
    import struct
    if kind == "big":
        tags = [(256, 3, 1, 2), (257, 3, 1, 1), (258, 3, 1, 24), (259, 3, 1, 1), (262, 3, 1, 1),
                (273, 4, 1, 16 + 8 + 8 * 20 + 8), (277, 3, 1, 1), (279, 4, 1, 6)]
        return (b"II" + struct.pack("<HHHQ", 43, 8, 0, 16) + struct.pack("<Q", len(tags)) +
                b"".join(struct.pack("<HHQQ", *t) for t in tags) + struct.pack("<Q", 0) + bytes(range(6)))
    order, mark = ("<", b"II") if kind == "little" else (">", b"MM")
    tags = [(256, 3, 1, 2 << (16 if kind == "big-endian" else 0)), (257, 3, 1, 1 << (16 if kind == "big-endian" else 0)),
            (258, 3, 1, 24 << (16 if kind == "big-endian" else 0)), (259, 3, 1, 1 << (16 if kind == "big-endian" else 0)),
            (262, 3, 1, 1 << (16 if kind == "big-endian" else 0)), (273, 4, 1, 8 + 2 + 12 * 8 + 4),
            (277, 3, 1, 1 << (16 if kind == "big-endian" else 0)), (279, 4, 1, 6)]
    return (mark + struct.pack(order + "HI", 42, 8) + struct.pack(order + "H", len(tags)) +
            b"".join(struct.pack(order + "HHII", *t) for t in tags) + struct.pack(order + "I", 0) + bytes(range(6)))


@pytest.mark.parametrize("kind", ["little", "big-endian", "big"])
def test_unsupported_tiff_layout_is_named_with_a_remedy(tmp_path, kind):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / f"gray24-{kind}.tif"
    p.write_bytes(gray24_tiff(kind))
    with pytest.raises(ValueError, match=r"unsupported or damaged TIFF variant \(.+\); convert it to PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "TIFF variant" in str(stop.value)


def planar_tiff(bits, order="<", planes_count=3, deflate=False):
    """A 2x1 separate-plane (PlanarConfiguration 2) RGB or RGBA TIFF: pixel 0 is red, pixel 1 is green with half
    blue; with 4 planes the second pixel's alpha is half."""
    import struct
    import zlib
    mark = b"II" if order == "<" else b"MM"
    if bits == 16:
        values = [(65535, 0), (0, 65535), (0, 32768), (65535, 32768)]
        planes = [struct.pack(order + "2H", *v) for v in values[:planes_count]]
    else:
        planes = [bytes(v) for v in [(255, 0), (0, 255), (0, 128), (255, 128)][:planes_count]]
    if deflate:
        planes = [zlib.compress(plane) for plane in planes]
    short = (lambda v: v << 16) if order == ">" else (lambda v: v)
    count = 10 + (planes_count == 4)
    bps_at = 8 + 2 + 12 * count + 4
    offsets_at, counts_at = bps_at + 2 * planes_count, bps_at + 6 * planes_count
    data_at = bps_at + 10 * planes_count
    starts = [data_at + sum(len(q) for q in planes[:i]) for i in range(planes_count)]
    tags = [(256, 4, 1, 2), (257, 4, 1, 1), (258, 3, planes_count, bps_at), (259, 3, 1, short(8 if deflate else 1)),
            (262, 3, 1, short(2)), (273, 4, planes_count, offsets_at), (277, 3, 1, short(planes_count)),
            (278, 4, 1, 1), (279, 4, planes_count, counts_at), (284, 3, 1, short(2))]
    if planes_count == 4:
        tags.append((338, 3, 1, short(2)))  # unassociated alpha
    return (mark + struct.pack(order + "HIH", 42, 8, len(tags)) +
            b"".join(struct.pack(order + "HHII", *t) for t in tags) + struct.pack(order + "I", 0) +
            struct.pack(order + f"{planes_count}H", *[bits] * planes_count) +
            struct.pack(order + f"{planes_count}I", *starts) +
            struct.pack(order + f"{planes_count}I", *[len(q) for q in planes]) + b"".join(planes))


@pytest.mark.parametrize("deflate", [False, True])
@pytest.mark.parametrize("planes_count", [3, 4])
@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("bits", [8, 16])
def test_planar_tiff_preserves_samples(tmp_path, bits, order, planes_count, deflate):
    p = tmp_path / "planar.tif"
    p.write_bytes(planar_tiff(bits, order, planes_count, deflate))
    image, info = wb.load_source(p, high_bit="reduce")
    second_alpha = 128 if planes_count == 4 else 255
    assert [image.getpixel((x, 0)) for x in range(2)] == [(255, 0, 0, 255), (0, 255, 128, second_alpha)]
    assert info["bits_per_sample"] == bits


def test_planar_tiff_through_the_cli(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "planar16.tif"
    p.write_bytes(planar_tiff(16, ">"))
    out = tmp_path / "c.png"
    lens.main(["crop", str(p), "0", "0", "2", "1", "--high-bit", "reduce", "-o", str(out)])
    with Image.open(tmp_path / "c.png") as image:
        assert image.size[0] >= 2


def planar_cmyk16_tiff(order="<"):
    """The round-45 critic's 2x1 separate-plane CMYK16 TIFF (red, then white) in either byte order."""
    import struct
    short = (lambda v: v << 16) if order == ">" else (lambda v: v)
    tags = [(256, 4, 1, 2), (257, 4, 1, 1), (258, 3, 4, 134), (259, 3, 1, short(1)), (262, 3, 1, short(5)),
            (273, 4, 4, 142), (277, 3, 1, short(4)), (278, 4, 1, 1), (279, 4, 4, 158), (284, 3, 1, short(2))]
    return ((b"II" if order == "<" else b"MM") + struct.pack(order + "HIH", 42, 8, len(tags)) +
            b"".join(struct.pack(order + "HHII", *t) for t in tags) + struct.pack(order + "I", 0) +
            struct.pack(order + "4H", 16, 16, 16, 16) + struct.pack(order + "4I", 174, 178, 182, 186) +
            struct.pack(order + "4I", 4, 4, 4, 4) + struct.pack(order + "8H", 0, 0, 65535, 0, 65535, 0, 0, 0))


@pytest.mark.parametrize("order", ["<", ">"])
def test_planar_cmyk16_is_refused_before_decoding(tmp_path, monkeypatch, order):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "planar-cmyk16.tif"
    p.write_bytes(planar_cmyk16_tiff(order))
    loads = []
    original = Image.Image.load

    def track(self):
        loads.append(self.format)
        return original(self)
    monkeypatch.setattr(Image.Image, "load", track)
    with pytest.raises(ValueError, match=r"CMYK TIFF with separate colour planes at 16 bits.*convert it to PNG"):
        wb.load_source(p, high_bit="reduce")
    assert "TIFF" not in loads  # refused before any decode
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "--high-bit", "reduce", "-o", str(tmp_path / "c.png")])
    assert "separate colour planes" in str(stop.value) and not (tmp_path / "c.png").exists()


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("bits", [8, 16])
def test_planar_premultiplied_alpha_is_refused_with_a_remedy(tmp_path, bits, order):
    import struct
    raw = bytearray(planar_tiff(bits, order, 4))
    at = raw.find(struct.pack(order + "HH", 338, 3))
    struct.pack_into(order + "I", raw, at + 8, 1 << 16 if order == ">" else 1)  # ExtraSamples 1: associated alpha
    p = tmp_path / "planar-assoc.tif"
    p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match=r"separate colour planes.*convert it to PNG"):
        wb.load_source(p, high_bit="reduce")


def ycbcr_tiff():
    """The round-45 reviewer's 1x1 uncompressed YCbCr TIFF (a red pixel), padded so a misread is not a truncation."""
    import struct
    tags = [(256, 4, 1, 1), (257, 4, 1, 1), (258, 3, 3, 134), (259, 3, 1, 1), (262, 3, 1, 6), (273, 4, 1, 140),
            (277, 3, 1, 3), (278, 4, 1, 1), (279, 4, 1, 3), (530, 3, 2, 0x00010001)]
    return (b"II" + struct.pack("<HIH", 42, 8, len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) +
            struct.pack("<I", 0) + struct.pack("<3H", 8, 8, 8) + bytes((76, 85, 255, 0)))


@pytest.mark.parametrize("compression", ["raw", "tiff_lzw"])
def test_ycbcr_tiff_is_never_shown_as_rgb(tmp_path, compression):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / f"ycbcr-{compression}.tif"
    if compression == "raw":
        p.write_bytes(ycbcr_tiff())
    else:
        Image.new("RGB", (8, 8), (255, 0, 0)).save(p, compression=compression, tiffinfo={262: 6})
    with pytest.raises(ValueError, match=r"YCbCr TIFF: its luma and chroma samples would be shown as RGB.*PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "YCbCr TIFF" in str(stop.value) and not (tmp_path / "c.png").exists()


def jpeg_ycbcr_tiff(order="<"):
    """A 32x16 JPEG-compressed YCbCr TIFF (one strip holding a Pillow JPEG, 2x2 subsampling) and that JPEG."""
    import struct
    source = Image.new("RGB", (32, 16), (220, 30, 40))
    source.paste((20, 60, 230), (16, 0, 32, 16))
    buffer = io.BytesIO()
    source.save(buffer, "JPEG", quality=95, subsampling=2)
    jpeg = buffer.getvalue()
    short = (lambda v: v << 16) if order == ">" else (lambda v: v)
    bps_at = 8 + 2 + 12 * 11 + 4
    tags = [(256, 3, 1, short(32)), (257, 3, 1, short(16)), (258, 3, 3, bps_at), (259, 3, 1, short(7)),
            (262, 3, 1, short(6)), (273, 4, 1, bps_at + 6), (277, 3, 1, short(3)), (278, 4, 1, 16),
            (279, 4, 1, len(jpeg)), (284, 3, 1, short(1)), (530, 3, 2, 2 << 16 | 2)]
    raw = ((b"II" if order == "<" else b"MM") + struct.pack(order + "HIH", 42, 8, len(tags)) +
           b"".join(struct.pack(order + "HHII", *t) for t in tags) + struct.pack(order + "I", 0) +
           struct.pack(order + "3H", 8, 8, 8) + jpeg)
    return raw, jpeg


@pytest.mark.parametrize("order", ["<", ">"])
def test_jpeg_ycbcr_tiff_matches_an_independent_jpeg_decode(tmp_path, order):
    raw, jpeg = jpeg_ycbcr_tiff(order)
    p = tmp_path / "jpeg-ycbcr.tif"
    p.write_bytes(raw)
    from PIL import ImageChops
    image, _ = wb.load_source(p)
    with Image.open(io.BytesIO(jpeg)) as reference:
        diff = ImageChops.difference(image.convert("RGB"), reference.convert("RGB"))
    assert image.size == (32, 16) and max(high for _, high in diff.getextrema()) == 0


def padded_tile_tiff(tile=16384, deflate=True):
    """A 1x1 RGB TIFF holding one tile of tile x tile pixels (the round-46 critic's padded-tile layout)."""
    import struct
    import zlib
    payload = zlib.compress(bytes(3 * 16 * 16)) if deflate else bytes(3 * tile * tile)
    tags = [(256, 4, 1, 1), (257, 4, 1, 1), (258, 3, 3, 146), (259, 3, 1, 8 if deflate else 1), (262, 3, 1, 2),
            (277, 3, 1, 3), (284, 3, 1, 1), (322, 4, 1, tile), (323, 4, 1, tile), (324, 4, 1, 152),
            (325, 4, 1, len(payload))]
    return (b"II" + struct.pack("<HIH", 42, 8, len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) +
            struct.pack("<I3H", 0, 8, 8, 8) + payload)


def test_padded_tiff_tile_is_refused_before_decode(tmp_path, monkeypatch):
    from PIL import TiffImagePlugin
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "padded-tile.tif"
    p.write_bytes(padded_tile_tiff())

    def forbidden_decode(self):
        raise AssertionError("TIFF decode reached before the tile check")
    monkeypatch.setattr(TiffImagePlugin.TiffImageFile, "load", forbidden_decode)
    with pytest.raises(ValueError, match=r"TIFF tiles are 16384x16384 .*limit is 20 MP.*smaller tiles .* PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "TIFF tiles are 16384x16384" in str(stop.value) and not (tmp_path / "c.png").exists()


def test_ordinary_padded_tiff_tiles_still_open(tmp_path):
    import struct
    import zlib
    pixels = bytearray(3 * 16 * 16)
    for y in range(10):
        for x in range(10):
            pixels[3 * (y * 16 + x):3 * (y * 16 + x) + 3] = bytes((10 * x, 20 * y, 99))
    for deflate in (True, False):
        payload = zlib.compress(bytes(pixels)) if deflate else bytes(pixels)
        tags = [(256, 4, 1, 10), (257, 4, 1, 10), (258, 3, 3, 146), (259, 3, 1, 8 if deflate else 1),
                (262, 3, 1, 2), (277, 3, 1, 3), (284, 3, 1, 1), (322, 4, 1, 16), (323, 4, 1, 16), (324, 4, 1, 152),
                (325, 4, 1, len(payload))]
        p = tmp_path / f"tiled-{deflate}.tif"
        p.write_bytes(b"II" + struct.pack("<HIH", 42, 8, len(tags)) +
                      b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I3H", 0, 8, 8, 8) + payload)
        image, _ = wb.load_source(p)
        assert image.size == (10, 10) and image.getpixel((9, 9)) == (90, 180, 99, 255), deflate


def planar_fillorder2_tiff():
    """The round-46 reviewer's 2x1 separate-plane RGB TIFF declaring FillOrder 2."""
    import struct
    tags = [(256, 4, 1, 2), (257, 4, 1, 1), (258, 3, 3, 146), (259, 3, 1, 1), (262, 3, 1, 2), (266, 3, 1, 2),
            (273, 4, 3, 152), (277, 3, 1, 3), (278, 4, 1, 1), (279, 4, 3, 164), (284, 3, 1, 2)]
    return (b"II" + struct.pack("<HIH", 42, 8, len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) +
            struct.pack("<I", 0) + struct.pack("<3H", 8, 8, 8) + struct.pack("<3I", 176, 178, 180) +
            struct.pack("<3I", 2, 2, 2) + bytes((255, 0, 0, 255, 0, 1)))


def test_planar_fillorder_two_is_refused(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "planar-fillorder2.tif"
    p.write_bytes(planar_fillorder2_tiff())
    with pytest.raises(ValueError, match=r"separate colour planes and FillOrder 2.*convert it to PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "FillOrder 2" in str(stop.value)


def test_separated_tiff_inks_and_dot_range(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    inks = tmp_path / "custom-inks.tif"
    Image.new("CMYK", (1, 1), (255, 0, 0, 0)).save(inks, compression="raw",
                                                   tiffinfo={332: 2, 333: "Red\0Green\0Blue\0White\0", 334: 4})
    with pytest.raises(ValueError, match=r"InkSet 2 \(inks other than CMYK: Red, Green, Blue, White\).*PNG"):
        wb.load_source(inks)
    dot = tmp_path / "dot-range.tif"
    Image.new("CMYK", (1, 1), (0, 0, 0, 100)).save(dot, compression="raw", tiffinfo={336: (0, 100)})
    with pytest.raises(ValueError, match=r"DotRange \(0, 100\).*PNG"):
        wb.load_source(dot)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(dot), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "DotRange" in str(stop.value)
    full = tmp_path / "full-range.tif"
    Image.new("CMYK", (1, 1), (0, 0, 0, 255)).save(full, compression="raw", tiffinfo={336: (0, 255)})
    assert wb.load_source(full)[0].getpixel((0, 0)) == (0, 0, 0, 255)


def test_per_component_dot_range(tmp_path):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "per-component-dot-range.tif"  # the round-47 critic's fixture: black's range is 0..100
    Image.new("CMYK", (1, 1), (0, 0, 0, 100)).save(p, compression="raw",
                                                  tiffinfo={336: (0, 255, 0, 255, 0, 255, 0, 100)})
    with pytest.raises(ValueError, match=r"DotRange \(0, 255, 0, 255, 0, 255, 0, 100\).*every ink.*PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "DotRange" in str(stop.value) and not (tmp_path / "c.png").exists()
    full = tmp_path / "per-component-full.tif"
    Image.new("CMYK", (1, 1), (0, 0, 0, 255)).save(full, compression="raw",
                                                   tiffinfo={336: (0, 255, 0, 255, 0, 255, 0, 255)})
    assert wb.load_source(full)[0].getpixel((0, 0)) == (0, 0, 0, 255)


def many_strips_tiff(n=1_000_000):
    """The round-47 reviewer's valid 2 x n grayscale TIFF with one row per strip (10 MB at a million strips)."""
    import struct
    from array import array
    table = 8 + 2 + 9 * 12 + 4
    pixels = table + 8 * n
    tags = [(256, 4, 1, 2), (257, 4, 1, n), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, n, table),
            (277, 3, 1, 1), (278, 4, 1, 1), (279, 4, n, table + 4 * n)]
    return (b"II" + struct.pack("<HIH", 42, 8, len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) +
            struct.pack("<I", 0) + array("I", range(pixels, pixels + 2 * n, 2)).tobytes() +
            array("I", [2] * n).tobytes() + bytes(2 * n))


def test_tiff_strip_count_is_bounded_before_pillow_setup(tmp_path, monkeypatch):
    from PIL import ImageFile
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / "many-strips.tif"
    p.write_bytes(many_strips_tiff())

    def forbidden_descriptor(*args, **kwargs):
        pytest.fail("TIFF descriptors expanded before bounded preflight")
    monkeypatch.setattr(ImageFile, "_Tile", forbidden_descriptor)
    with pytest.raises(ValueError, match=r"TIFF page 0 has 1000000 strips or tiles.*at most 131072.*PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "strips or tiles" in str(stop.value) and not (tmp_path / "c.png").exists()


def test_ordinary_multi_strip_tiff_still_opens(tmp_path):
    p = tmp_path / "strips.tif"
    p.write_bytes(many_strips_tiff(64))  # 2 x 64, one row per strip, all zero
    image, _ = wb.load_source(p)
    assert image.size == (2, 64) and image.getpixel((1, 63)) == (0, 0, 0, 255)


def test_tiff_segment_total_and_entries_are_bounded(tmp_path, monkeypatch):
    import struct
    pages = [Image.new("L", (2, 40), n * 40) for n in range(3)]
    p = tmp_path / "pages.tif"
    pages[0].save(p, save_all=True, append_images=pages[1:], compression="raw", tiffinfo={278: 1})
    assert wb.load_source(p, page=2)[0].getpixel((0, 0))[0] == 80
    monkeypatch.setattr(wb, "MAX_TIFF_SEGMENTS_TOTAL", 100)  # 3 pages x 40 strips = 120
    with pytest.raises(ValueError, match=r"TIFF page 2 has 40 strips or tiles \(120 so far\)"):
        wb.load_source(p, page=0)
    tags = [(256, 4, 1, 1)] * 4097
    crowded = tmp_path / "crowded.tif"
    crowded.write_bytes(b"II" + struct.pack("<HIH", 42, 8, len(tags)) +
                        b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I", 0))
    with pytest.raises(ValueError, match=r"TIFF directory 0 declares 4097 entries"):
        wb.load_source(crowded)


def test_planar_jpeg_ycbcr_tiff_is_refused(tmp_path):
    import struct
    tags = [(256, 4, 1, 16), (257, 4, 1, 16), (258, 3, 3, 152), (259, 3, 1, 7), (262, 3, 1, 6), (273, 4, 3, 158),
            (277, 3, 1, 3), (278, 4, 1, 16), (279, 4, 3, 170), (284, 3, 1, 2), (530, 3, 2, 2 << 16 | 2)]
    p = tmp_path / "planar-jpeg-ycbcr.tif"
    p.write_bytes(b"II" + struct.pack("<HIH", 42, 8, len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) +
                  struct.pack("<I", 0) + struct.pack("<3H", 8, 8, 8) + struct.pack("<3I", 182, 184, 186) +
                  struct.pack("<3I", 2, 2, 2) + bytes(6))
    # Refused either by Pillow (no mode for it: the named TIFF-variant refusal) or by tiff_colour_space's guard.
    with pytest.raises(ValueError, match=r"(YCbCr TIFF with separate colour planes|TIFF variant).*PNG"):
        wb.load_source(p)


def aliased_metadata_tiff(payload_size=1 << 20, private_count=4000):
    """The round-48 reviewer's 1x1 TIFF whose private tags all point at one shared payload."""
    import struct
    payload = 8 + 2 + (9 + private_count) * 12 + 4
    pixel = payload + payload_size
    tags = [(256, 4, 1, 1), (257, 4, 1, 1), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, pixel),
            (277, 3, 1, 1), (278, 4, 1, 1), (279, 4, 1, 1)]
    tags += [(60000 + i, 7, payload_size, payload) for i in range(private_count)]
    return (b"II" + struct.pack("<HIH", 42, 8, len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) +
            struct.pack("<I", 0) + bytes(payload_size + 1))


def test_tiff_metadata_bounded_before_pillow(tmp_path, monkeypatch):
    from PIL import ImageFile
    lens = pytest.importorskip("vision_lens.lens")
    path = tmp_path / "aliased-metadata.tif"
    path.write_bytes(aliased_metadata_tiff())
    original = ImageFile._safe_read

    def guarded_read(fp, size):
        if size >= 1 << 20:
            pytest.fail("TIFF metadata expanded before bounded preflight")
        return original(fp, size)
    monkeypatch.setattr(ImageFile, "_safe_read", guarded_read)
    with pytest.raises(ValueError, match=r"TIFF directory 0 declares 4194304000 bytes of tag data.*PNG"):
        wb.load_source(path)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(path), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert "bytes of tag data" in str(stop.value) and not (tmp_path / "c.png").exists()


def test_ordinary_tiff_tag_data_still_opens(tmp_path):
    p = tmp_path / "tags.tif"
    Image.new("RGB", (64, 64), (9, 99, 199)).save(p, compression="raw",
                                                  tiffinfo={60001: b"x" * 5000, 700: b"<x/>" * 300})
    assert wb.load_source(p)[0].getpixel((0, 0)) == (9, 99, 199, 255)


def truncated_aliased_metadata_tiff():
    """The round-49 reviewer's directory placed after its shared payload, declaring one entry more than the file holds."""
    import struct
    size = 1 << 20
    tags = [(256, 4, 1, 1), (257, 4, 1, 1), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 8),
            (277, 3, 1, 1), (278, 4, 1, 1), (279, 4, 1, 1)] + [(60000 + i, 7, size, 10) for i in range(4000)]
    return (b"II" + struct.pack("<HI", 42, 10 + size) + bytes(size + 2) + struct.pack("<H", len(tags) + 1) +
            b"".join(struct.pack("<HHII", *t) for t in tags))


def big_endian_bigtiff_aliased():
    """The round-49 critic's big-endian BigTIFF header: Pillow reads it as classic TIFF at a different directory."""
    import struct
    n, size, ifd = 4000, 1 << 20, 524288
    payload = ifd + 2 + (9 + n) * 12 + 4
    tags = [(256, 4, 1, 1), (257, 4, 1, 1), (258, 3, 1, 8 << 16), (259, 3, 1, 1 << 16), (262, 3, 1, 1 << 16),
            (273, 4, 1, payload + size), (277, 3, 1, 1 << 16), (278, 4, 1, 1), (279, 4, 1, 1)]
    tags += [(60000 + i, 7, size, payload) for i in range(n)]
    return (b"MM" + struct.pack(">HHHQ", 43, 8, 0, 16) + bytes(ifd - 16) + struct.pack(">H", len(tags)) +
            b"".join(struct.pack(">HHII", *t) for t in tags) + struct.pack(">I", 0) + bytes(size + 1))


def aliased_exif_block():
    """An EXIF (TIFF) block whose 4,000 tags all point at one 60,000-byte payload."""
    import struct
    tags = [(60000 + i, 7, 60000, 8 + 2 + 4000 * 12 + 4) for i in range(4000)]
    return (b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", len(tags)) +
            b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I", 0) + bytes(60000))


@pytest.fixture
def no_large_reads(monkeypatch):
    """Fails as soon as Pillow's metadata reads add up to more than 1 MiB (an aliased expansion asks for 240 MB or
    more); reading an EXIF block or chunk once stays far below."""
    from PIL import ImageFile
    original = ImageFile._safe_read
    total = [0]

    def guarded_read(fp, size):
        total[0] += size
        if total[0] > 1 << 20:
            pytest.fail(f"metadata reads reached {total[0]} bytes before the bound")
        return original(fp, size)
    monkeypatch.setattr(ImageFile, "_safe_read", guarded_read)


@pytest.mark.parametrize("kind", ["truncated", "big-endian-bigtiff"])
def test_tiff_metadata_bypasses_are_refused(tmp_path, no_large_reads, kind):
    lens = pytest.importorskip("vision_lens.lens")
    p = tmp_path / f"{kind}.tif"
    p.write_bytes(truncated_aliased_metadata_tiff() if kind == "truncated" else big_endian_bigtiff_aliased())
    reason = "declares 4010 entries but the file ends after 4009" if kind == "truncated" else "big-endian BigTIFF"
    with pytest.raises(ValueError, match=reason + r".*PNG"):
        wb.load_source(p)
    with pytest.raises(SystemExit) as stop:
        lens.main(["crop", str(p), "0", "0", "1", "1", "-o", str(tmp_path / "c.png")])
    assert reason in str(stop.value) and not (tmp_path / "c.png").exists()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_aliased_exif_is_never_expanded(tmp_path, no_large_reads, fmt):
    p = tmp_path / f"exif.{fmt.lower()}"
    exif = aliased_exif_block()
    if fmt == "JPEG":  # one APP1 segment holds at most 65,533 bytes, "Exif\0\0" header included
        exif = b"Exif\x00\x00" + exif[:65000]
    Image.new("RGB", (16, 16), (200, 10, 10)).save(p, fmt, exif=exif)
    image, info = wb.load_source(p)
    assert image.size == (16, 16)
    assert info["orientation_applied"].startswith("none: the EXIF metadata could not be read")


def test_ordinary_exif_orientation_still_applies(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    p = tmp_path / "rotated.jpg"
    Image.new("RGB", (4, 2), (9, 9, 9)).save(p, exif=exif.tobytes())
    image, info = wb.load_source(p)
    assert image.size == (2, 4) and info["orientation_applied"] == "EXIF 6 applied"


@pytest.mark.parametrize("zoom", [4, 1])
def test_highlight_outlines_leave_the_highlighted_pixels_visible(zoom):
    import random
    rng = random.Random(5)
    image = Image.new("RGBA", (60, 40))
    image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256), 255) for _ in range(60 * 40)])
    region, mark = [0, 0, 60, 40], [20, 10, 30, 20]
    plain, geometry = wb.render(image, region, zoom=zoom, ruler=False)
    marked, _ = wb.render(image, region, zoom=zoom, ruler=False, marks=[mark])
    x0, y0 = geometry["content_box"][:2]
    box = (x0 + mark[0] * zoom, y0 + mark[1] * zoom, x0 + mark[2] * zoom, y0 + mark[3] * zoom)
    assert marked.crop(box).tobytes() == plain.crop(box).tobytes()  # every highlighted pixel unchanged
    assert marked.convert("RGB").getpixel((box[0] - 1, box[1] + 1)) == (255, 204, 0)  # outline just outside


def test_blob_carets_keep_clear_of_other_outlines_and_carets(tmp_path, monkeypatch):
    import random
    lens = pytest.importorskip("vision_lens.lens")
    rng = random.Random(3)
    boxes = []
    for _ in range(60):
        x, y = rng.randrange(0, 290), rng.randrange(0, 190)
        boxes.append((x, y, x + rng.randint(1, 10), y + rng.randint(1, 10)))
    _blob_scene(tmp_path, (300, 200), boxes)
    frames, carets = set(), set()
    rectangle, polygon, line = ImageDraw.ImageDraw.rectangle, ImageDraw.ImageDraw.polygon, ImageDraw.ImageDraw.line

    def record_rectangle(draw, xy, *args, **kwargs):
        if kwargs.get("outline") is not None and kwargs.get("fill") is None:
            frames.add(tuple(xy))
        return rectangle(draw, xy, *args, **kwargs)

    def record_caret(original):
        def record(draw, xy, *args, **kwargs):
            xs, ys = [p[0] for p in xy], [p[1] for p in xy]
            carets.add((min(xs), min(ys), max(xs), max(ys), xy[0][0]))
            return original(draw, xy, *args, **kwargs)
        return record
    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", record_rectangle)
    monkeypatch.setattr(ImageDraw.ImageDraw, "polygon", record_caret(polygon))
    monkeypatch.setattr(ImageDraw.ImageDraw, "line", record_caret(line))
    lens.main(["blobs", str(tmp_path / "s.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    assert frames and carets
    for x0, y0, x1, y1, apex in carets:
        foot = (x0, y0, x1, y1)
        for frame in frames:
            own = frame[3] == y0 - 1 and frame[0] <= apex <= frame[2]  # it hangs from its own outline
            inside = x0 > frame[0] + 1 and x1 < frame[2] - 1 and y0 > frame[1] + 1 and y1 < frame[3] - 1
            assert own or inside or not lens.near(foot, frame), (foot, frame)
        for other in carets:
            assert other[:4] == foot or not lens.near(foot, other[:4]), (foot, other)


def test_tile_headers_and_index_match_the_cli_box_format(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    Image.new("RGB", (1200, 700), "white").save(tmp_path / "s.png")
    lens.main(["inspect", str(tmp_path / "s.png"), "-o", str(tmp_path / "t")])
    printed = {line.split("  source ")[0].rsplit("\\", 1)[-1].rsplit("/", 1)[-1]: line.split("  source ")[1]
               for line in capsys.readouterr().out.splitlines() if line.startswith("tile ")}
    index = (tmp_path / "t" / "index.txt").read_text(encoding="utf-8").splitlines()[1:]
    assert index and len(index) == len(printed)
    for line in index:
        name, box = line.split("  source ")
        assert printed[name] == box and box.count(",") == 2 and box.count("-") == 1, (line, printed)  # x0,y0-x1,y1


def test_blob_notes_never_promise_an_omitted_caret(tmp_path, capsys):
    lens = pytest.importorskip("vision_lens.lens")
    _blob_scene(tmp_path, (20, 20), [(0, 3, 20, 6), (0, 9, 20, 12)])  # the round-51 reviewer's R5 fixture
    lens.main(["blobs", str(tmp_path / "s.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    err = capsys.readouterr().err
    assert "no caret for" in err and "carets are drawn" not in err, err


def test_crowded_blob_labels_slide_into_free_places(tmp_path, capsys):
    import random
    lens = pytest.importorskip("vision_lens.lens")
    rng = random.Random(3)  # the crowded scene whose id 33 lost its label in round 51
    boxes = []
    for _ in range(40):
        x, y = rng.randrange(0, 290), rng.randrange(0, 190)
        boxes.append((x, y, x + rng.randint(1, 10), y + rng.randint(1, 10)))
    _blob_scene(tmp_path, (300, 200), boxes)
    lens.main(["blobs", str(tmp_path / "s.png"), "-o", str(tmp_path / "b.png"), "--bg", "0,0,0", "--min-area", "1"])
    captured = capsys.readouterr()
    assert "37 objects" in captured.out and "no free place" not in captured.err, captured.err



def test_cli_prints_on_a_console_that_cannot_show_the_text(tmp_path):
    folder = tmp_path / "caf\u00e9 \u221a"
    folder.mkdir()
    src = folder / "shot.png"
    Image.new("RGB", (64, 48), (30, 30, 30)).save(src)
    other = folder / "other.png"
    Image.new("RGB", (64, 48), (230, 30, 30)).save(other)
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    result = subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", "compare", str(src), str(other), "-o",
                             str(folder / "out")],
                            capture_output=True, text=True, encoding="ascii", errors="replace", env=env, cwd=tmp_path)
    assert result.returncode == 0 and "Traceback" not in result.stderr, result.stderr
    assert "caf? ?" in result.stdout
