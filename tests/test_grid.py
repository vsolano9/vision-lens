"""Grids drawn in place: cells name exact source boxes, a gridded view maps to the source exactly like a clean one, its
lines show on any background, and it never counts as a clean look (coverage and the UI gate stay as they were)."""
import asyncio
import base64
import io
import json
import re
import subprocess
import sys

import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image, ImageDraw

from vision_lens import grid as gridlines
from vision_lens import look
from vision_lens import workbench as wb
from vision_lens.workbench import Workbench


def noisy(path, size, seed=1):
    """A picture whose every pixel differs from its neighbours, so any overdrawn pixel shows."""
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), np.uint8)).save(path)
    return str(path)


def flat(path, size, colour):
    Image.new("RGB", size, colour).save(path)
    return str(path)


def pixels(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(np.int16)


def images(blocks):
    return [Image.open(io.BytesIO(b["data"])).convert("RGB") for b in blocks if b["type"] == "image"]


def words(blocks):
    return "\n".join(b["text"] for b in blocks if b["type"] == "text")


# ---------------------------------------------------------------- the grid itself

@pytest.mark.parametrize("size,counts", [((1920, 1080), (6, 3)), ((3840, 2160), (8, 4)), ((800, 600), (3, 2)),
                                         ((390, 844), (2, 3)), ((4000, 100), (8, 2)), ((20, 20), (2, 2)),
                                         ((1000, 12), (3, 1)), ((12, 1000), (1, 3))])
def test_auto_picks_about_square_cells(size, counts):
    g = gridlines.parse("auto", size)
    assert (g.cols, g.rows) == counts and g.spec == f"{counts[0]}x{counts[1]}"
    for cuts, length in ((g.xs, size[0]), (g.ys, size[1])):
        steps = [b - a for a, b in zip(cuts, cuts[1:])]
        assert cuts[0] == 0 and cuts[-1] == length and max(steps) - min(steps) <= 1 and min(steps) >= gridlines.MIN_CELL


def test_specs_and_refusals():
    size = (1920, 1080)
    assert gridlines.parse(None, size) is None
    assert gridlines.parse(" 4X3 ", size).spec == "4x3" and gridlines.parse("4 x 3", size).xs == (0, 480, 960, 1440, 1920)
    step = gridlines.parse(100, size)
    assert step.spec == "100px" and not step.cells and step.xs[:3] == (0, 100, 200) and step.xs[-2:] == (1900, 1920)
    assert gridlines.parse("100px", size) == step == gridlines.parse("100", size)
    for bad, said in [("0x3", "1 to 26"), ("27x2", "1 to 26"), ("1x1", "at least 2"), ("x", "'auto'"), (True, "'auto'"),
                      (2.5, "'auto'"), ([4, 3], "'auto'"), ("3", "at least 4 px"), (1920, "4 to 1919"), ("-5", "'auto'"),
                      ("241x2", "1 to 26"), ("2411x2", "'auto'"), ("26x2", "under 8 px")]:
        with pytest.raises(ValueError, match=said):
            gridlines.parse(bad, (200, 1080) if bad == "26x2" else size)
    with pytest.raises(ValueError, match="too small"):
        gridlines.parse("auto", (10, 10))
    # read() takes what no picture could: a spec that only this image is too small for passes it
    assert gridlines.read("26X26") == ("cells", 26, 26) and gridlines.read("auto") == ("auto",)
    assert gridlines.read(5000) == ("step", 5000) and gridlines.read("40px") == ("step", 40)
    for bad in ("0x3", "x", True, 2.5, "3"):
        with pytest.raises(ValueError):
            gridlines.read(bad)


def test_cells_resolve_to_exact_boxes_with_a_margin():
    size = (1920, 1080)
    g = gridlines.parse("6x3", size)
    assert gridlines.resolve(g, "A1", size) == ([0, 0, 320, 360], [0, 0, 352, 392])
    assert gridlines.resolve(g, "b2", size) == ([320, 360, 640, 720], [288, 328, 672, 752])
    assert gridlines.resolve(g, "D3:C2", size) == gridlines.resolve(g, "C2:D3", size) == \
        ([640, 360, 1280, 1080], [608, 328, 1312, 1080])
    assert gridlines.resolve(g, "F3", size)[1] == [1568, 688, 1920, 1080]          # clipped at the image edges
    assert gridlines.name(g, " c3 : b2 ") == "B2:C3" and gridlines.name(g, "e1") == "E1"
    assert gridlines.padding(gridlines.parse("2x2", (40, 40))) == 8 and gridlines.padding(g) == 32
    for bad, said in [("G1", "A1..F3"), ("A4", "A1..F3"), ("A0", "A1..F3"), ("B2:C3:D4", "one colon"), ("", "name"),
                      ("2B", "A1..F3")]:
        with pytest.raises(ValueError, match=said):
            gridlines.resolve(g, bad, size)
    with pytest.raises(ValueError, match="cell grid"):
        gridlines.resolve(None, "A1", size)
    with pytest.raises(ValueError, match="cell grid"):
        gridlines.resolve(gridlines.parse(100, size), "A1", size)


def test_description_states_every_range():
    text = gridlines.describe(gridlines.parse("6x3", (1920, 1080)))
    assert "A [0,320)" in text and "F [1600,1920)" in text and "3 [720,1080)" in text and "B2 = [320, 360, 640, 720]" in text
    text = gridlines.describe(gridlines.parse(100, (1920, 1080)))
    assert "x = 100, 200, ... 1900 (19 lines)" in text and "y = 100, 200, 300" in text
    assert "e.g. A1" in gridlines.describe(gridlines.parse("2x1", (100, 100)))
    assert "'A1:A2'" in gridlines.describe(gridlines.parse("1x2", (100, 100)))      # only ranges that exist
    assert "'A1:B1'" in gridlines.describe(gridlines.parse("2x1", (100, 100)))
    assert "'A1:B2'" in gridlines.describe(gridlines.parse("6x3", (1920, 1080)))
    text = gridlines.describe(gridlines.parse(500, (900, 500)))                     # one step cuts only the width
    assert "x = 500 and y = none" in text


# ---------------------------------------------------------------- drawing

def _line_mask(g, region, out_size):
    """Delivered columns and rows that hold a grid line."""
    (ow, oh), rw, rh = out_size, region[2] - region[0], region[3] - region[1]
    cols = {(x - region[0]) * ow // rw for x in g.xs if region[0] < x < region[2]}
    rows = {(y - region[1]) * oh // rh for y in g.ys if region[1] < y < region[3]}
    return cols, rows


@pytest.mark.parametrize("size,spec,box", [((900, 500), "auto", None), ((900, 500), "4x3", [130, 70, 610, 330]),
                                           ((900, 500), 50, None), ((640, 1100), "auto", None), ((3000, 400), 200, None)])
def test_a_grid_moves_no_pixel(tmp_path, size, spec, box):
    """The gridded view has the clean view's size, content box and scale; it differs only on the line columns and rows
    and in the tag chips beside them."""
    b = Workbench()
    sid = b.open(noisy(tmp_path / "n.png", size))["session"]
    _, clean, cdata, _ = b.view(sid, box=box, ruler=False)
    _, gridded, gdata, _ = b.view(sid, box=box, ruler=False, grid=spec)
    for key in ("box", "content_box", "scale_xy", "output_size"):
        assert gridded[key] == clean[key], key
    assert gridded["content_box"][:2] == [0, 0]
    a, g = pixels(cdata), pixels(gdata)
    changed = np.abs(a - g).max(-1) > 0
    grid = gridlines.parse(spec, size)
    cols, rows = _line_mask(grid, gridded["box"], gridded["output_size"])
    off_line = changed.copy()
    off_line[:, sorted(cols)] = False
    off_line[sorted(rows), :] = False
    ys, xs = np.nonzero(off_line)
    # Whatever else changed is a tag: a small chip in a corner where lines meet the view's edges or each other.
    corners_x, corners_y = [0, *sorted(cols)], [0, *sorted(rows)]
    for x, y in zip(xs, ys):
        assert any(cx <= x < cx + 44 for cx in corners_x) and any(cy <= y < cy + 20 for cy in corners_y), (x, y)
    assert all(changed[:, c].mean() > 0.5 for c in cols) and all(changed[r, :].mean() > 0.5 for r in rows)
    assert not gridded["detail_eligible"] and gridded["grid_drawn"] == grid.spec
    assert clean["detail_eligible"] == (min(clean["scale_xy"]) >= 1)


@pytest.mark.parametrize("colour", [(0, 0, 0), (255, 255, 255), (128, 128, 128), (250, 250, 20), (10, 30, 200)])
def test_lines_and_tags_show_on_any_background(tmp_path, colour):
    b = Workbench()
    sid = b.open(flat(tmp_path / "f.png", (600, 400), colour))["session"]
    _, meta, data, _ = b.view(sid, ruler=False, grid="3x2")
    px = pixels(data)
    line = px[:, meta["output_size"][0] // 3]                       # the first column cut, at 1x or more
    contrast = np.abs(line - np.array(colour)).max(-1)
    # Light and dark dashes in turn: on white or black one tone stands out fully, on mid grey both by about 90 levels.
    assert contrast.max() >= 85 and (contrast >= 85).mean() >= 0.45, contrast[:16]
    tag = px[2:16, 2:30]                                            # A1: white letters on a dark chip
    assert tag.max() >= 240 and tag.min() <= 100 and meta["grid_untagged"] == []


def test_tags_never_touch_each_other_or_cross_lines():
    for spec in ("auto", "26x20", 25, 60):
        g = gridlines.parse(spec, (1000, 700))
        region, content = [0, 0, 1000, 700], (0, 0, 1000, 700)
        lines_x = [x for x in g.xs if 0 < x < 1000]
        lines_y = [y for y in g.ys if 0 < y < 700]
        placed, untagged = gridlines._tags(g, region, lines_x, lines_y, lambda x: x, lambda y: y, content, wb.label_font())
        assert placed, spec
        for n, (_, a) in enumerate(placed):
            assert 0 <= a[0] < a[2] <= 1000 and 0 <= a[1] < a[3] <= 700
            assert not any(a[0] < x < a[2] for x in lines_x) and not any(a[1] < y < a[3] for y in lines_y), (spec, a)
            for _, o in placed[n + 1:]:
                assert a[2] < o[0] or o[2] < a[0] or a[3] < o[1] or o[3] < a[1], (spec, a, o)
        if g.cells:
            assert {t for t, _ in placed} | set(untagged) == {f"{gridlines.column(c)}{r + 1}"
                                                              for c in range(g.cols) for r in range(g.rows)}


def test_a_cell_tag_left_out_is_named(tmp_path):
    b = Workbench()
    sid = b.open(noisy(tmp_path / "n.png", (520, 220)))["session"]
    _, meta, _, _ = b.view(sid, ruler=False, grid="26x2", zoom=1)   # cells 20 px wide: a tag needs more after a line
    # How many tags fit depends on the label font (Consolas, DejaVu, ... or Pillow's own), so the receipt is checked
    # against the placement itself: every tag left out is named, the first 24 listed and the rest counted.
    g = gridlines.parse("26x2", (520, 220))
    lines_x, lines_y = [x for x in g.xs if 0 < x < 520], [y for y in g.ys if 0 < y < 220]
    _, left_out = gridlines._tags(g, [0, 0, 520, 220], lines_x, lines_y, lambda x: x, lambda y: y, (0, 0, 520, 220),
                                  wb.label_font())
    assert len(left_out) > 24 and meta["grid_untagged"] == left_out[:24]
    assert meta["grid_untagged_more"] == len(left_out) - 24
    assert meta["grid_untagged"][:4] == ["B1", "B2", "C1", "C2"]
    assert "A1" not in left_out and "A2" not in left_out                       # no line before column A
    with pytest.raises(ValueError, match="delivered px apart"):
        b.view(sid, ruler=False, grid=4)
    with pytest.raises(ValueError, match="at least 12 px"):
        b.view(sid, ruler=False, grid=6, zoom=1)


def test_too_dense_a_grid_is_refused_with_the_step_that_works(tmp_path):
    b = Workbench()
    sid = b.open(noisy(tmp_path / "big.png", (3840, 2160)))["session"]
    with pytest.raises(ValueError, match=r"at least \d+ px"):
        b.view(sid, ruler=False, grid=20)                           # 0.41x overview: lines 8 px apart
    assert b.get(sid).views == {}                                   # nothing booked for a refused view
    sid = b.open(noisy(tmp_path / "wide.png", (3840, 400)))["session"]
    with pytest.raises(ValueError, match="use at most 26x13") as refused:
        b.view(sid, ruler=False, grid="26x26")                      # rows 15 px tall, 6 delivered px at 0.41x
    scale = float(str(refused.value).split("view's ")[1].split("x:")[0])
    gridlines.check_spacing(gridlines.parse("26x13", (3840, 400)), scale)           # what it suggests does draw
    assert b.get(sid).views == {} and b.get(sid).grid is None


# ---------------------------------------------------------------- views, receipts and coverage

def test_cell_zoom_is_a_clean_native_view(tmp_path):
    b = Workbench()
    path = noisy(tmp_path / "n.png", (1200, 800))
    sid = b.open(path)["session"]
    with pytest.raises(ValueError, match="cell grid"):
        b.view(sid, cells="B2")
    b.view(sid, ruler=False, grid="4x4")
    _, meta, data, _ = b.view(sid, cells="b2", ruler=False)
    assert meta["box"] == [280, 180, 620, 420] and meta["core"] == [300, 200, 600, 400] and meta["cells"] == "B2"
    assert meta["cell_grid"] == "4x4" and meta["detail_eligible"] and "grid_drawn" not in meta
    z = int(meta["scale_xy"][0])
    with Image.open(path) as source:
        src = np.asarray(source.crop(meta["box"])).astype(np.int16)
    assert (pixels(data)[::z, ::z] == src).all()                    # exactly the source pixels, magnified
    with pytest.raises(ValueError, match="one of tile_id, box or cells"):
        b.view(sid, box=[0, 0, 10, 10], cells="A1")
    _, meta, _, _ = b.view(sid, cells="A1", grid="2x2", ruler=False)   # a grid in the call names its own cells
    assert meta["core"] == [0, 0, 600, 400] and meta["grid_drawn"] == "2x2" and not meta["detail_eligible"]
    assert b.get(sid).grid["spec"] == "2x2"
    _, meta, _, _ = b.view(sid, cells="A1", grid=100, ruler=False)  # a coordinate grid names no cells: the last cell grid
    assert meta["cell_grid"] == "2x2" and b.get(sid).grid["spec"] == "2x2"


def test_a_gridded_view_never_counts_as_a_clean_look(tmp_path):
    b = Workbench()
    sid = b.open(noisy(tmp_path / "n.png", (500, 300)))["session"]
    _, meta, _, _ = b.view(sid, ruler=False, grid="auto")
    result = b.note(sid, meta["id"], "Random colour noise under a 3x2 grid of dashed lines.")
    assert not result["counts_for_detail"] and result["coverage"]["detail_observed_fraction"] == 0
    report = b.report(sid)
    assert report["status"] == "INCOMPLETE" and report["coverage"]["pending_tiles"] == ["r0c0"]
    assert "+ grid 3x2 [0, 0, 500, 300] @" in report["handoff_markdown"] and "(aid)" in report["handoff_markdown"]
    _, clean, _, _ = b.view(sid, ruler=False)
    b.note(sid, clean["id"], "Random colour noise, the same picture without the grid.")
    assert b.report(sid)["status"] == "COMPLETE"


def test_grid_views_cannot_be_ui_evidence_and_the_gate_still_passes_on_clean_views(ui_captures):
    b = Workbench()
    path = str(ui_captures / "window-scene.png")
    look.look(b, [path], profile="ui", question="Is the header intact?", checks=[], text_lines=0, grid="auto")
    sid = next(iter(b.sessions))
    views = b.get(sid).views
    grid_view = next(v for v in views.values() if v.get("grid_drawn"))
    assert not grid_view["detail_eligible"]
    note = "The Garden title bar sits above the tab strip."
    results = dict.fromkeys(wb.PROFILES["ui"], "pass")
    with pytest.raises(ValueError, match="native view id"):
        b.note(sid, None, note, checklist_results=results,
               ui_evidence_by_item={"sprites": f"{grid_view['id']} Close icon has crisp edges under the grid"})
    look.look(b, [sid], cells=["A1"], checks=[], text_lines=0)       # a clean magnified cell zoom
    zoom = next(v for v in b.get(sid).views.values() if v.get("cells") == "A1")
    assert zoom["detail_eligible"] and min(zoom["scale_xy"]) > 1
    clean = next(v for v in b.get(sid).views.values() if v["kind"] == "overview" and v["detail_eligible"])
    evidence = {"sprites": f"{zoom['id']} Close icon has crisp edges", "containment": f"{clean['id']} Title stays inside the frame",
                "siblings": f"{clean['id']} All three tabs match in height",
                "clearance": f"{clean['id']} Neighbour HUD outside this crop"}
    b.note(sid, None, note, checklist_results=results, ui_evidence_by_item=evidence)
    report = b.report(sid)
    assert report["status"] == "COMPLETE" and report["ui_gate"] == "PASS"


def test_the_cell_grid_survives_a_restart(tmp_path):
    state = tmp_path / "state"
    b = Workbench(str(state))
    sid = b.open(noisy(tmp_path / "n.png", (800, 600)))["session"]
    b.view(sid, grid="4x2", ruler=False)
    _, meta, _, _ = Workbench(str(state)).view(sid, cells="D2", ruler=False)
    assert meta["core"] == [600, 300, 800, 600]
    ledger = json.loads((state / f"{sid}.json").read_text(encoding="utf-8"))
    del ledger["grid"]                                              # a ledger written before grids existed
    (state / f"{sid}.json").write_text(json.dumps(ledger), encoding="utf-8")
    with pytest.raises(ValueError, match="cell grid"):
        Workbench(str(state)).view(sid, cells="D2")


def test_cells_follow_exif_orientation(tmp_path):
    raw = Image.new("RGB", (80, 40), (200, 30, 30))
    ImageDraw.Draw(raw).rectangle([0, 0, 39, 39], fill=(30, 30, 200))
    exif = Image.Exif()
    exif[274] = 6                                                   # stored 80x40, shown 40x80 turned clockwise
    path = tmp_path / "turned.jpg"
    raw.save(path, quality=95, exif=exif)
    b = Workbench()
    sid = b.open(str(path))["session"]
    _, meta, data, _ = b.view(sid, grid="auto", ruler=False)
    assert meta["grid_drawn"] == "2x3" and b.get(sid).grid["xs"] == [0, 20, 40] and b.get(sid).grid["ys"][-1] == 80
    _, meta, data, _ = b.view(sid, cells="A3", ruler=False)
    assert meta["core"] == [0, 53, 20, 80] and meta["box"] == [0, 45, 28, 80]


# ---------------------------------------------------------------- lens_look

def menu(path, size=(900, 500)):
    im = Image.new("RGB", size, (24, 26, 32))
    d = ImageDraw.Draw(im)
    for n in range(3):
        d.rectangle([60, 60 + n * 70, 319, 107 + n * 70], fill=(52, 60, 80))
    im.save(path)
    return str(path)


def badge(path):
    """An asset picture find= recognises: a yellow disc with a bar on red."""
    im = Image.new("RGB", (48, 48), (200, 40, 40))
    d = ImageDraw.Draw(im)
    d.ellipse([6, 6, 41, 41], fill=(250, 220, 60))
    d.rectangle([20, 12, 27, 35], fill=(30, 30, 120))
    im.save(path)
    return im


def test_look_pairs_the_gridded_picture_with_the_clean_one(tmp_path):
    b = Workbench()
    path = menu(tmp_path / "m.png")
    blocks = look.look(b, [path], grid="auto", checks=[], text_lines=0)
    text, pics = words(blocks), images(blocks)
    assert len(pics) == 2 and pics[0].size == pics[1].size
    assert "v001 whole picture at 1x (source = pixel)" in text
    assert "v002 the whole picture with grid 3x2 at 1x (source = pixel; an aid" in text and "judge pixels on v001" in text
    assert "GRID 3x2: columns A-C by rows 1-2" in text and "A [0,300)" in text
    clean = np.asarray(pics[0]).astype(np.int16)
    with Image.open(path) as source:
        assert (clean == np.asarray(source.convert("RGB"))).all()     # the clean picture is untouched
    blocks = look.look(b, [path], cells=["C2", "A1:B1"], checks=[], text_lines=0)
    text = words(blocks)
    assert "CELL C2 = [600, 250, 900, 500], shown with its margin as [575, 225, 900, 500]" in text
    assert "CELL A1:B1 = [0, 0, 600, 250], shown with its margin as [0, 0, 625, 275]" in text
    assert "v003 cells C2 [575, 225, 900, 500]" in text
    assert len(images(blocks)) == 2 and "GRID" not in text
    sid = next(iter(b.sessions))
    assert all(b.get(sid).views[v]["detail_eligible"] for v in ("v003", "v004"))


def test_look_refuses_cells_without_a_cell_grid(tmp_path):
    b = Workbench()
    path = menu(tmp_path / "m.png")
    with pytest.raises(ValueError, match="cell grid"):
        look.look(b, [path], cells=["B2"], checks=[])
    with pytest.raises(ValueError, match="cell grid"):
        look.look(b, [path], grid=100, cells=["B2"], checks=[])
    with pytest.raises(ValueError, match="list of cell names"):
        look.look(b, [path], grid="auto", cells="B2")
    with pytest.raises(ValueError, match="more than 16 crops"):
        look.look(b, [path], grid="auto", cells=["A1"] * 9, boxes=[[0, 0, 5, 5]] * 8)
    sid = next(iter(b.sessions))
    assert b.get(sid).views == {} and b.get(sid).grid is None


def test_look_grid_on_a_4k_picture_matches_the_clean_overview(tmp_path):
    b = Workbench()
    path = noisy(tmp_path / "big.png", (3840, 2160))
    blocks = look.look(b, [path], grid="auto", checks=[], text_lines=0)
    sid = next(iter(b.sessions))
    views = list(b.get(sid).views.values())
    overview, gridded = views[0], views[-1]
    assert overview["kind"] == "overview" and gridded["grid_drawn"] == "8x4"
    assert overview["scale_xy"] == gridded["scale_xy"] and overview["output_size"] == gridded["output_size"]
    assert len(images(blocks)) == len(views) and "below native" in words(blocks) and gridded["grid_untagged"] == []
    blocks = look.look(b, [sid], grid=10, checks=[], text_lines=0)  # too dense to draw: the clean look still comes
    text = words(blocks)
    assert re.search(r"Not drawn: grid 10px draws lines \d delivered px apart .*a step of at least \d\d px", text)
    assert "with grid" not in text and len(images(blocks)) == len(b.get(sid).views) - len(views)


def test_look_leaves_the_grid_out_without_room_for_both(tmp_path, monkeypatch):
    """Two pictures per image at most, one of them the sheet of findings: the clean picture keeps the other."""
    monkeypatch.setattr(look, "MAX_PICTURES", 2)
    b = Workbench()
    path = tmp_path / "w.png"
    im = Image.new("RGB", (900, 500), (24, 26, 32))
    ImageDraw.Draw(im).text((84, 71), "Quit to Desktop", font=look.detectors._font(20), fill=(84, 92, 112))
    im.save(path)
    blocks = look.look(b, [str(path)], grid="auto", text_lines=0)
    text = words(blocks)
    assert "magnified findings" in text and "v001 whole picture" in text and len(images(blocks)) == 2
    assert "GRID 3x2: columns A-C" in text
    assert "Not drawn: no room beside the clean pictures; lens_view(session, grid='3x2') shows it." in text
    assert "with grid" not in text
    assert b.get(next(iter(b.sessions))).grid["spec"] == "3x2"


def test_look_with_find_still_delivers_the_grid(tmp_path):
    b = Workbench()
    path = menu(tmp_path / "m.png")
    blocks = look.look(b, [path], grid="3x2", find=["nothing here"], text_lines=0)
    assert "with grid 3x2" in words(blocks)


# ---------------------------------------------------------------- MCP and CLI

def test_mcp_grid_and_cells_over_stdio(tmp_path):
    path = menu(tmp_path / "m.png")

    async def body(client):
        tools = {t.name: t for t in (await client.list_tools()).tools}
        for tool in ("lens_look", "lens_view"):
            spec = tools[tool].input_schema["properties"]["grid"]
            assert {"string", "integer"} <= {t.get("type") for t in spec["anyOf"]}, spec
        cells = tools["lens_look"].input_schema["properties"]["cells"]["anyOf"][0]
        assert cells["items"]["pattern"].startswith("^") and cells["maxItems"] == 16
        looked = await client.call_tool("lens_look", {"images": [path], "grid": "auto", "checks": [],
                                                      "text_lines": 0})
        assert not looked.is_error and [c.type for c in looked.content] == ["text", "image", "image", "text"]
        assert "GRID 3x2" in looked.content[0].text
        bad = await client.call_tool("lens_look", {"images": [path], "cells": ["B9x"]})
        assert bad.is_error
        for wrong in (True, False, 100.0):                          # no quiet bool or float: false is not step 0
            bad = await client.call_tool("lens_view", {"session": path, "grid": wrong})
            assert bad.is_error and "grid" in bad.content[0].text, wrong
        view = await client.call_tool("lens_view", {"session": path, "cells": "c2"})
        assert not view.is_error, view.content[0].text
        meta = json.loads(view.content[0].text)
        assert meta["cells"] == "C2" and meta["core"] == [600, 250, 900, 500] and meta["detail_eligible"]
        view = await client.call_tool("lens_view", {"session": path, "grid": 100})
        meta = json.loads(view.content[0].text)
        assert meta["grid_drawn"] == "100px" and "GRID every 100 px" in meta["grid"] and meta["detail_eligible"] is False
        px = Image.open(io.BytesIO(base64.b64decode(view.content[1].data)))
        assert px.size == (900, 500)

    params = StdioServerParameters(command=sys.executable, args=["-B", "-m", "vision_lens.server"],
                                   env={"VISION_LENS_STATE": "off"})

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                await body(client)
    asyncio.run(run())


def run_cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", *map(str, args)], capture_output=True,
                          text=True)


def test_cli_look_and_view_take_grids_and_cells(tmp_path):
    path = menu(tmp_path / "m.png")
    out = run_cli("look", path, "--grid", "auto", "--cell", "B1", "--cell", "a2:b2", "--text-lines", "0",
                  "-o", tmp_path / "look")
    assert out.returncode == 0, out.stderr
    assert "CELL B1 = [300, 0, 600, 250]" in out.stdout and "CELL A2:B2 = [0, 250, 600, 500]" in out.stdout
    assert "with grid 3x2" in out.stdout and len(list((tmp_path / "look").glob("picture-*.png"))) == 3
    out = run_cli("view", path, "--no-ruler", "--grid", "100", "-o", tmp_path / "g.png")
    assert out.returncode == 0, out.stderr
    receipt = json.loads(out.stdout)
    with Image.open(tmp_path / "g.png") as drawn:
        assert receipt["grid_drawn"] == "100px" and not receipt["detail_eligible"] and drawn.size == (900, 500)
    out = run_cli("view", path, "--grid", "3x2", "--cells", "C1", "-o", tmp_path / "c.png")
    assert out.returncode == 0 and json.loads(out.stdout)["core"] == [600, 0, 900, 250]
    out = run_cli("look", path, "--cell", "B1")
    assert out.returncode != 0 and "cell grid" in out.stderr and "Traceback" not in out.stderr


def test_tags_that_do_not_fit_are_counted_not_listed_at_length(tmp_path):
    b = Workbench()
    sid = b.open(noisy(tmp_path / "n.png", (520, 520)))["session"]
    _, meta, _, _ = b.view(sid, ruler=False, grid="26x26", zoom=1)  # 20 px cells: most tags need more room
    assert len(meta["grid_untagged"]) == 24 and meta["grid_untagged_more"] > 500
    assert "A1" not in meta["grid_untagged"]                        # the edge column has room without a line before it


# ---------------------------------------------------------------- the grid never displaces or replaces a clean view

def test_the_grid_takes_only_a_place_the_clean_views_leave(tmp_path):
    b = Workbench()
    path = noisy(tmp_path / "n.png", (900, 500))
    every = [f"{gridlines.column(c)}{r}" for c in range(8) for r in (1, 2)]
    blocks = look.look(b, [path], grid="8x2", cells=every, checks=[], text_lines=0)
    text = words(blocks)
    assert len(images(blocks)) == 16 and "Not delivered" not in text and "with grid" not in text
    assert "Not drawn: no room beside the clean pictures" in text and text.count("shown with its margin") == 16
    paths = [menu(tmp_path / f"p{n}.png", (1920, 1080)) for n in range(5)]
    blocks = look.look(Workbench(), paths, grid="auto", checks=[], text_lines=0)
    text = words(blocks)                    # 3 places each: overview and 2 native parts; the last one has room left
    assert "For native pixels" not in text and text.count("part [") == 10 and "Not delivered" not in text
    assert text.count("Not drawn: no room beside the clean pictures") == 4 and text.count("with grid 6x3") == 1


def test_no_gridded_picture_without_a_clean_one(tmp_path, monkeypatch):
    b = Workbench()
    path = menu(tmp_path / "m.png")
    with Image.open(path) as page:
        page.load()
        page.paste(badge(tmp_path / "badge.png"), (600, 300))
        page.save(path)
    blocks = look.look(b, [path], grid="auto", find=[str(tmp_path / "badge.png")], text_lines=0)
    text = words(blocks)                                            # asked where, answered from close by: no clean whole
    assert "with grid" not in text and "it comes only beside a clean picture, and this reply has none" in text
    monkeypatch.setattr(wb, "MAX_REPLY_BYTES", 120_000)
    blocks = look.look(Workbench(), [noisy(tmp_path / "n.png", (900, 500))], grid="4x2", cells=["A1:D2"], checks=[],
                       text_lines=0)
    text = words(blocks)
    assert images(blocks) == [] and "with grid" not in text
    assert "Not delivered: cells A1:D2 (" in text and "CELL A1:D2 = [0, 0, 900, 500], not delivered" in text
    assert "its clean picture was not delivered, and a gridded one never comes in its place" in text


def test_a_grid_the_image_cannot_take_leaves_the_clean_look_alone(tmp_path):
    b = Workbench()
    icon, page = flat(tmp_path / "icon.png", (12, 12), (200, 40, 40)), menu(tmp_path / "m.png")
    blocks = look.look(b, [icon, page], grid="auto", checks=[], text_lines=0)
    text = words(blocks)
    assert "FAILED" not in text and "GRID not drawn: a 12x12 image is too small for a cell grid" in text
    assert "with grid 3x2" in text and len(images(blocks)) == 3
    icon_sid = next(sid for sid, s in b.sessions.items() if s.source["width"] == 12)
    assert b.get(icon_sid).grid is None
    with pytest.raises(ValueError, match="too small"):
        look.look(b, [icon], grid="auto", cells=["A1"], checks=[])     # cells need the grid: no quiet fallback
    with pytest.raises(ValueError, match="1 to 26"):
        look.look(b, [icon, page], grid="0x3", checks=[])              # no picture takes this: the call fails


def test_nothing_fits_is_said_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(look, "MAX_PICTURES", 2)
    b = Workbench()
    path = tmp_path / "w.png"
    im = Image.new("RGB", (900, 500), (24, 26, 32))
    ImageDraw.Draw(im).text((84, 71), "Quit to Desktop", font=look.detectors._font(20), fill=(84, 92, 112))
    im.paste(badge(tmp_path / "badge.png"), (600, 300))
    im.save(path)
    blocks = look.look(b, [str(path)], find=[str(tmp_path / "badge.png")], checks=["contrast"], grid="auto",
                       text_lines=0)
    text = words(blocks)
    assert "Not delivered for lack of room (pass them in another call): the whole picture" in text
    assert "with grid" not in text
