"""lens_scan red-green: every detector catches a planted defect and stays quiet on its clean twin; pending
candidates, per-consumer budgets, checklists and boilerplate notes gate the report status."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from vision_lens import scan  # noqa: E402
from vision_lens import workbench as wb  # noqa: E402
from vision_lens.workbench import Workbench  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONT = scan._font(18)


def found(image, checks, **kw):
    return scan.run(image, [0, 0, *image.size], checks=checks, control=False, **kw)["candidates"]


def blocking(cands, check=None):
    return [c for c in cands if c["severity"] in ("high", "medium") and (check is None or c["check"] == check)]


def hits(cands, check, box):
    return [c for c in blocking(cands, check) if scan._boxes_intersect(c["box"], box)]


# ---------------------------------------------------------------- planted fixtures (also the positive control)

@pytest.mark.parametrize("check", ["clipping", "overlap", "contrast", "alignment", "artifacts", "blank"])
def test_planted_fixture_caught_and_clean_twin_quiet(check):
    bad, clean, box = scan.control_fixtures()[check]
    assert hits(found(bad, [check]), check, box), f"{check}: planted defect missed"
    assert not blocking(found(clean, [check])), f"{check}: false positive on the clean twin"


def test_positive_control_reports_every_ran_check():
    pc = scan.positive_control(("clipping", "overlap", "contrast", "alignment", "artifacts", "blank"))
    assert pc["ok"] and set(pc["checks"]) == {"clipping", "overlap", "contrast", "alignment", "artifacts", "blank"}


def test_positive_control_fails_when_a_detector_goes_blind(monkeypatch):
    monkeypatch.setitem(scan.DETECTORS, "contrast", lambda ctx, boxes=(): [])
    scan.positive_control.cache_clear()
    try:
        pc = scan.positive_control(("contrast",))
        assert not pc["ok"] and pc["checks"]["contrast"] == {"planted_caught": False, "clean_quiet": True}
    finally:
        scan.positive_control.cache_clear()


# ---------------------------------------------------------------- D1 clipping

def label(text, xy, size=(320, 100), bg=(250, 250, 250), fg=(20, 20, 20)):
    im = Image.new("RGB", size, bg)
    ImageDraw.Draw(im).text(xy, text, font=FONT, fill=fg)
    return im


def test_clipping_text_running_off_the_image_border():
    bad = label("Inventory", (270, 40))            # runs off the right edge
    clean = label("Inventory", (200, 40))
    assert hits(found(bad, ["clipping"]), "clipping", [300, 30, 320, 70])
    assert not blocking(found(clean, ["clipping"]))


def test_clipping_text_cut_by_a_panel_bottom():
    def make(cut):
        im = Image.new("RGB", (300, 140), (236, 236, 236))
        ImageDraw.Draw(im).rectangle([30, 20, 269, 69], fill=(40, 44, 52))
        layer = Image.new("RGB", im.size, (40, 44, 52))
        ImageDraw.Draw(layer).text((60, 54 if cut else 35), "Quest log", font=FONT, fill=(250, 250, 250))
        im.paste(layer.crop((31, 21, 269, 69)), (31, 21))
        return im
    assert hits(found(make(True), ["clipping"]), "clipping", [60, 50, 160, 70])
    assert not blocking(found(make(False), ["clipping"]))


# ---------------------------------------------------------------- D2 overlap

def test_overlap_of_two_labels_and_its_stacked_twin():
    def pair(y):
        im = label("Inventory full", (40, 30))
        ImageDraw.Draw(im).text((70, y), "Old Moss", font=FONT, fill=(20, 20, 20))
        return im
    assert hits(found(pair(37), ["overlap"]), "overlap", [40, 30, 200, 60])
    assert not blocking(found(pair(62), ["overlap"]))


def test_overlap_label_crossing_an_element_edge():
    def make(cross):
        im = Image.new("RGB", (320, 140), (250, 250, 250))
        d = ImageDraw.Draw(im)
        d.rectangle([150, 10, 300, 130], fill=(250, 250, 250), outline=(30, 30, 30), width=2)
        d.text((100 if cross else 20, 60), "Overflowing", font=FONT, fill=(20, 20, 20))
        return im
    assert hits(found(make(True), ["overlap"]), "overlap", [100, 55, 210, 85])
    assert not blocking(found(make(False), ["overlap"]))


def badge_over_label(gap):
    """A dark label and a filled pill badge with its own text on the same rows. gap < 0: the badge covers the label's
    last letters; gap >= 0: that many px of the label's own background stand between them."""
    im = Image.new("RGB", (420, 100), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((30, 38), "Team plan", font=FONT, fill=(29, 35, 51))
    end = 30 + int(d.textlength("Team plan", font=FONT))
    left = end + gap
    d.rounded_rectangle([left, 32, left + 128, 64], radius=16, fill=(79, 91, 213))
    d.text((left + 14, 38), "Most popular", font=FONT, fill=(255, 255, 255))
    return im, [30, 34, left + 128, 64]


@pytest.mark.parametrize("gap", [-24, -12])
def test_overlap_label_covered_by_a_badge(gap):
    im, box = badge_over_label(gap)
    covered = [c for c in hits(found(im, ["overlap"]), "overlap", box) if c.get("evidence", {}).get("kind") == "covered"]
    assert covered and "Most" in covered[0]["text"]


def test_overlap_label_covered_by_a_badge_read_as_two_lines():
    """DirectML reads the demo's "Team plan" under its badge as two lines, "Tear" reaching 9 px into the badge (CPU
    reads one line). The badge pixels inside that short label's box outnumber its letters: they are the surface, not
    the label's ink colour."""
    im = Image.open(Path(__file__).resolve().parents[1] / "docs" / "demo" / "pricing.png").convert("RGB")
    lines = [{"box": [502, 279, 551, 302], "text": "Tear", "confidence": 0.994},
             {"box": [542, 278, 638, 300], "text": "Most popular", "confidence": 1.0}]
    covered = [c for c in found(im, ["overlap"], lines=lines) if c.get("evidence", {}).get("kind") == "covered"]
    assert covered and covered[0]["severity"] == "high" and "Most popular" in covered[0]["text"]


@pytest.mark.parametrize("gap", [4, 10, 24])
def test_overlap_label_beside_a_badge_is_quiet(gap):
    im, _ = badge_over_label(gap)
    assert not blocking(found(im, ["overlap"]))


def test_overlap_is_quiet_for_a_label_cut_by_its_own_button_beside_another_button():
    """2026-12-13: a label clipped by its filled button met the white page, which the next ghost button also stands
    on; the clipping is the defect, nothing covers the label."""
    im = Image.new("RGB", (520, 100), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([20, 30, 140, 70], radius=8, fill=(79, 91, 213))
    layer = Image.new("RGB", im.size, (79, 91, 213))
    ImageDraw.Draw(layer).text((40, 40), "Start free trial", font=FONT, fill=(255, 255, 255))
    im.paste(layer.crop((28, 30, 140, 70)), (28, 30))
    d.rounded_rectangle([330, 30, 490, 70], radius=8, outline=(201, 205, 224), width=1)
    d.text((360, 40), "Talk to sales", font=FONT, fill=(29, 35, 51))
    cands = found(im, ["overlap", "clipping"])
    assert not [c for c in cands if c.get("evidence", {}).get("kind") == "covered"]
    assert hits(cands, "clipping", [120, 35, 141, 65])


def test_overlap_ignores_normal_mixed_case_text_with_descenders():
    im = label("Not chosen: gouache painting. Pretty, but it", (10, 40), size=(420, 100))
    assert not blocking(found(im, ["overlap"]))


@pytest.mark.skipif(not Path("C:/Windows/Fonts/segoeui.ttf").is_file(), reason="needs Segoe UI")
def test_overlap_is_not_seen_in_slanted_digits_beside_small_letters():
    """2026-12-11: the bars of "HP 77" were taken for a second line drawn above "wave 3"."""
    im = Image.new("RGB", (640, 90), (25, 30, 40))
    ImageDraw.Draw(im).text((40, 30), "HP 77   wave 3", font=ImageFont.truetype("segoeui.ttf", 22), fill=(230, 230, 230))
    assert not blocking(found(im, ["overlap"]))


def test_overlap_heading_over_a_panel_in_its_colour_does_not_touch_the_panel_text():
    """2026-12-14: a panel in a large heading's colour starts right under it on a busy scene. The heading's box reaches
    into the panel, whose solid rows outweighed the letters, so the heading's rows ran down to the panel's first line
    and the two lines were called touching or drawn over each other."""
    rng = np.random.default_rng(3)
    scene = Image.fromarray(rng.integers(40, 120, (220, 640, 3), dtype=np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    # 56 px: the CPU reader's box hugs a 60-64 px heading so tightly that the outlined-letter model takes its strokes
    # for an outline round the scene in its counters and refuses the line (docs/validation.md, known misses).
    for size, below in ((56, 8), (56, 4), (56, 6)):
        im = scene.copy()
        d = ImageDraw.Draw(im)
        d.text((60, 30), "Thornmother", font=scan._font(size), fill=(236, 214, 150))
        top = d.textbbox((60, 30), "Thornmother", font=scan._font(size))[3]
        d.rectangle([40, top, 600, top + 80], fill=(236, 214, 150))
        d.text((60, top + below), "Phase 3: the moth returns", font=FONT, fill=(40, 30, 20))
        assert not blocking(found(im, ["overlap"])), (size, below)
        heading = [ln for ln in scan.Ctx(im, [0, 0, *im.size], scan.read_lines(im, [0, 0, *im.size])).lines
                   if ln.text == "Thornmother"]
        assert heading and heading[0].tight[3] <= top + 1, (size, below, heading and heading[0].tight)


def test_overlap_heading_on_a_narrower_light_panel_does_not_touch_the_panel_text():
    """A light panel that starts under a heading but spans a third of it (a tooltip over a title) fills only part of
    each row the heading's box reaches into, so no row is inked end to end; its long runs of ink still outweighed the
    letters and ran the rows the heading's letters fill down to the panel's text."""
    rng = np.random.default_rng(5)
    scene = Image.fromarray(rng.integers(8, 30, (220, 760, 3), dtype=np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    for size, gap in ((56, 0), (56, 1), (64, 0), (64, 1)):
        im = scene.copy()
        d = ImageDraw.Draw(im)
        bottom = d.textbbox((40, 30), "TheHollowVale", font=scan._font(size))[3]
        d.text((40, 30), "TheHollowVale", font=scan._font(size), fill=(242, 236, 222), stroke_width=1,
               stroke_fill=(242, 236, 222))
        d.rectangle([50, bottom + gap, 200, bottom + 70], fill=(228, 231, 240))
        d.text((70, bottom + gap + 16), "Hold F to mount", font=FONT, fill=(50, 52, 60))
        d.text((208, bottom + gap + 20), "ASSET KITS  DEV TOOLS", font=FONT, fill=(214, 180, 110))
        assert not blocking(found(im, ["overlap"])), (size, gap)
        heading = [ln for ln in scan.Ctx(im, [0, 0, *im.size], scan.read_lines(im, [0, 0, *im.size])).lines
                   if ln.text.startswith("TheHollow")]
        assert heading and heading[0].letter_body[1] <= bottom + 1, (size, gap, heading and heading[0].letter_body)


# ---------------------------------------------------------------- outlined game text, synthetic
# A light fill inside a 1 px dark outline, drawn without antialiasing as pixel fonts are. Each defect has its clean twin.

def outlined(d, xy, text, size=14):
    d.fontmode = "1"
    d.text(xy, text, font=scan._font(size), fill=(250, 246, 230), stroke_width=1, stroke_fill=(0, 0, 0))
    return d.textbbox(xy, text, font=scan._font(size), stroke_width=1)


def kinds(cands, check):
    return {(c.get("evidence") or {}).get("kind") for c in blocking(cands, check)}


def test_clipping_outlined_letters_cut_by_a_flat_surface():
    """A clip leaves no edge of its own on outlined letters: their fill meets what lies beyond with no outline."""
    def make(cut):
        im = Image.new("RGB", (360, 90), (122, 96, 60))
        d = ImageDraw.Draw(im)
        b = outlined(d, (30, 30), "Strengthen the sword")[3]
        if cut:
            d.rectangle([0, b - 4, im.width, im.height], fill=(46, 70, 104))
        return im
    assert "bare_fill" in kinds(found(make(True), ["clipping"]), "clipping")
    assert not blocking(found(make(False), ["clipping"]))


def test_clipping_outlined_title_with_its_feet_under_an_element_edge():
    """A window drawn over a title's lower half: its top edge, as dark as the letters' outline, runs through the letters
    and their gaps, so their fill meets an outline-dark row and the bare-fill test cannot see the cut. Letters that only
    stand on such an edge keep their feet."""
    def make(edge):
        im = Image.new("RGB", (460, 90), (122, 96, 60))
        d = ImageDraw.Draw(im)
        _, t, _, b = outlined(d, (30, 30), "The Legend of Grey Peaks", size=16)
        if edge is not None:
            y = {"through": b - (b - t) // 2, "under": b + 1}[edge]
            d.rectangle([0, y, im.width, im.height], fill=(58, 52, 46))
            d.line([0, y, im.width, y], fill=(8, 8, 8))
        return im
    assert "hidden_feet" in kinds(found(make("through"), ["clipping"]), "clipping")
    assert not blocking(found(make("under"), ["clipping"]))
    assert not blocking(found(make(None), ["clipping"]))


def test_clipping_outlined_block_on_its_containers_left_edge_has_no_margin():
    """Left-aligned lines start on one edge by design; a block that starts on its container's edge lacks a margin."""
    def make(flush):
        im = Image.new("RGB", (420, 140), (40, 44, 52))
        d = ImageDraw.Draw(im)
        d.rectangle([40, 20, 300, 120], fill=(90, 80, 70), outline=(200, 180, 120))
        layer = Image.new("RGB", (600, 140), (90, 80, 70))
        for i, word in enumerate(["Skills", "Rewards", "Honor"]):
            outlined(ImageDraw.Draw(layer), (36 if flush else 50, 32 + i * 26), word)
        im.paste(layer.crop((41, 21, 300, 120)), (41, 21))
        return im
    assert "block_flush" in kinds(found(make(True), ["clipping"]), "clipping")
    assert not blocking(found(make(False), ["clipping"]))


def test_overlap_outlined_label_wider_than_its_button():
    """A label wider than its button runs under the button's rounded ends, past the straight part of its border."""
    def make(over):
        im = Image.new("RGB", (360, 80), (135, 128, 118))
        d = ImageDraw.Draw(im)
        l, t, r, b = d.textbbox((0, 0), "Strengthen Armor", font=scan._font(14), stroke_width=1)
        rad = (b - t + 5) // 2
        d.rounded_rectangle([100 + over - rad, 27, 100 + r - l - over + rad, 32 + b - t], radius=rad,
                            fill=(150, 150, 150), outline=(220, 190, 80))
        outlined(d, (100 - l, 30 - t), "Strengthen Armor")
        return im
    assert "too_wide" in kinds(found(make(10), ["overlap"]), "overlap")
    assert not blocking(found(make(-8), ["overlap"]))


def test_overlap_outlined_value_drawn_across_its_fields_border():
    """A value too wide for its field: its first figure stands on the field's left border, which shows between the
    strokes and runs on above and below them."""
    def make(x):
        im = Image.new("RGB", (300, 80), (40, 44, 52))
        d = ImageDraw.Draw(im)
        d.rectangle([120, 22, 200, 54], fill=(52, 44, 36), outline=(150, 130, 90))
        outlined(d, (x, 29), "150", size=16)
        return im
    assert kinds(found(make(116), ["overlap"]), "overlap") & {"over_edge", "over_border"}
    assert not blocking(found(make(126), ["overlap"]))


# ---------------------------------------------------------------- D3 contrast

def test_contrast_large_text_uses_the_large_threshold():
    big = scan._font(30)
    im = Image.new("RGB", (360, 100), (255, 255, 255))
    ImageDraw.Draw(im).text((20, 30), "Settings", font=big, fill=(130, 130, 130))   # about 3.9:1
    assert not blocking(found(im, ["contrast"]))
    near = found(label("Settings menu", (20, 40), bg=(255, 255, 255), fg=(130, 130, 130)), ["contrast"])
    assert [c["severity"] for c in near] == ["low"]        # just short of 4.5:1: listed, not a verdict to settle
    small = label("Settings menu", (20, 40), bg=(255, 255, 255), fg=(160, 160, 160))     # 2.6:1
    assert hits(found(small, ["contrast"]), "contrast", [20, 35, 160, 65])


def test_contrast_partial_washout_is_found_at_its_weakest_window():
    im = Image.new("RGB", (420, 100), (40, 40, 40))
    arr = np.asarray(im).copy()
    arr[:, 150:] = (200, 200, 200)                   # bright patch behind the right half of the line
    im = Image.fromarray(arr)
    ImageDraw.Draw(im).text((20, 40), "Health 87/100 Stamina 40/100", font=FONT, fill=(235, 235, 235))
    cands = blocking(found(im, ["contrast"]), "contrast")
    assert cands and cands[0]["evidence"]["weakest_window"][2] > 150 and cands[0]["box"][2] > 150
    assert cands[0]["evidence"]["ratio"] < 1.6
    clean = label("Health 87/100 Stamina 40/100", (20, 40), size=(420, 100), bg=(40, 40, 40), fg=(235, 235, 235))
    assert not blocking(found(clean, ["contrast"]))


def test_contrast_ratio_matches_wcag_reference_values():
    assert scan.contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert scan.contrast_ratio((118, 118, 118), (255, 255, 255)) == pytest.approx(4.54, abs=0.02)


# ---------------------------------------------------------------- D4 alignment

def test_alignment_uneven_gap_in_a_column():
    def make(bad):
        im = Image.new("RGB", (260, 300), (245, 245, 245))
        d = ImageDraw.Draw(im)
        y = 20
        for i in range(5):
            d.rectangle([40, y, 199, y + 31], fill=(60, 110, 200))
            y += 32 + (30 if bad and i == 2 else 12)
        return im
    cands = found(make(True), ["alignment"])
    assert any("gap" in c["summary"] for c in blocking(cands, "alignment"))
    assert not blocking(found(make(False), ["alignment"]))


def test_alignment_row_of_cards_with_one_top_edge_off():
    def make(bad):
        im = Image.new("RGB", (420, 160), (245, 245, 245))
        d = ImageDraw.Draw(im)
        for i in range(4):
            y = 40 + (3 if bad and i == 1 else 0)
            d.rectangle([20 + i * 100, y, 99 + i * 100, y + 69], fill=(200, 80, 60))
        return im
    assert hits(found(make(True), ["alignment"]), "alignment", [120, 43, 200, 113])
    assert not blocking(found(make(False), ["alignment"]))


HELP = ("When you strengthen an item, its level rises by one and its attributes improve. If the attempt fails, the item "
        "may lose a level or even break, so keep a clover in your bag to protect it. Clovers are sold by the merchant in "
        "the square and can also be won in events.")


def wrapped(text, width, font):
    lines = [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if font.getlength(trial) <= width or not lines[-1]:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


def test_alignment_paragraph_wrapped_twice_breaks_its_lines_early():
    """Help text hard-wrapped at one width and wrapped again at a narrower one leaves stubs: a line stops mid-sentence
    though the next word would fit. Wrapped once, each line stops where the next word would not fit. An alignment-only
    scan reads the text too (2026-12-14: it read none, so it never saw a paragraph)."""
    font = scan._font(16)

    def make(lines):
        im = Image.new("RGB", (560, 40 + 21 * len(lines)), (236, 232, 220))
        d = ImageDraw.Draw(im)
        for i, line in enumerate(lines):
            d.text((20, 16 + i * 21), line, font=font, fill=(30, 28, 24))
        return im
    twice = [part for line in wrapped(HELP, 640, font) for part in wrapped(line, 500, font)]
    early = [c for c in blocking(found(make(twice), ["alignment"]), "alignment")
             if (c.get("evidence") or {}).get("kind") == "early_break"]
    assert early and len(early[0]["evidence"]["stubs"]) == 2, early
    assert not blocking(found(make(wrapped(HELP, 500, font)), ["alignment"]))


# ---------------------------------------------------------------- D5 artifacts

def texture(w=240, h=160, seed=5):
    return scan._smooth_noise(w, h, seed=seed)


def test_artifacts_magenta_threshold_is_twelve_pixels():
    rgb = texture()
    rgb[10:13, 10:14] = (255, 0, 255)               # 12 px
    assert hits(found(Image.fromarray(rgb.astype(np.uint8)), ["artifacts"]), "artifacts", [10, 10, 14, 13])
    rgb = texture()
    rgb[10:13, 10:13] = (255, 0, 255)               # 9 px
    rgb[10, 13] = (255, 0, 255)                     # 10 px: an isolated speck stays quiet
    rgb[11, 13] = (255, 0, 255)                     # 11 px
    assert not [c for c in found(Image.fromarray(rgb.astype(np.uint8)), ["artifacts"])
                if c["evidence"]["kind"] == "magenta"]


def test_artifacts_horizontal_seam():
    rgb = texture(160, 240, seed=11)
    rgb[120:] = np.clip(rgb[120:] - 35, 0, 255)
    cands = [c for c in found(Image.fromarray(rgb.astype(np.uint8)), ["artifacts"]) if c["evidence"]["kind"] == "seam"]
    assert cands and cands[0]["box"][1] <= 120 <= cands[0]["box"][3]
    assert not blocking(found(Image.fromarray(texture(160, 240, seed=11).astype(np.uint8)), ["artifacts"]))


def test_artifacts_zfight_interleave():
    rng = np.random.default_rng(3)
    rgb = texture(240, 160, seed=7)
    pick = rng.random((48, 64)) < 0.5
    patch = rgb[40:88, 60:124]
    patch[pick] = (200, 60, 40)
    patch[~pick] = (90, 200, 240)
    cands = [c for c in found(Image.fromarray(rgb.astype(np.uint8)), ["artifacts"]) if c["evidence"]["kind"] == "zfight"]
    assert cands and scan._boxes_intersect(cands[0]["box"], [60, 40, 124, 88])


# ---------------------------------------------------------------- D6 blank

def test_blank_flat_frame():
    cands = found(Image.new("RGB", (320, 180), (0, 0, 0)), ["blank"])
    assert cands and cands[0]["severity"] == "high" and cands[0]["evidence"]["kind"] == "flat_frame"


def test_blank_missing_texture_checker():
    rgb = texture(256, 192, seed=2)
    yy, xx = np.mgrid[0:64, 0:96]
    cell = ((yy // 8 + xx // 8) % 2).astype(bool)
    patch = np.where(cell[..., None], np.array([20, 20, 20]), np.array([200, 200, 200]))
    rgb[64:128, 80:176] = patch
    cands = [c for c in found(Image.fromarray(rgb.astype(np.uint8)), ["blank"]) if c["evidence"]["kind"] == "checker"]
    assert cands and cands[0]["severity"] == "high"


def test_blank_transparent_hole_but_not_a_sprite_border():
    rgba = np.zeros((160, 200, 4), np.uint8)
    rgba[..., :3] = texture(200, 160, seed=4).astype(np.uint8)
    rgba[..., 3] = 255
    rgba[50:110, 70:140, 3] = 0
    cands = found(Image.fromarray(rgba, "RGBA"), ["blank"])
    assert any(c["evidence"]["kind"] == "transparent_hole" for c in blocking(cands, "blank"))
    sprite = np.zeros((160, 200, 4), np.uint8)
    sprite[40:120, 50:150, :3] = 180
    sprite[40:120, 50:150, 3] = 255
    assert not [c for c in found(Image.fromarray(sprite, "RGBA"), ["blank"]) if c["evidence"]["kind"] == "transparent_hole"]


# ---------------------------------------------------------------- D7 triage and the driver

def test_triage_puts_the_defective_tile_first():
    rgb = np.full((600, 1300, 3), 235, np.float64)
    rgb[400:440, 1000:1100] = (255, 0, 255)
    im = Image.fromarray(rgb.astype(np.uint8))
    tiles = wb.tile_boxes(im.size, 640)
    res = scan.run(im, [0, 0, *im.size], tiles, control=False)
    owner = next(c["tile_id"] for c in res["candidates"] if c["check"] == "artifacts")
    assert res["tile_priority"][0] == owner


def test_scan_box_reports_source_coordinates_and_rejects_unknown_checks():
    bad, _, box = scan.control_fixtures()["artifacts"]
    big = Image.new("RGB", (600, 400), (128, 128, 128))
    big.paste(bad, (300, 200))
    region = [300, 200, 300 + bad.width, 200 + bad.height]
    res = scan.run(big.crop(region), region, checks=["artifacts"], control=False, image_size=big.size)
    assert any(c["box"] == [box[0] + 300, box[1] + 200, box[2] + 300, box[3] + 200] for c in res["candidates"])
    with pytest.raises(ValueError, match="unknown checks"):
        scan.normalize_checks(["clipping", "sharpness"])


# ---------------------------------------------------------------- session gating

@pytest.fixture
def defect_png(tmp_path):
    bad, _, _ = scan.control_fixtures()["clipping"]
    p = tmp_path / "defect.png"
    bad.save(p)
    return p


def test_pending_candidate_blocks_complete_until_viewed_and_noted(defect_png):
    w = Workbench()
    sid = w.open(str(defect_png))["session"]
    v = w.view(sid, tile_id="r0c0")[1]["id"]
    w.note(sid, v, "Dark settings panel; the word Settings runs to its right edge.")
    assert w.report(sid)["status"] == "COMPLETE"            # no scan yet: tiles alone
    res = w.scan(sid)
    assert res["positive_control_ok"] and res["pending_candidates"]
    rep = w.report(sid)
    assert rep["status"] == "INCOMPLETE" and rep["pending_candidates"]
    assert "candidate" in " ".join(rep["status_reasons"])
    cid = res["pending_candidates"][0]
    cbox = next(c["box"] for c in res["candidates"] if c["id"] == cid)
    aid = w.view(sid, box=cbox, enhance="autocontrast")[1]["id"]   # aids never clear a candidate
    w.note(sid, aid, "Autocontrast aid of the cut Settings label at the panel edge.")
    assert cid in w.report(sid)["coverage"]["pending_candidates"]
    vid = w.view(sid, box=cbox)[1]["id"]
    assert cid in w.report(sid)["pending_candidates"][0]["id"]      # delivered but not noted yet
    w.note(sid, vid, "Settings label is cut mid-glyph at the panel's right edge: real clipping.")
    rep = w.report(sid)
    assert rep["status"] == "COMPLETE" and rep["pending_candidates"] == []
    assert "Status: COMPLETE" in rep["handoff_markdown"] and "Detectors: 1 lens_scan" in rep["handoff_markdown"]


def test_large_candidate_is_cleared_by_the_union_of_native_views(tmp_path):
    p = tmp_path / "flat.png"
    Image.new("RGB", (1600, 900), (0, 0, 0)).save(p)
    w = Workbench()
    sid = w.open(str(p))["session"]
    res = w.scan(sid, checks=["blank"])
    assert res["pending_candidates"]
    for t in w.sessions[sid].tiles:
        vid = w.view(sid, tile_id=t["id"])[1]["id"]
        w.note(sid, vid, f"Tile {t['id']} is uniform pure black with no content at all.")
    rep = w.report(sid)
    assert rep["pending_candidates"] == [] and rep["status"] == "COMPLETE"


def test_failed_positive_control_keeps_the_report_incomplete(defect_png, monkeypatch):
    monkeypatch.setitem(scan.DETECTORS, "clipping", lambda ctx, boxes=(): [])
    scan.positive_control.cache_clear()
    try:
        w = Workbench()
        sid = w.open(str(defect_png))["session"]
        assert w.scan(sid, checks=["clipping"])["positive_control_ok"] is False
        v = w.view(sid, tile_id="r0c0")[1]["id"]
        w.note(sid, v, "Dark settings panel with a white label near its right edge.")
        rep = w.report(sid)
        assert rep["status"] == "INCOMPLETE" and "positive control" in " ".join(rep["status_reasons"])
    finally:
        scan.positive_control.cache_clear()


def test_full_frame_overview_note_does_not_clear_small_candidates(tmp_path):
    base = Image.fromarray(np.full((1080, 1920, 3), 235, np.uint8))
    ImageDraw.Draw(base).rectangle([900, 500, 915, 511], fill=(255, 0, 255))
    p = tmp_path / "hd_magenta.png"
    base.save(p)
    w = Workbench()
    sid = w.open(str(p), consumer="claude-5")["session"]
    res = w.scan(sid, checks=["artifacts"])
    cid = res["pending_candidates"][0]
    ov = w.view(sid)[1]
    assert ov["detail_eligible"] and ov["scale_xy"] == [1.0, 1.0]
    w.note(sid, ov["id"], "Whole 1080p frame at native scale: pale grey with one small magenta square.")
    rep = w.report(sid)
    assert rep["coverage"]["pending_tiles"] == [] and cid in rep["coverage"]["pending_candidates"]
    vid = w.view(sid, tile_id=w.sessions[sid].tiles[0]["id"])[1]["id"]
    w.note(sid, vid, "Top-left tile is flat pale grey; the magenta square is not in it.")
    assert cid in w.report(sid)["coverage"]["pending_candidates"]   # a focused view that misses the box
    box = next(c["box"] for c in res["candidates"] if c["id"] == cid)
    vid = w.view(sid, box=[box[0] - 40, box[1] - 40, box[2] + 40, box[3] + 40])[1]["id"]
    w.note(sid, vid, "Solid pure-magenta 16x12 block on grey: a missing-texture style artifact.")
    assert w.report(sid)["status"] == "COMPLETE"


def test_ocr_fragments_of_one_line_are_not_overlap():
    im = label("Target: web build, 1.8 m tall.", (20, 40), size=(420, 100))
    lines = [{"box": b, "text": t, "confidence": 0.95, "angle": 0.0}
             for b, t in (([20, 41, 200, 62], "Target: web build,"), ([185, 41, 280, 62], "1.8 m tall."))]
    assert not blocking(found(im, ["overlap"], lines=lines))


def test_alignment_ignores_unrelated_elements_at_similar_height():
    im = Image.new("RGB", (900, 200), (245, 245, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 42, 200, 75], fill=(220, 230, 250))    # a pill 2 px lower than unrelated elements
    for i, (w_, h_) in enumerate([(60, 120), (90, 30), (140, 80)]):
        d.rectangle([260 + i * 200, 40, 260 + i * 200 + w_, 40 + h_], fill=(90, 90, 90))
    assert not blocking(found(im, ["alignment"]))


# ---------------------------------------------------------------- consumer budgets

@pytest.fixture
def hd_png(tmp_path):
    p = tmp_path / "hd.png"
    Image.new("RGB", (1920, 1080), (30, 60, 90)).save(p)
    return p


@pytest.mark.parametrize("consumer", ["claude-5", "codex"])
def test_wide_consumers_get_1080p_overview_at_native_scale(hd_png, consumer):
    w = Workbench()
    info = w.open(str(hd_png), consumer=consumer)
    assert info["overview_scale"] == 1.0 and info["consumer"] == consumer
    img, meta, _, _ = w.view(info["session"])
    assert meta["scale_xy"] == [1.0, 1.0] and meta["detail_eligible"]
    assert wb.fits_budget(*img.size, consumer) and max(img.size) <= 2000


def test_strict_default_still_downscales_1080p(hd_png):
    w = Workbench()
    info = w.open(str(hd_png))
    assert info["consumer"] == "strict" and 0.7 < info["overview_scale"] < 0.75
    img, meta, _, _ = w.view(info["session"])
    assert wb.fits_budget(*img.size) and not meta["detail_eligible"]
    with pytest.raises(ValueError, match="consumer must be one of"):
        w.open(str(hd_png), consumer="gpt-9")


# ---------------------------------------------------------------- notes and checklists

@pytest.mark.parametrize("note", ["ok", "OK.", "Looks fine", "no issues", "LGTM!", "all good", "✓", "checked",
                                  "Looks good, no issues"])
def test_boilerplate_notes_are_rejected(hd_png, note):
    w = Workbench()
    sid = w.open(str(hd_png))["session"]
    v = w.view(sid, box=[0, 0, 100, 100])[1]["id"]
    with pytest.raises(ValueError, match="boilerplate"):
        w.note(sid, v, note)


@pytest.mark.parametrize("note", ["flat", "obs", "x", "first look", "Uniform dark blue-grey fill, no text or edges."])
def test_short_specific_or_legacy_notes_are_accepted(hd_png, note):
    w = Workbench()
    sid = w.open(str(hd_png))["session"]
    v = w.view(sid, box=[0, 0, 100, 100])[1]["id"]
    assert w.note(sid, v, note)["notes_on_view"] == 1


def test_profile_checklist_must_be_answered(hd_png):
    w = Workbench()
    info = w.open(str(hd_png), profile="ui", checklist=["logo visible"])
    sid, items = info["session"], info["checklist"]
    assert items[0] == "text clipping or truncation" and items[-1] == "logo visible"
    v = w.view(sid, box=[0, 0, 640, 640])[1]["id"]
    with pytest.raises(ValueError, match="must be one of"):
        w.note(sid, v, "Top-left corner is flat blue-grey.", checklist_results={"text contrast": "fine"})
    with pytest.raises(ValueError, match="not in this session's checklist"):
        w.note(sid, v, "Top-left corner is flat blue-grey.", checklist_results={"sharpness": "pass"})
    w.note(sid, v, "Top-left corner is flat blue-grey.", checklist_results={i: "n/a" for i in items[:-1]})
    rep = w.report(sid)
    assert rep["coverage"]["checklist_pending"] == ["logo visible"] and rep["status"] == "INCOMPLETE"
    w.note(sid, v, "No logo anywhere in this flat frame.", checklist_results={"logo visible": "fail"})
    assert w.report(sid)["coverage"]["checklist_pending"] == []
    plain = w.open(str(hd_png))["session"]
    pv = w.view(plain, box=[0, 0, 50, 50])[1]["id"]
    with pytest.raises(ValueError, match="no checklist"):
        w.note(plain, pv, "Flat blue-grey square.", checklist_results={"text contrast": "pass"})


# ---------------------------------------------------------------- CLI and stdio

def run_cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", *map(str, args)], capture_output=True,
                          text=True, timeout=120)


def test_cli_scan_exit_codes_red_green(tmp_path):
    bad, clean, _ = scan.control_fixtures()["contrast"]
    bp, cp = tmp_path / "bad.png", tmp_path / "clean.png"
    bad.save(bp)
    clean.save(cp)
    r = run_cli("scan", bp)
    assert r.returncode == 1 and "contrast" in r.stdout and "positive control ok" in r.stdout
    r = run_cli("scan", cp)
    assert r.returncode == 0, r.stdout + r.stderr
    r = run_cli("scan", bp, "--checks", "contrast", "--json")
    data = json.loads(r.stdout)
    assert r.returncode == 1 and data["exit_code"] == 1 and data["ran_checks"] == ["contrast"]
    r = run_cli("scan", bp, "--checks", "nope")
    assert r.returncode != 0 and "unknown checks" in r.stderr


def test_stdio_lens_scan_round_trip_and_errors(defect_png):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def body():
        params = StdioServerParameters(command=sys.executable, args=["-B", "-m", "vision_lens.server"],
                                       env={"VISION_LENS_STATE": "off"})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                tools = {t.name: t for t in (await client.list_tools()).tools}
                assert "lens_scan" in tools and tools["lens_scan"].annotations.read_only_hint
                assert tools["lens_open"].input_schema["properties"]["consumer"]["enum"] == ["auto", "strict",
                                                                                             "claude-5", "codex"]
                sid = (await client.call_tool("lens_open", {"path": str(defect_png)})).structured_content["session"]
                res = await client.call_tool("lens_scan", {"session": sid})
                assert not res.is_error
                data = res.structured_content
                assert data["positive_control_ok"] and data["pending_candidates"]
                bad = await client.call_tool("lens_scan", {"session": "nope"})
                assert bad.is_error and "unknown session" in " ".join(c.text for c in bad.content)
                v = await client.call_tool("lens_view", {"session": sid, "box": [0, 0, 50, 50]})
                vid = json.loads(v.content[0].text)["id"]
                note = await client.call_tool("lens_note", {"session": sid, "view_id": vid, "observation": "ok"})
                assert note.is_error and "boilerplate" in " ".join(c.text for c in note.content)
                rep = await client.call_tool("lens_report", {"session": sid})
                assert rep.structured_content["status"] == "INCOMPLETE"
    asyncio.run(body())


# ---------------------------------------------------------------- cold-review regressions (2026-12-07)

def test_720p_overview_note_does_not_clear_candidates(tmp_path):
    base = Image.fromarray(np.full((720, 1280, 3), 235, np.uint8))
    ImageDraw.Draw(base).rectangle([300, 300, 315, 312], fill=(255, 0, 255))
    p = tmp_path / "hd720.png"
    base.save(p)
    w = Workbench()
    sid = w.open(str(p))["session"]                 # strict: 1280x720 overview is native 1.0x
    cid = w.scan(sid, checks=["artifacts"])["pending_candidates"][0]
    ov = w.view(sid)[1]
    assert ov["detail_eligible"]
    w.note(sid, ov["id"], "Whole 720p frame, pale grey with a small magenta square left of centre.")
    assert cid in w.report(sid)["coverage"]["pending_candidates"]


def test_clipping_ignores_text_one_pixel_short_of_the_border():
    im = label("Settings", (240, 40))
    end = int(np.nonzero((np.asarray(im.convert("L")) < 200).any(0))[0][-1]) + 1
    near = blocking(found(im.crop((0, 0, end + 1, im.height)), ["clipping"]))     # one clean column on the right
    assert [c["evidence"]["kind"] for c in near] == ["no_room"]                     # cramped, never reported as cut
    assert blocking(found(im.crop((0, 0, end - 5, im.height)), ["clipping"]), "clipping")


def test_alignment_single_linkage_finds_outliers_on_both_sides():
    im = Image.new("RGB", (260, 300), (245, 245, 245))
    d = ImageDraw.Draw(im)
    for i, x in enumerate([38, 40, 40, 40, 42]):
        d.rectangle([x, 20 + i * 52, x + 159, 20 + i * 52 + 31], fill=(60, 110, 200))
    lefts = sorted(c["box"][0] for c in blocking(found(im, ["alignment"]), "alignment") if "edge" in c["summary"])
    assert lefts == [38, 42]


def test_short_non_ascii_note_is_accepted(hd_png):
    w = Workbench()
    sid = w.open(str(hd_png))["session"]
    v = w.view(sid, box=[0, 0, 100, 100])[1]["id"]
    assert w.note(sid, v, "\u554f\u984c\u306a\u3057")["notes_on_view"] == 1


def test_cli_scan_empty_checks_is_an_error(tmp_path):
    p = tmp_path / "x.png"
    label("Settings", (20, 40)).save(p)
    r = run_cli("scan", p, "--checks", "")
    assert r.returncode != 0 and "unknown checks" in r.stderr


# ---------------------------------------------------------------- TVAJ polish regressions (2026-12-07)

@pytest.mark.parametrize("note", ["." * 25, "-" * 40, "!?!? ... ---- ____ ////"])
def test_long_wordless_punctuation_note_is_boilerplate(hd_png, note):
    w = Workbench()
    sid = w.open(str(hd_png))["session"]
    v = w.view(sid, box=[0, 0, 100, 100])[1]["id"]
    with pytest.raises(ValueError, match="boilerplate"):
        w.note(sid, v, note)


def test_tiny_region_where_no_detector_ran_fails_positive_control():
    res = scan.run(Image.new("RGB", (5, 5), (40, 40, 40)), [0, 0, 5, 5], checks=["clipping", "contrast"])
    assert res["ran_checks"] == [] and len(res["skipped_checks"]) == 2
    assert res["positive_control_ok"] is False
    assert res["positive_control"]["ok"] is False and res["positive_control"]["reason"] == "no detectors ran"
    big = scan.run(label("Settings", (240, 40)), [0, 0, 240, 40], checks=["clipping"])
    assert big["positive_control_ok"] is True and "reason" not in big["positive_control"]


def test_text_checks_are_reported_unchecked_when_the_reader_is_missing(defect_png, monkeypatch, capsys):
    from vision_lens import lens, reader

    def gone(*a, **k):
        raise reader.Unavailable("text model missing: run fetch_models.py")
    monkeypatch.setattr(scan, "read_lines", gone)
    w = Workbench()
    res = w.scan(w.open(str(defect_png))["session"], checks=["overlap", "clipping", "artifacts"])
    assert res["ran_checks"] == ["artifacts"]
    assert {sk["check"]: sk["reason"] for sk in res["skipped_checks"]} == dict.fromkeys(
        ["overlap", "clipping"], "text model missing: run fetch_models.py")
    with pytest.raises(SystemExit) as done:
        lens.main(["scan", str(defect_png), "--checks", "clipping"])
    assert done.value.code == 3 and "fetch_models.py" in capsys.readouterr().out      # never a clean 0


def test_report_says_no_detectors_ran_for_a_tiny_scan(hd_png):
    w = Workbench()
    sid = w.open(str(hd_png))["session"]
    res = w.scan(sid, checks=["clipping"], box=[0, 0, 5, 5])
    assert res["positive_control_ok"] is False and res["positive_control"]["reason"] == "no detectors ran"
    reasons = " ".join(w.report(sid)["status_reasons"])
    assert "no detectors ran" in reasons and "unreliable" not in reasons


def test_tiny_scan_alone_keeps_the_report_incomplete(hd_png):
    w = Workbench()
    sid = w.open(str(hd_png))["session"]
    for t in w.sessions[sid].tiles:
        w.note(sid, w.view(sid, tile_id=t["id"])[1]["id"], f"Tile {t['id']} is flat mid grey with no content.")
    assert w.report(sid)["status"] == "COMPLETE"            # baseline: tiles alone
    w.scan(sid, checks=["clipping", "contrast"], box=[0, 0, 5, 5])
    rep = w.report(sid)
    assert rep["status"] == "INCOMPLETE" and "no detectors ran" in " ".join(rep["status_reasons"])


def test_tiny_scan_is_superseded_by_a_later_covering_scan(hd_png):
    w = Workbench()
    sid = w.open(str(hd_png))["session"]
    for t in w.sessions[sid].tiles:
        w.note(sid, w.view(sid, tile_id=t["id"])[1]["id"], f"Tile {t['id']} is flat mid grey with no content.")
    w.scan(sid, checks=["clipping", "contrast"], box=[0, 0, 5, 5])
    narrow = w.scan(sid, checks=["clipping"])                 # covers the box but not every requested check
    assert narrow["positive_control_ok"] is True
    assert w.report(sid)["status"] == "INCOMPLETE"
    w.scan(sid, checks=["clipping", "contrast"], box=[100, 100, 400, 400])   # right checks, box misses [0,0,5,5]
    assert w.report(sid)["status"] == "INCOMPLETE"
    full = w.scan(sid, checks=["clipping", "contrast"])     # obeys "scan a larger box"
    assert full["positive_control_ok"] is True and not full["pending_candidates"]
    rep = w.report(sid)
    assert rep["status"] == "COMPLETE", rep["status_reasons"]
    assert "positive control ok" in rep["handoff_markdown"]


def test_real_positive_control_failure_is_not_cleared_by_a_later_scan(defect_png, monkeypatch):
    w = Workbench()
    sid = w.open(str(defect_png))["session"]
    monkeypatch.setitem(scan.DETECTORS, "clipping", lambda ctx, boxes=(): [])
    scan.positive_control.cache_clear()
    try:
        assert w.scan(sid, checks=["clipping"])["positive_control_ok"] is False
    finally:
        monkeypatch.undo()
        scan.positive_control.cache_clear()
    res = w.scan(sid, checks=["clipping"])
    assert res["positive_control_ok"] is True
    for cid in res["pending_candidates"]:
        cbox = next(c["box"] for c in res["candidates"] if c["id"] == cid)
        w.note(sid, w.view(sid, box=cbox)[1]["id"], "Settings label cut mid-glyph at the panel's right edge.")
    w.note(sid, w.view(sid, tile_id="r0c0")[1]["id"], "Dark settings panel with a white label near its right edge.")
    rep = w.report(sid)
    assert rep["status"] == "INCOMPLETE" and "unreliable" in " ".join(rep["status_reasons"])


def test_cli_tiny_scan_prints_the_positive_control_reason(defect_png):
    r = run_cli("scan", defect_png, "--box", "0,0,5,5", "--checks", "clipping")
    assert r.returncode == 3 and "no detectors ran" in r.stdout, r.stdout + r.stderr
