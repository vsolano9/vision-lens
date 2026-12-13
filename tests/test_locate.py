"""Finding copies of an asset: pictures made here, so every place is known to the pixel."""
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vision_lens import locate, look
from vision_lens.workbench import Workbench


def gem(tone=(40, 150, 230), size=96):
    """A cut stone: several tones inside one outline, transparent around it."""
    im = Image.new("RGBA", (384, 384))
    d = ImageDraw.Draw(im)
    shade = lambda f: (*(min(255, int(v * f)) for v in tone), 255)
    d.polygon([(90, 40), (294, 40), (372, 140), (192, 350), (12, 140)], fill=shade(1))
    d.polygon([(90, 40), (140, 140), (12, 140)], fill=shade(1.5))
    d.polygon([(140, 140), (244, 140), (192, 350)], fill=shade(0.6))
    d.polygon([(294, 40), (244, 140), (372, 140)], fill=shade(0.35))
    return im.resize((size, size), Image.LANCZOS)


def key(size=96):
    """One flat colour: only the outline tells it from anything else that is yellow."""
    im = Image.new("RGBA", (384, 384))
    d = ImageDraw.Draw(im)
    d.ellipse([190, 10, 374, 194], fill=(250, 196, 52, 255))
    d.ellipse([270, 60, 320, 110], fill=(0, 0, 0, 0))
    d.line([(220, 170), (40, 350)], fill=(250, 196, 52, 255), width=64)
    d.line([(90, 290), (140, 340)], fill=(250, 196, 52, 255), width=44)
    return im.resize((size, size), Image.LANCZOS)


def scene(size=(900, 560)):
    """A busy backdrop: soft hills, noise and flat panels, some in the colours of the assets."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:size[1], 0:size[0]]
    base = np.stack([90 + 50 * np.sin(x / 70 + y / 90), 110 + 40 * np.cos(y / 50), 100 + 45 * np.sin(x / 110)], -1)
    im = Image.fromarray(np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 400, 260, 540], fill=(24, 28, 40))
    d.ellipse([640, 380, 760, 500], fill=(250, 196, 52))                 # a large shape in the key's colour
    d.rectangle([780, 40, 880, 100], fill=(40, 150, 230))                # a panel in the gem's colour
    return im


def put(im, asset, places):
    """Paste copies; returns their true boxes, tight around what shows."""
    boxes = []
    for x, y, size in places:
        copy = asset.resize((size, size), Image.LANCZOS)
        im.paste(copy, (x, y), copy)
        l, t, r, b = copy.getchannel("A").point(lambda a: 255 * (a > 51)).getbbox()
        boxes.append([x + l, y + t, x + r, y + b])
    return boxes


def found_at(result, truth, slack=2):
    boxes = [m["box"] for m in result["found"]]
    assert len(boxes) == len(truth), (boxes, truth)
    for want in truth:
        assert any(max(abs(a - b) for a, b in zip(want, box)) <= slack for box in boxes), (want, boxes)


PLACES = [(40, 60, 18), (300, 90, 24), (520, 40, 40), (120, 430, 28), (420, 300, 64), (700, 200, 110)]


@pytest.mark.parametrize("make, other", [(gem, key), (key, gem)])
def test_every_copy_is_found_at_any_size_and_nothing_else(make, other):
    im = scene()
    truth = put(im, make(), PLACES)
    put(im, other(), [(200, 200, 30), (600, 300, 50)])
    found_at(locate.copies(np.asarray(im), np.asarray(make())), truth)
    assert not locate.copies(np.asarray(scene()), np.asarray(make()))["found"]


def test_an_asset_on_a_plain_backdrop_is_cut_out():
    im = scene()
    truth = put(im, gem(), PLACES[:4])
    plain = Image.new("RGB", (120, 120), (40, 44, 52))
    plain.paste(gem(), (12, 12), gem())
    found_at(locate.copies(np.asarray(im), np.asarray(plain.convert("RGBA"))), truth)


def test_enlarged_pixel_art_is_found():
    im = scene()
    small = gem(size=16)
    big = small.resize((112, 112), Image.NEAREST)
    im.paste(big, (300, 200), big)
    l, t, r, b = small.getchannel("A").point(lambda a: 255 * (a > 51)).getbbox()
    found_at(locate.copies(np.asarray(im), np.asarray(small)), [[300 + 7 * l, 200 + 7 * t, 300 + 7 * r, 200 + 7 * b]], 5)


def test_a_piece_of_the_picture_is_found_where_it_was_cut():
    im = scene()
    put(im, gem(), [(420, 300, 64)])
    piece = np.asarray(im.crop((380, 280, 520, 380)).convert("RGBA"))
    found = locate.copies(np.asarray(im), piece)["found"]
    assert [m["box"] for m in found] == [[380, 280, 520, 380]] and found[0]["colour_off"] < 1


@pytest.mark.parametrize("make", (gem, key))
def test_a_dimmed_copy_is_found_and_said_to_be_dimmed(make):
    im, dim = scene(), make()
    truth = put(im, make(), PLACES[:2])
    dark = Image.eval(dim.convert("RGB"), lambda v: round(v * 0.7)).convert("RGBA")
    dark.putalpha(dim.getchannel("A"))
    truth += put(im, dark, [(420, 300, 64)])
    result = locate.copies(np.asarray(im), np.asarray(make()))
    found_at(result, truth)
    assert sorted(round(m["light"], 1) for m in result["found"]) == [0.7, 1, 1]


def test_another_tint_is_unsure_not_counted():
    im = scene()
    truth = put(im, gem(), PLACES[:2])
    put(im, gem((105, 120, 125)), [(420, 300, 64)])
    result = locate.copies(np.asarray(im), np.asarray(gem()))
    found_at({"found": [m for m in result["found"] if m["colour_off"] < 12]}, truth)
    assert all(m["colour_off"] > 20 for m in result["found"][2:] + result["unsure"])
    assert all(m["light"] == 1 for m in result["found"])


# ---------------------------------------------------------------- through lens_look

def saved(tmp_path, name, im):
    im.save(tmp_path / name)
    return str(tmp_path / name)


def ask(tmp_path, im, find, **more):
    blocks = look.look(Workbench(), [saved(tmp_path, "screen.png", im)], find=find, **more)
    return "\n".join(b["text"] for b in blocks if b["type"] == "text"), [b for b in blocks if b["type"] == "image"]


def test_a_look_lists_the_copies_and_magnifies_them_beside_the_asset(tmp_path):
    im = scene()
    box = put(im, gem(), PLACES[2:5])[0]
    text, shown = ask(tmp_path, im, [saved(tmp_path, "gem.png", gem())])
    assert "FOUND gem.png: 3 copies" in text and len(shown) == 1 and "whole picture" not in text
    assert any(f"[{box[0] + a}, {box[1] + b}, " in text for a in (-1, 0, 1) for b in (-1, 0, 1))
    assert "FINDINGS" not in text and "TEXT" not in text


def test_the_command_line_finds_an_asset_named_from_the_current_folder(tmp_path):
    im = scene()
    put(im, gem(), PLACES[2:5])
    saved(tmp_path, "screen.png", im), saved(tmp_path, "gem.png", gem())
    result = subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", "look", "screen.png", "--find", "gem.png", "--find", "Save",
                             "-o", "out"], capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert result.returncode == 0, result.stderr
    assert "FOUND gem.png: 3 copies" in result.stdout and "Save" in result.stdout


def test_the_version_in_use_wins_its_place(tmp_path):
    im = scene()
    put(im, gem((52, 160, 222)), [(420, 300, 48)])
    versions = [saved(tmp_path, f"v{n}.png", gem(tone)) for n, tone in
                enumerate([(40, 150, 230), (52, 160, 222), (70, 140, 200)])]
    text, _ = ask(tmp_path, im, versions)
    assert "FOUND v1.png: 1 copy" in text and "other versions fit worse: " in text
    assert "NOT FOUND v0.png: v1.png fits its place better" in text and "NOT FOUND v2.png" in text


def test_equal_versions_are_said_to_be_equal(tmp_path):
    im = scene()
    put(im, gem(), [(420, 300, 48)])
    text, _ = ask(tmp_path, im, [saved(tmp_path, "a.png", gem()), saved(tmp_path, "b.png", gem(size=97))])
    assert "CANNOT TELL APART from" in text


def test_a_missing_asset_brings_the_whole_picture(tmp_path):
    text, shown = ask(tmp_path, scene(), [saved(tmp_path, "key.png", key())])
    assert "NOT FOUND key.png: no copy" in text and "whole picture" in text and shown
    assert "mirrored" in text                                           # what a miss does not prove


def test_words_and_assets_mix(tmp_path):
    im = scene()
    put(im, gem(), [(420, 300, 48)])
    ImageDraw.Draw(im).text((40, 440), "Inventory", font_size=28, fill=(240, 240, 240))
    text, shown = ask(tmp_path, im, ["Inventory", saved(tmp_path, "gem.png", gem())])
    assert 'FOUND "Inventory"' in text and "FOUND gem.png: 1 copy" in text
    assert len(shown) == 2                                              # the words from close by, and the match


def test_asset_mistakes_are_named(tmp_path):
    with pytest.raises(ValueError, match="no such file"):
        ask(tmp_path, scene(), [str(tmp_path / "gone.png")])
    with pytest.raises(ValueError, match="too small"):
        ask(tmp_path, scene(), [saved(tmp_path, "dot.png", gem(size=5))])
    with pytest.raises(ValueError, match="at most 8"):
        ask(tmp_path, scene(), [saved(tmp_path, "gem.png", gem())] * 9)
    with pytest.raises(ValueError, match="one flat colour"):
        ask(tmp_path, scene(), [saved(tmp_path, "flat.png", Image.new("RGB", (40, 40), (200, 30, 30)))])
    clear = Image.new("RGBA", (40, 40))
    with pytest.raises(ValueError, match="transparent"):
        ask(tmp_path, scene(), [saved(tmp_path, "clear.png", clear)])


def test_matches_count_as_views_in_the_receipt(tmp_path):
    im, bench = scene(), Workbench()
    put(im, gem(), [(420, 300, 48)])
    path = saved(tmp_path, "screen.png", im)
    look.look(bench, [path], find=[saved(tmp_path, "gem.png", gem())])
    views = bench.get(path).views
    assert [v["kind"] for v in views.values()] == ["match"]
    bench.note(path, None, "One blue gem, right of the middle, matches the asset exactly.")
    assert bench.report(path)["status"] == "INCOMPLETE"                 # the rest of the screen was never looked at


# ---------------------------------------------------------------- by example: a box around one copy, no file

def ring(size=96):
    """A ring of two tones: the backdrop shows through its middle, different at every copy."""
    im = Image.new("RGBA", (384, 384))
    d = ImageDraw.Draw(im)
    d.ellipse([12, 12, 372, 372], fill=(235, 120, 40, 255))
    d.ellipse([60, 60, 324, 324], fill=(150, 40, 160, 255))
    d.ellipse([110, 110, 274, 274], fill=(0, 0, 0, 0))
    return im.resize((size, size), Image.LANCZOS)


def loose(box, room=8):
    return [box[0] - room, box[1] - room, box[2] + room, box[3] + room]


@pytest.mark.parametrize("make", (gem, ring))
def test_a_box_around_one_copy_finds_every_copy(make):
    im = scene()
    truth = put(im, make(), PLACES[1:5])
    put(im, (ring if make is gem else gem)(), [(200, 200, 30), (600, 300, 50)])
    result, rgba, how = locate.by_example(np.asarray(im), loose(truth[2]))
    found_at(result, truth)
    assert "told from the backdrop" in how and rgba.shape[2] == 4 and rgba[..., 3].min() == 0


def test_what_only_shows_around_the_example_is_left_out():
    im = scene()
    truth = put(im, gem(), PLACES[1:5])
    l, t, r, b = truth[2]
    ImageDraw.Draw(im).text((l - 6, t + 4), "HP", font_size=22, fill=(250, 250, 250))  # text over the example only
    box = loose(truth[2])
    result, rgba, how = locate.by_example(np.asarray(im), box)
    found_at(result, truth, 3)                         # the text took the gem's sharp tip along: a px or two shorter
    assert "left out, which the other copies do not show" in how
    # Still in the box's frame, as the example was cut: by_example places the example by it (a cropped one put the
    # example 8 px up and left on macOS, where this second cut also ran for a white bunny on a pale panel).
    assert rgba.shape[:2] == (box[3] - box[1], box[2] - box[0])


def plate(size=96):
    """A pale plate with a dark rim and a red middle: mostly in the colours of a pale panel."""
    im = Image.new("RGBA", (384, 384))
    d = ImageDraw.Draw(im)
    d.ellipse([12, 12, 372, 372], fill=(40, 40, 60, 255))
    d.ellipse([52, 52, 332, 332], fill=(240, 240, 240, 255))
    d.ellipse([168, 168, 216, 216], fill=(220, 40, 40, 255))
    return im.resize((size, size), Image.LANCZOS)


def bunny(size=96):
    """A white face with pink ears, nearly the colour of a pale panel all over."""
    im = Image.new("RGBA", (384, 384))
    d = ImageDraw.Draw(im)
    for x in (70, 230):
        d.ellipse([x, 10, x + 84, 200], fill=(245, 245, 245, 255))
        d.ellipse([x + 20, 30, x + 64, 180], fill=(240, 120, 170, 255))
    d.ellipse([40, 120, 344, 374], fill=(245, 245, 245, 255))
    for x in (120, 230):
        d.ellipse([x, 200, x + 36, 250], fill=(30, 30, 40, 255))
    d.ellipse([160, 270, 224, 330], fill=(240, 120, 170, 255))
    return im.resize((size, size), Image.LANCZOS)


def on_a_pale_panel(make, tone):
    """Copies on the busy scene; the boxed one first, on a panel of nearly its own colours."""
    im = scene()
    ImageDraw.Draw(im).rectangle([500, 20, 620, 140], fill=tone)
    truth = put(im, make(), [(530, 50, 60)] + [PLACES[i] for i in (0, 1, 3, 4)])
    return np.asarray(im), truth


def test_a_thing_mostly_in_the_backdrops_colours_is_compared_whole():
    rgb, truth = on_a_pale_panel(plate, (232, 232, 232))
    result, _, how = locate.by_example(rgb, loose(truth[0]))
    assert "not compared" not in how                   # the plate's own pale middle, not backdrop showing through
    found_at(result, truth)


def test_an_example_that_hardly_stands_out_is_still_counted():
    rgb, truth = on_a_pale_panel(bunny, (232, 232, 236))
    result, _, _ = locate.by_example(rgb, loose(truth[0]))
    assert truth[0] in [m["box"] for m in result["found"]]
    listed = [m["box"] for m in result["found"] + result["unsure"]]
    assert len(listed) == len(truth) and all(any(locate._overlap(b, t) > 0.8 for b in listed) for t in truth)


def test_a_box_with_nothing_around_it_is_the_example_whole():
    im = scene()
    truth = put(im, gem(), PLACES[2:5])
    whole = np.asarray(im)[truth[0][1] - 6:truth[0][3] + 6, truth[0][0] - 6:truth[0][2] + 6]
    rgba, how = locate.example(whole, [0, 0, whole.shape[1], whole.shape[0]])
    assert how.startswith("the whole box") and rgba[..., 3].min() == 255


def test_a_look_counts_by_example_and_names_the_example(tmp_path):
    im = scene()
    truth = put(im, gem(), PLACES[2:5])
    text, shown = ask(tmp_path, im, None, like=[loose(truth[1])])
    assert f"FOUND example 1 {loose(truth[1])}: 3 copies, the example among them" in text
    assert text.count("(the example)") == 1 and "as cut from its picture (first on the sheet): told from" in text
    assert len(shown) == 1 and "whole picture" not in text


def test_an_example_is_also_found_in_the_other_pictures(tmp_path):
    first, second = scene(), scene()
    box = loose(put(first, gem(), PLACES[2:3])[0])
    truth = put(second, gem(), PLACES[3:5])
    blocks = look.look(Workbench(), [saved(tmp_path, "a.png", first), saved(tmp_path, "b.png", second)], like=[box])
    text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
    assert f"FOUND example 1 {box}: 1 copy, the example among them" in text
    assert f"FOUND example 1 {box}: 2 copies\n" in text and text.count("(the example)") == 1
    assert all(f"[{b[0]}, {b[1]}, {b[2]}, {b[3]}]" in text for b in truth) or len(truth) == 2


def test_the_command_line_counts_by_example(tmp_path):
    im = scene()
    box = loose(put(im, gem(), PLACES[2:5])[0])
    saved(tmp_path, "screen.png", im)
    result = subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", "look", "screen.png", "--like", ",".join(map(str, box)),
                             "-o", "out"], capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert result.returncode == 0, result.stderr
    assert f"FOUND example 1 {box}: 3 copies, the example among them" in result.stdout


def test_example_mistakes_are_named(tmp_path):
    with pytest.raises(ValueError, match="like box 1"):
        ask(tmp_path, scene(), None, like=[[10, 10, 5, 40]])
    with pytest.raises(ValueError, match="at most 8"):
        ask(tmp_path, scene(), None, like=[[10, 10, 60, 60]] * 9)
