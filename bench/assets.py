"""Asset-finding benchmark: colour glyphs at known places in real captures, 14 to 60 px, every fourth copy dimmed, with a
second glyph that must not be counted.

    python -X utf8 bench/assets.py <corpus> dev

`<corpus>/<split>/` holds your own captures; the glyphs come from the Windows colour emoji font.

Glyphs, captures and seeds differ between the splits: rules are set on `dev`, `test` is for the final score. A copy counts
as found when the centre of a match lies within 3 px of it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

HERE = Path(__file__).resolve().parent
RANGES = ((0x1F32D, 0x1F37F), (0x1F380, 0x1F3D3), (0x1F400, 0x1F43F), (0x1F484, 0x1F4FC), (0x1F525, 0x1F52E),
          (0x1F680, 0x1F6A2), (0x1F950, 0x1F9AD), (0x1F9C0, 0x1F9FF), (0x1FA70, 0x1FA7A), (0x1FA80, 0x1FAA9))
FONT = "C:/Windows/Fonts/seguiemj.ttf"
SEEDS = {"dev": 1000, "test": 9000}


def drawn(code, size=109):
    im = Image.new("RGBA", (size * 2, size * 2))
    ImageDraw.Draw(im).text((size // 4, size // 4), chr(code), font=ImageFont.truetype(FONT, size), embedded_color=True)
    return im.crop(im.getbbox() or (0, 0, 1, 1))


def glyphs(split):
    """Every second colour glyph of the system font: the other half belongs to the other split."""
    codes = [c for a, b in RANGES for c in range(a, b + 1)]
    for code in codes[0 if split == "dev" else 1::2]:
        im = drawn(code, 24)
        pixels = np.asarray(im).reshape(-1, 4)
        if min(im.size) >= 8 and np.ptp(pixels[pixels[:, 3] > 200][:, :3].astype(int), axis=1).max(initial=0) > 25:
            yield code


def scaled(im, size, light=1.0):
    k = size / max(im.size)
    im = im.resize([max(1, round(n * k)) for n in im.size], Image.Resampling.LANCZOS)
    if light != 1:
        alpha = im.getchannel("A")
        im = ImageEnhance.Brightness(im.convert("RGB")).enhance(light)
        im.putalpha(alpha)
    return im


def place(im, copy, rng, taken):
    for _ in range(500):
        x, y = rng.randint(20, im.width - copy.width - 20), rng.randint(20, im.height - copy.height - 20)
        box = [x, y, x + copy.width, y + copy.height]
        if all(box[0] > t[2] + 30 or box[2] < t[0] - 30 or box[1] > t[3] + 30 or box[3] < t[1] - 30 for t in taken):
            im.paste(copy, (x, y), copy)
            taken.append(box)
            return box
    return None


def pictures(corpus, split, count):
    """(picture, asset, name, true boxes, light of each)."""
    rng = random.Random(SEEDS[split])
    captures = [p for p in sorted((corpus / split).iterdir()) if 1200 <= Image.open(p).width <= 2600]
    codes = list(glyphs(split))
    for _ in range(count):
        im = Image.open(rng.choice(captures)).convert("RGB")
        code, other = rng.sample(codes, 2)
        art, taken, boxes = drawn(code), [], []
        for i in range(rng.randint(5, 12)):
            light = rng.choice([0.5, 0.65, 0.8]) if i % 4 == 3 else 1.0
            box = place(im, scaled(art, rng.randint(14, 60), light), rng, taken)
            if box:
                boxes.append((box, light))
        for _ in range(6):
            place(im, scaled(drawn(other), rng.randint(14, 60)), rng, taken)
        yield im, scaled(art, rng.choice([48, 96, 109])), f"U+{code:X}", boxes


def roughly(rng, truth):
    """The box an agent might draw around one clear copy: a full-brightness one of at least 24 px, a few px loose."""
    clear = [box for box, light in truth if light == 1 and max(box[2] - box[0], box[3] - box[1]) >= 24] or \
        [max((box for box, _ in truth), key=lambda b: b[2] - b[0])]
    l, t, r, b = rng.choice(clear)
    slack = max(2, max(r - l, b - t) // 4)
    return [l - rng.randint(-1, slack), t - rng.randint(-1, slack), r + rng.randint(-1, slack), b + rng.randint(-1, slack)]


def near(a, b, loose=False):
    """The centres of the boxes within 3 px on each axis; loosely, within an eighth of the true copy's width plus
    height (at least 3 px). Coordinates are compared doubled (l + r is twice the centre), so slack is twice that."""
    slack = max(6, (b[2] - b[0] + b[3] - b[1]) // 4) if loose else 6
    return all(abs(a[i] + a[i + 2] - b[i] - b[i + 2]) <= slack for i in (0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path)
    ap.add_argument("split", choices=("dev", "test"))
    ap.add_argument("--pictures", type=int, default=60)
    ap.add_argument("--engine", type=Path, help="a folder holding another vision_lens package")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--example", action="store_true", help="no asset file: a rough box around one clear copy instead")
    a = ap.parse_args()
    if a.engine:
        sys.path.insert(0, str(a.engine))
    from vision_lens import locate
    rows, seconds, cuts, rng = [], [], {}, random.Random(SEEDS[a.split] + 1)
    for im, asset, name, truth in pictures(a.corpus, a.split, a.pictures):
        screen, sought = np.asarray(im), np.asarray(asset)
        started = time.perf_counter()
        if a.example:
            result, _, how = locate.by_example(screen, roughly(rng, truth))
            for part in (how.split(",")[0], "left out" if "left out" in how else None):
                cuts[part] = cuts.get(part, 0) + 1
        else:
            result = locate.copies(screen, sought)
        seconds.append(time.perf_counter() - started)
        row = {"asset": name, "size": im.size, "copies": len(truth), "missed": [], "unsure": 0}
        for box, light in truth:
            if not any(near(m["box"], box) for m in result["found"]):
                row["missed"].append([box, light])
                row["unsure"] += any(near(m["box"], box) for m in result["unsure"])
        row["wrong"] = [m for m in result["found"] if not any(near(m["box"], box) for box, _ in truth)]
        row["unsure_wrong"] = len(result["unsure"]) - row["unsure"]
        row["matches"] = [dict(m, true=any(near(m["box"], box, True) for box, _ in truth)) for m in result["found"]]
        row["loosely"] = sum(any(near(m["box"], box, True) for m in result["found"]) for box, _ in truth)
        row["loosely_wrong"] = sum(not any(near(m["box"], box, True) for box, _ in truth) for m in result["found"])
        rows.append(row)
        if row["missed"] or row["wrong"]:
            print(f"{name} {im.width}x{im.height} found {len(truth) - len(row['missed'])}/{len(truth)}, wrong "
                  f"{len(row['wrong'])}, unsure {row['unsure']} right {row['unsure_wrong']} wrong", flush=True)
    total, missed = sum(r["copies"] for r in rows), sum(len(r["missed"]) for r in rows)
    seconds.sort()
    print(f"{a.split}: {len(rows)} assets, found {total - missed}/{total} ({1 - missed / total:.1%}), "
          f"{sum(len(r['wrong']) for r in rows)} wrong, {sum(r['unsure'] for r in rows)} more unsure; "
          f"median {seconds[len(seconds) // 2]:.1f} s, longest {seconds[-1]:.1f} s")
    print(f"  loosely placed: found {sum(r['loosely'] for r in rows)}/{total}, "
          f"{sum(r['loosely_wrong'] for r in rows)} wrong")
    if cuts:
        print("examples:", "; ".join(f"{n} {how}" for how, n in cuts.items() if how))
    if a.out:
        a.out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
