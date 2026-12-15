"""Grounding benchmark for agents: small named glyphs at known places in real captures; the agent returns a box for each.

    python -X utf8 bench/grounding.py make <corpus> test OUT --pictures 4 [--scale 2]
    python -X utf8 bench/grounding.py score OUT answers.json

`make` writes OUT/task/ (the pictures and task.json with the names to find, all an agent may see) and OUT/truth.json.
`score` reads answers {"picture-1.png": {"NAME": [l, t, r, b] or null}} and prints, per picture and in total, how many
were placed (box centre within an eighth of the glyph's width plus height, at least 3 px, on each axis: bench/assets.py's
"loosely placed"), how many exactly (within 3 px on each axis) and the mean centre error. Glyphs and captures come from the split, as in
bench/assets.py, with their own seed. `--scale 2` doubles each capture first (a 4K screen whose overview arrives well
below native) and keeps the glyphs small.
"""
from __future__ import annotations

import argparse
import json
import random
import unicodedata
from pathlib import Path

from assets import drawn, glyphs, near, place, scaled
from PIL import Image

SEED = 4242


def make(corpus, split, out, count, per_picture=8, scale=1):
    rng = random.Random(SEED + (split == "test"))
    captures = [p for p in sorted((corpus / split).iterdir()) if 1200 <= Image.open(p).width <= 2600]
    codes = [c for c in glyphs(split) if unicodedata.name(chr(c), "")]
    task, truth = {}, {}
    (out / "task").mkdir(parents=True, exist_ok=False)
    for n in range(1, count + 1):
        im = Image.open(rng.choice(captures)).convert("RGB")
        if scale != 1:
            im = im.resize((im.width * scale, im.height * scale), Image.Resampling.LANCZOS)
        taken, placed = [], {}
        for code in rng.sample(codes, per_picture):
            box = place(im, scaled(drawn(code), rng.randint(16, 28)), rng, taken)
            if box:
                placed[unicodedata.name(chr(code))] = box
        name = f"picture-{n}.png"
        im.save(out / "task" / name)
        task[name] = {"size": list(im.size), "find": sorted(placed)}
        truth[name] = placed
    (out / "task" / "task.json").write_text(json.dumps(task, indent=2), encoding="utf-8")
    (out / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(f"{count} pictures, {sum(len(t) for t in truth.values())} glyphs: {out / 'task'}")


def score(out, answers):
    truth = json.loads((out / "truth.json").read_text(encoding="utf-8"))
    given = json.loads(Path(answers).read_text(encoding="utf-8"))
    total = placed = exact = 0
    errors = []
    for picture, wanted in truth.items():
        mine = given.get(picture, {})
        hits = 0
        for name, box in wanted.items():
            total += 1
            guess = mine.get(name)
            if not (isinstance(guess, list) and len(guess) == 4):
                continue
            errors.append(((guess[0] + guess[2] - box[0] - box[2]) ** 2 + (guess[1] + guess[3] - box[1] - box[3]) ** 2)
                          ** 0.5 / 2)
            hits += near(guess, box, loose=True)
            exact += near(guess, box)
        placed += hits
        print(f"{picture}: placed {hits}/{len(wanted)}")
    mean = sum(errors) / len(errors) if errors else float("nan")
    print(f"total: placed {placed}/{total}, exactly {exact}, answered {len(errors)}, mean centre error {mean:.1f} px")
    return {"placed": placed, "exact": exact, "total": total, "answered": len(errors), "mean_centre_error": mean}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("corpus", type=Path)
    m.add_argument("split", choices=("dev", "test"))
    m.add_argument("out", type=Path)
    m.add_argument("--pictures", type=int, default=4)
    m.add_argument("--scale", type=int, default=1, help="enlarge each capture this many times before placing glyphs")
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("answers", type=Path)
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.corpus, a.split, a.out, a.pictures, scale=a.scale)
    else:
        score(a.out, a.answers)


if __name__ == "__main__":
    main()
