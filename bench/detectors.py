"""Detector benchmark: recall on planted defects, false alarms on their clean twins and load on untouched images.

    python -X utf8 bench/detectors.py <corpus> dev --out result.json

`<corpus>/<split>/` is a folder of your own screenshots and renders; `plants.py` draws known defects into them (it uses
Windows system fonts). Tune on `dev` only and score `test` once. `--engine SRC` scores another copy of the package
(a folder that holds `vision_lens/`), for before/after tables. A hit is a high or medium candidate of the planted check
that touches the planted box and is not larger than 12x its area (or 240x240). Alarms on a clean twin count only
candidates the untouched image does not already raise there.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_engine(src=None):
    """scan(image) -> candidates, through the engine's own full path (text boxes included). An engine that skips a
    check (no text model where it was copied to, say) would score every defect of that check as missed: it stops the
    run instead."""
    if src:
        sys.path.insert(0, str(src))
    from vision_lens import scan

    def run(im):
        result = scan.scan_image(im)
        if result["skipped_checks"]:
            sys.exit(f"{scan.__file__} skipped checks: {result['skipped_checks']}")
        return result["candidates"]
    return run


def touches(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def hit(cands, check, box):
    limit = max(240 * 240, 12 * (box[2] - box[0]) * (box[3] - box[1]))
    for c in cands:
        for b in c.get("members") or [c["box"]]:
            if c["check"] == check and c["severity"] != "low" and touches(b, box) and \
                    (b[2] - b[0]) * (b[3] - b[1]) <= limit:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path)
    ap.add_argument("split", choices=("dev", "test"))
    ap.add_argument("--engine", type=Path, help="a folder holding another vision_lens package")
    ap.add_argument("--per-kind", type=int, default=24)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    scan = load_engine(args.engine)
    sys.path.insert(0, str(HERE))
    import plants
    from PIL import Image
    folder = args.corpus / args.split
    rec = collections.defaultdict(lambda: [0, 0, 0])
    misses, alarms = [], []
    for name, check, bad, clean, box in plants.cases(folder, args.split, per_kind=args.per_kind):
        kind = name.split(":")[0]
        found, twin = hit(scan(bad), check, box), hit(scan(clean), check, box)
        row = rec[kind]
        row[0] += 1
        row[1] += found
        row[2] += twin
        if not found:
            misses.append([name, box])
        if twin:
            alarms.append([name, box])
    load, real, times = collections.Counter(), {}, []
    for path in sorted(folder.iterdir()):
        with Image.open(path) as src:
            im = src.convert("RGB")
        t = time.perf_counter()
        cands = [c for c in scan(im) if c["severity"] != "low"]
        times.append(time.perf_counter() - t)
        real[path.name] = cands
        load.update(c["check"] for c in cands)
    times.sort()
    n = sum(r[0] for r in rec.values())
    result = {"engine": str(args.engine or "installed"), "split": args.split, "planted": n,
              "recall": round(sum(r[1] for r in rec.values()) / n, 3),
              "twin_alarm_rate": round(sum(r[2] for r in rec.values()) / n, 3),
              "by_kind": {k: {"n": r[0], "caught": r[1], "twin_alarms": r[2]} for k, r in rec.items()},
              "real_images": len(real), "real_candidates": sum(load.values()), "real_by_check": dict(load),
              "real_images_flagged": sum(bool(v) for v in real.values()),
              "scan_seconds": {"median": round(times[len(times) // 2], 3), "p90": round(times[int(.9 * len(times))], 3)}}
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.write_text(json.dumps(dict(result, misses=misses, alarms=alarms, real=real), default=str), "utf8")


if __name__ == "__main__":
    main()
