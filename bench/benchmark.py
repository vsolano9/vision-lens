"""Time and memory of one lens_look on a screenshot resized to 1080p and 4K: python bench/benchmark.py shot.png --out DIR"""
import argparse
import json
import statistics
import time
from pathlib import Path

import psutil
from PIL import Image

from vision_lens import look
from vision_lens.pack import prepare
from vision_lens.reader import reader
from vision_lens.workbench import Workbench


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image"); p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    reader.warm()
    rows = []
    for w, h in [(1920, 1080), (3840, 2160)]:
        path = out / f"resized-{w}x{h}.png"
        with Image.open(a.image) as im:
            im.convert("RGB").resize((w, h)).save(path)
        start = time.perf_counter(); blocks = look.look(Workbench(), [str(path)], consumer="claude-5")
        looked = time.perf_counter()-start
        b = Workbench(); start = time.perf_counter(); info = b.open(path); opened = time.perf_counter()-start
        sid = info["session"]; times = []
        for i in range(20):
            start = time.perf_counter()
            b.view(sid, tile_id=info["tiles"][i % len(info["tiles"])]["id"])  # renders and encodes
            times.append((time.perf_counter()-start)*1000)
        start = time.perf_counter(); b.report(sid); report_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter(); result = prepare(path, out/f"pack-{w}"); packed = time.perf_counter()-start
        mem = process.memory_info()
        rows.append({"size": [w, h], "provenance": "resized real screenshot, benchmark derivative only",
                     "look_ms": looked*1000,
                     "look_pictures": sum(x["type"] == "image" for x in blocks),
                     "tiles": len(info["tiles"]), "open_ms": opened*1000,
                     "view_encode_median_ms": statistics.median(times),
                     "view_encode_p95_ms": sorted(times)[18], "pack_total_ms": packed*1000,
                     "report_ms": report_ms,
                     "rss_mib": mem.rss/(1024**2), "process_peak_working_set_mib": getattr(mem, "peak_wset", mem.rss)/(1024**2),
                     "pack_views": result["views"]})
        b.close(sid)
    receipt = {"source": str(Path(a.image).resolve()), "runs": rows,
               "limits": "Local measurement, no model latency. Resident source cache bound is not total process memory. Synthetic resolution derivatives are not native 4K captures."}
    (out/"benchmark.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__": main()
