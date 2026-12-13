"""Local text reading: PP-OCRv6 small (Apache-2.0) through ONNX Runtime on DirectML, or the CPU when no GPU answers.

`Reader.lines(rgb)` returns every text line with its source box, exact text and confidence. Knowing where real text is
also lets the defect checks ignore brick, foliage and cloth that only look like glyph strokes (scan.py). Nothing
leaves the machine: wheels bundle the two weight files; a source checkout runs `vision-lens fetch-models` once.

Every inference uses one of a few fixed input shapes, because DirectML compiles a program per shape (about 0.5 s the
first time, 20-80 ms afterwards). `warm()` compiles them on a background thread when the server starts.
"""
from __future__ import annotations

import gc
import os
import threading
import time

import cv2
import numpy as np

from .fetch_models import model_dir

DET, REC = "PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx"
CANVASES = ((544, 960), (1088, 1920))    # detector inputs (short, long); larger pictures take several, overlapping
OVERLAP = 96
REC_SHAPES = ((8, 320), (8, 768), (2, 1920))   # (batch, width) at 48 px height
THRESH, BOX_THRESH, UNCLIP = 0.3, 0.5, 1.6
MIN_CONFIDENCE = 0.5         # below this a detection is not reported as text ...
FAINT_CONFIDENCE = 0.3       # ... but the overlap check still looks at it: colliding lines read as gibberish
DEVICE_ENV = "VISION_LENS_DEVICE"


class Unavailable(ValueError):
    """The weights or the runtime are missing; the message says how to install them."""


class Reader:
    def __init__(self):
        self._lock = threading.Lock()
        self._runs = {}          # (model, batch, height, width) -> compiled session
        self._chars = []
        self.device = None

    # ------------------------------------------------------------ sessions
    def _start(self):
        """Pick the device once. A driver that loads the model but cannot run it must not break reading."""
        if self.device:
            return
        self._models = model_dir()
        if self._models is None:
            raise Unavailable("the text model is missing: run `vision-lens fetch-models` once (about 31 MB, SHA-256 "
                              "pinned), or point VISION_LENS_MODELS at a folder holding it")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise Unavailable(f"onnxruntime is not installed ({exc})") from None
        self._ort = ort
        ort.set_default_logger_severity(4)
        self.device = "cpu"
        if os.environ.get(DEVICE_ENV, "auto").strip().lower() != "cpu" and \
                "DmlExecutionProvider" in ort.get_available_providers():
            self.device = "gpu"
            try:
                self._run(DET, np.zeros((1, 3, *CANVASES[-1]), np.float32))
            except Exception:
                self.device, self._runs = "cpu", {}
        meta = self._session(REC, (REC_SHAPES[0][0], 3, 48, REC_SHAPES[0][1])).get_modelmeta()
        self._chars = [""] + meta.custom_metadata_map["character"].splitlines() + [" "]

    def _session(self, name, shape):
        """One session per input shape on the GPU (DirectML fuses the graph only when every size is known), one
        session for every shape on the CPU."""
        key = (name, shape) if self.device == "gpu" else name
        if key not in self._runs:
            opts = self._ort.SessionOptions()
            opts.log_severity_level = 4
            providers = ["CPUExecutionProvider"]
            if self.device == "gpu":
                opts.enable_mem_pattern = False     # required by DirectML
                dims = (shape[0], shape[2], shape[3]) if name == DET else (shape[0], shape[3])
                for i, size in enumerate(dims):
                    opts.add_free_dimension_override_by_name(f"DynamicDimension.{i}", size)
                providers = ["DmlExecutionProvider", *providers]
            else:
                opts.enable_cpu_mem_arena = False   # it only ever grows
                opts.intra_op_num_threads = min(8, max(1, (os.cpu_count() or 2) // 2))
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._runs[key] = self._ort.InferenceSession(str(self._models / name), opts, providers=providers)
        return self._runs[key]

    def release(self):
        """Give the models' memory back (about 1.5 GB on the GPU path); the next read compiles what it needs again."""
        with self._lock:
            self._runs = {}
        gc.collect()

    def _run(self, name, x):
        return self._session(name, x.shape).run(None, {"x": x})[0]

    def warm(self, busy=lambda: False):
        """Compile the usual shapes from a background thread. While `busy()` a call is waiting for an answer and
        compiles just the shapes it needs, so the rest waits."""
        with self._lock:
            self._start()
        if self.device != "gpu":
            return
        for name, shape in [(DET, (1, 3, *canvas)) for canvas in CANVASES] + \
                           [(REC, (batch, 3, 48, width)) for batch, width in REC_SHAPES]:
            while busy():
                time.sleep(0.02)
            with self._lock:
                if (name, shape) not in self._runs:
                    self._run(name, np.zeros(shape, np.float32))

    # ------------------------------------------------------------ detection
    def _canvas(self, h, w):
        """The smallest compiled input that holds the picture, turned to its orientation."""
        if self.device == "cpu" and max(h, w) <= CANVASES[-1][1]:
            return -(-h // 32) * 32, -(-w // 32) * 32     # any shape is cheap to run there
        fits = [c if w >= h else c[::-1] for c in CANVASES]
        return next((c for c in fits if h <= c[0] and w <= c[1]), fits[-1])

    def _probability(self, bgr):
        """Text probability for every pixel: one pass per canvas, blended where canvases overlap."""
        h, w = bgr.shape[:2]
        ch, cw = self._canvas(h, w)
        tops, lefts = _starts(h, ch), _starts(w, cw)
        parts = []
        for t in tops:
            for l in lefts:
                part = bgr[t:t + ch, l:l + cw]
                ph, pw = part.shape[:2]
                if (ph, pw) != (ch, cw):
                    # Repeating the edge keeps a small picture's own statistics (the network normalises over the
                    # whole input); an even fill hid cut or tiny words.
                    part = cv2.copyMakeBorder(part, 0, ch - ph, 0, cw - pw, cv2.BORDER_REPLICATE)
                x = cv2.dnn.blobFromImage(part, 1 / 127.5, mean=(127.5, 127.5, 127.5))
                parts.append((t, l, ph, pw, self._run(DET, x)[0, 0, :ph, :pw]))
        if len(parts) == 1:
            return parts[0][4]
        acc, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for t, l, ph, pw, prob in parts:
            ramp = np.minimum(_ramp(ph), OVERLAP)[:, None] * np.minimum(_ramp(pw), OVERLAP)[None, :]
            acc[t:t + ph, l:l + pw] += prob * ramp
            weight[t:t + ph, l:l + pw] += ramp
        return acc / weight

    def _boxes(self, prob, scale):
        """Rotated text boxes in source pixels from a probability map computed at `scale`."""
        mask = cv2.dilate((prob > THRESH).astype(np.uint8), np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            l, t, w, h = cv2.boundingRect(c)
            if min(w, h) < 3:
                continue
            fill = np.zeros((h, w), np.uint8)
            cv2.drawContours(fill, [c], -1, 1, -1, offset=(-l, -t))
            score = float(cv2.mean(prob[t:t + h, l:l + w], fill)[0])
            if score < BOX_THRESH:
                continue
            (cx, cy), (rw, rh), angle = cv2.minAreaRect(c)
            if rw < rh:
                rw, rh, angle = rh, rw, angle - 90
            angle = (angle + 90) % 180 - 90
            grow = rw * rh * UNCLIP / max(1.0, 2 * (rw + rh))
            if abs(angle) < 4 or abs(angle) > 86:    # upright text: the straight box is tighter and steadier
                flat = angle if abs(angle) < 4 else 90
                cx, cy, rw, rh = l + w / 2, t + h / 2, max(w, h), min(w, h)
                angle = 0.0 if flat != 90 else 90.0
            out.append({"center": (cx / scale, cy / scale), "size": ((rw + 2 * grow) / scale, (rh + 2 * grow) / scale),
                        "angle": float(angle), "det": score})
        return out

    def detect(self, bgr):
        """Small text at native (or 2x) scale, large titles at half scale; duplicates keep the wider box."""
        h, w = bgr.shape[:2]
        fine = 2.0 if max(h, w) <= 960 else 1.0
        found = []
        scales = [fine] + ([fine / 2] if max(h, w) * fine > 640 else []) \
            + ([fine / 6] if max(h, w) * fine > 1600 else [])
        for scale in scales:
            img = bgr if scale == 1 else cv2.resize(
                bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            boxes = self._boxes(self._probability(img), scale)
            for b in boxes:
                b["box"] = _bounds(b, w, h)
                if scale == fine:
                    b["fine"] = True
            found += [b for b in boxes if b["box"]]
        return _merge(found)

    # ------------------------------------------------------------ recognition
    def _recognise(self, bgr, boxes):
        crops = []
        for i, b in enumerate(boxes):
            crop = _straighten(bgr, b)
            ch, cw = crop.shape[:2]
            crops.append((i, crop, max(8, round(cw * 48 / ch))))
        for (batch, width), low in zip(REC_SHAPES, (0, *(s[1] for s in REC_SHAPES))):
            last = width == REC_SHAPES[-1][1]
            group = [c for c in crops if c[2] > low and (c[2] <= width or last)]
            for k in range(0, len(group), batch):
                part = group[k:k + batch]
                x = np.zeros((batch if self.device == "gpu" else len(part), 3, 48, width), np.float32)
                for row, (_, crop, cw) in enumerate(part):
                    cw = min(cw, width)
                    img = cv2.resize(crop, (cw, 48), interpolation=cv2.INTER_LINEAR if crop.shape[0] < 96
                                     else cv2.INTER_AREA)
                    x[row, :, :, :cw] = (img.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)
                y = self._run(REC, x)
                best, conf = y.argmax(-1), y.max(-1)
                for row, (i, _, _) in enumerate(part):
                    keep = best[row] > 0
                    keep[1:] &= best[row][1:] != best[row][:-1]
                    boxes[i]["text"] = "".join(self._chars[k_] for k_ in best[row][keep]).strip()
                    boxes[i]["confidence"] = round(float(conf[row][keep].mean()), 3) if keep.any() else 0.0
        return boxes

    def lines(self, rgb, read=True, least=MIN_CONFIDENCE):
        """[{box, text, confidence, angle}] in reading order. `rgb` is an HxWx3 uint8 array."""
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        if min(bgr.shape[:2]) < 8:
            return []
        with self._lock:
            self._start()
            boxes = self.detect(bgr)
            if read and boxes:
                self._recognise(bgr, boxes)
        rows = [{"box": b["box"], "text": b.get("text", ""), "confidence": b.get("confidence", b["det"]),
                 "angle": round(b["angle"], 1)} for b in boxes
                if not read or (b["text"] and b["confidence"] >= least)]
        return reading_order(rows)


def _starts(size, canvas):
    if size <= canvas:
        return [0]
    n = -(-(size - OVERLAP) // (canvas - OVERLAP))
    return [round(i * (size - canvas) / (n - 1)) for i in range(n)]


def _ramp(n):
    i = np.arange(n, dtype=np.float32)
    return np.minimum(i + 1, n - i)


def _bounds(b, w, h):
    pts = cv2.boxPoints((b["center"], b["size"], b["angle"]))
    l, t = np.floor(pts.min(0) + 0.5).astype(int)
    r, bt = np.ceil(pts.max(0) - 0.5).astype(int)
    l, t, r, bt = max(0, int(l)), max(0, int(t)), min(w, int(r)), min(h, int(bt))
    return [l, t, r, bt] if r - l >= 3 and bt - t >= 3 else None


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _cut(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def _merge(found):
    """The same line seen at several scales becomes one. A coarser box adds only what the finer passes lack: a title
    nothing else found, or one line they broke into pieces of its own height (never a paragraph of smaller lines)."""
    out = [b for b in found if b.get("fine")]
    for c in (b for b in found if not b.get("fine")):
        height = c["box"][3] - c["box"][1]
        inside = [f for f in out if _area(_cut(f["box"], c["box"])) >= 0.5 * _area(f["box"])]
        if inside:
            tall = all(f["box"][3] - f["box"][1] >= 0.6 * height for f in inside)
            if tall and len(inside) > 1:
                out = [f for f in out if not any(f is i for i in inside)] + [c]
        elif not any(_area(_cut(f["box"], c["box"])) >= 0.2 * _area(c["box"]) for f in out):
            out.append(c)
    return out


def _straighten(bgr, b):
    """The line's own pixels, turned upright."""
    if b["angle"] == 0:
        l, t, r, bt = b["box"]
        return bgr[t:bt, l:r]
    if abs(b["angle"]) == 90:
        l, t, r, bt = b["box"]
        return cv2.rotate(bgr[t:bt, l:r], cv2.ROTATE_90_COUNTERCLOCKWISE)
    (cx, cy), (w, h) = b["center"], b["size"]
    w, h = max(4, round(w)), max(4, round(h))
    m = cv2.getRotationMatrix2D((cx, cy), b["angle"], 1.0)
    m[0, 2] += w / 2 - cx
    m[1, 2] += h / 2 - cy
    return cv2.warpAffine(bgr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def reading_order(rows):
    """Top to bottom, then left to right; lines whose centres share a row stay together."""
    rows = sorted(rows, key=lambda r: (r["box"][1] + r["box"][3]) / 2)
    out, line = [], []
    for r in rows:
        mid = (r["box"][1] + r["box"][3]) / 2
        if line and not line[0]["box"][1] <= mid <= line[0]["box"][3]:
            out += sorted(line, key=lambda q: q["box"][0])
            line = []
        line.append(r)
    return out + sorted(line, key=lambda q: q["box"][0])


reader = Reader()
