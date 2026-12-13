"""Computed visual defects (lens_look, lens_scan): local OpenCV/NumPy measurements, no network.

The text checks work on lines the local text model actually read (reader.py), never on "glyph-like strokes": before
v3, brick, cobbles and foliage were most of what these checks reported. Each finding is a measured anomaly with a box,
the text it concerns and the numbers behind it. Boxes are [left, top, right, bottom) source pixels.

D1 clipping   a line cut by the image border or by a straight container edge; a line shortened with an ellipsis (low)
D2 overlap    two lines drawn over each other, or a line crossed by another element's edge
D3 contrast   WCAG 2.x ratio between a line's own ink and the pixels touching it, worst window; text too small to read
D4 alignment  same-size siblings whose edges miss by 1-4 px, one uneven gap in a repeated run
D5 artifacts  pure magenta, a brightness step cutting through one continuous texture, z-fight two-tone interleave
D6 blank      single-colour frame, two-tone checker, transparent hole, exactly flat rectangle inside a busy picture
D7 triage     tile order: findings, then text and detail density

Severity says what to do: high and medium need your eyes before a report is COMPLETE, low is information. Thresholds
are tuned on `bench/` dev images and scored on its held-out test images; a miss stays possible.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHECKS = ("clipping", "overlap", "contrast", "alignment", "artifacts", "blank", "triage")
TEXT_CHECKS = ("clipping", "overlap", "contrast")
SEVERITIES = ("high", "medium", "low")
MAX_CANDIDATES = 64           # per scan, highest score first; the rest are counted, not listed
MAX_SCAN_PIXELS = 20_000_000  # the largest image the workbench opens
EDGE_STEP = 11                # levels a container edge must stand out by: fainter lines are rules, shadows, scenery
SHOWN_TEXT = 0.5              # reader confidence from which a line is reported as text
GARBLED = 0.87                # reader confidence below which clear text counts as unreadable (bench/ dev images)
SURE_TEXT = 0.8               # reader confidence from which a line counts as text for the defect checks


# ---------------------------------------------------------------- shared measures

def relative_luminance(rgb):
    """WCAG 2.x relative luminance of sRGB 0..255 colours (any leading shape, last axis RGB)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722])


def contrast_ratio(a, b):
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _boxes_intersect(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _cut(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


class Line:
    """One line of real text in region pixels: its ink, its background and the container edges that bound it.

    The reader pads a line by a few pixels, so its box may reach past a button, bar or panel edge. `edges` holds the
    straight edges found around the text ({side: first coordinate outside}); ink is only looked for between them."""

    def __init__(self, ctx, box, text="", confidence=1.0, angle=0.0):
        self.text, self.confidence, self.angle, self.edges = text, confidence, angle, {}
        self.box = _cut(box, [0, 0, ctx.w, ctx.h])
        l, t, r, b = self.box
        h = b - t
        self.ok = r - l >= 4 and h >= 5
        if not self.ok:
            return
        bg = self._background(ctx.rgb[t + h // 4:b - h // 4, l:r])
        self.ok = bg is not None
        if not self.ok:
            return
        self.bg, self.noise = bg
        pad = max(6, h // 2)
        wl, wt, wr, wb = max(0, l - pad), max(0, t - pad), min(ctx.w, r + pad), min(ctx.h, b + pad)
        far = np.abs(ctx.rgb[wt:wb, wl:wr].astype(np.int16) - self.bg.astype(np.int16)).max(-1)
        if self.noise <= 6 and abs(angle) < 4:
            self._find_edges(far > max(EDGE_STEP, 5 * self.noise), wl, wt)
            self._drop_crossed(ctx.rgb[wt:wb, wl:wr].astype(np.float32), wl, wt)
        self.inner = [max(l, self.edges.get("left", l)), max(t, self.edges.get("top", t)),
                      min(r, self.edges.get("right", r)), min(b, self.edges.get("bottom", b))]
        l, t, r, b = self.inner
        self.ok = r - l >= 4 and b - t >= 4
        if not self.ok:
            return
        far = np.clip(far[t - wt:b - wt, l - wl:r - wl], 0, 255).astype(np.uint8)
        self.paper = float((far <= 24).mean())     # share of the box that is background; key caps in a row mix tones
        level = cv2.threshold(far, 0, 255, cv2.THRESH_OTSU)[0]
        self.ink = self._own(far > max(level, 3))
        self.ok = bool(self.ink.any()) and self.ink.mean() < 0.8
        if not self.ok:
            return
        rows, cols = np.nonzero(self.ink.any(1))[0], np.nonzero(self.ink.any(0))[0]
        self.tight = [l + int(cols[0]), t + int(rows[0]), l + int(cols[-1]) + 1, t + int(rows[-1]) + 1]

    @staticmethod
    def _background(band):
        """(colour, noise): of the two tones in the line's middle rows, the one that also fills its
        ends and most of its area is what the text sits on."""
        ends = np.zeros(band.shape[:2], bool)
        ends[:, :2] = ends[:, -2:] = True
        code = (band >> 3).astype(np.int32) @ np.array([1024, 32, 1])
        codes, counts = np.unique(code, return_counts=True)
        tones = []
        for k in counts.argsort()[::-1][:8]:    # flat surfaces: the two commonest colours are paper and ink
            tone = np.median(band[code == codes[k]], axis=0)
            if all(np.abs(tone - other).max() > 24 for other in tones):
                tones.append(tone)
            if len(tones) == 2:
                break
        near = [np.abs(band.astype(np.float32) - tone).max(-1) <= 16 for tone in tones]
        if max(m.mean() for m in near) >= 0.35:
            mask = max(near, key=lambda m: m.mean() + m[ends].mean())
        else:
            px = band.reshape(-1, 3).astype(np.float32)
            px = px - px.mean(0)
            level = px @ np.linalg.eigh(px.T @ px)[1][:, -1]
            lo, hi = float(level.min()), float(level.max())
            if hi - lo < 4:
                return None
            scaled = ((level - lo) * (255 / (hi - lo))).astype(np.uint8).reshape(band.shape[:2])
            mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_OTSU)[1] > 0
            if mask.mean() + mask[ends].mean() < 1:
                mask = ~mask
        if mask.all() or not mask.any():
            return None
        colour = np.median(band[mask], axis=0)
        return colour, float(np.median(np.abs(band[mask].astype(np.float32) - colour).max(-1)))

    def _find_edges(self, off, wl, wt):
        """`off` marks window pixels that are not the line's background. An edge is the first row (or column) out from
        the text's centre that is off-background across the whole line and beyond one end of it: an underline stops
        with the text, a container does not."""
        l, t, r, b = self.box[0] - wl, self.box[1] - wt, self.box[2] - wl, self.box[3] - wt
        H, W = off.shape

        def first(m, lo, hi, order):
            """m is (lines, length); lo..hi the text's span along the length."""
            for i in order:
                row = m[i]
                if row[lo:hi].mean() >= 0.97 and max(row[:lo].mean() if lo else 0, row[hi:].mean() if hi < len(row)
                                                     else 0) >= 0.9:
                    return i
            return None
        mid = (t + b) // 2
        top, bottom = first(off, l, r, range(mid, -1, -1)), first(off, l, r, range(mid, H))
        if top is not None:
            self.edges["top"] = wt + top + 1
        if bottom is not None:
            self.edges["bottom"] = wt + bottom
        y0, y1 = t if top is None else max(t, top + 1), b if bottom is None else min(b, bottom)
        if y1 - y0 < 4:
            return
        h, cols = b - t, off.T
        left = first(cols, y0, y1, range(min(l + h, (l + r) // 2), -1, -1))
        right = first(cols, y0, y1, range(max(r - h, (l + r) // 2), W))
        if left is not None:
            self.edges["left"] = wl + left + 1
        if right is not None:
            self.edges["right"] = wl + right

    def _drop_crossed(self, px, wl, wt):
        """Forget edges the text runs across: on a see-through panel the scene behind changes tone under the words.
        Past a real container edge the letters stop; across a mere tone change the same rows still differ."""
        l, t, r, b = self.box[0] - wl, self.box[1] - wt, self.box[2] - wl, self.box[3] - wt
        h = b - t
        for side, at in list(self.edges.items()):
            level, after = side in ("left", "right"), side in ("right", "bottom")
            at -= wl if level else wt
            reach = {"right": r - at, "left": at - l, "bottom": b - at, "top": at - t}[side]
            z = (px[t:b] if level else px[:, l:r].transpose(1, 0, 2)).transpose(1, 0, 2)     # (along, across, 3)
            inside, outside = (z[max(0, at - 2):at], z[at + 1:at + 3]) if after else \
                (z[at:at + 2], z[max(0, at - 3):max(0, at - 1)])
            past = z[at + 2:at + 5] if after else z[max(0, at - 5):max(0, at - 2)]
            # Text set on a ruled line: the same surface goes on past the edge.
            ruled = side == "left" and past.size and \
                np.abs(np.median(past.reshape(-1, 3), axis=0) - self.bg).max() < EDGE_STEP
            if reach > 0.6 * h or ruled:
                del self.edges[side]
                continue
            if not len(inside) or not len(outside):
                continue
            inside, outside = inside.mean(0), outside.mean(0)
            ink = np.abs(inside - self.bg).max(-1) > 40
            if ink.sum() < 2 or (~ink).sum() < 2:
                continue
            within = np.abs(inside[ink].mean(0) - inside[~ink].mean(0)).max()
            beyond = np.abs(outside[ink].mean(0) - outside[~ink].mean(0)).max()
            # ... and further letters of the same colour follow within a letter's width.
            far = round((0.8 if level else 0.25) * h)
            zone = z[at + 1:at + 1 + far] if after else z[max(0, at - 1 - far):max(0, at - 1)]
            more = float((np.abs(zone - inside[ink].mean(0)).max(-1) < 48).mean()) if zone.size else 0
            if beyond > 0.35 * within or 0.02 < more < 0.5:
                del self.edges[side]

    def _own(self, ink):
        """Ink of this line only, and `body`, the rows its small letters fill: what hangs in from the line above or
        below touches the box border and misses those rows."""
        rows = ink.sum(1).astype(np.float32)
        n = len(rows)
        rows = np.convolve(rows, [0.25, 0.5, 0.25], "same") if n >= 5 else rows
        peak = n // 4 + int(rows[n // 4:max(n // 4 + 1, n - n // 4)].argmax())
        y0 = y1 = peak
        while y0 > 0 and rows[y0 - 1] >= 0.4 * rows[peak]:
            y0 -= 1
        while y1 < n - 1 and rows[y1 + 1] >= 0.4 * rows[peak]:
            y1 += 1
        self.body = [self.inner[1] + y0, self.inner[1] + y1 + 1]
        lab, comps = _components(ink)
        wide, on = ink.shape[1], {side: self.edges.get(side) == self.inner[i]
                                  for i, side in enumerate(("left", "top", "right", "bottom"))}
        strays = [i for i, (l, t, w, h, _) in enumerate(comps, 1)
                  if (t == 0 or t + h == n) and (t > y1 or t + h <= y0)
                  or w <= 2 and h >= 0.6 * n and (on["left"] and l == 0 or on["right"] and l + w == wide)  # soft rim
                  or h <= 2 and w >= 0.6 * wide and (on["top"] and t == 0 or on["bottom"] and t + h == n)]
        return ink & ~np.isin(lab, strays) if strays else ink

    @property
    def letters(self):
        return sum(ch.isalnum() for ch in self.text)

    @property
    def sure(self):
        """Real words: several letters or digits read with confidence (a lone glyph is often an icon)."""
        return self.confidence >= SURE_TEXT and (self.letters >= 3 or (self.letters == 2 and self.confidence >= 0.95))


class Ctx:
    """Arrays shared by every detector for one scanned region."""

    def __init__(self, image, region, lines=()):
        self.region = list(region)
        arr = np.asarray(image if image.mode in ("RGB", "RGBA") else image.convert("RGBA"), dtype=np.uint8)
        self.alpha = arr[..., 3] if arr.shape[2] == 4 and arr[..., 3].min() < 255 else None
        self.rgb_raw = np.ascontiguousarray(arr[..., :3])
        self.rgb = self.rgb_raw if self.alpha is None else \
            cv2.multiply(self.rgb_raw, cv2.merge([self.alpha] * 3), scale=1 / 255)   # transparent over black
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.h, self.w = self.gray.shape
        self.gx, self.gy = np.zeros_like(self.gray), np.zeros_like(self.gray)
        self.gx[:, 1:] = cv2.absdiff(self.gray[:, 1:], self.gray[:, :-1])
        self.gy[1:] = cv2.absdiff(self.gray[1:], self.gray[:-1])
        self.grad = cv2.max(self.gx, self.gy)
        ox, oy = region[0], region[1]
        self.lines = []
        for ln in lines:
            b = ln["box"]
            line = Line(self, [b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy], ln.get("text", ""),
                        ln.get("confidence", 1.0), ln.get("angle", 0.0))
            if line.ok:
                self.lines.append(line)
        self._elements = None

    def src(self, box):
        """Region-local [l,t,r,b) -> source box."""
        ox, oy = self.region[0], self.region[1]
        return [int(box[0]) + ox, int(box[1]) + oy, int(box[2]) + ox, int(box[3]) + oy]

    def text(self):
        """Upright lines the defect checks may speak about."""
        return [ln for ln in self.lines if ln.sure and abs(ln.angle) < 4]

    @property
    def elements(self):
        if self._elements is None:
            self._elements = element_boxes(self)
        return self._elements


def _candidate(ctx, check, severity, score, box, summary, text=None, **evidence):
    return {"check": check, "severity": severity, "score": round(float(score), 3), "box": ctx.src(box),
            **({"text": text} if text else {}), "summary": summary, **({"evidence": evidence} if evidence else {})}


def _components(mask, connectivity=8):
    """(label image, rows of [left, top, width, height, area]) without the background row."""
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    return lab, stats[1:].tolist()


# ---------------------------------------------------------------- D1 clipping

def detect_clipping(ctx):
    out = []
    border = {"left": 0, "top": 0, "right": ctx.w, "bottom": ctx.h}
    for ln in ctx.lines:
        if ln.letters < 2 or abs(ln.angle) >= 4:
            continue
        l, t, r, b = ln.tight
        if ln.sure and ln.text.rstrip().endswith(("…", "...")) and ln.letters >= 3:
            out.append(_candidate(ctx, "clipping", "low", 0.3, ln.tight, "line shortened with an ellipsis",
                                  text=ln.text, kind="ellipsis"))
        if ln.paper < 0.5:
            continue
        il, it, _, _ = ln.inner
        ink = ln.ink[t - it:b - it, l - il:r - il]
        ends = {"right": (r, ink[:, -1]), "left": (l, ink[:, 0]), "bottom": (b, ink[-1]), "top": (t, ink[0])}
        for side, (at, row) in ends.items():
            level, px = side in ("left", "right"), int(row.sum())
            if px < (3 if level else max(6, 0.08 * (r - l))):
                continue
            if at == border[side]:
                if side in ctx.image_sides:
                    out.append(_candidate(ctx, "clipping", "high" if ln.sure else "medium", 0.95, ln.tight,
                                          f"text runs off the image's {side} border ({px} ink px on the last line)",
                                          text=ln.text, side=side, ink_px=px, kind="image_border"))
                break
            edge = ln.edges.get(side)
            if edge is not None and abs(edge - at) <= 1 and ln.letters >= 3:
                # Not softened when the reader is still sure of the words: its confidence on cut letters swings with
                # the cut's depth and the inference device, and it misreads cut letters with confidence ("Ouest loa").
                out.append(_candidate(ctx, "clipping", "high" if ln.sure else "medium", 0.9, ln.tight, f"text is cut by "
                                      f"its container's {side} edge ({px} ink px touch it)", text=ln.text, side=side,
                                      ink_px=px, edge=edge + ctx.region[0 if level else 1]))
                break
        else:
            # A cut can fall between two letters. Then the line ends against the edge while its start has room.
            end = ln.edges.get("right", ctx.w if "right" in ctx.image_sides else None)
            start = ln.edges.get("left", max(0, l - (b - t)))
            near = 0 if end is None else end - r
            if end is not None and ln.sure and near <= max(2, 0.25 * (b - t)) and l - start >= 2 * near + 4:
                whole = "right" not in ln.edges
                # Side padding is never much smaller than the padding above and below in a laid-out button or panel.
                above = min([t - ln.edges["top"] if "top" in ln.edges else 999,
                             ln.edges["bottom"] - b if "bottom" in ln.edges else 999])
                above = 0 if above == 999 else above
                out.append(_candidate(ctx, "clipping", "medium" if whole or above >= 2 * near + 4 else "low", 0.5,
                                      ln.tight, f"text stops {near} px before {'the image' if whole else 'its container'}'s right edge but starts "
                                      f"{l - start} px in: cut off or cramped", text=ln.text, side="right",
                                      gap_px=near, kind="no_room"))
    return out


# ---------------------------------------------------------------- D2 overlap

def _mode(values, tol=1):
    """Centre of the most populated run of values within +-tol."""
    vals, counts = np.unique(values, return_counts=True)
    return int(vals[np.argmax([counts[(vals >= v - tol) & (vals <= v + tol)].sum() for v in vals])])


def _second_baseline(ln):
    """Rows between two baselines when a shifted second line is drawn over this one, else None: windows along the
    line show the same letter height at two positions, and both its top and its bottom move together."""
    l, t = ln.inner[:2]
    ink = ln.ink[ln.tight[1] - t:ln.tight[3] - t, ln.tight[0] - l:ln.tight[2] - l]
    h, w = ink.shape
    cols = ink.any(0)
    if cols.sum() < 12 or h < 8:
        return None
    bottoms, tops = h - 1 - np.argmax(ink[::-1], axis=0), np.argmax(ink, axis=0)
    win, rows = max(8, 2 * h), []
    for x0 in range(0, max(1, w - win + 1), max(3, h // 3)):
        sel = cols[x0:x0 + win]
        if sel.sum() >= 4:
            top, bottom = tops[x0:x0 + win][sel], bottoms[x0:x0 + win][sel]
            rows.append((_mode(top), _mode(bottom), np.quantile(top, 0.1), np.quantile(bottom, 0.9)))
    if len(rows) < 4:
        return None
    ts, bs, highest, lowest = np.array(rows).T
    hm = int(np.median(bs - ts))
    single = np.abs(bs - ts - hm) <= 1
    if single.sum() < 3:
        hm = int((bs - ts).min())
        single = np.abs(bs - ts - hm) <= 1
    if single.sum() < 2:
        return None
    t1, b1 = ts[single], bs[single]
    lo, hi = int(t1.min()), int(t1.max())
    d = hi - lo
    # Cap versus x-height steps are about a third of the line and alternate word by word; a colliding second line
    # shifts by half a line or more and fills one contiguous stretch.
    if not max(6, 0.5 * hm) <= d <= 1.5 * hm + 2:
        return None
    at_lo, at_hi = np.abs(t1 - lo) <= 1, np.abs(t1 - hi) <= 1
    seq = ["lo" if a else "hi" for a, b in zip(at_lo, at_hi) if a or b]
    if min(at_lo.sum(), at_hi.sum()) < 2 or sum(a != b for a, b in zip(seq, seq[1:])) > 2:
        return None
    upper, lower = np.median(b1[at_lo]), np.median(b1[at_hi])
    # Somewhere each line must stand alone. In "HP 77 wave 3" the bars and slants look like a raised baseline, but the
    # stems beside them still reach the true one.
    if lowest[single][at_lo].min() > (upper + lower) / 2 or highest[single][at_hi].max() < (lo + hi) / 2:
        return None
    return d if abs(lower - upper - d) <= max(0.5, 0.1 * d) else None


def _crossing_edge(steps):
    """A column whose brightness step is unbroken for the whole height (well above and below the text)."""
    if steps.shape[1] < 4:
        return None
    share = (steps > 14).mean(0)
    k = int(share.argmax())
    return k if share[k] >= 0.97 else None


def _foreign_to_ink(px, bg, colour):
    """True when the letters in `px` (drawn on `bg`) are not in `colour`: a bold stem, or a key chip filled in the
    text's own colour, is part of the line, not something laid over it. Pixels on the way from `bg` to `colour` (that
    colour itself, edge blends, the surface's own pixels inside the line's box) say nothing about the letters, so the
    letters are what stands off that line."""
    bg, colour = np.asarray(bg, np.float32), np.asarray(colour, np.float32)
    ink = px[np.abs(px - bg).max(-1) > 80]
    way = colour - bg
    t = np.clip((ink - bg) @ way / max(float(way @ way), 1.0), 0, 1)
    off = np.abs(ink - (bg + t[:, None] * way)).max(-1) > 60
    return len(ink) > 0 and off.sum() >= 0.2 * len(ink)


def _covered_end(ctx, a, c):
    """Columns of `a` hidden under the surface `c` stands on (a badge, chip or popover over a label), else None.

    `a` is covered when its ink runs straight into a surface of another colour, with none of its own background in
    between, and that one surface reaches on, unbroken, to the text `c` it carries. A label that merely sits beside a
    chip keeps a strip of its own background before the chip begins; a label cut by its own button meets the page, not
    the surface of text further along the row."""
    if np.abs(a.bg.astype(np.float32) - c.bg).max() <= 40:
        return None
    t, b = a.tight[1], a.tight[3]
    rows = slice(t + (b - t) // 4, b - (b - t) // 4)
    if not _foreign_to_ink(ctx.rgb[rows, a.tight[0]:a.tight[2]].astype(np.float32), a.bg, c.bg):
        return None
    if c.tight[0] >= a.tight[2] - 1:                      # c to the right: from a's last ink column to c's first
        span = list(range(a.tight[2], c.tight[0]))
    elif c.tight[2] <= a.tight[0] + 1:                    # c to the left: from a's first ink column back to c's last
        span = list(range(a.tight[0] - 1, c.tight[2] - 1, -1))
    else:
        return None
    if len(span) > 2 * (b - t) + 8:                       # a badge's text starts within its padding of the edge
        return None
    start = None
    for step, x in enumerate(span):
        band = ctx.rgb[rows, x].astype(np.float32)
        on_c = np.abs(np.median(band, axis=0) - c.bg).max() <= 24 and (np.abs(band - c.bg).max(-1) <= 24).mean() >= 0.9
        if start is None:
            if on_c:
                if step > 1:
                    return None                         # a's own background or something else came first
                start = x
            elif (np.abs(band - a.bg).max(-1) <= 24).mean() >= 0.9:
                return None                             # a's own background first: the two only sit side by side
        elif not on_c:
            return None                                 # the surface breaks before c's text: not the one c stands on
    return start


def _surface_inside(ctx, ln):
    """(x, colour) where a filled surface starts inside one read line and the line's ink runs straight into it, else
    None. The reader often reads a label and the badge drawn over its end as one line ("Team plaMost popular")."""
    l, t, r, b = ln.tight
    rows = ctx.rgb[t + (b - t) // 4:b - (b - t) // 4, l:r].astype(np.float32)
    # Sure text only (art can read as a gibberish line), on a plain background: on a photo or texture, flat patches are
    # scenery.
    if not ln.sure or ln.noise > 6 or rows.shape[0] < 3 or rows.shape[1] < 24:
        return None
    med = np.median(rows, axis=0)                                  # per column
    share = (np.abs(rows - med).max(-1) <= 24).mean(0)
    foreign = (np.abs(med - ln.bg).max(-1) > 40) & (share >= 0.6)
    run = 10
    for x in range(1, len(foreign) - run):
        if not foreign[x:x + run].all() or foreign[x - 1]:
            continue
        colour = np.median(med[x:x + run], axis=0)
        if np.abs(med[x:x + run] - colour).max() > 24:
            continue
        before = rows[:, max(0, x - 3):x]
        own = (np.abs(before - ln.bg).max(-1) <= 24).mean(0)
        ink = ((np.abs(before - ln.bg).max(-1) > 80) & (np.abs(before - colour).max(-1) > 80)).sum(0)
        if own.max() >= 0.95 or ink.max() < 2:
            continue
        if _foreign_to_ink(rows[:, :x], ln.bg, colour):
            return l + x, colour
    return None


def detect_overlap(ctx):
    out = []
    for ln in (ln for ln in ctx.lines if ln.letters >= 3 and abs(ln.angle) < 15):   # colliding lines read as a slanted one
        d = _second_baseline(ln)
        if d:
            out.append(_candidate(ctx, "overlap", "high", 0.8, ln.tight, f"two lines of text {d} px apart are drawn "
                                  "over each other", text=ln.text, offset_px=d))
            continue
        hidden = _surface_inside(ctx, ln)
        if hidden:
            at = hidden[0] + ctx.region[0]
            out.append(_candidate(ctx, "overlap", "high", 0.7, ln.tight, f"text runs under another element at x={at}: "
                                  "the letters stop where a filled surface with text of its own begins",
                                  text=ln.text, kind="covered", edge_x=at))
            continue
        # Large, sharp, high-contrast letters on a plain surface that still read as gibberish are drawn over something.
        if ln.confidence < GARBLED and ln.letters >= 5 and ln.noise <= 4 and ln.body[1] - ln.body[0] >= 10:
            px = ctx.rgb[ln.inner[1]:ln.inner[3], ln.inner[0]:ln.inner[2]][ln.ink].astype(np.float32)
            far = np.abs(px - ln.bg).sum(1)
            if contrast_ratio(np.median(px[far >= np.quantile(far, 0.6)], axis=0), ln.bg) >= 3:
                out.append(_candidate(ctx, "overlap", "medium", 1 - ln.confidence, ln.tight, "large clear letters that do "
                                      f"not read as words ({ln.confidence:.0%} sure): text drawn over other text, or an "
                                      "ornamental font", text=ln.text, kind="garbled", confidence=ln.confidence))
    level = [ln for ln in ctx.lines if abs(ln.angle) < 4 and ln.letters >= 2]
    for i, a in enumerate(level):
        for c in level[i + 1:]:
            rows = min(a.body[1], c.body[1]) - max(a.body[0], c.body[0])
            cols = min(a.tight[2], c.tight[2]) - max(a.tight[0], c.tight[0])
            short = min(a.body[1] - a.body[0], c.body[1] - c.body[0])
            if rows >= 0.5 * short and (a.sure or c.sure) and cols < 0.3 * min(a.tight[2] - a.tight[0],
                                                                                c.tight[2] - c.tight[0]):
                for under, over in ((a, c), (c, a)):
                    at = _covered_end(ctx, under, over)
                    if at is not None:
                        out.append(_candidate(ctx, "overlap", "high", 0.7, _union(under.tight, over.tight),
                                              f"text runs under another element at x={at + ctx.region[0]}: "
                                              f"\"{under.text}\" is covered by \"{over.text}\"",
                                              text=f"{under.text} / {over.text}", kind="covered",
                                              edge_x=at + ctx.region[0]))
                        break
            if rows < max(3, 0.25 * short) or cols < 0.3 * min(a.tight[2] - a.tight[0], c.tight[2] - c.tight[0]) \
                    or not (a.sure or c.sure):
                continue
            out.append(_candidate(ctx, "overlap", "high", 0.75, _union(a.tight, c.tight), f"two text lines are drawn "
                                  f"over each other ({rows} px)", text=f"{a.text} / {c.text}", overlap_px=rows))
    for ln in ctx.text():
        l, t, r, b = ln.tight
        h = b - t
        top, bottom = max(0, t - h), min(ctx.h, b + h)
        if r - l < 3 * h or bottom - top < 2.4 * h:
            continue
        x = _crossing_edge(ctx.gx[top:bottom, l + h:r - h])
        if x is not None:
            at = l + h + x + ctx.region[0]
            out.append(_candidate(ctx, "overlap", "medium", 0.5, ln.tight, f"an element edge at x={at} runs straight "
                                  "through this text", text=ln.text, edge_x=at))
    return out


# ---------------------------------------------------------------- D3 contrast

def _letters_on_plain(px):
    """(ink, background) pixels of one window judged by its own surface, which may shade from top to bottom as bars do;
    empty unless that surface is smooth and what stands on it covers about what letters cover."""
    nothing = px[:0, 0]
    rows = np.median(px, axis=1)
    rows = np.median(np.stack([np.roll(rows, n, 0) for n in (-2, -1, 0, 1, 2)]), axis=0) if len(rows) >= 9 else rows
    far = np.abs(px.astype(np.float32) - rows[:, None]).max(-1).clip(0, 255).astype(np.uint8)
    ink = far > max(8, cv2.threshold(far, 0, 255, cv2.THRESH_OTSU)[0])
    paper = far <= 8
    return (px[ink], px[paper]) if 0.05 < ink.mean() < 0.45 and paper.mean() > 0.4 else (nothing, nothing)


def line_contrast(ctx, ln):
    """(ratio, window box, ink colour, background colour) where the line is hardest to read: in each window the ink's
    core against the pixels 1-3 px around it, so a dark outline or a shadow counts as the background it provides."""
    l, t, r, b = ln.inner
    out = ln.edges     # what lies past a container edge is not behind the text
    x0, y0 = max(out.get("left", 0), l - 3), max(out.get("top", 0), t - 3)
    x1, y1 = min(out.get("right", ctx.w), r + 3), min(out.get("bottom", ctx.h), b + 3)
    ink = np.zeros((y1 - y0, x1 - x0), np.uint8)
    ink[t - y0:b - y0, l - x0:r - x0] = ln.ink
    k = np.ones((3, 3), np.uint8)
    near = cv2.dilate(ink, k)
    ring = (cv2.dilate(near, k, iterations=2) > 0) & (near == 0)
    core = cv2.erode(ink, k) > 0
    if core.sum() < 0.15 * ink.sum():
        core = ink > 0
    rgb = ctx.rgb[y0:y1, x0:x1]
    h, w = b - t, x1 - x0
    win = max(12, 2 * h)
    worst = None
    on_paper = np.abs(rgb.astype(np.int16) - ln.bg.astype(np.int16)).max(-1) <= 24
    windows = [slice(a, min(w, a + win)) for a in range(0, max(1, w - win // 2), max(6, h))]
    # One background and one ink threshold cannot describe a line that runs on over a surface of another colour.
    split = any(on_paper[:, z].mean() < 0.15 for z in windows)
    for z in windows:
        a = z.start
        fg_px, bg_px = _letters_on_plain(rgb[t - y0:b - y0, z]) if split else \
            (rgb[:, z][core[:, z]], rgb[:, z][ring[:, z]])
        if len(fg_px) < 8 or len(bg_px) < 8:
            continue
        bg = np.median(bg_px, axis=0)
        # Anti-aliased strokes thin out towards the background: the ink's true colour is its far end.
        d = np.abs(fg_px.astype(np.float32) - bg).sum(1)
        fg = np.median(fg_px[d >= np.quantile(d, 0.6)], axis=0)
        ratio = float(contrast_ratio(fg, bg))
        if worst is None or ratio < worst[0]:
            worst = (ratio, [x0 + a, t, min(x0 + a + win, r), b], fg, bg)
    return worst


def detect_contrast(ctx):
    out = []
    for ln in ctx.text():
        h = ln.tight[3] - ln.tight[1]
        res = line_contrast(ctx, ln)
        large = h >= 24
        need = 3.0 if large else 4.5
        if res and res[0] < 1.15 or ln.letters < 3 and h >= 40:
            continue    # a line this legible has more contrast than that: the tones were not separated; or a big ornament
        if res and res[0] < need - 0.25:
            ratio, win, fg, bg = res
            box = ln.tight if ln.tight[0] <= (win[0] + win[2]) // 2 <= ln.tight[2] else _union(ln.tight, win)
            sev = "high" if ratio < (1.8 if large else 2.2) else "medium" if ratio < (2.4 if large else 3.2) else "low"
            out.append(_candidate(ctx, "contrast", sev, 1.0 - ratio / need, box, f"text contrast {ratio:.2f}:1 "
                                  f"(WCAG AA needs {need}:1 for {'large' if large else 'normal'} text)", text=ln.text,
                                  ratio=round(ratio, 2), weakest_window=ctx.src(win), fg=[int(v) for v in fg],
                                  bg=[int(v) for v in bg]))
        elif h < 8 and ln.letters >= 3:
            out.append(_candidate(ctx, "contrast", "medium" if h < 6 else "low", 0.3, ln.tight, f"text is only {h} px "
                                  "tall: too small to read at 1x", text=ln.text, kind="small_text", height_px=h))
    return out


# ---------------------------------------------------------------- D4 alignment

def element_boxes(ctx):
    """Flat rectangular elements (buttons, cards, rows, panels), whatever they sit on: connected areas of one colour
    with straight sides. Returns [(box, colour)]."""
    lab, rows = _components(ctx.grad <= 2, 4)
    out = []
    for i, (l, t, w, h, area) in enumerate(rows, 1):
        if w < 24 or h < 12 or area < 0.45 * w * h or (w >= 0.9 * ctx.w and h >= 0.9 * ctx.h):
            continue
        if l <= 1 or t <= 1 or l + w >= ctx.w or t + h >= ctx.h:
            continue    # cut by the region border: its edge is not the element's
        part = lab[t:t + h, l:l + w] == i
        # Text inside may break the fill; the sides may not.
        if min(part[1].mean(), part[-2].mean(), part[:, 1].mean(), part[:, -2].mean()) < 0.6:
            continue
        out.append(([l - 1, t - 1, l + w, t + h], np.median(ctx.rgb[t:t + h, l:l + w][part], axis=0)))
    return out


def _runs(items, along, across):
    """Groups of same-looking siblings stacked `along` one axis: equal size and colour, near-equal `across` edge."""
    groups = []
    for box, colour in sorted(items, key=lambda it: it[0][along]):
        for g in groups:
            ref, ref_colour = g[-1]
            size = ref[along + 2] - ref[along]
            if abs((box[2] - box[0]) - (ref[2] - ref[0])) <= 2 and abs((box[3] - box[1]) - (ref[3] - ref[1])) <= 2 \
                    and abs(box[across] - ref[across]) <= 6 and 0 <= box[along] - ref[along + 2] <= 3 * size \
                    and np.abs(colour - ref_colour).max() <= 24:
                g.append((box, colour))
                break
        else:
            groups.append([(box, colour)])
    return [[b for b, _ in g] for g in groups if len(g) >= 3]


def detect_alignment(ctx):
    out = []
    for along, across, edge, name in ((1, 0, "left", "vertical"), (0, 1, "top", "horizontal")):
        for g in _runs(ctx.elements, along, across):
            edges = [b[across] for b in g]
            mode = max(set(edges), key=edges.count)
            n = edges.count(mode)
            if n >= 2 and n > len(g) / 2:
                for b in g:
                    off = b[across] - mode
                    if 1 <= abs(off) <= 4:
                        out.append(_candidate(ctx, "alignment", "medium" if abs(off) >= 2 else "low",
                                              0.5 + 0.1 * abs(off), b, f"{edge} edge is {off:+d} px off the "
                                              f"{mode + ctx.region[across]} shared by {n} same-size siblings",
                                              offset_px=off))
            gaps = [c[along] - a[along + 2] for a, c in zip(g, g[1:])]
            if len(gaps) < 3:
                continue
            med = float(np.median(gaps))
            odd = [i for i, v in enumerate(gaps) if abs(v - med) > 2]
            if len(odd) == 1 and abs(gaps[odd[0]] - med) > max(3.0, 0.25 * med):
                gap = gaps[odd[0]]
                out.append(_candidate(ctx, "alignment", "medium", 0.5 + min(0.4, abs(gap - med) / max(med, 1)),
                                      _union(g[odd[0]], g[odd[0] + 1]), f"{name} gap of {gap} px between repeated "
                                      f"elements where the others use {med:.0f} px", gap_px=int(gap), median_gap_px=med))
    return out


# ---------------------------------------------------------------- D5 artifacts

def _magenta(ctx):
    mask = cv2.inRange(ctx.rgb_raw, (235, 0, 235), (255, 30, 255))
    if ctx.alpha is not None:
        mask[ctx.alpha == 0] = 0
    total = cv2.countNonZero(mask)
    if not total:
        return []
    if total > 0.25 * mask.size:
        return [_candidate(ctx, "artifacts", "low", 0.2, [0, 0, ctx.w, ctx.h], "pure magenta covers over a quarter of "
                           "the picture: a chroma key background?", kind="magenta_key")]
    out = []
    for l, t, w, h, area in _components(mask)[1]:
        if area >= 12:
            thin = min(w, h) <= 3 and max(w, h) >= 24 or w >= 0.95 * ctx.w or h >= 0.95 * ctx.h
            out.append(_candidate(ctx, "artifacts", "low" if thin else "high", 0.9 + min(0.1, area / 1e5),
                                  [l, t, l + w, t + h], f"{area} pure-magenta pixels: "
                                  + ("a thin marker or separator line" if thin else "missing texture or shader"),
                                  kind="magenta", pixels=area))
    return out


def _highpass(v):
    return v - cv2.blur(v.reshape(-1, 1), (1, 31)).ravel()


def _corr(a, b):
    a, b = _highpass(a), _highpass(b)
    return float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-6)), float(a.std()), float(b.std())


def _seams(ctx):
    """A straight brightness step through one continuous texture. Four things tell it from a drawn edge (a frame, a
    column, a table line): the pattern carries on across the line as well as it does between any two neighbouring
    columns, both sides are equally rough, the step stays the same size all along, and it lasts past the line."""
    out = []
    quiet = np.zeros((ctx.h, ctx.w), bool)
    for ln in ctx.lines:
        l, t, r, b = ln.box
        quiet[max(0, t - 4):b + 4, max(0, l - 4):r + 4] = True
    for vertical in (True, False):
        g = (ctx.gray if vertical else ctx.gray.T).astype(np.float32)
        H, W = g.shape
        if W < 24 or H < 64:
            continue
        step = np.zeros_like(g)
        step[:, 1:] = g[:, 1:] - g[:, :-1]
        D = np.abs(step)
        left, right = cv2.blur(np.roll(D, 4, 1), (3, 25)), cv2.blur(np.roll(D, -4, 1), (3, 25))
        sign = np.abs(cv2.blur(step, (1, 25)))
        cond = (sign > 2 * np.minimum(left, right) + 4) & (sign > np.maximum(left, right) + 4) \
            & (sign > 0.7 * cv2.blur(D, (1, 25)))
        cond[:, :10] = cond[:, -10:] = False
        cond &= ~(quiet if vertical else quiet.T)
        cond = cv2.morphologyEx(cond.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((31, 1), np.uint8))
        need = max(64, int(0.12 * H))
        for x, y, w, h, _ in _components(cv2.morphologyEx(cond, cv2.MORPH_OPEN, np.ones((need, 1), np.uint8)))[1]:
            if w > 4:
                continue
            c = x + int(D[y:y + h, x:x + w].mean(0).argmax())
            z = g[y:y + h]
            across, ra, rb = _corr(z[:, c - 1], z[:, c])
            inside = min(_corr(z[:, c - 2], z[:, c - 1])[0], _corr(z[:, c], z[:, c + 1])[0])
            jump = step[y:y + h, c]
            size = float(np.median(jump))
            local = cv2.blur(jump.reshape(-1, 1), (1, 17)).ravel()
            spread = float(np.quantile(local, 0.9) - np.quantile(local, 0.1))
            past = float(np.median(z[:, c + 1:c + 9].mean(1) - z[:, c - 9:c - 1].mean(1)))
            if across < 0.6 or across < 0.75 * inside or min(ra, rb) < 1.5 or not 0.6 <= ra / rb <= 1.7 \
                    or abs(size) < 6 or spread > 0.5 * abs(size) or not 0.7 <= past / size <= 1.3:
                continue
            # Rendering never softens a seam: a drawn edge spreads over its neighbours.
            if max(abs(float(np.median(step[y:y + h, c + k]))) for k in (-2, -1, 1, 2)) > 0.15 * abs(size):
                continue
            if h > 0.9 * H and min(c, W - c) < 0.05 * W:      # a frame around the picture
                continue
            rgb = (ctx.rgb[y:y + h, c - 1:c + 1] if vertical else ctx.rgb[c - 1:c + 1, y:y + h].transpose(1, 0, 2))
            a, b = np.median(rgb.astype(np.float32), axis=0)
            if np.ptp(a - b) > 40:       # two materials, not one that got brighter
                continue
            box = [c - 2, y, c + 2, y + h] if vertical else [y, c - 2, y + h, c + 2]
            out.append(_candidate(ctx, "artifacts", "medium", 0.5 + min(0.4, h / H),
                                  _cut(box, [0, 0, ctx.w, ctx.h]),
                                  f"{'vertical' if vertical else 'horizontal'} seam: one texture jumps {abs(size):.0f} "
                                  f"levels along a straight {h} px line", kind="seam", length_px=h,
                                  step=round(size, 1), continuity=round(across, 2),
                                  steadiness=round(1 - spread / abs(size), 2)))
    return out


def _block_view(a, s):
    h, w = a.shape[0] // s * s, a.shape[1] // s * s
    return a[:h, :w].reshape(h // s, s, w // s, s, *a.shape[2:]).swapaxes(1, 2)


def _block_share(mask, s):
    """Share of true pixels in every s x s block."""
    hb, wb = mask.shape[0] // s, mask.shape[1] // s
    return cv2.resize(mask[:hb * s, :wb * s].astype(np.float32), (wb, hb), interpolation=cv2.INTER_AREA)


def _zfight(ctx, s=8):
    if ctx.h < s or ctx.w < s:
        return []
    th, tv = _block_share(ctx.gx > 24, s), _block_share(ctx.gy > 24, s)
    trans = (th + tv) / 2
    flag = (trans >= 0.4) & (np.minimum(th, tv) >= 0.25) & (trans < 0.95)
    for ln in ctx.lines:
        l, t, r, b = ln.box
        flag[max(0, t - 4) // s:(b + 4) // s + 1, max(0, l - 4) // s:(r + 4) // s + 1] = False
    ys, xs = np.nonzero(flag)
    if not ys.size:
        return []
    blocks = _block_view(ctx.gray, s)[ys, xs].reshape(len(ys), -1).astype(np.float32)
    lo, hi = blocks.min(1, keepdims=True), blocks.max(1, keepdims=True)
    near_lo, near_hi = (blocks <= lo + 0.2 * (hi - lo)).mean(1), (blocks >= hi - 0.2 * (hi - lo)).mean(1)
    two = (near_lo + near_hi >= 0.85) & (np.minimum(near_lo, near_hi) >= 0.25) & ((hi - lo).ravel() >= 30)
    flag[ys[~two], xs[~two]] = False
    out, places, total = [], 0, 0
    for l, t, w, h, n in _components(flag, 4)[1]:
        if n < 4:
            continue
        z = ctx.gray[t * s:(t + h) * s, l * s:(l + w) * s].astype(np.float32)
        z -= cv2.blur(z, (9, 9))
        repeat = float((z[4:, 4:] * z[:-4, :-4]).mean()) / (float((z * z).mean()) + 1e-6)
        if repeat > 0.6:        # an ordered dither repeats every 4 px along the diagonal; two fighting surfaces do not
            places, total = places + 1, total + n
            continue
        out.append(_candidate(ctx, "artifacts", "medium", 0.5 + min(0.45, n / 64), [l * s, t * s, (l + w) * s, (t + h) * s],
                              f"irregular two-tone pixel interleave over {n} blocks: z-fighting or shimmering noise",
                              kind="zfight", blocks=n))
    if places:
        out.append(_candidate(ctx, "artifacts", "low", 0.3, [0, 0, ctx.w, ctx.h], f"regular dither pattern in {places} "
                              f"place(s), {total} blocks: screen-door transparency or a palette image", kind="dither",
                              blocks=total))
    return out


def detect_artifacts(ctx):
    return _magenta(ctx) + _seams(ctx) + _zfight(ctx)


# ---------------------------------------------------------------- D6 blank / missing

def _checkers(ctx, s=16):
    """Exact two-colour checker cells (missing-texture placeholder), on two grids."""
    out = []
    for off in (0, s // 2):
        rgb, gx, gy = ctx.rgb_raw[off:, off:], ctx.gx[off:, off:], ctx.gy[off:, off:]
        if rgb.shape[0] < s or rgb.shape[1] < s:
            continue
        th, tv = _block_share(gx > 20, s), _block_share(gy > 20, s)
        ys, xs = np.nonzero((th > 0.02) & (tv > 0.02) & ((th + tv) / 2 < 0.3) & (np.abs(th - tv) < 0.08))
        if not ys.size:
            continue
        two = np.zeros(th.shape, np.uint8)
        blocks = _block_view(rgb, s)[ys, xs].reshape(len(ys), -1, 3)
        first = (blocks == blocks[:, :1]).all(-1)
        share = first.mean(1)
        other = blocks[np.arange(len(ys)), first.argmin(1)][:, None]
        two[ys, xs] = (share >= 0.3) & (share <= 0.7) & (first | (blocks == other).all(-1)).all(1)
        out += [_candidate(ctx, "blank", "high", 0.85,
                           [l * s + off, t * s + off, (l + w) * s + off, (t + h) * s + off],
                           f"exact two-colour checker over {n} blocks: missing-texture placeholder", kind="checker",
                           blocks=n) for l, t, w, h, n in _components(two, 4)[1] if n >= 4]
    return out


def detect_blank(ctx):
    if float(ctx.gray.std()) < 1.0 and (ctx.alpha is None or int(ctx.alpha.max()) - int(ctx.alpha.min()) < 8):
        colour = [int(v) for v in np.median(ctx.rgb_raw.reshape(-1, 3), axis=0)]
        return [_candidate(ctx, "blank", "high", 1.0, [0, 0, ctx.w, ctx.h], "the whole region is one flat colour "
                           f"{colour}: blank or missing frame", kind="flat_frame", colour=colour)]
    out = []
    if ctx.alpha is not None:
        clear = ctx.alpha < 16
        if clear.any() and clear.mean() < 0.5:
            for l, t, w, h, _ in _components(clear, 4)[1]:
                if w >= 32 and h >= 32 and l > 0 and t > 0 and l + w < ctx.w and t + h < ctx.h:
                    out.append(_candidate(ctx, "blank", "medium", 0.6, [l, t, l + w, t + h], "transparent hole inside "
                                          "an opaque image: missing content", kind="transparent_hole"))
    out += _checkers(ctx)
    # An exactly flat rectangle inside a busy picture. Sky, walls and gradients are never pixel-exact or square-cut.
    for l, t, w, h, area in _components(ctx.grad == 0, 4)[1]:
        if w < 48 or h < 48 or area < 0.97 * w * h or w * h > 0.5 * ctx.w * ctx.h:
            continue
        if l <= 1 or t <= 1 or l + w >= ctx.w or t + h >= ctx.h:
            continue
        pad = 24
        a, b, c, d = max(0, t - pad), min(ctx.h, t + h + pad), max(0, l - pad), min(ctx.w, l + w + pad)
        around = np.ones((b - a, d - c), bool)
        around[max(0, t - a - 2):t - a + h + 2, max(0, l - c - 2):l - c + w + 2] = False
        if not around.any():
            continue
        colour = [int(v) for v in ctx.rgb_raw[t + h // 2, l + w // 2]]
        plain = len(set(colour)) == 1 and colour[0] in (0, 127, 128, 255)
        ring = ctx.grad[a:b, c:d][around]
        flat = float((ring == 0).mean())     # interfaces are exactly flat around a card; scenes and photos are not
        if not (plain and flat < 0.64 or float((ring > 3).mean()) >= 0.35):
            continue
        out.append(_candidate(ctx, "blank", "high" if plain else "medium", 0.8 if plain else 0.55,
                              [l - 1, t - 1, l + w, t + h], f"exactly flat {w + 1}x{h + 1} px rectangle of {colour} in a "
                              "busy picture: missing or unloaded content", kind="flat_hole", colour=colour))
    return out


# ---------------------------------------------------------------- D7 triage

def triage(ctx, tiles, candidates):
    if not tiles:
        return [], []
    text = np.zeros((ctx.h, ctx.w), np.uint8)
    for ln in ctx.lines:
        l, t, r, b = ln.box
        text[t:b, l:r] = 1
    edges, text = cv2.integral((ctx.grad > 14).astype(np.uint8)), cv2.integral(text)
    weight = {"high": 3.0, "medium": 1.5, "low": 0.25}
    rows = []
    for tile in tiles:
        core = [v - ctx.region[i % 2] for i, v in enumerate(tile["core"])]
        l, t, r, b = _cut(core, [0, 0, ctx.w, ctx.h])
        if l >= r or t >= b:
            continue
        e, tx = (float(int(s[b, r]) - int(s[t, r]) - int(s[b, l]) + int(s[t, l])) / ((r - l) * (b - t))
                 for s in (edges, text))
        cand = sum(weight[cd["severity"]] for cd in candidates if cd.get("tile_id") == tile["id"])
        rows.append({"tile_id": tile["id"], "score": round(2 * e + 2 * tx + cand, 3), "edge_density": round(e, 3),
                     "text_density": round(tx, 3), "candidate_weight": cand})
    rows.sort(key=lambda row: -row["score"])
    return [row["tile_id"] for row in rows], rows


# ---------------------------------------------------------------- driver

DETECTORS = {"clipping": detect_clipping, "overlap": detect_overlap, "contrast": detect_contrast,
             "alignment": detect_alignment, "artifacts": detect_artifacts, "blank": detect_blank}


def _tile_for(box, tiles):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return next((t["id"] for t in tiles if t["core"][0] <= cx < t["core"][2] and t["core"][1] <= cy < t["core"][3]),
                None)


def normalize_checks(checks):
    if checks is None:
        return list(CHECKS)
    if isinstance(checks, str) or not isinstance(checks, (list, tuple)) or not checks:
        raise ValueError(f"checks must be a non-empty list drawn from {', '.join(CHECKS)} (omit for all)")
    bad = [c for c in checks if c not in CHECKS]
    if bad:
        raise ValueError(f"unknown checks {bad}; choose from {', '.join(CHECKS)}")
    return [c for c in CHECKS if c in checks]


def read_lines(image, region):
    """Text lines of `image` (already cropped to `region`) with source boxes, gibberish included (detect_overlap)."""
    from .reader import FAINT_CONFIDENCE, reader
    ox, oy = region[0], region[1]
    return [dict(ln, box=[ln["box"][0] + ox, ln["box"][1] + oy, ln["box"][2] + ox, ln["box"][3] + oy])
            for ln in reader.lines(np.asarray(image.convert("RGB")), least=FAINT_CONFIDENCE)]


def run(image, region, tiles=(), checks=None, image_size=None, control=True, lines=None):
    """Scan `image` (already cropped to `region`, a source box). `lines` are the text lines already read there."""
    checks = normalize_checks(checks)
    w, h = image.size
    if w * h > MAX_SCAN_PIXELS:
        raise ValueError(f"scan region is {w}x{h} ({w * h:,} px); scan at most {MAX_SCAN_PIXELS:,} px per call: "
                         "pass a box")
    tiny, no_text = min(w, h) < 8, None
    if lines is None:
        lines = []
        if not tiny and {*TEXT_CHECKS, "triage"} & set(checks):
            from .reader import Unavailable
            try:
                lines = read_lines(image, region)
            except Unavailable as exc:
                no_text = str(exc)
    ctx = Ctx(image, region, lines)
    iw, ih = image_size or (region[2], region[3])
    ctx.image_sides = {side for side, at in (("left", region[0] == 0), ("top", region[1] == 0),
                                             ("right", region[2] == iw), ("bottom", region[3] == ih)) if at}
    ran, skipped, candidates = [], [], []
    for check in checks:
        if check == "triage":
            continue
        if tiny or (no_text and check in TEXT_CHECKS):
            skipped.append({"check": check, "reason": "region smaller than 8 px" if tiny else no_text})
            continue
        candidates += DETECTORS[check](ctx)
        ran.append(check)
    candidates = _dedupe(candidates)
    for cd in candidates:
        cd["tile_id"] = _tile_for(cd["box"], tiles)
    candidates.sort(key=lambda cd: (SEVERITIES.index(cd["severity"]), -cd["score"]))
    omitted = max(0, len(candidates) - MAX_CANDIDATES)
    candidates = candidates[:MAX_CANDIDATES]
    priority, scores = [], []
    if "triage" in checks:
        priority, scores = triage(ctx, list(tiles), candidates)
        ran.append("triage")
    result = {"ran_checks": ran, "skipped_checks": skipped, "candidates": candidates, "candidates_omitted": omitted,
              "tile_priority": priority, "tile_scores": scores[:32],
              "lines": [ln for ln in lines if ln["confidence"] >= SHOWN_TEXT]}
    if control:
        detectors_ran = tuple(c for c in ran if c != "triage")
        if not detectors_ran and skipped:   # nothing was tested, so nothing is vouched for
            result["positive_control"] = {"ok": False, "checks": {}, "reason": "no detectors ran",
                                          "meaning": "every requested detector was skipped; no defect check ran"}
        else:
            result["positive_control"] = positive_control(detectors_ran)
        result["positive_control_ok"] = result["positive_control"]["ok"]
    return result


def scan_image(image):
    """Every check on a whole image (benchmarks, CLI)."""
    return run(image, [0, 0, *image.size], control=False)


CLUSTER_GAP = 24     # findings of one kind this close merge into one viewable box
CLUSTER_SIDE = 480


def _dedupe(cands):
    """One finding per problem area: near neighbours of the same check, kind and severity class merge."""
    out = []
    for cd in sorted(cands, key=lambda cd: (SEVERITIES.index(cd["severity"]), -cd["score"])):
        b = cd["box"]
        kind = (cd["check"], cd["severity"] == "low", (cd.get("evidence") or {}).get("kind"))
        for o, okind in out:
            ob = o["box"]
            u = _union(ob, b)
            if okind == kind and u[2] - u[0] <= CLUSTER_SIDE and u[3] - u[1] <= CLUSTER_SIDE and _boxes_intersect(
                    [ob[0] - CLUSTER_GAP, ob[1] - CLUSTER_GAP, ob[2] + CLUSTER_GAP, ob[3] + CLUSTER_GAP], b):
                o.setdefault("members", [list(ob)]).append(list(b))
                o["box"] = u
                break
        else:
            out.append((dict(cd), kind))
    for o, _ in out:
        if "members" in o:
            o["summary"] = f"{len(o['members'])} nearby: " + o["summary"]
            o["members"] = o["members"][:16]
    return [o for o, _ in out]


# ---------------------------------------------------------------- planted fixtures and the positive control

@lru_cache(maxsize=4)
def _font(size):
    return ImageFont.load_default(size=size)


def _smooth_noise(w, h, seed, sigma=2.0, amp=60.0, base=120.0):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(size=(h, w)), (0, 0), sigma)
    n = n / (n.std() or 1) * amp / 3 + base
    rgb = np.stack([n, n * 0.9 + 10, n * 0.8 + 20], -1)
    return np.clip(rgb, 0, 255)


def control_fixtures():
    """{check: (defective RGB image, clean RGB image, expected source box)} planted with the default font."""
    fx = {}
    f18 = _font(18)

    # D1 clipping: white label inside a dark panel, cut at the panel's right edge.
    def panel(clipped):
        im = Image.new("RGB", (320, 120), (236, 236, 236))
        d = ImageDraw.Draw(im)
        d.rectangle([40, 30, 219, 89], fill=(40, 44, 52))
        layer = Image.new("RGB", (320, 120), (40, 44, 52))
        ImageDraw.Draw(layer).text((172 if clipped else 60, 50), "Settings", font=f18, fill=(250, 250, 250))
        im.paste(layer.crop((41, 31, 219, 89)), (41, 31))
        return im
    fx["clipping"] = (panel(True), panel(False), [172, 50, 220, 74])

    # D2 overlap: one label drawn over a vertically shifted copy of another.
    def overlap(bad):
        im = Image.new("RGB", (320, 120), (250, 250, 250))
        d = ImageDraw.Draw(im)
        d.text((40, 40), "Inventory full", font=f18, fill=(20, 20, 20))
        if bad:
            d.text((96, 48), "Quest updated", font=f18, fill=(20, 20, 20))
        else:
            d.text((40, 75), "Quest updated", font=f18, fill=(20, 20, 20))
        return im
    fx["overlap"] = (overlap(True), overlap(False), [40, 40, 220, 75])

    # D3 contrast: grey on grey vs near-black on white.
    def contrast(bad):
        im = Image.new("RGB", (320, 100), (128, 128, 128) if bad else (250, 250, 250))
        ImageDraw.Draw(im).text((30, 35), "Health 87/100", font=f18, fill=(160, 160, 160) if bad else (25, 25, 25))
        return im
    fx["contrast"] = (contrast(True), contrast(False), [30, 35, 170, 60])

    # D4 alignment: a column of five buttons; one shifted 2 px.
    def column(bad):
        im = Image.new("RGB", (260, 260), (245, 245, 245))
        d = ImageDraw.Draw(im)
        for i in range(5):
            x = 40 + (2 if bad and i == 2 else 0)
            y = 20 + i * 44
            d.rectangle([x, y, x + 159, y + 31], fill=(60, 110, 200))
        return im
    fx["alignment"] = (column(True), column(False), [42, 108, 202, 140])

    # D5 artifacts: magenta patch and a seam through texture.
    def artifacts(bad):
        rgb = _smooth_noise(240, 160, seed=5)
        if bad:
            rgb[:, 120:] = np.clip(rgb[:, 120:] + 35, 0, 255)
            rgb[20:30, 20:34] = (255, 0, 255)
        return Image.fromarray(rgb.astype(np.uint8))
    fx["artifacts"] = (artifacts(True), artifacts(False), [20, 20, 34, 30])

    # D6 blank: flat grey hole in a busy texture.
    def blank(bad):
        rgb = _smooth_noise(240, 200, seed=9, sigma=1.2, amp=90)
        if bad:
            rgb[60:140, 80:180] = (90, 90, 90)
        return Image.fromarray(rgb.astype(np.uint8))
    fx["blank"] = (blank(True), blank(False), [80, 60, 180, 140])
    return fx


def _hits(found, check, box):
    for cd in found:
        b = cd["box"]
        if cd["check"] == check and cd["severity"] in ("high", "medium") and _boxes_intersect(b, box):
            return True
    return False


@lru_cache(maxsize=16)
def positive_control(checks):
    """Each requested detector must flag its planted defect and stay quiet on the clean twin."""
    fx = control_fixtures()
    rows = {}
    for check in checks:
        if check not in fx:
            continue
        bad, clean, box = fx[check]
        found_bad = run(bad, [0, 0, *bad.size], checks=[check], control=False)["candidates"]
        found_clean = run(clean, [0, 0, *clean.size], checks=[check], control=False)["candidates"]
        caught = _hits(found_bad, check, box)
        quiet = not any(cd["severity"] in ("high", "medium") for cd in found_clean)
        rows[check] = {"planted_caught": caught, "clean_quiet": quiet}
    return {"ok": all(r["planted_caught"] and r["clean_quiet"] for r in rows.values()), "checks": rows,
            "meaning": "planted-defect fixture caught and its clean twin quiet for every check that ran"}
