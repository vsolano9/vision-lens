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
READS_TEXT = (*TEXT_CHECKS, "alignment", "triage")    # checks that need the text lines: alignment for paragraphs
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


def _cheb(d):
    """np.abs(d).max(-1), the largest difference over the channels. Taken channel by channel: numpy reduces a short last
    axis many times slower."""
    if d.ndim < 2:
        return np.abs(d).max(-1)
    out = np.abs(d[..., 0])
    for i in range(1, d.shape[-1]):
        np.maximum(out, np.abs(d[..., i]), out=out)
    return out


def _mixes(x, a, b, lo=0.05):
    """Pixels (or one colour) that mix colours a and b, as anti-aliasing does. With several b (rows), one answer per
    row: give x an axis for them."""
    d = b - a
    p = ((x - a) * d).sum(-1) / np.maximum(1.0, (d * d).sum(-1))
    return (p > lo) & (p < 1 - lo) & (_cheb(x - (a + p[..., None] * d)) <= 24)


def _shifted(a, dy, dx, fill=0):
    """`a` moved so that each pixel holds its neighbour at (dy, dx); past the border: `fill`."""
    H, W = a.shape[:2]
    out = np.full_like(a, fill)
    out[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)] = \
        a[max(0, dy):H - max(0, -dy), max(0, dx):W - max(0, -dx)]
    return out


RIM_SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))     # the rim above, below, left and right of a component


def _tones(px, most, keep):
    """Up to `keep` distinct tones (medians of 5-bit colour codes, commonest first, at least 24 apart) among the `most`
    commonest codes of `px` (..., 3, uint8)."""
    flat = px.reshape(-1, 3)
    q = (flat >> 3).astype(np.int32)
    codes, inverse, counts = np.unique(q[:, 0] << 10 | q[:, 1] << 5 | q[:, 2], return_inverse=True, return_counts=True)
    order = counts.argsort()[::-1][:most]
    top, n = codes[order], counts[order]
    rank = np.full(len(codes), -1)
    rank[order] = np.arange(len(order))
    r = rank[inverse.ravel()]
    sel = r >= 0
    # Within one code each channel spans 8 levels: its median is read off a count of the low 3 bits.
    at, low = (r[sel] * 3)[:, None] + np.arange(3), flat[sel] & 7
    cum = np.bincount((at * 8 + low).ravel(), minlength=24 * len(top)).reshape(-1, 3, 8).cumsum(-1)
    mid = ((cum <= ((n - 1) // 2)[:, None, None]).sum(-1) + (cum <= (n // 2)[:, None, None]).sum(-1)) / 2
    med = 8 * (top[:, None] >> np.array([10, 5, 0]) & 31) + mid
    apart = (_cheb(med[:, None] - med[None]) > 24).tolist()
    chosen = []
    for i in range(len(med)):
        if all(apart[i][j] for j in chosen):
            chosen.append(i)
            if len(chosen) == keep:
                break
    return [med[i] for i in chosen]


def _rim(comp, n, edge, skip=None, sides=False):
    """(rim pixels, rim pixels on `edge`) of each labelled component: the 4-neighbours outside it, not in `skip`.
    With `sides`, one row per side of RIM_SIDES instead of their sums; `edge` may then hold one mask per side."""
    tot, hit = np.zeros((4, n)), np.zeros((4, n))
    for i, (dy, dx) in enumerate(RIM_SIDES):
        k, e = _shifted(comp, dy, dx), edge[i] if edge.ndim == 3 else edge
        sel = (comp == 0) & (k > 0) if skip is None else (comp == 0) & (k > 0) & ~skip
        tot[i] = np.bincount(k[sel], minlength=n)
        hit[i] = np.bincount(k[sel], weights=e[sel], minlength=n)
    return (tot, hit) if sides else (tot.sum(0), hit.sum(0))


def _two_tone(px, fill, outline, near=24):
    """Pixels of outlined letters: their fill, their outline and the blends where the two meet. A blend counts only
    beside both tones: from light to dark, half a busy scene lies on the line between them."""
    a, b = _cheb(px - fill) <= near, _cheb(px - outline) <= near
    k = np.ones((3, 3), np.uint8)
    beside = (cv2.dilate(a.astype(np.uint8), k) > 0) & (cv2.dilate(b.astype(np.uint8), k) > 0)
    out = a | b
    test = beside & ~out
    out[test] = _mixes(px[test], fill, outline)
    return out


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
        self.fill = self.outline = self.rows = self.letter_fill = None
        letters = self._letters(ctx.rgb[t:b, l:r], self.bg, self.noise)
        if letters:
            self.fill, self.outline, self.bg, self.noise, glyph, self.letter_fill, rows = letters
            self.rows = None if rows is None else [t + rows[0], t + rows[1]]
        pad = max(6, h // 2)
        wl, wt, wr, wb = max(0, l - pad), max(0, t - pad), min(ctx.w, r + pad), min(ctx.h, b + pad)
        surface = self.bg[None].astype(np.int16)
        if self.outline is not None:
            # A glossy button or a bar shades from top to bottom: each row is judged by its own surface between the
            # letters; rows above and below the box by the nearest row's.
            span = np.nonzero(glyph.any(0))[0]
            sub = ctx.rgb[t:b, l + span[0]:l + span[-1] + 1]
            free = cv2.dilate(glyph[:, span[0]:span[-1] + 1].astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
            surface = np.array([np.median(sub[y][free[y]], axis=0) if free[y].sum() >= 4 else self.bg
                                for y in range(h)]).astype(np.int16)[np.clip(np.arange(wt, wb) - t, 0, h - 1)]
        far = _cheb(ctx.rgb[wt:wb, wl:wr].astype(np.int16) - surface[:, None])
        if self.noise <= 6 and abs(angle) < 4:
            self._find_edges(far > max(EDGE_STEP, 5 * self.noise),
                             None if self.outline is None else ctx.rgb[wt:wb, wl:wr].astype(np.int16), wl, wt)
            self._drop_crossed(ctx.rgb[wt:wb, wl:wr].astype(np.float32), wl, wt)
        self.inner = [max(l, self.edges.get("left", l)), max(t, self.edges.get("top", t)),
                      min(r, self.edges.get("right", r)), min(b, self.edges.get("bottom", b))]
        l, t, r, b = self.inner
        self.ok = r - l >= 4 and b - t >= 4
        if not self.ok:
            return
        far = np.clip(far[t - wt:b - wt, l - wl:r - wl], 0, 255).astype(np.uint8)
        self.paper = float((far <= 24).mean())     # share of the box that is background; key caps in a row mix tones
        if self.outline is None:
            self.ink = self._own(far > max(cv2.threshold(far, 0, 255, cv2.THRESH_OTSU)[0], 3))
        else:       # outlined letters are their two tones next to this line's glyphs; a busy scene behind them is not
            box_l, box_t = self.box[:2]
            near = cv2.dilate(glyph[t - box_t:b - box_t, l - box_l:r - box_l].astype(np.uint8), np.ones((3, 3), np.uint8))
            self.ink = self._own(_two_tone(ctx.rgb[t:b, l:r].astype(np.float32), self.fill, self.outline) & (near > 0))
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
        tones = _tones(band, 8, 2)      # flat surfaces: the two commonest colours are paper and ink
        near = [_cheb(band.astype(np.float32) - tone) <= 16 for tone in tones]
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
        return colour, float(np.median(_cheb(band[mask].astype(np.float32) - colour)))

    @staticmethod
    def _letters(px, bg, noise):
        """(fill, outline, surface, noise, glyph mask, fill mask, letter rows) of the whole line box, for this line's
        letters only: the rows span most of its glyphs with their outline (an x-height line has small letters). Games draw letters of one tone inside a thin outline
        of another; their middle rows are then mostly letter, and `_background` takes the fill or the outline for the
        surface. Outlined letters: pieces of one tone that stay off the box's rim, each enclosed by a thin second tone
        of clearly different brightness that is not a blend of the first with the rim's tone. Plain letters keep `bg`
        unless it is one flat tone (`noise` low) that hardly touches the rim while forming strokes (black glyphs on a
        glossy band). None: no change."""
        H, W = px.shape[:2]
        if H < 7 or W < 12:
            return None
        tones = np.array(_tones(px, 48, 6), np.float32)
        f = px.astype(np.float32)
        T = len(tones)
        low, near = _cheb(f - tones[0]), np.zeros((H, W), np.intp)     # the nearest tone, the first on a tie
        for i in range(1, T):
            gap = _cheb(f - tones[i])
            closer = gap < low
            low[closer], near[closer] = gap[closer], i
        lab = np.where(low <= 20, near, -1)
        frame = np.ones((H, W), bool)
        frame[2:-2, 2:-2] = False
        rim = np.bincount(lab[frame] + 1, minlength=T + 1)[1:] / frame.sum()
        s0 = int(rim.argmax())

        band = max(3.0, 0.15 * H)
        best = None
        lum = [relative_luminance(t) for t in tones]
        flat_lab, flat_f, inside = lab.ravel(), f.reshape(-1, 3), ~frame
        for a in range(T):
            n, comp = cv2.connectedComponents((lab == a).astype(np.uint8), connectivity=4)
            if n < 3:
                continue
            outer = np.bincount(comp[frame], minlength=n)
            size = np.bincount(comp.ravel(), minlength=n)
            # Each piece's rim: its 4-neighbours outside it and off the box's frame, once per side they touch it.
            free, piece = (comp == 0) & inside, comp > 0
            below, above = free[:-1] & piece[1:], free[1:] & piece[:-1]
            left, right = free[:, :-1] & piece[:, 1:], free[:, 1:] & piece[:, :-1]
            i, j = np.flatnonzero(left), np.flatnonzero(right)
            at = np.concatenate((np.flatnonzero(below), np.flatnonzero(above) + W, i + i // (W - 1), j + j // (W - 1) + 1))
            of = np.concatenate((comp[1:][below], comp[:-1][above], comp[:, 1:][left], comp[:, :-1][right]))
            tot = np.bincount(of, minlength=n)
            can = (tot >= 4) & (outer <= 0.1 * size)
            can[0] = False
            if can.sum() < 2:
                continue
            # Rim pixels of each tone, per piece; unlabelled ones count for tone c when they blend a and c.
            tone_of = flat_lab[at]
            tinted = tone_of >= 0
            blend_of, blend_px = of[~tinted], flat_f[at[~tinted]]
            mixed = _mixes(blend_px[:, None], tones[a], tones)
            hits = np.bincount(of[tinted] * T + tone_of[tinted], minlength=n * T) + \
                np.bincount((blend_of[:, None] * T + np.arange(T))[mixed], minlength=n * T)
            hits = hits.reshape(n, T)
            blend = _mixes(tones, tones[a], tones[s0])
            for c in range(T):
                if c == a or (max(lum[a], lum[c]) + 0.05) / (min(lum[a], lum[c]) + 0.05) < 3 or blend[c]:
                    continue
                hit = hits[:, c]
                ok = can & (hit >= 0.6 * tot)
                if ok.sum() < 2:
                    continue
                fill = ok[comp]
                if fill.mean() < 0.02 or fill.any(0).mean() < 0.4:
                    continue
                # Letter-high glyphs: the counters of dark letters are small holes of the light surface showing through.
                # Pixel fonts join a glyph's strokes corner to corner, so a glyph is its pieces taken 8-connected.
                tall = np.median(cv2.connectedComponentsWithStats(fill.astype(np.uint8), connectivity=8)[2][1:, 3])
                if tall < 0.3 * H:
                    continue
                reach = cv2.distanceTransform((~fill).astype(np.uint8), cv2.DIST_L2, 3)
                beyond = (reach > band) & (reach <= band + 2) & ~frame
                if beyond.any() and float((lab[beyond] == c).mean()) > 0.35:
                    continue        # a thick plate of the second tone, not an outline
                enc = float(hit[ok].sum() / tot[ok].sum())
                if best is None or enc > best[0]:
                    best = (enc, a, c, fill)
        if best is not None:
            _, a, c, fill = best
            edge, loose = lab == c, lab < 0
            edge[loose] = _mixes(f[loose], tones[a], tones[c])
            found = Line._outlined(f, lab, tones, a, c, fill, edge, band)
            if found:
                return found
        own = _cheb(f - bg) <= 20
        thin = cv2.erode(own.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).sum() < 0.25 * own.sum()
        if noise > 6 or own[frame].mean() >= 0.15 or not thin:
            return None     # a busy scene's median is no letter colour
        # `bg` hardly touches the rim and forms strokes, not an area: it is the letters' own tone, and the surface is
        # the tone around those strokes that also reaches the rim. Unless a tone of its own hugs the strokes: that is
        # an outline the search above missed (soft, anti-aliased letters), and the surface lies past it.
        k = np.ones((3, 3), np.uint8)
        around = (cv2.dilate(own.astype(np.uint8), k, iterations=2) > 0) & ~own
        near = (cv2.dilate(own.astype(np.uint8), k) > 0) & ~own
        past = (cv2.dilate(own.astype(np.uint8), k, iterations=3) > 0) & ~own & ~near

        def major(m):
            v = lab[m]
            v = v[v >= 0]
            return int(np.bincount(v).argmax()) if v.size else None
        s, hug = major(past), major(near)
        if s is None or rim[s] < 0.15 or hug is not None and hug != s and contrast_ratio(tones[hug], tones[s]) >= 1.5:
            return None
        surface_px = f[around & (lab == s)]
        if not surface_px.size:
            return None
        colour = np.median(surface_px, axis=0)
        return None, None, colour, float(np.median(_cheb(f[around] - colour))), None, None, None

    @staticmethod
    def _outlined(f, lab, tones, a, c, fill, edge, band):
        """`_letters`' answer for letters of tone a outlined in tone c, or None when tone c is a plate the letters fill
        rather than an outline drawn round them: an outline is thinner than the strokes it follows and gives way to the
        surface right after; a plate is as wide as the strokes and goes on past that."""
        H, W = f.shape[:2]
        # The reader centres its box on its line: glyphs that miss the box's middle half belong to the lines above
        # and below, whose letters reach into it.
        n, groups, stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), connectivity=8)
        own = np.nonzero((stats[:, 1] < H - H // 4) & (stats[:, 1] + stats[:, 3] > H // 4))[0]
        own = own[own > 0]
        fill = np.isin(groups, own)
        if not fill.any():
            return None
        # The outline is as thick as the outline pixels that border the surface lie from the fill; where the outlines
        # of two lines touch, the pixels further out are the other line's.
        reach = cv2.distanceTransform((~fill).astype(np.uint8), cv2.DIST_L2, 3)
        loose = cv2.dilate((~(edge | fill)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rim_px = reach[edge & ~fill & loose & (reach <= band)]
        width = float(np.median(rim_px)) if rim_px.size else band
        depth = cv2.distanceTransform(fill.astype(np.uint8), cv2.DIST_L2, 3)
        stroke = 2 * float(np.median(depth[fill & (depth >= cv2.dilate(depth, np.ones((3, 3), np.uint8)) - 1e-6)]))
        past = (reach > width + 0.5) & (reach <= width + 2.5)
        past[:2], past[-2:], past[:, :2], past[:, -2:] = False, False, False, False
        if width >= 0.7 * stroke and past.any() and float((lab[past] == c).mean()) > 0.15:
            return None
        glyph = fill | edge & (reach <= min(band, width + 1))
        top, bottom = np.median(stats[own, 1]), np.median(stats[own, 1] + stats[own, 3])
        rows = (int(round(top - width)), int(round(bottom + width)))
        # What the letters sit on lies just around them; past the box's rim may already be another element.
        around = (cv2.dilate(glyph.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0) & ~glyph
        rest = lab[around]
        rest = rest[(rest >= 0) & (rest != c)]
        if not rest.size:
            return None
        surface_px = f[around & (lab == np.bincount(rest).argmax())]
        colour = np.median(surface_px, axis=0)
        return tones[a], tones[c], colour, float(np.median(_cheb(surface_px - colour))), glyph, fill, rows

    def _find_edges(self, off, px, wl, wt):
        """`off` marks window pixels that are not the line's background. An edge is the first row (or column) out from
        the text's centre that is off-background across the whole line and beyond one end of it: an underline stops
        with the text, a container does not. `px` (int16 window pixels, outlined lines only) adds the boundary test."""
        l, t, r, b = self.box[0] - wl, self.box[1] - wt, self.box[2] - wl, self.box[3] - wt
        H, W = off.shape

        def first(m, p, lo, hi, order, inward):
            """m is (lines, length) and p its pixels or None; lo..hi the text's span along the length. With p, past the
            text the edge is a boundary: it differs from the line next to it on the text's side (an outlined letter's
            stem beside a dark frame does not, the frame goes on). Plain lines keep the first off-background line:
            there the test moves edges onto scenery and filled key caps and finds no stem."""
            for i in order:
                row = m[i]
                if row[lo:hi].mean() < 0.97:
                    continue
                step = _cheb(p[i] - p[i + inward]) > EDGE_STEP if p is not None and 0 <= i + inward < len(m) \
                    else None
                for end in (slice(0, lo), slice(hi, None)):
                    if row[end].size and row[end].mean() >= 0.9 and (step is None or step[end].mean() >= 0.5):
                        return i
            return None
        mid = (t + b) // 2
        top, bottom = first(off, px, l, r, range(mid, -1, -1), 1), first(off, px, l, r, range(mid, H), -1)
        if top is not None:
            self.edges["top"] = wt + top + 1
        if bottom is not None:
            self.edges["bottom"] = wt + bottom
        y0, y1 = t if top is None else max(t, top + 1), b if bottom is None else min(b, bottom)
        if y1 - y0 < 4:
            return
        h, cols = b - t, off.T
        pc = None if px is None else px.transpose(1, 0, 2)
        left = first(cols, pc, y0, y1, range(min(l + h, (l + r) // 2), -1, -1), 1)
        right = first(cols, pc, y0, y1, range(max(r - h, (l + r) // 2), W), -1)
        if left is not None:
            self.edges["left"] = wl + left + 1
        if right is not None:
            self.edges["right"] = wl + right

    def _drop_crossed(self, px, wl, wt):
        """Forget edges the text runs across: on a see-through panel the scene behind changes tone under the words.
        Past a real container edge the letters stop; across a mere tone change the same rows still differ. Outlined
        letters show it directly: their enclosed fill goes on across the line."""
        l, t, r, b = self.box[0] - wl, self.box[1] - wt, self.box[2] - wl, self.box[3] - wt
        h = b - t
        fill = pieces = None
        if self.letter_fill is not None:     # the letters' own fill, in window pixels, and all letters of their tones
            fill = np.zeros(px.shape[:2], bool)
            fill[t:b, l:r] = self.letter_fill
            near = _cheb(px - self.fill) <= 24
            n, comp = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
            tot, hit = _rim(comp, n, ~near & _two_tone(px, self.fill, self.outline))
            ok = (tot >= 4) & (hit >= 0.6 * tot)
            ok[0] = False
            pieces = ok[comp]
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
            if fill is not None:
                f = (fill[t:b] if level else fill[:, l:r].T).T       # (along, across)
                inside, outside = (f[max(0, at - 2):at], f[at + 1:at + 3]) if after else \
                    (f[at:at + 2], f[max(0, at - 3):max(0, at - 1)])
                # ... or letters of the same tones follow just past it: the words go on over a change in the scene.
                g = (pieces[t:b] if level else pieces[:, l:r].T).T
                far = round((0.6 if level else 0.25) * h)
                follow = g[at + 1:at + 1 + far] if after else g[max(0, at - 1 - far):max(0, at - 1)]
                if len(inside) and len(outside) and (inside.any(0) & outside.any(0)).sum() >= 2 or follow.sum() >= 4:
                    del self.edges[side]
                continue
            if not len(inside) or not len(outside):
                continue
            inside, outside = inside.mean(0), outside.mean(0)
            ink = _cheb(inside - self.bg) > 40
            if ink.sum() < 2 or (~ink).sum() < 2:
                continue
            within = np.abs(inside[ink].mean(0) - inside[~ink].mean(0)).max()
            beyond = np.abs(outside[ink].mean(0) - outside[~ink].mean(0)).max()
            # ... and further letters of the same colour follow within a letter's width.
            far = round((0.8 if level else 0.25) * h)
            zone = z[at + 1:at + 1 + far] if after else z[max(0, at - 1 - far):max(0, at - 1)]
            more = float((_cheb(zone - inside[ink].mean(0)) < 48).mean()) if zone.size else 0
            if beyond > 0.35 * within or 0.02 < more < 0.5:
                del self.edges[side]

    def _own(self, ink):
        """Ink of this line only, and `body`, the rows its small letters fill: what hangs in from the line above or
        below touches the box border and misses those rows. A row inked from end to end of a line's box is no letters'
        but a fill's: a panel in the letters' colour that the box reaches into would otherwise outweigh them. A box
        mostly inked had its surface misjudged and stays whole for the caller to refuse.
        `letter_body` leaves out runs of ink longer than one and a half times the box is tall as well: a panel under
        part of the line is no letters' either. The leading between lines is measured with it; the runs stay ink, and
        in `body`, for the checks that look for plates and rules."""
        fill = None
        if ink.shape[1] >= 2 * ink.shape[0] and ink.mean() < 0.8:
            ink = ink & (ink.mean(1) < 0.98)[:, None]
            fill = _long_runs(ink, 3 * ink.shape[0] // 2)
        n = len(ink)
        y0, y1 = _filled_rows(ink.sum(1))
        self.body = [self.inner[1] + y0, self.inner[1] + y1 + 1]
        self.letter_body = list(self.body)
        if fill is not None and fill.any() and fill.sum() <= 0.5 * ink.sum():
            f0, f1 = _filled_rows((ink & ~fill).sum(1))
            self.letter_body = [self.inner[1] + f0, self.inner[1] + f1 + 1]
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


def _filled_rows(rows):
    """(first, last) of the rows around the fullest one in the middle half that hold at least 0.4 times its ink."""
    rows = rows.astype(np.float32)
    n = len(rows)
    rows = np.convolve(rows, [0.25, 0.5, 0.25], "same") if n >= 5 else rows
    peak = n // 4 + int(rows[n // 4:max(n // 4 + 1, n - n // 4)].argmax())
    y0 = y1 = peak
    while y0 > 0 and rows[y0 - 1] >= 0.4 * rows[peak]:
        y0 -= 1
    while y1 < n - 1 and rows[y1 + 1] >= 0.4 * rows[peak]:
        y1 += 1
    return y0, y1


def _long_runs(mask, n):
    """The pixels of `mask` in horizontal runs longer than n."""
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, n + 1), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


# ---------------------------------------------------------------- D1 clipping

def _bare_fill(ctx, ln):
    """{side: px} of an outlined line: letter fill at the line's ends with nothing of the outline between it and what
    lies beyond. Intact outlined letters show none; letters cut by a clip, or covered by something drawn over them, do.
    None when the outline is open inside the line as well (a shadow style, not a cut)."""
    l, t, r, b = ln.box
    x0, y0, x1, y1 = max(0, l - 2), max(0, t - 2), min(ctx.w, r + 2), min(ctx.h, b + 2)
    px = ctx.rgb[y0:y1, x0:x1].astype(np.float32)
    to_fill = _cheb(px - ln.fill)
    glyph, own = _two_tone(px, ln.fill, ln.outline), _cheb(px - ln.outline)
    # The outline is what meets the surroundings. Read the other way round (the outline taken for the fill), the
    # "outline" hardly meets them, the "fill" does all along and every stroke looks cut: nothing here can be judged.
    around = cv2.dilate((~glyph).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if 4 * (around & (own <= 24)).sum() < (around & (to_fill <= 10)).sum():
        return None
    n, comp, stats, _ = cv2.connectedComponentsWithStats((to_fill <= 10).astype(np.uint8), connectivity=4)
    # Letters only: pieces no wider than a letter that the outline closes round on nearly every side. A surface of the
    # fill's own colour breaks into such pieces between the letters too, but its pieces border other things as well.
    # A letter a clip cut is closed on three sides and meets what lies beyond on the fourth: a flat surface, not the
    # outline. It must count, or the cut hides itself. A soft outline is no cut: past its blend lies the outline.
    tot, hit = _rim(comp, n, own <= 24, sides=True)
    beyond = np.stack([(own > 48) & (_cheb(px - _shifted(px, -dy, -dx)) <= 24) for dy, dx in RIM_SIDES])
    _, alien = _rim(comp, n, beyond, sides=True)
    cut = ((hit.sum(0) - hit) >= 0.75 * np.maximum(tot.sum(0) - tot, 1)) & (alien >= 0.75 * np.maximum(tot, 1))
    closed = (hit.sum(0) >= 0.75 * np.maximum(tot.sum(0), 1)) | cut.any(0)
    small = (stats[:, cv2.CC_STAT_WIDTH] <= 1.5 * (b - t)) & (stats[:, cv2.CC_STAT_HEIGHT] <= 1.2 * (b - t)) & closed
    small[0] = False
    letters = small[comp]
    if letters.sum() < 8:
        return None
    rows, cols = np.nonzero(letters.any(1))[0], np.nonzero(letters.any(0))[0]
    zones = {"left": (np.s_[:, cols[0]:cols[0] + 2], (0, -1)), "right": (np.s_[:, cols[-1] - 1:cols[-1] + 1], (0, 1)),
             "top": (np.s_[rows[0]:rows[0] + 2], (-1, 0)), "bottom": (np.s_[rows[-1] - 1:rows[-1] + 1], (1, 0))}
    bare, ends, everywhere = {}, np.zeros_like(letters), np.zeros_like(letters)
    for side, (zone, (dy, dx)) in zones.items():
        open_ = letters & ~_shifted(glyph, dy, dx, fill=True)    # past the window counts as covered: nothing is known
        here = np.zeros_like(letters)
        here[zone] = True
        bare[side] = int((open_ & here).sum())
        ends |= here
        everywhere |= open_
    return None if (everywhere & ~ends).sum() > max(3, 0.02 * letters.sum()) else bare


def _colours(px):
    """The distinct colours of `px` (..., 3), commonest first."""
    q = px.reshape(-1, 3).astype(np.int32)
    u, n = np.unique(q[:, 0] << 16 | q[:, 1] << 8 | q[:, 2], return_counts=True)
    u = u[np.argsort(-n, kind="stable")]
    return np.stack([u >> 16, u >> 8 & 255, u & 255], 1).astype(np.int16)


def _spans(mask):
    """[start, end) of each run of True in a 1-D mask."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _changes(row):
    """How often the colour changes along a row of pixels."""
    return int((_cheb(row[1:] - row[:-1]) > 24).sum())


def _hidden_feet(ctx, ln):
    """(y, x0, x1): the top edge of an element drawn over the lower part of the line's letters, else None. Below the
    letters' middle a row of one tone runs straight through the letters and the gaps between them, and on past their
    end; the two rows under it are as straight, in tones of their own that neither the surface (what the letters' top
    rows mostly show) nor the letters' middle row has; and the letters, a fill inside an outline, run their fill
    straight down into it about as often as it crosses their middle. An edge as dark as their outline hides the cut
    from the bare-fill test. Letters that only stand on an edge put their outline on it, not their fill."""
    l, t, r, b = ln.tight
    h = b - t
    xa, xb = max(0, l - h), min(ctx.w, r + h)
    for y in range(t + max(3, h // 2), min(b + 1, ctx.h - 2)):
        row = ctx.rgb[y, xa:xb].astype(np.int16)
        c = _colours(row[l - xa:r - xa])[0]
        x0, x1 = max(_spans(_cheb(row - c) <= 8), key=lambda s: min(s[1], r - xa) - max(s[0], l - xa))
        x0, x1 = int(x0) + xa, int(x1) + xa
        a, z = max(x0, l), min(x1, r)
        if z - a < max(24, 3 * (y - t)) or x0 > l - 2 and x1 < r + 2:
            continue        # too short, or it stops with the letters: an underline, not an element's edge
        bands = [ctx.rgb[y + k, a:z].astype(np.int16) for k in (1, 2)]
        tones = [_colours(band)[0] for band in bands]
        if any((_cheb(band - tone) <= 8).mean() < 0.9 for band, tone in zip(bands, tones)):
            continue
        strip = ctx.rgb[t:y, a:z].astype(np.int16)
        top, mid = strip[:3].reshape(-1, 3), strip[(y - t) // 2]
        surface = _colours(top)[0]
        if (_cheb(top - surface) <= 40).mean() < 0.3 or _cheb(c - surface) <= 48 \
                or any(_cheb(tone - surface) <= 24 or (_cheb(mid - tone) <= 24).mean() >= 0.1 for tone in tones):
            continue        # no surface to tell, or the edge and its bands are the line's own surroundings
        letter = _cheb(mid - surface) > 40
        ink = mid[letter]
        if len(ink) < 8:
            continue
        pair = []
        for q in _colours(ink):
            if all(_cheb(q - p) > 48 for p in pair) and (_cheb(ink - q) <= 32).mean() >= 0.15:
                pair.append(q)
            if len(pair) == 2:
                break
        if len(pair) < 2:
            continue        # one-tone letters end on an edge and are cut by it alike
        # The outline is the tone that borders the surface; the fill lies inside it.
        rim = letter & ~(np.r_[False, letter[:-1]] & np.r_[letter[1:], False])
        fill = min(pair, key=lambda q: (rim & (_cheb(mid - q) <= 32)).sum() / max(1, (letter & (_cheb(mid - q) <= 32)).sum()))
        into = (_cheb(strip[-1] - fill) <= 32) & (_cheb(strip[-2] - fill) <= 32)
        if into.sum() >= max(6, 0.5 * (_cheb(mid - fill) <= 32).sum()) and _changes(strip[-1]) >= 0.6 * _changes(mid):
            return y, x0, x1
    return None


def detect_clipping(ctx):
    out, flush = [], []
    border = {"left": 0, "top": 0, "right": ctx.w, "bottom": ctx.h}
    for ln in ctx.lines:
        if ln.letters < 2 or abs(ln.angle) >= 4:
            continue
        l, t, r, b = ln.tight
        if ln.sure and ln.text.rstrip().endswith(("…", "...")) and ln.letters >= 3:
            out.append(_candidate(ctx, "clipping", "low", 0.3, ln.tight, "line shortened with an ellipsis",
                                  text=ln.text, kind="ellipsis"))
        # Outlined letters tell a cut from a tight fit themselves; plain ones need one flat surface around them.
        bare = _bare_fill(ctx, ln) if ln.outline is not None and ln.letters >= 3 else None
        # A pixel or two is noise; a cut bares a letter's whole side. At the bottom one cut descender bares only the
        # width of its stem, two pixels in a small game font ("accessorv", "enqravements", a chat frame's lower edge).
        cut = sorted((side for side in bare or {} if bare[side] >= (2 if side == "bottom" else 3)),
                     key=lambda side: -bare[side])
        if cut:
            where = " and ".join(f"{side} {'end' if side in ('left', 'right') else 'edge'} ({bare[side]} px)"
                                 for side in cut)
            out.append(_candidate(ctx, "clipping", "high" if ln.sure else "medium", 0.92, ln.tight,
                                  f"letters are cut at the line's {where}: their fill meets what lies beyond with no "
                                  "outline (a clip, or something drawn over them)", text=ln.text,
                                  side=cut[0], sides=cut, bare_px=bare[cut[0]], kind="bare_fill"))
            continue
        # Letters that lost their feet stop reading cleanly; ones that only stand on an edge still read.
        if ln.confidence < 0.97 and ln.letters >= 3 and (hid := _hidden_feet(ctx, ln)) is not None:
            y, x0, x1 = (v + ctx.region[i] for v, i in zip(hid, (1, 0, 0)))
            out.append(_candidate(ctx, "clipping", "medium", 0.8, ln.tight, "the letters' lower part is hidden under an "
                                  f"element drawn over them: its edge at y={y} runs straight through them and the gaps "
                                  f"between them from x={x0} to x={x1}, and their fill runs into it", text=ln.text,
                                  side="bottom", edge=y, kind="hidden_feet"))
            continue
        if ln.paper < 0.5 and bare is None:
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
            if edge is not None and abs(edge - at) <= 1 and ln.letters >= 3 and bare is not None:
                flush.append((ln, side, edge, at - edge if side == "left" else edge - at if side == "right" else 1))
                break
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
    return out + _flush_findings(ctx, flush)


def _room(ctx, ln, side):
    """Margin the line keeps at its `side` end: up to its container's edge there, else the run of its own surface beyond
    its letters (median over the rows of its letters)."""
    l, t, r, b = ln.tight
    edge = ln.edges.get(side)
    if edge is not None:
        return l - edge if side == "left" else edge - r
    y0, y1 = ln.rows or ln.body
    reach = max(4, b - t)
    strip = ctx.rgb[max(0, y0):y1, r:min(ctx.w, r + reach)] if side == "right" else \
        ctx.rgb[max(0, y0):y1, max(0, l - reach):l][:, ::-1]
    if not strip.size:
        return 0
    same = _cheb(strip.astype(np.int16) - ln.bg.astype(np.int16)) <= 24
    return int(np.median(np.argmin(np.pad(same, ((0, 0), (0, 1))), axis=1)))


def _alike_in_row(ctx, ln, side):
    """The other lines of `ln`'s row that are as tall, about as wide and keep the same room at their `side` end: labels
    repeated along a bar (a hotbar's slot keys), each placed alike in its own cell."""
    l, t, r, b = ln.tight
    w, room = r - l, _room(ctx, ln, side)
    return [o for o in ctx.lines if o is not ln and o.letters >= 2 and (o.tight[2] <= l or o.tight[0] >= r)
            and abs(o.tight[1] - t) <= 2 and abs(o.tight[3] - b) <= 2
            and abs(o.tight[2] - o.tight[0] - w) <= max(2, 0.15 * w) and abs(_room(ctx, o, side) - room) <= 1]


def _flush_findings(ctx, flush):
    """Lines that touch their container's edge with no margin: a missing margin, or a cut that fell between two letters.
    Several lines of one column that end on the same right edge are cut by it: ragged ends never line up, while a clip
    ends each line it cuts on its one column. Left-aligned lines start on one edge by design: there the block lacks a
    margin, or runs on under what is drawn over it."""
    out, done = [], set()
    for i, (ln, side, edge, gap) in enumerate(flush):
        if i in done:
            continue
        level = side in ("left", "right")
        same = [j for j, (o, s, e, g) in enumerate(flush) if level and s == side and abs(e - edge) <= 1]
        # Wrapped lines that both reach the edge end a pixel apart ("players and" / "item Survivor"), cut ones do not.
        if len(same) >= 2 and (side == "left" or len({flush[j][0].tight[2] for j in same}) < len(same)):
            done.update(same)
            members = [flush[j][0] for j in same]
            top, bottom = min(m.tight[1] for m in members), max(m.tight[3] for m in members)
            x0, x1 = min(m.tight[0] for m in members), max(m.tight[2] for m in members)
            # The block's other lines (ending short of the edge) are part of what runs on under it.
            block = [o for o in ctx.lines if o.letters >= 2 and top <= o.tight[1] and o.tight[3] <= bottom
                     and min(o.tight[2], x1) - max(o.tight[0], x0) >= 0.5 * (o.tight[2] - o.tight[0])]
            box = members[0].tight
            for o in block + members:
                box = _union(box, o.tight)
            at, sure = edge + ctx.region[0], any(m.sure for m in members)
            ordered = sorted(dict.fromkeys(block + members), key=lambda o: (o.tight[1], o.tight[0]))   # reading order
            text = " / ".join(o.text for o in ordered)
            if side == "right":
                out.append(_candidate(ctx, "clipping", "high" if sure else "medium", 0.9, box, f"{len(members)} lines "
                                      f"of one text block end exactly on the same right edge (x={at}): the text runs on "
                                      "past it, cut there or hidden under what is drawn over it", text=text, side=side,
                                      kind="block_cut", edge=at, lines=len(members)))
                continue
            gap = min(flush[j][3] for j in same)
            out.append(_candidate(ctx, "clipping", "medium" if gap <= 0 and sure else "low", 0.6 - 0.2 * gap, box,
                                  f"{len(members)} lines of one text block start exactly on their container's left edge "
                                  f"(x={at})" + (" with no margin: a missing margin, or the block runs on under what is "
                                                 "drawn over it" if gap <= 0 else "; their letters look whole"),
                                  text=text, side=side, kind="block_flush", gap_px=gap, edge=at, lines=len(members)))
            continue
        # A label that fills its button from edge to edge is cramped; a line cut between two letters keeps the room
        # it had at its other end. A clip cuts one label short, not each of a row of labels alike.
        other = {"left": "right", "right": "left"}.get(side)
        room = other is not None and _room(ctx, ln, other) > max(2, 0.15 * (ln.tight[3] - ln.tight[1]))
        alike = _alike_in_row(ctx, ln, side) if level and gap <= 0 else []
        out.append(_candidate(ctx, "clipping", "medium" if gap <= 0 and ln.sure and room and len(alike) < 2 else "low",
                              0.6 - 0.2 * gap, ln.tight, f"text touches its container's {side} edge"
                              + (f" with no margin, as {len(alike)} labels like it in its row do: the row's layout"
                                 if len(alike) >= 2 else
                                 " with no margin: a missing margin, or a cut that fell between two letters"
                                 if gap <= 0 and room else " with no margin" if gap <= 0 else "; its letters look whole"),
                              text=ln.text, side=side, kind="flush", gap_px=gap,
                              edge=edge + ctx.region[0 if level else 1]))
    return out


# ---------------------------------------------------------------- D2 overlap

def _mode(values, tol=1):
    """Centre of the most populated run of values within +-tol, among the values present (non-negative integers: rows
    of a line); the lowest on a tie."""
    counts = np.bincount(values)
    near = np.convolve(counts, np.ones(2 * tol + 1, np.int64))[tol:tol + len(counts)]
    return int(np.argmax(np.where(counts > 0, near, -1)))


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
    win, rows, spans = max(8, 2 * h), [], []
    for x0 in range(0, max(1, w - win + 1), max(3, h // 3)):
        sel = cols[x0:x0 + win]
        if sel.sum() >= 4:
            top, bottom = tops[x0:x0 + win][sel], bottoms[x0:x0 + win][sel]
            rows.append((_mode(top), _mode(bottom)))
            spans.append((top, bottom))
    if len(rows) < 4:
        return None
    ts, bs = np.array(rows, np.float64).T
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
    highest = np.array([np.quantile(top, 0.1) for top, _ in spans])
    lowest = np.array([np.quantile(bottom, 0.9) for _, bottom in spans])
    # Somewhere each line must stand alone. In "HP 77 wave 3" the bars and slants look like a raised baseline, but the
    # stems beside them still reach the true one.
    if lowest[single][at_lo].min() > (upper + lower) / 2 or highest[single][at_hi].max() < (lo + hi) / 2:
        return None
    return d if abs(lower - upper - d) <= max(0.5, 0.1 * d) else None


def _hidden_line(ctx, ln):
    """(rows, zone box) when a second line is drawn a little lower over this outlined line, else None: along a
    stretch of several letters the bottoms settle d rows below the line's own baseline while the tops stay, and the rows
    between are inked across the stretch about as densely as the line's own letter rows, as a second line's letter
    bodies are. Descenders and the next line's ascenders leave most of those rows nearly empty; a key cap or a pill
    drawn round a word fills them with long runs of one colour. Under plain letters the same outline is just as often a
    key cap, an underline, a pill, the next line's ascenders or a baseline drifting across a tilted page, so only
    outlined letters (game fonts) are judged. A line drawn higher cannot be told from capitals and digits this way."""
    if ln.fill is None:
        return None
    l, t = ln.inner[:2]
    x, y = ln.tight[:2]
    ink = ln.ink[y - t:ln.tight[3] - t, x - l:ln.tight[2] - l]
    h, w = ink.shape
    cols = ink.any(0)
    if cols.sum() < 12 or h < 8:
        return None
    bottoms, tops = h - 1 - np.argmax(ink[::-1], axis=0), np.argmax(ink, axis=0)
    win, step = max(8, 2 * h), max(3, h // 3)
    seen = []
    for x0 in range(0, max(1, w - win + 1), step):
        sel = cols[x0:x0 + win]
        if sel.sum() >= 4:
            seen.append((x0, _mode(tops[x0:x0 + win][sel]), _mode(bottoms[x0:x0 + win][sel])))
    if len(seen) < 4:
        return None
    top = _mode(np.array([wt for _, wt, _ in seen]))
    # The line's own baseline shows in its clean stretches; a hidden line and descenders only lower it. Stretches whose
    # top stands higher than the line's do not count: two labels side by side at two heights, joined by the reader,
    # are not one line.
    bottom = int(np.percentile([wb for _, wt, wb in seen if wt >= top - 1], 25))
    need = max(3, round(0.3 * (bottom - top)))
    body = ink[top:bottom + 1].mean()
    rgb = ctx.rgb[y:ln.tight[3], x:ln.tight[2]].astype(np.int16)
    run, best = [], None
    for x0, wt, wb in seen:
        zone = ink[bottom + 1:wb + 1, x0:x0 + win]
        # Ink reaching the box's border belongs to a neighbour cut by it, not to a line hidden inside. The first row
        # under the baseline still holds the line's own outline.
        moved = abs(wt - top) <= 1 and wb - bottom >= need and wb <= h - 2 and zone.any(0).mean() >= 0.6 and \
            np.median(zone[1:].mean(1)) >= 0.8 * body and not _plate(rgb[bottom + 1:wb + 1, x0:x0 + win], zone,
                                                                      bottom - top)
        run = run + [(x0, wb)] if moved and run and run[-1][0] == x0 - step else [(x0, wb)] if moved else []
        if len(run) >= 3 and (best is None or len(run) > best[0]):
            low = max(b for _, b in run)
            best = (len(run), low - bottom, [x + run[0][0], y + bottom + 1, x + x0 + win, y + low + 1])
    return best and best[1:]


def _plate(px, ink, tall):
    """True when most of `ink` lies in runs of one colour longer than a letter is tall: a filled shape or a rule, not
    letter strokes."""
    same = (_cheb(px[:, 1:] - px[:, :-1]) <= 24) & ink[:, 1:] & ink[:, :-1]
    long = 0
    for row in same:
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        long += sum(b - a + 1 for a, b in zip(edges[::2], edges[1::2]) if b - a + 1 > tall)
    return long > 0.5 * ink.sum()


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


def _word_end(cols, k, h):
    """Whether the edge between columns k-1 and k of a line whose inked columns are `cols` is where one of its words
    starts or ends: on one side at most an outline's column of ink, then a gap wider than letters are spaced. Labels
    of separate cells that the reader joins into one line (a hotbar's slot keys) stand flush on their cells' borders."""
    for side in (cols[:k][::-1], cols[k:]):
        run = len(side) if side.all() else int(np.argmin(side))
        rest = side[run:]
        if run <= 1 and (len(rest) if not rest.any() else int(np.argmax(rest))) >= max(2, round(0.2 * h)):
            return True
    return False


def _covered_edge(ctx, ln):
    """x of an element edge the line's letters are drawn over, else None: on a flat surface a straight edge runs on
    above and below the line, letters of one of its words stand on both sides of it and cover it (no other line's
    strokes)."""
    l, t, r, b = ln.tight
    h = b - t
    a = max(3, round(0.3 * h))
    if ln.noise > 4 or t - a - 1 < 0 or b + a + 1 > ctx.h:
        return None
    above = (ctx.gx[t - a - 1:t - 1, l:r] > EDGE_STEP).mean(0)
    below = (ctx.gx[b + 1:b + a + 1, l:r] > EDGE_STEP).mean(0)
    il, it = ln.inner[:2]
    ink = ln.ink[t - it:b - it, l - il:r - il]
    cols = ink.any(0)
    for k in np.nonzero((above >= 0.9) & (below >= 0.9))[0]:
        x = l + k
        if not (cols[:max(0, k - 2)].any() and cols[k + 3:].any()) or ink[:, max(0, k - 1):k + 1].any(1).mean() < 0.3 \
                or _word_end(cols, k, h):
            continue        # at the line's end (a margin question), in or at the edge of a gap between its words
        if any(o is not ln and o.tight[0] <= x < o.tight[2] and (o.tight[1] < t and o.tight[3] > t - a - 2 or
               o.tight[3] > b and o.tight[1] < b + a + 2) for o in ctx.lines):
            continue        # the strokes above or below are a neighbouring line's letters
        x0 = max(0, x - 3)
        zone = np.concatenate([ctx.rgb[t - a - 1:t - 1, x0:x + 3], ctx.rgb[b + 1:b + a + 1, x0:x + 3]])
        if len(np.unique(zone.reshape(-1, 3), axis=0)) > 0.35 * zone.shape[0] * zone.shape[1]:
            continue        # a picture behind the label (a map, a scene through a banner): UI chrome has few colours
        # A frame or a bevel is drawn to be seen; a grid, a map's tile lines or a scenery boundary behind the text stand
        # out from the surface far less than its letters do.
        edge = np.median(_cheb(zone[:, max(0, x - 2) - x0:x + 3 - x0].astype(np.float32) - ln.bg).max(1))
        if edge < 0.25 * np.median(_cheb(ctx.rgb[it:it + ln.ink.shape[0], il:il + ln.ink.shape[1]][ln.ink] - ln.bg)):
            continue
        if ln.fill is not None:
            strip = zone[:, x - 1 - x0:x + 1 - x0].reshape(-1, 3).astype(np.float32)
            fill = (_cheb(strip - ln.fill) <= 24).mean()
            if fill > 0.1 and fill + (_cheb(strip - ln.outline) <= 24).mean() > 0.3:
                continue    # strokes of this line's tones: letters of lines above and below that were not read
        return int(x)
    return None


def _end_run(ctx, ln, side):
    """How far the colour just past the line's `side` end (a pixel past its letters' outline) runs on, median over the
    rows of its letters: a label with room keeps its surface for a while, one that fills its button meets the cap."""
    l, t, r, b = ln.tight
    y0, y1 = ln.rows or ln.body
    reach = max(4, b - t)
    strip = ctx.rgb[max(0, y0):y1, r + 1:min(ctx.w, r + 1 + reach)] if side == "right" else \
        ctx.rgb[max(0, y0):y1, max(0, l - 1 - reach):max(0, l - 1)][:, ::-1]
    if not strip.size:
        return 0
    s = strip.astype(np.int16)
    same = _cheb(s - s[:, :1]) <= 24
    return int(np.median(np.argmin(np.pad(same, ((0, 0), (0, 1))), axis=1)))


def _covered_rule(ctx, ln):
    """y of a frame's horizontal edge the line's letters cross, else None: past the rows of its small letters, where
    only descenders, capitals and ascenders reach, a row steps sharply from the one on the text's side all along the
    line except where letters cross it (a descender through a button's bottom border), in a tone none of the letters
    have (an underline is drawn in theirs). Letters that only touch the edge do not cross it."""
    l, t, r, b = ln.tight
    if ln.noise > 4 or r - l < 12:
        return None
    il, it = ln.inner[:2]
    ink = ln.ink[:, l - il:r - il]
    near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    px = ctx.rgb[it:it + len(ink), l:r].astype(np.int16)
    own = ctx.rgb[it:it + len(ink), il:il + ln.ink.shape[1]][ln.ink].astype(np.float32)
    tones = [ln.fill, ln.outline] if ln.fill is not None else [np.median(own, axis=0)]
    letters = np.median(_cheb(own - ln.bg))
    y0, y1 = (v - it for v in (ln.rows or ln.body))
    for y, inward in [(y, -1) for y in range(y1, b - it)] + [(y, 1) for y in range(y0 - 1, t - it - 1, -1)]:
        if not 0 <= y + inward < len(ink) or not 0 <= y - inward < len(ink) or ink[y].sum() < 2 \
                or not (ink[y] & near[y - inward]).any() or not (ink[y - inward] & near[y]).any():
            continue        # no letter reaches this row and the next one out
        free = ~(near[y] | near[y + inward])
        step = _cheb(px[y] - px[y + inward]) > EDGE_STEP
        xs = np.flatnonzero(ink[y])
        if free.sum() < 0.5 * (r - l) or step[free].mean() < 0.9 or not (free & step)[:xs[0]].any() \
                or not (free & step)[xs[-1] + 1:].any():
            continue        # no edge, or one that stops at the letters reaching it
        rule = np.median(px[y][free], axis=0)
        if any(np.abs(rule - tone).max() <= 24 for tone in tones) or np.abs(rule - ln.bg).max() < 0.25 * letters \
                or (_cheb(px[y][free] - rule) <= 24).mean() < 0.8:
            continue        # an underline in the letters' tone, a faint rule (see _covered_edge), a picture behind
        if any(o is not ln and o.tight[1] <= it + y < o.tight[3] and min(o.tight[2], r) > max(o.tight[0], l)
               for o in ctx.lines):
            continue        # a neighbouring line's letters
        return it + y
    return None


def _too_wide(ctx, ln):
    """(left, right) px by which an outlined label's letters reach past both ends of the straight part of its button's
    border, else None: a label wider than its button runs under the button's rounded or bevelled ends. The border is
    the starkest one-colour row within half a line height above the letters, in a colour the letters do not have, with
    a row of that colour as close below them; letters may stand closer to a cap than a tenth of their height."""
    l, t, r, b = ln.tight
    h = b - t
    if ln.outline is None or h < 6 or r - l < 2 * h:
        return None
    il, it, ir, ib = ln.inner
    span = max(2, int(np.ceil(0.5 * h)))
    y0, y1 = max(0, min(it, t - span - 1)), min(ctx.h, max(ib, b + span))
    x0, x1 = max(0, min(il, l - span)), min(ctx.w, max(ir, r + span))
    ink = np.zeros((y1 - y0, x1 - x0), np.uint8)
    ink[it - y0:it - y0 + ln.ink.shape[0], il - x0:il - x0 + ln.ink.shape[1]] = ln.ink
    free = cv2.dilate(ink, np.ones((3, 3), np.uint8))[:, l - x0:r - x0] == 0
    px = ctx.rgb[y0:y1, x0:x1].astype(np.int16)
    under = px[:, l - x0:r - x0]

    def colour(y):
        """The one colour the row has between the letters, else None."""
        if free[y].sum() < 0.5 * (r - l):
            return None
        p = under[y][free[y]]
        med = np.median(p, axis=0)
        return med if (_cheb(p - med) <= 24).mean() >= 0.8 else None
    border = None
    for y in range(t - 1 - y0, max(-1, t - 1 - span - y0), -1):
        c = colour(y)
        if c is not None and _cheb(c - ln.bg) > 48 and (border is None or _cheb(c - ln.bg) > border[1]):
            border = y, _cheb(c - ln.bg), c
    if border is None or min(_cheb(border[2] - ln.fill), _cheb(border[2] - ln.outline)) <= 48:
        return None         # no border above, or one in the letters' own colours that cannot be told from them
    top, _, c = border
    on = _cheb(px - c) <= 24
    base = (ln.rows or ln.body)[1] - y0
    if not any(free[y].sum() >= 0.5 * (r - l) and on[y, l - x0:r - x0][free[y]].mean() >= 0.8
               for y in range(base, min(len(px), b - y0 + span + 1))):
        return None         # no matching border below: a rule or a bar's edge above the text, not its button
    row, mid = on[top], (l + r) // 2 - x0
    if not row[mid]:
        return None
    gaps = np.flatnonzero(~row)
    over = int(x0 + (gaps[gaps < mid].max() + 1 if (gaps < mid).any() else 0) - l), \
        int(r - x0 - (gaps[gaps > mid].min() if (gaps > mid).any() else len(row)))
    # Past a line height the border run is another button's or a tab's: the reader joined several labels.
    return over if max(2, 0.1 * h) <= min(over) and max(over) <= h else None


def _over_border(ctx, ln):
    """x of a box's side border that the first or last letter of a label in the line is drawn across, else None: in
    that column a straight border in one colour, unlike the surface under the text, the letters and their outline,
    shows just above and below the letters and between their strokes, which cover it, and the letter reaches past it
    (a value too wide for its field: the 5 of a cost stands on the field's left border and its foot sticks out)."""
    l, t, r, b = ln.tight
    h = b - t
    il, it = ln.inner[:2]
    if h < 6 or t < 1 or b >= ctx.h:
        return None
    ink = ln.ink[t - it:b - it]
    on = np.pad(ink, ((1, 1), (0, 0)))                  # with a free row just above and below the letters
    px = ctx.rgb[t - 1:b + 1, il:il + ink.shape[1]].astype(np.int16)
    box = ctx.rgb[it:it + ln.ink.shape[0], il:il + ink.shape[1]]
    colour = np.median(box[ln.ink], axis=0)
    tones = np.array([ln.fill, ln.outline] if ln.fill is not None else [colour], np.float32)
    rim = box[(cv2.dilate(ln.ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~ln.ink].astype(np.int16)
    xs = np.flatnonzero(ink.any(0))
    if not len(xs):
        return None
    cuts = np.flatnonzero(np.diff(xs) > max(2, round(0.2 * h)))     # gaps wider than letters are spaced
    starts, ends = np.r_[xs[0], xs[cuts + 1]], np.r_[xs[cuts], xs[-1]] + 1
    # The ends of the labels the line holds (the reader joins values of separate fields): words set apart by more than
    # a space. A border lies within a quarter of the line height of that end; a letter crossed further in stands on a
    # line of a picture (a map's coast), not on its field's border.
    reach, apart = max(2, round(0.25 * h)), 0.5 * h
    sides = [(a, z, a, range(a, min(z, a + reach))) for i, (a, z) in enumerate(zip(starts, ends))
             if i == 0 or a - ends[i - 1] >= apart] + \
            [(a, z, z, range(z - 1, max(a, z - reach) - 1, -1)) for i, (a, z) in enumerate(zip(starts, ends))
             if i == len(ends) - 1 or starts[i + 1] - z >= apart]
    for a, z, end, columns in sides:
        for x in columns:
            covered = on[1:-1, x].mean()
            if on[0, x] or on[-1, x] or covered < 0.3 or (~on[1:-1, x]).sum() < 2:
                continue    # the border must show above, below and between the strokes, which cover it
            free = px[~on[:, x], x]
            border = np.median(free, axis=0)
            if _cheb(free - border).max() > 24 or _cheb(border - ln.bg) <= 24 or _cheb(border - colour) <= 48 \
                    or (_cheb(rim - border) <= 24).mean() > 0.4:
                continue    # not one straight colour, or the surface's, the letters' or their outline's (it hugs them)
            if any(not (_cheb(px[y, max(0, x - 3):x + 4] - border) > 24).any() for y in (0, -1)):
                continue    # an area of that colour, not a line
            if (_cheb(px[on[:, x], x][:, None] - tones).min(1) <= 48).mean() < 0.8:
                continue    # what covers it is not the letters: a neighbouring element in the reader's box
            if not (ink[:, a:x] if end == a else ink[:, x + 1:z]).any():
                continue    # the letter stops on the border: flush with it, not across it
            above, x0 = max(3, round(0.3 * h)), max(0, il + x - 3)
            zone = np.concatenate([ctx.rgb[max(0, t - above - 1):t - 1, x0:il + x + 4],
                                   ctx.rgb[b + 1:b + above + 1, x0:il + x + 4]]).reshape(-1, 3)
            if len(np.unique(zone, axis=0)) > 0.35 * len(zone):
                continue    # a picture behind the text (a map, a scene): UI chrome has few colours
            return il + x
    return None


def detect_overlap(ctx):
    out = []
    for ln in (ln for ln in ctx.lines if ln.letters >= 3 and abs(ln.angle) < 15):   # colliding lines read as a slanted one
        d = _second_baseline(ln)
        hidden = None if d else _hidden_line(ctx, ln)
        if hidden:
            # The next line of a tightly set block reaches into the box as well; the reader reads it on its own.
            zone = hidden[1]
            d = None if any(o is not ln and min(o.tight[2], zone[2]) - max(o.tight[0], zone[0]) >= 0.7 * (zone[2] - zone[0])
                            and min(o.tight[3], zone[3]) - max(o.tight[1], zone[1]) >= 0.5 * (zone[3] - zone[1])
                            for o in ctx.lines) else hidden[0]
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
        # Figures are no words: amounts with coin icons between them read unsure because of the icons, so a line needs
        # three letters to be judged; a word drawn over a figure ("Heat" over "87/100") still has them.
        if ln.confidence < GARBLED and ln.letters >= 5 and ln.noise <= 4 and ln.body[1] - ln.body[0] >= 10 \
                and sum(ch.isalpha() for ch in ln.text) >= 3:
            px = ctx.rgb[ln.inner[1]:ln.inner[3], ln.inner[0]:ln.inner[2]][ln.ink].astype(np.float32)
            far = np.abs(px - ln.bg).sum(1)
            if contrast_ratio(np.median(px[far >= np.quantile(far, 0.6)], axis=0), ln.bg) >= 3:
                out.append(_candidate(ctx, "overlap", "medium", 1 - ln.confidence, ln.tight, "large clear letters that do "
                                      f"not read as words ({ln.confidence:.0%} sure): text drawn over other text, or an "
                                      "ornamental font", text=ln.text, kind="garbled", confidence=ln.confidence))
    level = [ln for ln in ctx.lines if abs(ln.angle) < 4 and ln.letters >= 2]

    def rows_of(ln):
        """Rows of the line's letters: small letters fill only their body; capitals and digits their whole height,
        spanned by the pieces of ink that reach into the body (dots, specks of scenery and scraps of a neighbouring
        line in the reader's box stay out)."""
        if ln.rows or any(ch.islower() for ch in ln.text):
            return ln.rows or ln.letter_body
        top, y0, y1 = ln.inner[1], ln.letter_body[0] - ln.inner[1], ln.letter_body[1] - ln.inner[1]
        reach = [(t, t + h) for _, t, _, h, _ in _components(ln.ink)[1] if t < y1 and t + h > y0]
        return top + min(a for a, _ in reach), top + max(b for _, b in reach)

    spans = [rows_of(ln) for ln in level]
    for i, a in enumerate(level):
        for j in range(i + 1, len(level)):
            c, ra, rc = level[j], spans[i], spans[j]
            rows = min(ra[1], rc[1]) - max(ra[0], rc[0])
            cols = min(a.tight[2], c.tight[2]) - max(a.tight[0], c.tight[0])
            narrow = cols < 0.3 * min(a.tight[2] - a.tight[0], c.tight[2] - c.tight[0])
            beside = min(a.body[1], c.body[1]) - max(a.body[0], c.body[0])
            if beside >= 0.5 * min(a.body[1] - a.body[0], c.body[1] - c.body[0]) and (a.sure or c.sure) and narrow:
                for under, over in ((a, c), (c, a)):
                    at = _covered_end(ctx, under, over)
                    if at is not None:
                        out.append(_candidate(ctx, "overlap", "high", 0.7, _union(under.tight, over.tight),
                                              f"text runs under another element at x={at + ctx.region[0]}: "
                                              f"\"{under.text}\" is covered by \"{over.text}\"",
                                              text=f"{under.text} / {over.text}", kind="covered",
                                              edge_x=at + ctx.region[0]))
                        break
            short = min(ra[1] - ra[0], rc[1] - rc[0])
            lower = any(ch.islower() for ch in a.text + c.text)
            if rows < 0 or narrow or not (a.sure or c.sure):
                continue
            if rows >= max(3, (0.25 if lower else 0.2) * short):
                out.append(_candidate(ctx, "overlap", "high", 0.75, _union(a.tight, c.tight), f"two text lines are "
                                      f"drawn over each other ({rows} px)", text=f"{a.text} / {c.text}", overlap_px=rows))
            else:       # leading of zero: the letters of one line stand on the tops of the next
                out.append(_candidate(ctx, "overlap", "medium", 0.5, _union(a.tight, c.tight), "two text lines touch: no "
                                      f"space between their letters ({rows} px overlap)", text=f"{a.text} / {c.text}",
                                      overlap_px=rows, kind="touching"))
    for ln in ctx.text():
        l, t, r, b = ln.tight
        h = b - t
        top, bottom = max(0, t - h), min(ctx.h, b + h)
        x = _crossing_edge(ctx.gx[top:bottom, l + h:r - h]) if r - l >= 3 * h and bottom - top >= 2.4 * h else None
        if x is not None:
            at = l + h + x + ctx.region[0]
            out.append(_candidate(ctx, "overlap", "medium", 0.5, ln.tight, f"an element edge at x={at} runs straight "
                                  "through this text", text=ln.text, edge_x=at))
            continue
        x = _covered_edge(ctx, ln)
        if x is not None:
            at = x + ctx.region[0]
            out.append(_candidate(ctx, "overlap", "medium", 0.55, ln.tight, f"text is drawn over an element edge at "
                                  f"x={at}: the edge runs on above and below the line and the letters cover it",
                                  text=ln.text, edge_x=at, kind="over_edge"))
            continue
        y, over = _covered_rule(ctx, ln), _too_wide(ctx, ln)
        if y is not None:
            at, h = y + ctx.region[1], ln.tight[3] - ln.tight[1]
            # Descenders through a bar's border are a common pixel-font habit; a label that also meets its button's
            # caps at both ends does not fit its button.
            full = over is not None or max(_end_run(ctx, ln, "left"), _end_run(ctx, ln, "right")) <= 0.3 * h
            out.append(_candidate(ctx, "overlap", "medium" if full else "low", 0.55 if full else 0.3, ln.tight,
                                  ("the label does not fit its button: it meets the button's ends with no room and its "
                                   f"letters cross the edge at y={at}") if full else
                                  f"letters cross an element edge at y={at} that runs on along the line",
                                  text=ln.text, edge_y=at, kind="over_edge"))
        elif over is not None:
            out.append(_candidate(ctx, "overlap", "medium", 0.55, ln.tight, "the label does not fit its button: its "
                                  f"letters reach {over[0]} and {over[1]} px past the straight part of the button's "
                                  "border, under its rounded ends", text=ln.text, overhang_px=list(over),
                                  kind="too_wide"))
        elif (x := _over_border(ctx, ln)) is not None:
            at = x + ctx.region[0]
            out.append(_candidate(ctx, "overlap", "medium", 0.5, ln.tight, f"a letter is drawn across a border at "
                                  f"x={at}: the border shows between its strokes and the letter reaches past it, so "
                                  "the text is wider than its box or set over its edge", text=ln.text, edge_x=at,
                                  kind="over_border"))
    return out


# ---------------------------------------------------------------- D3 contrast

def _letters_on_plain(px):
    """(ink, background) pixels of one window judged by its own surface, which may shade from top to bottom as bars do;
    empty unless that surface is smooth and what stands on it covers about what letters cover."""
    nothing = px[:0, 0]
    rows = np.median(px, axis=1)
    rows = np.median(np.stack([np.roll(rows, n, 0) for n in (-2, -1, 0, 1, 2)]), axis=0) if len(rows) >= 9 else rows
    far = _cheb(px.astype(np.float32) - rows[:, None]).clip(0, 255).astype(np.uint8)
    ink = far > max(8, cv2.threshold(far, 0, 255, cv2.THRESH_OTSU)[0])
    paper = far <= 8
    return (px[ink], px[paper]) if 0.05 < ink.mean() < 0.45 and paper.mean() > 0.4 else (nothing, nothing)


def line_contrast(ctx, ln):
    """(ratio, window box, ink colour, background colour) where the line is hardest to read: in each window the ink's
    core against the pixels 1-3 px around it, so a dark outline or a shadow counts as the background it provides.
    Outlined letters read by their fill against the outline, or by the outline against the surface."""
    if ln.outline is not None:
        ratio = float(contrast_ratio(ln.fill, ln.outline))
        if ratio >= contrast_ratio(ln.outline, ln.bg):
            return ratio, list(ln.tight), ln.fill, ln.outline
        return float(contrast_ratio(ln.outline, ln.bg)), list(ln.tight), ln.outline, ln.bg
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
    on_paper = _cheb(rgb.astype(np.int16) - ln.bg.astype(np.int16)) <= 24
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
    return out + _early_breaks(ctx)


def _paragraphs(lines):
    """Runs of three or more upright lines that share a left edge and stand one line pitch apart, top to bottom."""
    out = []
    for ln in sorted((ln for ln in lines if abs(ln.angle) < 4 and len(ln.text.strip()) >= 2), key=lambda ln: ln.box[1]):
        h = ln.box[3] - ln.box[1]
        for blk in out:
            last = blk[-1]
            lh = last.box[3] - last.box[1]
            if abs(ln.box[0] - blk[0].box[0]) <= 4 and abs(h - lh) <= 4 and 0.6 * lh <= ln.box[1] - last.box[1] <= 1.4 * lh:
                blk.append(ln)
                break
        else:
            out.append([ln])
    return [blk for blk in out if len(blk) >= 3]


SENTENCE_END = tuple('.!?:;"”)]…')


def _early_breaks(ctx):
    """Paragraphs that break lines early: in a run of lines that share a left edge, stand one pitch apart and mostly
    fill one width, a line stops mid-sentence though the next line, going on in lower case, starts with a word that
    would have fit after it. Text hard-wrapped at one width and wrapped again at a narrower one leaves such stubs
    ("disappear," between two full lines of a help window). A log's records end in figures or open alike."""
    out = []
    for blk in _paragraphs(ctx.lines):
        width = max(ln.box[2] - ln.box[0] for ln in blk)
        if sum(ln.box[2] - ln.box[0] >= 0.75 * width for ln in blk[:-1]) < 0.5 * (len(blk) - 1):
            continue    # short entries of a log or a list, not a paragraph
        stubs = []
        for cur, nxt in zip(blk, blk[1:]):
            text, follow = cur.text.rstrip(), nxt.text.lstrip()
            if not text or not follow or text.endswith(SENTENCE_END) or text[-1].isdigit() \
                    or not (follow[0].islower() or follow[0] in "+-" and follow[1:2].isdigit()):
                continue    # a sentence's end, a record that ends in a figure, or a new item or sentence
            word = follow.split()[0]
            if word.lower() == text.split()[0].lower() and any(ch.isdigit() for ch in text):
                continue    # records of one kind, each on its own line
            w = cur.box[2] - cur.box[0]
            if w + w / len(text) * (1 + len(word)) <= 0.97 * width:
                stubs.append((cur, word))
        if stubs:
            box = blk[0].box
            for ln in blk[1:]:
                box = _union(box, ln.box)
            cur, word = stubs[0]
            out.append(_candidate(ctx, "alignment", "medium" if len(stubs) >= 2 else "low", 0.5 + 0.1 * min(4, len(stubs)),
                                  box, f"a paragraph breaks {len(stubs)} line(s) early: \"{cur.text.strip()}\" stops "
                                  f"mid-sentence though \"{word}\" would fit after it; the text was wrapped at another "
                                  "width and wrapped again", text=cur.text, kind="early_break",
                                  stubs=[ln.text.strip() for ln, _ in stubs]))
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
        g = np.ascontiguousarray(ctx.gray if vertical else ctx.gray.T, dtype=np.float32)
        H, W = g.shape
        if W < 24 or H < 64:
            continue
        step = np.zeros_like(g)
        np.subtract(g[:, 1:], g[:, :-1], out=step[:, 1:])
        D = np.abs(step)
        # Box sums of whole levels are exact: one blur, shifted 4 px each way, is the roughness on either side (the
        # wrapped columns fall in the 10 px margin cleared below).
        rough = cv2.blur(D, (3, 25))
        left, right = np.roll(rough, 4, 1), np.roll(rough, -4, 1)
        sign = np.abs(cv2.blur(step, (1, 25)))
        lo = np.minimum(left, right)
        lo *= 2
        lo += 4
        hi = np.maximum(left, right, out=left)
        hi += 4
        mean = cv2.blur(D, (1, 25))
        mean *= 0.7
        cond = sign > lo
        cond &= sign > hi
        cond &= sign > mean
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
        if not tiny and set(READS_TEXT) & set(checks):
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
    """One finding per problem area: near neighbours of the same check, kind and severity class merge. Cuts on
    different sides stay apart: a line cut at its bottom too must not hide behind its neighbours' left-end cuts."""
    out = []
    for cd in sorted(cands, key=lambda cd: (SEVERITIES.index(cd["severity"]), -cd["score"])):
        b, ev = cd["box"], cd.get("evidence") or {}
        kind = (cd["check"], cd["severity"] == "low", ev.get("kind"), tuple(ev.get("sides") or ()))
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
