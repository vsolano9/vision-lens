"""Where is this asset? Every copy of a given picture (icon, sprite, logo) inside another one, at any scale.

At each size of a ladder the screen is shrunk until the asset is about LEVEL px long, and every place is ranked by how
much better the asset's colours explain its pixels than the colour around it does. The best places are then settled at
native resolution over neighbouring sizes and have to pass: the colours fit, the inner drawing correlates or, for a
one-tone asset that has none, the outline ends where the asset ends. Transparent and plain backdrops are ignored.
It finds the same picture, scaled, tinted or dimmed a little; not a rotated or mirrored copy, and not another view of a
3D model.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

LEVEL = 12              # px, the asset's long side while ranking places, and the smallest copy looked for
STEP = 1.15             # between two sizes of the ladder
PLACES = 250            # ranked places settled at native resolution
RANKED = 0.3            # explained share a place needs to be settled
ALIKE = 12              # how fast likeness falls with colour distance: 0.5 at about 18 levels of 255 per channel
ASSET_EDGE = 512         # px; a larger asset is shrunk to this first
RANKED_PIXELS = 12e6     # a larger picture is ranked at this size, so its smallest copies are not looked for
SETTLED = 160           # px, the asset's long side while its size and place are settled; larger ones are polished after
LARGEST = 8             # times its own size an asset is looked for: pixel art is often shown enlarged
RELIT = 0.6              # score from which a place is tried again with the asset made as bright as the place
NEAR = 0.6              # score three rough sizes must reach before the finer ones are tried
WORKERS = 3
AROUND = 0.25           # of an example box's long side, the backdrop read around it to tell the thing from it
CUT_ROUNDS = 5          # GrabCut iterations
KEPT = (0.1, 0.95)      # share of an example box a cut-out must keep; outside it the whole box is the example
AGREEING = 2            # other copies needed to tell the thing from what only its example shows
SEEN = 0.6              # of the example's width, the smallest copy that votes when there are enough larger ones
AGREE = 48              # levels of 255 a pixel may differ, in the median copy, and still be part of the thing
DROPPED = 0.03          # share of the example the copies must disagree on before it is cut down and searched again
COMMON = 0.005          # share of the backdrop around an example a colour needs to count as one of the backdrop's
TELLING = 0.5           # share of an example that must differ from the backdrop's colours for the rest to be ignored: below
                        # it the thing itself is in those colours (a white face on a pale panel), not backdrop showing through
FINE = 40               # levels of 255 a pixel stands out from its 5x5 median: a thin stroke, text or a line
THICK = 0.4             # share of an example left after thin strokes are taken off, for a search without them
EXAMPLE_OFF = 18        # levels of 255 a copy of an example may be off in colour, at the same brightness
SHRUNK = 0.85           # of the smallest size looked for, below which a settled place is no copy
SPECK = 0.02            # of the largest piece of an example, a smaller piece is a speck of backdrop


def cut_out(rgba):
    """(colour, weight) of the asset itself, cropped. A plain backdrop joined to the border is removed, and what shows
    of it through the asset (a handle, a ring) is ignored too: on the screen something else shows there."""
    colour, alpha, _ = _cut(rgba)
    return colour, alpha


def _cut(rgba):
    """cut_out, and the slice of `rgba` it was cropped to."""
    colour, alpha = rgba[..., :3].astype(np.float32), rgba[..., 3].astype(np.float32) / 255
    if alpha.min() > 0.98:
        border = np.concatenate([colour[0], colour[-1], colour[:, 0], colour[:, -1]])
        gap = np.abs(colour - np.median(border, axis=0)).max(-1)
        _, label = cv2.connectedComponents((gap <= 10).astype(np.uint8), connectivity=4)
        rim = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
        outside = np.isin(label, rim[rim > 0])
        edge = np.concatenate([outside[0], outside[-1], outside[:, 0], outside[:, -1]])
        if edge.mean() >= 0.6 and 0.1 <= outside.mean() <= 0.97:
            colour, alpha = _unmixed(colour, np.median(border, axis=0), outside | (gap <= 4))
    rows, cols = np.nonzero(alpha.max(1) > 0.2)[0], np.nonzero(alpha.max(0) > 0.2)[0]
    if not len(rows):
        raise ValueError("the asset is fully transparent")
    part = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return colour[part], alpha[part], part


def example(rgb, box):
    """(RGBA, how it was cut) of the thing an agent boxed in a picture, to look for as an asset: told from the backdrop
    around the box (GrabCut), or the whole box where nothing in it stands apart. Its parts in the backdrop's own colours
    are not compared. The plain-backdrop rule of cut_out is not used: on a screen a backdrop is only roughly plain, and
    strips of it stayed on the example."""
    l, t, r, b = box
    crop = np.ascontiguousarray(rgb[t:b, l:r])
    opaque = np.dstack([crop, np.full(crop.shape[:2], 255, np.uint8)])
    pad = max(4, round(max(r - l, b - t) * AROUND))
    left, top, right, bottom = max(0, l - pad), max(0, t - pad), min(rgb.shape[1], r + pad), min(rgb.shape[0], b + pad)
    if (left, top, right, bottom) == (l, t, r, b):
        return opaque, "the whole box: nothing around it to tell it from"
    mask = np.zeros((bottom - top, right - left), np.uint8)
    cv2.setRNGSeed(1)                   # GrabCut seeds its colour clusters at random: one box, one cut
    cv2.grabCut(np.ascontiguousarray(rgb[top:bottom, left:right]), mask, (l - left, t - top, r - l, b - t),
                np.zeros((1, 65)), np.zeros((1, 65)), CUT_ROUNDS, cv2.GC_INIT_WITH_RECT)
    kept = np.isin(mask[t - top:b - top, l - left:r - left], (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    count, piece, stats, _ = cv2.connectedComponentsWithStats(kept, connectivity=8)
    if count > 2:                       # backdrop running in over the box's edge is not the thing: keep its largest piece
        x, y, w, h = (stats[1:, k] for k in range(4))
        edge = (x == 0) | (y == 0) | (x + w == r - l) | (y + h == b - t)
        out = 1 + np.flatnonzero(edge & (stats[1:, cv2.CC_STAT_AREA] < stats[1:, cv2.CC_STAT_AREA].max()))
        kept[np.isin(piece, out)] = 0
    if not KEPT[0] <= kept.mean() <= KEPT[1]:
        return opaque, "the whole box: nothing in it stands apart from what is around it"
    around = np.ones((bottom - top, right - left), bool)
    around[t - top:b - top, l - left:r - left] = False
    telling = kept.astype(bool) & ~_backdrop_coloured(crop, rgb[top:bottom, left:right][around])
    how = f"told from the backdrop, {kept.mean():.0%} of the box"
    if TELLING * kept.sum() <= telling.sum() < kept.sum():
        # Backdrop showing through the thing (inside a loop, in a gap) differs at every copy: those parts are not compared.
        how += f", {1 - telling.sum() / kept.sum():.0%} of it in the backdrop's colours not compared"
        kept = telling.astype(np.uint8)
    alpha = _unspecked((kept + cv2.erode(kept, np.ones((3, 3), np.uint8))) / 2)  # its rim half seen: mixed with the backdrop
    return np.dstack([crop, (alpha * 255).round().astype(np.uint8)]), how


def _backdrop_coloured(pixels, backdrop):
    """Whether each pixel has a colour common in `backdrop`, to within about one step of 16 levels per channel."""
    step = lambda p: (p // 16).astype(np.intp)
    seen = np.zeros((18, 18, 18), np.int64)
    q = step(backdrop.reshape(-1, 3)) + 1
    np.add.at(seen, (q[:, 0], q[:, 1], q[:, 2]), 1)
    common = seen >= max(2, COMMON * len(q))
    near = np.zeros_like(common)
    for dr in (-1, 0, 1):
        for dg in (-1, 0, 1):
            for db in (-1, 0, 1):
                near |= np.roll(common, (dr, dg, db), (0, 1, 2))
    p = step(pixels) + 1
    return near[p[..., 0], p[..., 1], p[..., 2]]


def _unspecked(alpha):
    """`alpha` without pieces of less than SPECK of its largest: a stray pixel of backdrop stretches the asset's box."""
    count, piece, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.2).astype(np.uint8), connectivity=8)
    if count <= 2:
        return alpha
    area = stats[1:, cv2.CC_STAT_AREA]
    return np.where(np.isin(piece, 1 + np.flatnonzero(area < SPECK * area.max())), 0, alpha).astype(np.float32)


def by_example(rgb, box):
    """(copies as copies() gives them, RGBA of the example, how it was cut) of the thing inside `box`. Copies on the
    screen the example comes from are drawn alike: one in colours further off than EXAMPLE_OFF, and not only darker or
    brighter, is listed as unsure. The example itself is always one of the copies."""
    result, rgba, how = _searched(rgb, box)
    off = [m for m in result["found"] if m["light"] == 1 and m["colour_off"] > EXAMPLE_OFF]
    found = [m for m in result["found"] if m not in off]
    if not any(_overlap(m["box"], box) >= 0.5 for m in found):
        # On a backdrop of nearly its own colours the example ranks below copies that stand out: it is still a copy.
        rows, cols = np.nonzero(rgba[..., 3].max(1) > 51)[0], np.nonzero(rgba[..., 3].max(0) > 51)[0]
        found.append({"box": [box[0] + int(cols[0]), box[1] + int(rows[0]), box[0] + int(cols[-1]) + 1,
                              box[1] + int(rows[-1]) + 1], "match": 1.0, "colour_off": 0.0, "light": 1.0})
    unsure = [m for m in off + result["unsure"] if _overlap(m["box"], box) < 0.5]
    return {**result, "found": found, "unsure": unsure}, rgba, how


def _searched(rgb, box):
    """by_example before the colour rule. The thing is what repeats: what only the example shows, text behind it or the
    edge of a neighbour, is dropped where the other copies disagree, and the copies are looked for once more."""
    rgba, how = example(rgb, box)
    result = copies(rgb, rgba)
    solid = (rgba[..., 3] > 127).astype(np.uint8)
    fine = np.abs(rgba[..., :3].astype(np.int16) - cv2.medianBlur(np.ascontiguousarray(rgba[..., :3]), 5)).max(-1) > FINE
    thick = cv2.erode(solid, np.ones((3, 3), np.uint8)) & ~fine
    if sum(_overlap(m["box"], box) < 0.5 for m in result["found"]) < AGREEING and thick.sum() >= THICK * solid.sum():
        # Text or a line across the example can hide every other copy. Its strokes are thin, on the outline or over the
        # thing: weighed next to nothing, in the same frame, the copies show and then say what to leave out.
        faint = np.dstack([rgba[..., :3], np.where(thick, rgba[..., 3], np.minimum(rgba[..., 3], 54))])
        retried = copies(rgb, faint)
        if len(retried["found"]) > len(result["found"]):
            result = retried
    colour, alpha, part = _cut(rgba)
    h, w = alpha.shape
    others = [m for m in result["found"] + result["unsure"] if _overlap(m["box"], box) < 0.5      # voters: copies drawn
              and (m["light"] != 1 or m["colour_off"] <= EXAMPLE_OFF)]                       # like it, or darker
    large = [m for m in others if m["box"][2] - m["box"][0] >= SEEN * w]
    others = large if len(large) >= AGREEING else others
    if len(others) < AGREEING:
        return result, rgba, how
    seen = [cv2.resize(rgb[t:b, l:r].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) / m["light"]
            for m in others for l, t, r, b in [m["box"]]]
    agree = np.median([np.abs(s - colour).max(-1) for s in seen], axis=0) <= AGREE
    solid = alpha > 0.5
    dropped = (solid & ~agree).sum() / max(1, solid.sum())
    if dropped < DROPPED:
        return result, rgba, how
    alpha = _unspecked(alpha * agree)
    framed = np.zeros_like(rgba)                    # in the box's frame again: callers place the example by it
    framed[part] = np.dstack([colour.round().astype(np.uint8), (alpha * 255).round().astype(np.uint8)])
    return copies(rgb, framed), framed, f"{how}; {dropped:.0%} of it left out, which the other copies do not show"


def _unmixed(colour, backdrop, outside):
    """(colour, alpha) with the soft edge between an asset and its plain backdrop taken apart again."""
    alpha = np.where(outside, 0, 1).astype(np.float32)
    reach = max(1, round(max(alpha.shape) / 40))
    far = cv2.distanceTransform(np.pad(alpha, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    inner = far > reach
    if not inner.any():
        return colour, alpha
    _, label = cv2.distanceTransformWithLabels((~inner).astype(np.uint8), cv2.DIST_L2, 5,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    own = np.zeros((label.max() + 1, 3), np.float32)
    own[label[inner]] = colour[inner]
    own = own[label]
    step = own - backdrop
    share = np.clip(((colour - backdrop) * step).sum(-1) / np.maximum((step * step).sum(-1), 1), 0, 1)
    rest = np.abs(colour - backdrop - share[..., None] * step).max(-1)
    band = (alpha > 0) & ~inner & (rest <= 12)
    return np.where(band[..., None], own, colour).astype(np.float32), np.where(band, share, alpha).astype(np.float32)


def _sized(colour, alpha, w, h):
    """The asset at w x h, resampled with its transparency."""
    way = cv2.INTER_AREA if w < alpha.shape[1] else cv2.INTER_LINEAR
    a = cv2.resize(alpha, (w, h), interpolation=way)
    c = cv2.resize(colour * alpha[..., None], (w, h), interpolation=way).reshape(h, w, 3)
    return c / np.maximum(a, 1e-3)[..., None], a


def _dot(image, row):
    """Weighted sum of the channels, as one plane."""
    return cv2.transform(image, np.asarray(row, np.float32).reshape(1, 3))


def _explained(image, c, weight):
    """1 - misfit of the asset's colours / misfit of the surrounding colour, for every place in the image."""
    (h, w), n, tone = weight.shape, float(weight.sum()), c * weight[..., None]
    pad = max(2, round(max(h, w) / 5))
    big, area = (w + 2 * pad, h + 2 * pad), (w + 2 * pad) * (h + 2 * pad)
    own = float((c * tone).sum())
    misfit = cv2.matchTemplate(_dot(cv2.multiply(image, image), (1, 1, 1)), weight, cv2.TM_CCORR)
    misfit = cv2.addWeighted(misfit, 1, cv2.matchTemplate(image, tone, cv2.TM_CCORR), -2, own)
    inside = np.s_[h // 2:h // 2 + misfit.shape[0], w // 2:w // 2 + misfit.shape[1]]
    share = area / (area - w * h)
    ring = cv2.addWeighted(cv2.blur(image, big), share, cv2.blur(image, (w, h)), 1 - share, 0)[inside]
    around = cv2.addWeighted(_dot(cv2.multiply(ring, ring), (n, n, n)), 1, _dot(ring, tone.sum((0, 1))), -2, own)
    return 1 - cv2.divide(cv2.max(misfit, 0), cv2.max(around, n * 0.018))        # floor: about 10 levels per channel


def _spill(image, c, a):
    """Share of the rim just outside the asset that goes on in the colour the asset has at that edge, for every place.
    Near 0 where the asset ends where it should; high for a small fit inside a larger shape of the same colour."""
    h, w = a.shape
    if a.min() > 0.98:                                                 # a full rectangle, as a crop: it may go on outside
        return np.zeros((image.shape[0] - h + 1, image.shape[1] - w + 1), np.float32)
    r = max(1, round(max(h, w) / 14))
    cover, tone = (cv2.copyMakeBorder(m, r, r, r, r, cv2.BORDER_CONSTANT) for m in (a, c * a[..., None]))
    size = (2 * r + 1, 2 * r + 1)
    reach, tone = cv2.blur(cover, size), cv2.blur(tone, size)
    rim = ((reach > 0.02) & (cover < 0.1)).astype(np.float32)
    if rim.sum() < 4:
        return np.zeros((image.shape[0] - h + 1, image.shape[1] - w + 1), np.float32)
    edge = tone[rim > 0] / reach[rim > 0][:, None]
    cut = edge @ np.array([1, 2, 1], np.float32)                      # up to three groups of edge colours, by lightness
    group = np.digitize(cut, np.quantile(cut, [1 / 3, 2 / 3])) if np.ptp(cut) > 0.3 else np.zeros(len(cut), int)
    total = 0
    for k in np.unique(group):
        part = np.zeros_like(rim)
        part[rim > 0] = group == k
        gap = cv2.subtract(image, (*np.median(edge[group == k], axis=0).tolist(), 0))
        like = cv2.exp(_dot(cv2.multiply(gap, gap), (-ALIKE, -ALIKE, -ALIKE)))
        total = total + cv2.matchTemplate(cv2.copyMakeBorder(like, r, r, r, r, cv2.BORDER_CONSTANT), part, cv2.TM_CCORR)
    return total / float(rim.sum())


def _overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def _apart(scored, limit=PLACES):
    """The best of each group of overlapping (score, box, ...), best first."""
    kept = []
    for item in sorted(scored, key=lambda s: -s[0]):
        if all(_overlap(item[1], k[1]) < 0.4 for k in kept):
            kept.append(item)
            if len(kept) == limit:
                break
    return kept


def _rank(screen, colour, alpha, side):
    """Promising places at one size: (score, box in screen pixels)."""
    height, width = screen.shape[:2]
    shrink = max(1.0, side / LEVEL)
    level = screen if shrink == 1 else cv2.resize(screen, (round(width / shrink), round(height / shrink)),
                                                  interpolation=cv2.INTER_AREA)
    w, h = (max(3, round(n * side / max(alpha.shape) / shrink)) for n in (alpha.shape[1], alpha.shape[0]))
    if w >= level.shape[1] or h >= level.shape[0]:
        return []
    c, a = _sized(colour, alpha, w, h)
    score = _explained(level, c, a * a) + _drawn(level, c, a * a) / 2 - _spill(level, c, a)
    ys, xs = np.nonzero((score == cv2.dilate(score, np.ones((3, 3), np.uint8))) & (score >= RANKED))
    best = sorted(((float(score[y, x]), int(x), int(y)) for y, x in zip(ys, xs)), reverse=True)[:PLACES]
    fx, fy = width / level.shape[1], height / level.shape[0]
    return [(s, [x * fx, y * fy, (x + w) * fx, (y + h) * fy]) for s, x, y in best]


def _drawn(image, c, weight):
    """Correlation of the inner drawing for every place, whatever the light: -1..1, near 0 where asset or place is flat."""
    n = float(weight.sum())
    tone = c - (c * weight[..., None]).sum((0, 1)) / n
    energy = float((tone * tone * weight[..., None]).sum())
    spread = cv2.matchTemplate(_dot(cv2.multiply(image, image), (1, 1, 1)), weight, cv2.TM_CCORR)
    for plane in cv2.split(image):
        spread = spread - cv2.matchTemplate(plane, weight, cv2.TM_CCORR) ** 2 / n
    product = cv2.matchTemplate(image, tone * weight[..., None], cv2.TM_CCORR)
    return product / np.sqrt(np.maximum(spread, n * 1.2e-3) * max(energy, n * 1.2e-3))


def _fit(screen, colour, alpha, box, factors, slack, shrink):
    """(score, box, what was seen) of the best of some sizes near `box`, at 1 / shrink of the native resolution."""
    cx, cy, side, best = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], box[3] - box[1]), None
    for size in sorted({round(side * f) for f in factors}):
        w, h = (max(3, round(n * size / max(alpha.shape))) for n in (alpha.shape[1], alpha.shape[0]))
        x0, y0 = max(0, int(cx - w / 2 - slack)), max(0, int(cy - h / 2 - slack))
        part = screen[y0:y0 + h + 2 * slack + 1, x0:x0 + w + 2 * slack + 1]
        if part.shape[0] <= h or part.shape[1] <= w:
            continue
        if shrink > 1:
            part = cv2.resize(part, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
        c, a = _sized(colour, alpha, max(3, round(w / shrink)), max(3, round(h / shrink)))
        fits, drawn, spill = _explained(part, c, a * a), _drawn(part, c, a * a), _spill(part, c, a)
        _, score, _, (x, y) = cv2.minMaxLoc(fits + drawn / 2 - spill)
        if best is None or score > best[0]:
            gap = np.abs(part[y:y + a.shape[0], x:x + a.shape[1]] - c).mean(-1)
            left, top = x0 + round(x * shrink), y0 + round(y * shrink)
            best = (score, [left, top, min(left + w, screen.shape[1]), min(top + h, screen.shape[0])],
                    {"fits": float(fits[y, x]), "drawing": float(drawn[y, x]), "spill": float(spill[y, x]),
                     "colour_off": float((gap * a * a).sum() / (a * a).sum()) * 128})
    return best


def _settle(screen, colour, alpha, box):
    """(score, box, what was seen) of the best fit around one ranked place, None where nothing fits in."""
    side = max(box[2] - box[0], box[3] - box[1])
    shrink, slack = max(1.0, side / SETTLED), max(3, round(side / LEVEL * 1.2))
    best = _fit(screen, colour, alpha, box, (0.92, 1, 1.08), slack, shrink)
    if best is None or best[0] < NEAR:
        return best
    best = max(best, _fit(screen, colour, alpha, box, (0.88, 0.96, 1.04, 1.12, 1.17), slack, shrink) or best, key=_score)
    found = max(best[1][2] - best[1][0], best[1][3] - best[1][1]) / side
    if not 0.9 < found < 1.1:                                          # the size still moves: go on from there
        best = max(best, _fit(screen, colour, alpha, best[1], (0.88, 0.94, 1.06, 1.12), slack, shrink) or best, key=_score)
    if shrink > 1:
        best = _fit(screen, colour, alpha, best[1], (0.985, 1, 1.015), math.ceil(shrink) + 1, 1) or best
    return best


def _polished(screen, colour, alpha, place):
    """The place to the pixel: one or two pixels of size more or less, until nothing fits better."""
    for _ in range(4):
        side = max(place[1][2] - place[1][0], place[1][3] - place[1][1])
        better = _fit(screen, colour, alpha, place[1], [(side + d) / side for d in (-2, -1, 0, 1, 2)], 3, 1)
        if better is None or better[0] <= place[0] + 1e-4:
            break
        place = better
    return place


def _relit(screen, colour, alpha, place):
    """(place, light): the place fitted again with the asset as bright as it is there. A disabled or shaded copy is the
    same drawing times one factor; another version differs channel by channel and keeps its misfit."""
    _, (l, t, r, b), _ = place
    c, a = _sized(colour, alpha, r - l, b - t)
    weight, here, own = (a * a)[..., None], screen[t:b, l:r] * 128 + 128, c * 128 + 128
    light = float((here * own * weight).sum() / max((own * own * weight).sum(), 1))
    if not 0.35 <= light <= 1.8:
        return place, 1.0
    lit = ((colour * 128 + 128) * light - 128) / 128
    again = _fit(screen, lit, alpha, place[1], (0.92, 0.96, 1, 1.04, 1.08, 1.17), max(3, round(max(r - l, b - t) / 10)), 1)
    return (_polished(screen, lit, alpha, again), light) if again else (place, 1.0)


def _score(place):
    return place[0]


def _same(seen, outlined):
    """The inner drawing agrees, whatever the light; or, for an asset of few tones, its colours and its outline do."""
    fits, drawing = seen["fits"], seen["drawing"]
    return fits >= 0.6 and drawing >= 0.8 and fits + drawing >= 1.6 and seen["colour_off"] <= 45 \
        or outlined and fits >= 0.9 and seen["spill"] <= 0.15 and seen["colour_off"] <= 14


def _alike(score, seen):
    """Outline and much of the drawing agree, the colours do not: another tint of the asset, or another thing."""
    return score >= 1.05 and seen["fits"] >= 0.6 and seen["drawing"] >= 0.4 and seen["spill"] <= 0.02


def _told(place, light=1.0):
    _, box, seen = place
    match = (seen["fits"] + seen["drawing"]) / 2 if seen["drawing"] >= 0.8 else seen["fits"] - seen["spill"]
    return {"box": box, "match": round(min(1, max(0, match)), 2), "colour_off": round(seen["colour_off"], 1),
            "light": round(light, 2)}


def copies(rgb, rgba):
    """{found, unsure, smallest}: copies of the asset in the picture, best first, each {box, match 0..1, colour_off in
    levels of 255, light: 0.8 for a copy shown at 80% brightness}; places that only resemble it; and the smallest copy
    looked for, in px."""
    if min(rgba.shape[:2]) < 6:
        raise ValueError(f"an asset of {rgba.shape[1]}x{rgba.shape[0]} px is too small to recognise")
    own = max(rgba.shape[:2])
    if own > ASSET_EDGE:
        rgba = np.asarray(Image.fromarray(rgba).resize([max(1, round(n * ASSET_EDGE / own)) for n in rgba.shape[1::-1]],
                                                       Image.Resampling.BOX))
    colour, alpha = cut_out(rgba)
    outlined = bool(alpha.min() < 0.98)
    if not outlined and colour.reshape(-1, 3).std(0).max() < 3:
        raise ValueError("the asset is one flat colour without an outline: nothing to recognise")
    colour, screen = (colour - 128) / 128, (rgb.astype(np.float32) - 128) / 128
    smallest = LEVEL * max(1.0, math.sqrt(rgb.shape[0] * rgb.shape[1] / RANKED_PIXELS))
    sides = [min(smallest, max(alpha.shape))]
    while sides[-1] * STEP <= min(LARGEST * own, max(rgb.shape[:2])):
        sides.append(sides[-1] * STEP)
    with ThreadPoolExecutor(WORKERS) as pool:
        ranked = [place for places in pool.map(lambda s: _rank(screen, colour, alpha, s), sides) for place in places]
        settled = [s for s in pool.map(lambda p: _settle(screen, colour, alpha, p[1]), _apart(ranked)) if s]
        sure = list(pool.map(lambda p: _polished(screen, colour, alpha, p),
                             _apart([p for p in settled if _same(p[2], outlined)])))
        others = _apart([p for p in settled if not _same(p[2], outlined) and p[0] >= RELIT])
        relit = dict(zip(map(id, sure + others),
                         pool.map(lambda p: _relit(screen, colour, alpha, p) if p[2]["colour_off"] > 5 else (p, 1.0),
                                  sure + others)))
    found, unsure = [], []
    for place in _apart(sure + others):
        if max(place[1][2] - place[1][0], place[1][3] - place[1][1]) < SHRUNK * sides[0]:
            continue                    # settled below the smallest size looked for: a speck of something, not a copy
        again, light = relit[id(place)]
        shaded = abs(light - 1) >= 0.04 and _same(again[2], outlined) and again[2]["colour_off"] <= 10
        if any(place is p for p in sure) or shaded:
            # The misfit stays the one against the asset's own colours: it ranks versions of one icon.
            found.append(_told(again if shaded else place, light if shaded else 1.0)
                         | {"colour_off": round(place[2]["colour_off"], 1)})
        elif _alike(place[0], place[2]):
            unsure.append(_told(place))
    return {"found": found, "unsure": unsure, "smallest": round(sides[0])}
