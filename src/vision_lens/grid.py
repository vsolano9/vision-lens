"""Grids drawn in place over a view: cell grids (columns A, B, ... by rows 1, 2, ...) and coordinate grids (a line
every N source px, labelled with its source coordinate).

A grid never moves a pixel. It is drawn inside the picture at exact source positions, so a gridded view maps to the
source exactly as the same view without one (a ruler margin shifted half of agents' boxes by its width, 2026-12-11).
Lines and tags still cover pixels, and a 1 px seam under a line is gone, so a gridded view is an aid like highlight
marks: it never counts as a clean look, and lens_look delivers it beside the clean picture. A cell names a source box,
so an agent zooms with cells=['B2'] instead of computing coordinates.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from PIL import Image, ImageDraw

MAX_CELLS_PER_AXIS = 26      # columns are lettered A..Z
MIN_CELL = 8                 # source px per cell side
MIN_STEP = 4                 # source px between coordinate lines
MIN_GAP = 12                 # delivered px between two lines: closer ones turn the picture to mud
AUTO_CELL = 320              # auto grids aim at square cells of about this many source px
AUTO_LONG = (3, 8)           # auto cells along the long side
DASH = 4                     # delivered px per dash: light and dark dashes alternate, visible on any background
ALPHA = 0.7                  # line opacity
LIGHT, DARK = (255, 255, 255), (0, 0, 0)
TAG_ALPHA = 0.62             # opacity of the dark chip under a tag's white letters
TAG_PAD = 2                  # px of chip around the letters, and between a tag and its lines
CELL_REF = re.compile(r"([A-Za-z])(\d{1,2})")


@dataclass(frozen=True)
class Grid:
    """xs and ys are the cuts, from 0 to the source width and height. Cell grids have cols x rows cells; coordinate
    grids have a line every `step` source px and no cell names."""
    spec: str
    xs: tuple
    ys: tuple
    step: int | None = None

    @property
    def cells(self):
        return self.step is None

    @property
    def cols(self):
        return len(self.xs) - 1

    @property
    def rows(self):
        return len(self.ys) - 1


def _cuts(length, parts):
    """Integer cuts splitting [0, length) into `parts` near-equal ranges (exact integer rounding, no floats)."""
    return tuple((n * length * 2 + parts) // (parts * 2) for n in range(parts + 1))


def column(n):
    return chr(ord("A") + n)


def auto_counts(size):
    """(columns, rows) of about square cells near AUTO_CELL px: 6x3 for 1920x1080, 8x4 for 3840x2160."""
    w, h = size
    long_side, short_side = max(w, h), min(w, h)
    along = min(AUTO_LONG[1], max(AUTO_LONG[0], round(long_side / AUTO_CELL)))
    across = min(AUTO_LONG[1], max(2, round(short_side * along / long_side)))
    cols, rows = (along, across) if w >= h else (across, along)
    return max(1, min(cols, w // MIN_CELL)), max(1, min(rows, h // MIN_CELL))


def read(spec):
    """What `spec` asks for, whatever the image: ('auto',), ('cells', columns, rows) or ('step', px). Raises on a spec
    no image could take; parse() adds what depends on the image's size."""
    text = spec.strip().lower() if isinstance(spec, str) else spec
    if isinstance(text, bool) or not isinstance(text, (int, str)):
        raise ValueError(f"grid must be 'auto', 'CxR' such as '4x3' (columns x rows) or a step in px such as 100, "
                         f"got {spec!r}")
    if text == "auto":
        return ("auto",)
    match = re.fullmatch(r"(\d{1,3})\s*x\s*(\d{1,3})", text) if isinstance(text, str) else None
    if match:
        cols, rows = int(match[1]), int(match[2])
        if not (1 <= cols <= MAX_CELLS_PER_AXIS and 1 <= rows <= MAX_CELLS_PER_AXIS) or cols * rows < 2:
            raise ValueError(f"grid {spec!r}: 1 to {MAX_CELLS_PER_AXIS} columns and rows, at least 2 cells")
        return ("cells", cols, rows)
    step = text if isinstance(text, int) else int(text[:-2] if text.endswith("px") else text) \
        if re.fullmatch(r"\d{1,6}(px)?", text) else None
    if step is None:
        raise ValueError(f"grid must be 'auto', 'CxR' such as '4x3' (columns x rows) or a step in px such as 100, "
                         f"got {spec!r}")
    if step < MIN_STEP:
        raise ValueError(f"grid step {step} px: at least {MIN_STEP} px (a step draws a line every that many source px)")
    return ("step", step)


def parse(spec, size):
    """The grid `spec` names for a source of `size`: 'auto', 'CxR' (columns x rows, as in 1920x1080), or a step in
    source px (100 or '100px'). None stays None."""
    if spec is None:
        return None
    w, h = size
    kind, *values = read(spec)
    if kind == "auto":
        cols, rows = auto_counts(size)
        if cols * rows < 2:
            raise ValueError(f"a {w}x{h} image is too small for a cell grid (cells need {MIN_CELL} px a side)")
        return Grid(f"{cols}x{rows}", _cuts(w, cols), _cuts(h, rows))
    if kind == "cells":
        cols, rows = values
        if w // cols < MIN_CELL or h // rows < MIN_CELL:
            raise ValueError(f"grid {spec!r} on a {w}x{h} image makes cells under {MIN_CELL} px; at most "
                             f"{max(1, w // MIN_CELL)} columns and {max(1, h // MIN_CELL)} rows")
        return Grid(f"{cols}x{rows}", _cuts(w, cols), _cuts(h, rows))
    step = values[0]
    if step >= max(w, h):
        raise ValueError(f"grid step {step} px: use {MIN_STEP} to {max(w, h) - 1} px on a {w}x{h} image (a step "
                         "draws a line every that many source px)")
    return Grid(f"{step}px", (*range(0, w, step), w), (*range(0, h, step), h), step)


def stored(grid):
    """What a session keeps of its cell grid, so later cell names resolve the same way."""
    return {"spec": grid.spec, "xs": list(grid.xs), "ys": list(grid.ys)}


def restored(data):
    return Grid(data["spec"], tuple(data["xs"]), tuple(data["ys"]))


def padding(grid):
    """Margin added around a zoomed cell so a defect on a grid line is never split between two cells."""
    side = min(min(b - a for a, b in zip(grid.xs, grid.xs[1:])), min(b - a for a, b in zip(grid.ys, grid.ys[1:])))
    return min(32, max(8, round(side * 0.1)))


def _cell(grid, ref, whole):
    m = CELL_REF.fullmatch(ref.strip())
    col, row = (ord(m[1].upper()) - ord("A"), int(m[2]) - 1) if m else (-1, -1)
    if not (0 <= col < grid.cols and 0 <= row < grid.rows):
        raise ValueError(f"cell {whole!r} is not in grid {grid.spec}: cells run A1..{column(grid.cols - 1)}{grid.rows}, "
                         "and a range is 'B2:C3'")
    return col, row


def resolve(grid, ref, size):
    """(core box, zoom box) of a cell 'B2' or a range 'B2:C3' (either corner order): the cells' exact union, and that
    with a margin of padding(grid) px clipped to the image."""
    if grid is None or not grid.cells:
        raise ValueError("cells need a cell grid: pass grid='auto' or a size such as '4x3' (columns x rows) with them "
                         "(within one session, the last cell grid shown also names cells)")
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"a cell is a name such as 'B2' or a range such as 'B2:C3', got {ref!r}")
    (c0, r0), (c1, r1) = _corners(grid, ref)
    core = [grid.xs[c0], grid.ys[r0], grid.xs[c1 + 1], grid.ys[r1 + 1]]
    pad = padding(grid)
    return core, [max(0, core[0] - pad), max(0, core[1] - pad), min(size[0], core[2] + pad), min(size[1], core[3] + pad)]


def _corners(grid, ref):
    """((first column, first row), (last column, last row)) of a cell or a range in either corner order."""
    if ref.count(":") > 1:
        raise ValueError(f"cell range {ref!r}: one colon, as in 'B2:C3'")
    corners = [_cell(grid, part, ref) for part in ref.split(":")]
    return (min(c for c, _ in corners), min(r for _, r in corners)), \
        (max(c for c, _ in corners), max(r for _, r in corners))


def name(grid, ref):
    """The canonical spelling of a cell or range: 'b2' is B2, 'C3:B2' is B2:C3."""
    (c0, r0), (c1, r1) = _corners(grid, ref)
    first = f"{column(c0)}{r0 + 1}"
    return first if (c0, r0) == (c1, r1) else f"{first}:{column(c1)}{r1 + 1}"


def describe(grid):
    """The grid as text an agent applies without arithmetic."""
    if grid.cells:
        cols = " ".join(f"{column(n)} [{a},{b})" for n, (a, b) in enumerate(zip(grid.xs, grid.xs[1:])))
        rows = " ".join(f"{n + 1} [{a},{b})" for n, (a, b) in enumerate(zip(grid.ys, grid.ys[1:])))
        example = "B2" if grid.cols > 1 and grid.rows > 1 else "A1"
        span = f"A1:{column(min(1, grid.cols - 1))}{min(2, grid.rows)}"
        core, _ = resolve(grid, example, (grid.xs[-1], grid.ys[-1]))
        return (f"GRID {grid.spec}: columns A-{column(grid.cols - 1)} by rows 1-{grid.rows}, the tag in each cell's top "
                f"left corner names it. Columns x: {cols}. Rows y: {rows}. A cell is its column by its row, e.g. "
                f"{example} = {core}. Zoom on cells with cells=['{example}'] or a range such as '{span}' (one box); "
                f"each zoom adds a {padding(grid)} px margin so nothing on a line is split.")
    xs, ys = grid.xs[1:-1], grid.ys[1:-1]
    return (f"GRID every {grid.step} px: lines at x = {_listed(xs)} and y = {_listed(ys)}; each line's tag is its source "
            "coordinate (a line is the left or top edge of that pixel column or row).")


def _listed(values):
    if not values:
        return "none (the image is shorter than one step)"
    return ", ".join(map(str, values)) if len(values) <= 12 else \
        f"{values[0]}, {values[1]}, ... {values[-1]} ({len(values)} lines)"


def check_spacing(grid, scale):
    """Refuse a grid whose lines would come closer than MIN_GAP delivered px at this view's scale."""
    least = grid.step or min(b - a for cuts in (grid.xs, grid.ys) for a, b in zip(cuts, cuts[1:]))
    if least * scale < MIN_GAP:
        if grid.cells:
            # n cells of at least MIN_GAP delivered px, allowing for a cut rounded 1 source px short
            most = [min(MAX_CELLS_PER_AXIS, int(side * scale / (MIN_GAP + scale))) for side in (grid.xs[-1], grid.ys[-1])]
            fewer = f"use at most {most[0]}x{most[1]}, or " if min(most) >= 1 and most[0] * most[1] >= 2 else ""
            raise ValueError(f"grid {grid.spec} draws cells {least * scale:.0f} delivered px apart at this view's "
                             f"{scale:.3g}x: {fewer}zoom on a part (box or cells)")
        raise ValueError(f"grid {grid.spec} draws lines {least * scale:.0f} delivered px apart at this view's "
                         f"{scale:.3g}x: use a step of at least {math.ceil(MIN_GAP / scale)} px, or a smaller box")


def draw(canvas, region, content, grid, font):
    """Draw `grid` over the picture inside `content` (delivered pixels of source `region`) of `canvas`, in place.
    Returns the names or coordinates whose tags did not fit. Lines are 1 px dashes, light and dark in turn, on the
    delivered column or row holding the source edge (the floor of the exact integer mapping, as for marks)."""
    lm, tm, cr, cb = content
    ow, oh, rw, rh = cr - lm, cb - tm, region[2] - region[0], region[3] - region[1]
    check_spacing(grid, min(ow / rw, oh / rh))

    def at_x(x):
        return lm + (x - region[0]) * ow // rw

    def at_y(y):
        return tm + (y - region[1]) * oh // rh

    import numpy as np  # here, not at import: CLI commands that never draw a grid run without NumPy

    xs = [x for x in grid.xs if region[0] < x < region[2]]
    ys = [y for y in grid.ys if region[1] < y < region[3]]
    light, dark = np.array(LIGHT, np.float32), np.array(DARK, np.float32)
    px = np.asarray(canvas, np.float32).copy()
    down, across = (np.arange(tm, cb) // DASH) % 2, (np.arange(lm, cr) // DASH) % 2
    for x in xs:
        tone = np.where(down[:, None] == 0, light, dark)
        px[tm:cb, at_x(x)] = px[tm:cb, at_x(x)] * (1 - ALPHA) + tone * ALPHA
    for y in ys:
        tone = np.where(across[:, None] == 0, dark, light)
        px[at_y(y), lm:cr] = px[at_y(y), lm:cr] * (1 - ALPHA) + tone * ALPHA
    tags, untagged = _tags(grid, region, xs, ys, at_x, at_y, content, font)
    for _, (l, t, r, b) in tags:
        px[t:b, l:r] *= 1 - TAG_ALPHA
    canvas.paste(Image.fromarray(px.round().astype(np.uint8)))
    pen = ImageDraw.Draw(canvas)
    for text, (l, t, _, _) in tags:
        left, top, _, _ = font.getbbox(text)
        pen.text((l + TAG_PAD - left, t + TAG_PAD - top), text, font=font, fill=(255, 255, 255))
    return untagged


def _tag_size(text, font):
    left, top, right, bottom = font.getbbox(text)
    return right - left + 2 * TAG_PAD, bottom - top + 2 * TAG_PAD


def _tags(grid, region, xs, ys, at_x, at_y, content, font):
    """([(text, delivered box)], texts left untagged): a cell's name in the top left of its visible part, or a line's
    coordinate beside it (x tags along the top, y tags down the left). No tag crosses a line or another tag."""
    lm, tm, cr, cb = content
    placed, untagged = [], []
    if grid.cells:
        for c in range(grid.cols):
            x0, x1 = max(grid.xs[c], region[0]), min(grid.xs[c + 1], region[2])
            for r in range(grid.rows):
                y0, y1 = max(grid.ys[r], region[1]), min(grid.ys[r + 1], region[3])
                if x0 >= x1 or y0 >= y1:
                    continue
                text = f"{column(c)}{r + 1}"
                w, h = _tag_size(text, font)
                l, t = at_x(x0) + (TAG_PAD if x0 > region[0] else 0), at_y(y0) + (TAG_PAD if y0 > region[1] else 0)
                if l + w <= (at_x(x1) if x1 < region[2] else cr) - 1 and t + h <= (at_y(y1) if y1 < region[3] else cb) - 1:
                    placed.append((text, (l, t, l + w, t + h)))
                else:
                    untagged.append(text)
        return placed, untagged
    lines = [(str(x), at_x(x), None) for x in xs] + [(str(y), None, at_y(y)) for y in ys]
    for text, x, y in lines:
        w, h = _tag_size(text, font)
        l, t = (x + TAG_PAD, tm) if y is None else (lm, y + TAG_PAD)
        box = (l, t, l + w, t + h)
        fits = box[2] <= cr and box[3] <= cb
        crosses = any(box[0] < lx < box[2] for lx in map(at_x, xs)) or any(box[1] < ly < box[3] for ly in map(at_y, ys))
        if fits and not crosses and not any(box[0] <= o[2] and o[0] <= box[2] and box[1] <= o[3] and o[1] <= box[3]
                                            for _, o in placed):
            placed.append((text, box))
        else:
            untagged.append(text)
    return placed, untagged
