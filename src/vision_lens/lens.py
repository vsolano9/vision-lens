#!/usr/bin/env python3
"""vision-lens: close visual inspection of screenshots and frames.

Judge images at pixel scale, not on contact sheets. Every subcommand prints
the path(s) it wrote. Coordinates are EXIF-oriented source-image pixels, origin
top-left; legacy ranges are inclusive (x0-x1 covers pixels x0..x1), unlike the
workbench's half-open [left, top, right, bottom) boxes.

  vision-lens look IMG... [-o OUTDIR] [--box l,t,r,b]... [--find WORDS]... [--like l,t,r,b]... [--time S]...   (start here)
                  [--grid auto|CxR|STEP] [--cell B2|B2:C3]...
  vision-lens measure IMG [--find LABEL]... [--point x,y]... [--box l,t,r,b]...
  vision-lens compare A B [-o OUTDIR] [--box l,t,r,b] [--threshold 24]
  vision-lens grid  IMG -o OUT [--step 100]
  vision-lens tiles IMG -o OUTDIR [--rows 2] [--cols 3] [--zoom 2] [--overlap 0.12]
  vision-lens inspect IMG [-o OUTDIR] [--tile 640] [--max-tiles 12]
  vision-lens crop  IMG X Y W H -o OUT [--zoom 3]
  vision-lens diff  A B -o OUT [--threshold 24]
  vision-lens blobs IMG -o OUT [--plate PLATE | --bg R,G,B] [--tol 30]
                [--min-area 150] [--region x,y,w,h]
  vision-lens ground IMG -o OUT --x X1,X2,... [--y0 Y] [--y1 Y] [--tol 30]
"""

import argparse
import contextlib
import io
import os
import re
import secrets
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # NumPy and SciPy each reserve ~350 MB for threads never used here

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FG = (20, 20, 20)
BG = (255, 255, 255)
BOX = (255, 0, 255)
MARK = (255, 255, 0)
RULER_STEPS = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000)


def die(msg):
    sys.exit(f"vision-lens: {msg}")


SELECT = {"page": None, "high_bit": "reduce"}
INPUTS = []  # resolved paths of every image this command read: outputs may never be one of them
PLANNED = {}  # outputs this command will write, by resolved path (resolved once: a tile run plans hundreds)
STAGED = []  # (temporary file, final path): published together when the command succeeds


def cli_message(text):
    """Workbench errors name MCP parameters; say the CLI flags instead."""
    import re
    text = re.sub(r"page=(\d+)\.\.(\d+)", r"--page \1..\2", text)
    text = re.sub(r"high_bit='(\w+)'", r"--high-bit \1", text)
    return text


def load_image(path):
    """RGBA source pixels with the workbench decoder rules: raster formats only, EXIF orientation applied once,
    high-bit reduced to its 8 most significant bits, alpha corrections; notes on stderr (--high-bit, --page
    select). Coordinates are oriented source pixels."""
    from .workbench import load_source
    try:
        img, info = load_source(path, SELECT["page"], SELECT["high_bit"])
    except ValueError as exc:
        die(cli_message(str(exc)))
    if info["display_conversion"]:
        print(f"note: {path}: {info['display_conversion']['formula']}", file=sys.stderr)
    if info["orientation_applied"] != "none":
        print(f"note: {path}: {info['orientation_applied']}", file=sys.stderr)
    if info["alpha_note"]:
        print(f"note: {path}: {info['alpha_note']}", file=sys.stderr)
    INPUTS.append(info["path"])
    return img


def _same(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:  # one of them does not exist yet
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _resolved(path):
    return os.path.normcase(os.path.realpath(path))


def check_outputs(paths, index_ok=False):
    """Refuse before writing anything: an output that is not a .png (only the internal tile index, with index_ok, may
    be index.txt), an output that is an input image under any spelling, hard link or symbolic link (vision-lens never
    writes its sources), two outputs that are the same path, an output that is an existing directory, or one whose
    parent path is a file."""
    for out in map(Path, paths):
        if out.suffix.lower() != ".png" and not (index_ok and out.name == "index.txt"):
            die(f"output {out} must be a .png file: vision-lens writes PNG only, since other formats change the pixels or "
                f"the size (JPEG is lossy, ICO resizes); use {out.with_suffix('.png')}")
        for src in INPUTS:
            if _same(out, src):
                die(f"output {out} is the input image {src}; vision-lens never writes its sources: choose another "
                    "output path")
        key = _resolved(out)
        other = PLANNED.get(key)  # one directory entry spelled twice (hard links to one file are fine: see staged)
        if other is not None and other != out:
            die(f"outputs {other} and {out} are the same path; choose separate output paths")
        if out.is_dir():
            die(f"output {out} is an existing directory; remove it or choose another output path")
        if out.exists() and not os.access(out, os.W_OK):
            die(f"output {out} is read-only; make it writable or choose another output path")
        for parent in out.parents:
            if parent.exists():
                if not parent.is_dir():
                    die(f"cannot create {out}: {parent} is a file, not a directory")
                break
        PLANNED.setdefault(key, out)


def _reserve(directory, prefix, suffix):
    """Create a new empty file with a random name in `directory` and return its path. Creation is exclusive, so an
    existing file (a source image, an unrelated file) is never chosen or replaced; collisions retry."""
    for _ in range(100):
        candidate = Path(directory) / f"{prefix}{secrets.token_hex(4)}{suffix}"
        if _resolved(candidate) in PLANNED:
            continue  # never a destination this command will publish to
        try:
            os.close(os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return candidate
        except FileExistsError:
            continue
    raise OSError(f"could not reserve a temporary file in {directory} after 100 attempts")  # publish() rolls back


def _unlink_quietly(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def staged(path, index_ok=False):
    """A temporary file beside `path` (same extension, so Pillow picks the format) that publish() renames onto
    `path`. Renaming replaces the directory entry: an existing hard or symbolic link at `path` is not written
    through, and a failed command leaves earlier outputs untouched."""
    path = Path(path)
    check_outputs([path], index_ok)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _reserve(path.parent, ".vl-tmp-", path.suffix)  # short name: any legal output name fits
    STAGED.append((tmp, path))
    return tmp


def publish():
    """Rename every staged file onto its destination, all or nothing: an existing destination is first moved aside to
    a backup; if any rename fails, every destination already handled is restored (or removed if it is new) and the
    error is raised, so earlier outputs stay as they were. A destination that cannot be restored is named, with its
    backup, and nothing is claimed about it."""
    done = []  # [final, backup or None, placed]
    try:
        for tmp, final in STAGED:
            backup = None
            if os.path.lexists(final):
                backup = _reserve(final.parent, ".vl-old-", final.suffix)  # replaces only this reserved file
                try:
                    os.replace(final, backup)
                except OSError:
                    _unlink_quietly(backup)
                    raise
            done.append([final, backup, False])
            os.replace(tmp, final)
            done[-1][2] = True
    except BaseException:  # any failure (an OSError, an interrupt) restores what was already handled
        unrestored = []
        for final, backup, placed in reversed(done):
            try:
                if backup is not None:
                    os.replace(backup, final)
                elif placed:
                    os.unlink(final)
            except OSError as exc:
                unrestored.append(f"{final} (previous version kept at {backup}: {exc.strerror or exc})"
                                  if backup is not None else f"{final} ({exc.strerror or exc})")
        if unrestored:
            discard()
            die("could not publish the outputs and could not restore " + "; ".join(unrestored) +
                ". Every other output is as it was before this command")
        raise
    for _, backup, _ in done:
        if backup is not None:
            try:
                os.unlink(backup)
            except OSError:
                pass  # only the replaced version stays behind under its hidden backup name
    STAGED.clear()


def discard():
    for tmp, _ in STAGED:
        try:
            tmp.unlink()
        except OSError:
            pass
    STAGED.clear()


def transparent(img):
    return img.getextrema()[3][0] < 255


def load_rgb(path):
    """What the workbench shows: transparent pixels over its checkerboard (noted on stderr), never the colour hidden
    under alpha 0; opaque images are unchanged."""
    from .workbench import display
    img = load_image(path)
    if transparent(img):
        print(f"note: {path}: transparent pixels shown over the workbench checkerboard", file=sys.stderr)
    return display(img)


def visible_array(img, with_alpha):
    """Analysis pixels: RGB, or premultiplied RGBA when transparency matters, so colour hidden under alpha 0 never
    counts and a change of opacity does."""
    import numpy as np
    arr = np.asarray(img.convert("RGBA")).astype(np.int32)
    if not with_alpha:
        return arr[..., :3].astype(np.int16)
    arr[..., :3] = (arr[..., :3] * arr[..., 3:4] + 127) // 255
    return arr.astype(np.int16)


def budget_fits(size):
    from .workbench import fits_budget
    return fits_budget(*size)


def tile_extent(w, h, rows, cols, zoom, overlap, header_h=28):
    """Largest tile canvas write_tiles produces for this layout (pixels plus heading)."""
    tile_w, tile_h = w / cols, h / rows
    pad_x, pad_y = round(tile_w * overlap), round(tile_h * overlap)
    span_w = max(min(w, round((c + 1) * tile_w) + pad_x) - max(0, round(c * tile_w) - pad_x) for c in range(cols))
    span_h = max(min(h, round((r + 1) * tile_h) + pad_y) - max(0, round(r * tile_h) - pad_y) for r in range(rows))
    return max(span_w * zoom, 320), span_h * zoom + header_h


def fit_tiles(w, h, rows, cols, zoom, overlap, grow):
    """(rows, cols, zoom, note) whose every tile fits the model image budget: zoom is lowered first; if 1x still
    does not fit, more tiles are used when `grow`, else the layout is refused."""
    note = None
    start = (rows, cols, zoom)
    zoom = min(zoom, 64)  # no tile fits the budget beyond this; huge requests must not count down one step at a time
    while not budget_fits(tile_extent(w, h, rows, cols, zoom, overlap)):
        if zoom > 1:
            zoom -= 1
        elif grow and rows * cols < 256:
            span_w, span_h = tile_extent(w, h, rows, cols, 1, overlap)
            if span_w >= span_h:
                cols += 1
            else:
                rows += 1
        elif grow:
            die(f"a {w}x{h} source needs more than 256 tiles to fit the model image budget; crop a region first")
        else:
            die(f"tiles of a {w}x{h} source in {rows}x{cols} exceed the model image budget even at 1x zoom; use more "
                "--rows/--cols so each tile is about 1000 source px or less")
    if (rows, cols, zoom) != start:
        note = (f"layout {start[0]}x{start[1]} at {start[2]}x adjusted to {rows}x{cols} at {zoom}x so every tile "
                "fits the model image budget")
    return rows, cols, zoom, note


def save(img, path):
    img.save(staged(path), format="PNG")  # check_outputs allows .png names only; the format is never left to a suffix
    return path


def cell(v, content, source):
    """The delivered pixel (0..content-1) whose span contains the centre of source pixel v, under the printed mapping
    source = output * source / content: exact integer arithmetic, never outside the picture."""
    return (2 * v + 1) * content // (2 * source)


def span(v0, v1, content, source):
    """Delivered pixels first..last overlapping source pixels v0..v1 (inclusive), never outside the picture."""
    return v0 * content // source, max(v0 * content // source, -(-(v1 + 1) * content // source) - 1)


def extension(w, h, new_w, new_h):
    """Where a picture's canvas grew, for the stderr note: only the sides that actually changed."""
    sides = ([f"right of x={w - 1}"] if new_w > w else []) + ([f"below y={h - 1}"] if new_h > h else [])
    return "dark grey " + " and ".join(sides)


def pool_any(mask, out_w, out_h):
    """Which delivered pixels (out_h x out_w, never more than the source) overlap at least one True source pixel under
    the printed mapping source = output * n / m: a source pixel straddling two delivered pixels marks both."""
    import numpy as np

    def along(m, n_out, axis):
        n_src = m.shape[axis]
        if n_src == n_out:
            return m
        p = np.arange(n_out)
        starts = (p * n_src) // n_out
        pooled = np.maximum.reduceat(m, starts, axis=axis)
        straddle = np.flatnonzero((p[1:] * n_src) % n_out)  # boundary p|p+1 falls inside source pixel starts[p+1]
        if straddle.size:
            index = [slice(None), slice(None)]
            index[axis] = straddle
            pooled[tuple(index)] |= np.take(m, starts[straddle + 1], axis=axis)
        return pooled
    return along(along(np.asarray(mask, dtype=bool), out_w, 1), out_h, 0)


def near(a, b, gap=1):
    """Inclusive boxes a and b overlap or come closer than `gap` empty pixels (labels keep that gap between them)."""
    return a[0] <= b[2] + gap and a[2] >= b[0] - gap and a[1] <= b[3] + gap and a[3] >= b[1] - gap


MAX_GRID_LINES = 1568  # per axis: one per delivered pixel at most; checked before any tick list exists


def label(draw, xy, text, fnt, fill_bg=BG, fill_fg=FG):
    """Text on an opaque box; xy is the text's top-left corner."""
    x, y = xy
    l, t, r, b = draw.textbbox((x, y), text, font=fnt)
    draw.rectangle((l - 2, t - 2, r + 2, b + 2), fill=fill_bg)
    draw.text((x, y), text, font=fnt, fill=fill_fg)


def fit_label(draw, xy, text, fnt, size):
    """Top-left corner nearest xy that keeps a label() box fully inside an image of size (w, h)."""
    x, y = xy
    l, t, r, b = draw.textbbox((0, 0), text, font=fnt)
    w, h = size
    return min(max(x, 2 - l), w - 3 - r), min(max(y, 2 - t), h - 3 - b)


def parse_ints(text, n, what):
    try:
        vals = [int(v) for v in text.split(",")]
    except ValueError:
        vals = []
    if len(vals) != n:
        die(f"{what} needs {n} comma-separated integers, got {text!r}")
    return vals


def fit_scale(w, h, extra_w=0, extra_h=0):
    """Largest scale <= 1 at which a w x h picture plus fixed margins fits the model image budget. It starts from the
    long-edge bound (no fixed floor: a 2000000x1 source needs about 0.0008) and shrinks until the result fits."""
    scale = min(1.0, max(1e-9, (1568 - extra_w) / w), max(1e-9, (1568 - extra_h) / h))
    while not budget_fits((max(1, round(w * scale)) + extra_w, max(1, round(h * scale)) + extra_h)):
        if scale < 1e-9:
            die(f"a {w}x{h} picture cannot be drawn within the model image budget; crop a region first")
        scale *= 0.97
    return scale


def publish_map(img, path):
    """Save a map output only if its final size fits the model image budget (the fitting is verified, not assumed)."""
    if not budget_fits(img.size):
        die(f"internal: {path} would be {img.width}x{img.height}, outside the model image budget; nothing was written")
    return save(img, path)


def scale_note(path, area, content, origin=(0, 0), what="picture"):
    """The exact mapping of a fitted map output, as integer ratios (never rounded decimals): area is the source box
    (x0, y0, w, h) that was drawn, content the delivered picture size, origin where the picture starts in the output."""
    x0, y0, w, h = area
    cw, ch = content
    if (cw, ch) != (w, h):
        print(f"note: {path}: {what} drawn at scale x {cw}/{w}, y {ch}/{h} ({cw}x{ch} from the {w}x{h} source area at "
              f"{x0},{y0}) to fit the model image budget; exact mapping: source x = {x0} + (output x - {origin[0]}) * "
              f"{w} / {cw}, source y = {y0} + (output y - {origin[1]}) * {h} / {ch} (an output pixel covers the source "
              "from its own value up to the next pixel's); inspect detail with `vision-lens inspect` or `vision-lens prepare`",
              file=sys.stderr)


def cmd_grid(a):
    if a.step < 1:
        die("--step must be at least 1")
    source = load_rgb(a.image)
    check_outputs([a.out])
    w, h = source.size
    lines_x, lines_y = -(-w // a.step), -(-h // a.step)
    if max(lines_x, lines_y) > MAX_GRID_LINES:
        die(f"--step {a.step} gives {lines_x}x{lines_y} grid lines on a {w}x{h} image; at most {MAX_GRID_LINES} per "
            f"axis can be drawn: use --step {-(-max(w, h) // MAX_GRID_LINES)} or more, or crop a region first")
    fnt = ImageFont.load_default(size=12)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    xs, ys = list(range(0, w, a.step)), list(range(0, h, a.step))
    x_widths = [measure.textlength(str(x), font=fnt) for x in xs]  # measured once, reused while fitting and drawing
    left = int(max(measure.textlength(str(y), font=fnt) for y in ys)) + 12
    _, lt, _, lb = measure.textbbox((0, 0), "0", font=fnt)
    label_h = lb - lt
    top = label_h + 12
    # Labels sit in a top and a left margin; the picture is drawn at the largest scale that keeps the whole output
    # within the model image budget (1 for ordinary screenshots), lines and ticks at their scaled source positions.
    scale = fit_scale(w, h, left + 80, top + label_h + 8)
    while True:
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        right = max(left + sw, max(left + x * sw // w + 3 + int(tw) + 4 for x, tw in zip(xs, x_widths)))
        bottom = top + max(sh, ys[-1] * sh // h + 2 + label_h + 4)
        if budget_fits((right, bottom)):
            break
        if scale < 1e-9:
            die(f"a {w}x{h} grid cannot be drawn within the model image budget; crop a region first")
        scale *= 0.97
    picture = (source.resize((sw, sh), Image.LANCZOS) if scale < 1 else source).convert("RGBA")
    lines = Image.new("RGBA", picture.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(lines)
    colour = (255, 0, 255, 120)
    # Lines start at the first step: a line at 0 would tint the whole edge row and column (all of a 1-px source);
    # the origin is marked by the margin ticks and labels instead.
    # A line marks the left (top) edge of its source column (row): the delivered pixel holding that edge.
    for x in xs[1:]:
        ld.line([(x * sw // w, 0), (x * sw // w, sh - 1)], fill=colour)
    for y in ys[1:]:
        ld.line([(0, y * sh // h), (sw - 1, y * sh // h)], fill=colour)
    picture = Image.alpha_composite(picture, lines).convert("RGB")
    out = Image.new("RGB", (right, bottom), BG)
    out.paste(picture, (left, top))
    d = ImageDraw.Draw(out)
    for x in xs:  # ticks in the margins, origin included
        d.line([(left + x * sw // w, top - 4), (left + x * sw // w, top - 1)], fill=FG)
    for y in ys:
        d.line([(left - 4, top + y * sh // h), (left - 1, top + y * sh // h)], fill=FG)
    last = -1e9
    for x, tw in zip(xs, x_widths):
        tx = left + x * sw // w + 3
        if tx > last + 4:
            label(d, (tx, 6 - lt), str(x), fnt)
            last = tx + tw
    last = -1e9
    for y in ys:
        ty = top + y * sh // h + 2
        if ty > last + 2:
            label(d, (4, ty - lt), str(y), fnt)
            last = ty + label_h
    scale_note(a.out, (0, 0, w, h), (sw, sh), (left, top), "grid")
    print(publish_map(out, a.out))


MAX_TILES = 256  # one cap for tiles and inspect, checked before any layout output is planned


def write_tiles(img, out, rows, cols, zoom, overlap, also=()):
    """Overlapping zoomed tiles of img into out: [(path, (x0, y0, x1, y1) inclusive)], plus index.txt. Every
    output (and `also`, written later by the caller) is checked against the inputs before the first write."""
    if rows * cols > MAX_TILES:
        die(f"{rows}x{cols} = {rows * cols} tiles; at most {MAX_TILES} are written: use fewer --rows/--cols or a "
            "larger --tile")
    check_outputs([Path(out) / f"tile_r{r}_c{c}.png" for r in range(rows) for c in range(cols)] +
                  [Path(out) / "index.txt", *also], index_ok=True)
    w, h = img.size
    tile_w, tile_h = w / cols, h / rows
    pad_x, pad_y = round(tile_w * overlap), round(tile_h * overlap)
    header_h = 28
    fnt = ImageFont.load_default(size=16)
    index = [f"source {w}x{h}  rows={rows} cols={cols} zoom={zoom} overlap={overlap}"]
    written = []
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, round(c * tile_w) - pad_x)
            x1 = min(w, round((c + 1) * tile_w) + pad_x)
            y0 = max(0, round(r * tile_h) - pad_y)
            y1 = min(h, round((r + 1) * tile_h) + pad_y)
            crop = img.crop((x0, y0, x1, y1))
            big = crop.resize((crop.width * zoom, crop.height * zoom), Image.NEAREST)
            box = f"{x0},{y0}-{x1 - 1},{y1 - 1}"  # the same inclusive x0,y0-x1,y1 form the CLI prints for each tile
            heading = f"tile_r{r}_c{c}   source {box}   zoom {zoom}x"
            # Wide enough for the heading (a tiny tile is narrower than its text); pixels keep place and scale.
            heading_w = int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(heading, font=fnt)) + 16
            tile = Image.new("RGB", (max(big.width, heading_w), big.height + header_h), (16, 16, 16))
            tile.paste(big, (0, header_h))
            ImageDraw.Draw(tile).text((8, 6), heading, font=fnt, fill=(255, 255, 255))
            name = f"tile_r{r}_c{c}.png"
            written.append((str(save(tile, Path(out) / name)), (x0, y0, x1 - 1, y1 - 1)))
            index.append(f"{name}  source {box}")
    index_path = Path(out) / "index.txt"
    staged(index_path, index_ok=True).write_text("\n".join(index) + "\n", encoding="utf-8")
    return written, index_path


def cmd_tiles(a):
    if min(a.rows, a.cols, a.zoom) < 1:
        die("--rows, --cols and --zoom must be at least 1")
    if not 0 <= a.overlap < 0.5:
        die("--overlap must be in [0, 0.5)")
    img = load_rgb(a.image)
    rows, cols = min(a.rows, img.height), min(a.cols, img.width)  # every tile holds at least one source pixel
    if rows * cols > MAX_TILES:
        die(f"{rows}x{cols} = {rows * cols} tiles requested; at most {MAX_TILES} are written: use fewer --rows/--cols")
    if (rows, cols) != (a.rows, a.cols):
        print(f"note: {a.rows}x{a.cols} tiles reduced to {rows}x{cols} for a {img.width}x{img.height} source",
              file=sys.stderr)
    rows, cols, zoom, note = fit_tiles(img.width, img.height, rows, cols, a.zoom, a.overlap, grow=False)
    if note:
        print(f"note: {note}", file=sys.stderr)
    written, index_path = write_tiles(img, a.out, rows, cols, zoom, a.overlap)
    for p, _ in written:
        print(p)
    print(index_path)


def inspect_layout(w, h, tile=640, max_tiles=12):
    """(rows, cols, zoom) so every tile is about `tile` source px or less, aiming at max_tiles tiles (fit_tiles adds
    tiles when the model image budget requires it), and each tile
    shows at 2x (3x for small images) unless that would make it wider than about 1400 px: small detail (a clipped
    letter, a 1 px seam, a 5 px misalignment) is lost when a model sees a whole screen downscaled."""
    if max(w, h) <= tile:
        return 1, 1, (3 if max(w, h) <= 420 else 2)
    side = tile
    while True:
        cols, rows = -(-w // side), -(-h // side)
        if rows * cols <= max_tiles:
            break
        side = max(side + 1, round(side * 1.15))  # round() alone never grows sides of 1-3: endless loop
    tw = max(w / cols, h / rows)
    zoom = 2 if tw * 2 <= 1500 else 1
    return rows, cols, zoom


MAGENTA_MIN = 12  # px: engines paint missing textures and shaders pure magenta


MAGENTA_MAX_RUNS = 200_000


class MagentaFragmented(Exception):
    def __init__(self, count, runs, bbox):
        super().__init__(f"{count} pure-magenta pixels in {runs} separate runs within {bbox[0]},{bbox[1]}-"
                         f"{bbox[2] - 1},{bbox[3] - 1}: too fragmented to box each cluster; look at that area")


def magenta_boxes(img, min_px=MAGENTA_MIN):
    """Boxes (x0, y0, x1, y1 inclusive) of pure-magenta 8-connected components of at least min_px pixels: a missing
    texture or shader, almost never meant. Exact component labelling over row runs with union-find, Pillow only,
    so `inspect` needs no numpy (same result as the former scipy labelling)."""
    from PIL import ImageChops
    r, g, b = img.convert("RGB").split()
    mask = ImageChops.multiply(ImageChops.multiply(r.point(lambda v: 255 if v >= 235 else 0),
                                                   g.point(lambda v: 255 if v <= 30 else 0)),
                               b.point(lambda v: 255 if v >= 235 else 0))
    count = mask.histogram()[255]
    if count < min_px:
        return []
    # Runs are counted first (C passes): labelling keeps a record per run, so a fragmented pattern (a 4000x4000
    # magenta checkerboard has 8 million runs) is summarised instead of labelled.
    shifted = ImageChops.offset(mask, 1, 0)
    shifted.paste(0, (0, 0, 1, mask.height))
    runs = ImageChops.subtract(mask, shifted).histogram()[255]
    if runs > MAGENTA_MAX_RUNS:
        raise MagentaFragmented(count, runs, mask.getbbox())
    w = mask.width
    data = mask.tobytes()
    parent, stats = [], []  # stats per run root: [pixels, x0, y0, x1, y1]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, c):
        a, c = find(a), find(c)
        if a != c:
            parent[c] = a
            sa, sc = stats[a], stats[c]
            stats[a] = [sa[0] + sc[0], min(sa[1], sc[1]), min(sa[2], sc[2]), max(sa[3], sc[3]), max(sa[4], sc[4])]

    left, top, right, bottom = mask.getbbox()
    prev = []
    for y in range(top, bottom):
        row = data[y * w:(y + 1) * w]
        runs, j = [], 0
        x = row.find(b"\xff", left, right)
        while x != -1:
            end = row.find(b"\x00", x, right)
            end = right if end == -1 else end  # run covers x .. end-1
            rid = len(parent)
            parent.append(rid)
            stats.append([end - x, x, y, end - 1, y])
            while j < len(prev) and prev[j][1] < x - 1:  # previous runs ending left of this run's reach
                j += 1
            k = j
            while k < len(prev) and prev[k][0] <= end:  # 8-connected: columns overlap within one pixel
                union(prev[k][2], rid)
                k += 1
            runs.append((x, end - 1, rid))
            x = row.find(b"\xff", end, right)
        prev = runs
    roots = {find(i) for i in range(len(parent))}
    return sorted(tuple(stats[r][1:]) for r in roots if stats[r][0] >= min_px)


CHECKLIST = """Close-look checklist (go tile by tile; a small break is still a break, never "minor"):
 1. Inventory: list every element the concept, brief or spec says should be there; find each one. Missing = defect.
 2. Text: cut off, clipped by its box or the frame, truncated, overlapping, wrong glyphs (10 shown as IO), placeholder
    or debug text (undefined, NaN, TODO, raw keys), misspelt, unreadable contrast.
 3. Content: numbers, counts, names, states and messages agree with each other and make sense (a cost of 0 that asks
    you to pay, 3/3 done but still open, the wrong level or item).
 4. Layout: misaligned rows and icons (even 2-6 px), uneven spacing or padding, elements cut by the frame or a panel,
    windows or popups covering what they should not, stray windows or fragments left behind.
 5. Rendering: floating or sunk objects, intersections and clipping, holes, seams and 1 px lines, stretched, blurry,
    missing or magenta textures, z-fighting, wrong layer order, pasted rectangles, artifacts.
 6. Edges and corners: look at every image border and corner; that is where cut-off things hide.
Name each defect with its tile and source box (x0,y0-x1,y1). "Looks fine" is not a finding: say what you checked."""


def cmd_inspect(a):
    img = load_rgb(a.image)
    w, h = img.size
    rows, cols, zoom = inspect_layout(w, h, a.tile, a.max_tiles)
    rows, cols, zoom, layout_note = fit_tiles(w, h, rows, cols, zoom, 0.12, grow=True)
    source = Path(INPUTS[-1])  # normalised and resolved: file URIs, /d/... and ~ spellings all land beside it
    out = Path(a.out) if a.out else source.with_name(source.stem + "-inspect")
    written, index_path = write_tiles(img, out, rows, cols, zoom, 0.12, also=[out / "overview.png"])
    # A small image is enlarged by an integer zoom so every cell label fits inside its cell (a 1x1 source's label
    # was clipped to nothing); cell boundaries stay on source-pixel edges.
    oz = max(1, min(-(-80 // min(w, h)), 1600 // max(w, h) or 1))
    shrink = fit_scale(w * oz, h * oz)  # a large overview is a cell map fitted to the budget; detail is in the tiles
    size = (max(1, round(w * oz * shrink)), max(1, round(h * oz * shrink)))
    over = img.resize(size, Image.NEAREST if shrink == 1.0 else Image.LANCZOS).convert("RGBA")
    ow, oh = over.size  # the delivered picture: every annotation and the printed mapping use these exact sizes
    fnt = ImageFont.load_default(size=max(14, round(min(ow, oh) / 45)))
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    label_w = int(measure.textlength(f"r{rows - 1}_c{cols - 1}", font=fnt)) + 10
    _, lt, _, lb = measure.textbbox((0, 0), "r0_c0", font=fnt)
    label_h = lb - lt + 8
    # A thin source cannot hold its cell labels: they go in a band below (or beside) the image instead.
    band_y = label_h + 4 if oh < 2 * label_h else 0
    band_x = label_w + 4 if not band_y and ow < label_w + 6 else 0
    canvas = Image.new("RGBA", (max(ow + band_x, label_w + 6 if band_y else 0), oh + band_y), (40, 40, 40, 255))
    canvas.paste(over, (0, 0))
    over = canvas
    ov = Image.new("RGBA", over.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # the nominal cells, not the overlapping tile boxes (those drew confusing double lines); each tile also shows
    # 12% of its neighbours
    line_w = max(1, round(min(ow, oh) / 600))
    def edge_x(c):  # the delivered pixel holding a cell's left source edge (the same edges as write_tiles)
        return round(c * (w / cols)) * ow // w

    def edge_y(r):
        return round(r * (h / rows)) * oh // h
    for c in range(1, cols):
        d.line([(edge_x(c), 0), (edge_x(c), oh - 1)], fill=(255, 0, 255, 150), width=line_w)
    for r in range(1, rows):
        d.line([(0, edge_y(r)), (ow - 1, edge_y(r))], fill=(255, 0, 255, 150), width=line_w)
    placed, hidden = [], 0
    for r in range(rows):
        for c in range(cols):
            name = f"r{r}_c{c}"
            cx, cy = edge_x(c) + 4, edge_y(r) + 4
            if band_y:
                cy = oh + 4 - lt
            elif band_x:
                cx = ow + 6
            xy = fit_label(d, (cx, cy), name, fnt, over.size)
            l_, t_, r_, b_ = d.textbbox(xy, name, font=fnt)
            box = (l_ - 2, t_ - 2, r_ + 2, b_ + 2)  # label()'s background
            if any(near(box, q) for q in placed):
                hidden += 1  # it would cover an earlier label: the tile list below names every tile
                continue
            placed.append(box)
            label(d, xy, name, fnt, fill_bg=(255, 255, 255, 200))
    overview = publish_map(Image.alpha_composite(over, ov).convert("RGB"), out / "overview.png")
    try:
        flags, fragmented = magenta_boxes(img), None
    except MagentaFragmented as exc:
        flags, fragmented = [], str(exc)
    print(f"source {w}x{h}: {rows}x{cols} tiles at {zoom}x zoom")
    mapping = (f"exact mapping: source x = output x * {w} / {ow}, source y = output y * {h} / {oh}" +
               (f"; the label band {'below y=' + str(oh - 1) if band_y else 'right of x=' + str(ow - 1)} is not "
                "picture" if band_y or band_x else ""))
    if (ow, oh) == (w, h):
        print(f"overview {overview}" + (f"  ({mapping})" if band_y or band_x else ""))
    elif ow >= w and oh >= h:
        print(f"overview {overview}  (enlarged {ow // w}x to fit its labels, {ow}x{oh}; {mapping})")
    else:
        print(f"overview {overview}  (downscaled to {ow}x{oh} to fit the model image budget: a cell map, not detail; "
              f"{mapping})")
    if hidden:
        print(f"note: overview: {hidden} of {rows * cols} cell labels left out where they would cover another label; "
              "every tile is listed below with its source box")
    if layout_note:
        print(f"note: {layout_note}")
    for p, (x0, y0, x1, y1) in written:
        print(f"tile {p}  source {x0},{y0}-{x1},{y1}")
    if fragmented:
        print(f"flags: {fragmented} (missing texture or shader?)")
    elif flags:
        print("flags: pure-magenta pixels (missing texture or shader?) at " +
              "; ".join(f"{x0},{y0}-{x1},{y1}" for x0, y0, x1, y1 in flags[:10]))
    else:
        print("flags: none (only pure-magenta clusters are flagged here; `vision-lens scan` runs the full detectors; "
              "everything else needs your eyes)")
    print(CHECKLIST)


SCAN_EXIT = {"clean": 0, "candidates": 1, "control_failed": 3}


def cmd_scan(a):
    """Computed defect candidates (scan.py) on one image; exit 1 when high/medium candidates exist, 3 when the
    positive control failed (never a false clean 0)."""
    import json

    from . import scan
    from .workbench import box_clipped, tile_boxes
    img = load_image(a.image)
    checks = [c.strip() for c in a.checks.split(",")] if a.checks is not None else None
    region = [0, 0, img.width, img.height]
    if a.box:
        region, _ = box_clipped(parse_ints(a.box, 4, "--box"), img.size)
    result = scan.run(img.crop(region), region, tile_boxes(img.size, a.tile), scan.normalize_checks(checks),
                      image_size=img.size)
    blocking = [c for c in result["candidates"] if c["severity"] in ("high", "medium")]
    if not result["positive_control_ok"]:
        a.exit_code = SCAN_EXIT["control_failed"]
    else:
        a.exit_code = SCAN_EXIT["candidates"] if blocking else SCAN_EXIT["clean"]
    if a.json:
        print(json.dumps(dict(result, image=str(Path(a.image).resolve()), box=region, exit_code=a.exit_code), indent=1))
        return
    control = result["positive_control"]
    failed = f"FAILED ({control['reason']})" if "reason" in control else "FAILED " + json.dumps(control["checks"])
    print(f"scan {a.image} box {region}: ran {', '.join(result['ran_checks']) or 'nothing'}; positive control "
          f"{'ok' if result['positive_control_ok'] else failed}")
    for skip in result["skipped_checks"]:
        print(f"  NOT CHECKED {skip['check']}: {skip['reason']}")
    for c in result["candidates"]:
        print(f"  {c['severity']:6} {c['check']:9} {c['box']} {c['tile_id'] or '-'}: {c['summary']}")
    if result["candidates_omitted"]:
        print(f"  ... {result['candidates_omitted']} more candidates omitted (scan a smaller --box)")
    if result["tile_priority"]:
        print("tile priority: " + ", ".join(result["tile_priority"]))
    print(f"{len(blocking)} high/medium candidate(s): view each box at native scale before calling the image clean"
          if blocking else "no high/medium candidates (detectors can miss: still look at every tile)")


def _deliver(blocks, out):
    """Print the text blocks and write each picture beside them, named in the order the text names them."""
    folder = Path(out).resolve() if out else None
    n = 0
    for block in blocks:
        if block["type"] == "text":
            print(block["text"])
            continue
        n += 1
        if folder is None:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"picture-{n:02d}.{block['format']}"
        with open(path, "xb") as handle:      # never over an earlier look
            handle.write(block["data"])
        print(f"picture {n}: {path}")


def _reader(a):
    from .workbench import Workbench
    return Workbench(), a.consumer


def _found_on_disk(find):
    """Asset pictures may be given relative to the current folder; words stay words."""
    return [str(Path(f).resolve()) if re.search(r"\.\w{2,5}$", f) and Path(f).is_file() else f for f in find or []]


def cmd_look(a):
    """The one-call look the MCP tool lens_look gives: text to stdout, pictures into --out."""
    from . import look
    bench, consumer = _reader(a)
    blocks = look.look(bench, [str(Path(p).resolve()) for p in a.images], a.question,
                       [parse_ints(b, 4, "--box") for b in a.box or []] or None, _found_on_disk(a.find), a.time, a.page,
                       None, a.detail, a.text_lines, consumer, a.high_bit or "reduce",
                       [parse_ints(b, 4, "--like") for b in a.like or []] or None, a.profile, a.grid, a.cell)
    _deliver(blocks[:-1], a.out)


def cmd_measure(a):
    from . import look
    bench, consumer = _reader(a)
    print(look.measure(bench, str(Path(a.image).resolve()), [parse_ints(p, 2, "--point") for p in a.point or []],
                       [parse_ints(b, 4, "--box") for b in a.box or []], a.find, consumer))


def cmd_compare(a):
    from . import look
    bench, consumer = _reader(a)
    blocks, _ = look.compare(bench, str(Path(a.a).resolve()), str(Path(a.b).resolve()),
                             parse_ints(a.box, 4, "--box") if a.box else None, a.threshold, consumer)
    _deliver(blocks, a.out)


def ruler_step(zoom, min_gap=64):
    """Smallest nice source-pixel step whose ticks are at least min_gap screen px apart."""
    for step in RULER_STEPS:
        if step * zoom >= min_gap:
            return step
    return RULER_STEPS[-1]


def cmd_crop(a):
    if a.zoom < 1:
        die("--zoom must be at least 1")
    if a.W < 1 or a.H < 1:
        die("W and H must be at least 1")
    img = load_rgb(a.image)
    check_outputs([a.out])
    iw, ih = img.size
    x0, y0 = max(0, a.X), max(0, a.Y)
    x1, y1 = min(iw, a.X + a.W), min(ih, a.Y + a.H)
    if x1 <= x0 or y1 <= y0:
        die(f"crop box is outside the {iw}x{ih} image")
    z = min(a.zoom, 64)  # a crop never fits the budget beyond this zoom
    cw, ch = x1 - x0, y1 - y0
    requested = a.zoom
    fnt = ImageFont.load_default(size=13)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    top_h, foot_h = 20, 22

    def layout(z):
        """The complete crop canvas at zoom z: rulers, every label and the footer, measured, not estimated."""
        step = ruler_step(z)
        # The crop's own origin is always labelled (a crop between two ruler steps had no axis labels at all,
        # analyzer 2026-11-17); a step label that would overlap the previous one keeps its tick but not its text.
        xs = sorted({x0, *range(-(-x0 // step) * step, x1, step)})
        ys = sorted({y0, *range(-(-y0 // step) * step, y1, step)})
        left_w = int(measure.textlength(str(max(ys)), font=fnt)) + 14
        footer = f"source x {x0}-{x1 - 1}, y {y0}-{y1 - 1}   zoom {z}x   ruler step {step}px"
        x_labels, last = [], -1e9
        for sx in xs:
            px = left_w + (sx - x0) * z + z // 2
            if px + 3 > last + 4:
                x_labels.append((sx, px))
                last = px + 3 + measure.textlength(str(sx), font=fnt)
        y_labels, last = [], -1e9
        for sy in ys:
            py = top_h + (sy - y0) * z + z // 2
            if py - 7 > last + 1:
                y_labels.append((sy, py))
                last = py + 7
        # The canvas is wide enough for every label and the footer (a 1x1 crop at zoom 1 is far narrower than its
        # text); pixels keep their place and scale, the extra width is margin.
        label_ends = [px + 3 + int(measure.textlength(str(sx), font=fnt)) + 2 for sx, px in x_labels]
        width = max([left_w + cw * z, left_w + 4 + int(measure.textlength(footer, font=fnt)) + 4] + label_ends)
        return step, xs, ys, left_w, footer, x_labels, y_labels, (width, top_h + ch * z + foot_h)

    def fits(z):  # a cheap lower bound first, so a hopeless zoom never measures thousands of labels
        return budget_fits((cw * z + 15, ch * z + top_h + foot_h)) and budget_fits(layout(z)[-1])
    while z > 1 and not fits(z):
        z -= 1
    if not fits(z):
        die(f"a {cw}x{ch} crop with its rulers and labels exceeds the model image budget even at 1x zoom; nothing "
            "was written: crop a smaller box (about 1400x1400 source px or less) or use `vision-lens prepare` for tiled "
            "views")
    if z != requested:
        print(f"note: zoom {requested}x lowered to {z}x so the crop fits the model image budget", file=sys.stderr)
    step, xs, ys, left_w, footer, x_labels, y_labels, size = layout(z)
    body = img.crop((x0, y0, x1, y1)).resize((cw * z, ch * z), Image.NEAREST)
    out = Image.new("RGB", size, (232, 232, 232))
    out.paste(body, (left_w, top_h))
    d = ImageDraw.Draw(out)
    for sx in xs:
        px = left_w + (sx - x0) * z + z // 2
        d.line([(px, top_h - 5), (px, top_h - 1)], fill=FG)
    for sx, px in x_labels:
        d.text((px + 3, top_h // 2), str(sx), font=fnt, fill=FG, anchor="lm")
    for sy in ys:
        py = top_h + (sy - y0) * z + z // 2
        d.line([(left_w - 5, py), (left_w - 1, py)], fill=FG)
    for sy, py in y_labels:
        d.text((left_w - 7, py), str(sy), font=fnt, fill=FG, anchor="rm")
    d.text((left_w + 4, top_h + ch * z + 4), footer, font=fnt, fill=FG)
    print(publish_map(out, a.out))


def cmd_diff(a):
    """Changed pixels by the largest RGBA channel difference, the rule lens_compare uses: an opacity change counts."""
    import numpy as np

    from .workbench import display
    img_a, img_b = load_image(a.a), load_image(a.b)
    check_outputs([a.out])
    arr_a, arr_b = np.asarray(img_a).astype(np.int16), np.asarray(img_b).astype(np.int16)
    if arr_a.shape != arr_b.shape:
        die(f"size mismatch: {a.a} is {arr_a.shape[1]}x{arr_a.shape[0]}, {a.b} is {arr_b.shape[1]}x{arr_b.shape[0]}")
    changed = np.abs(arr_a - arr_b).max(axis=2) > a.threshold
    dimmed = Image.fromarray((np.asarray(display(img_a)) * 0.35).astype(np.uint8))
    mask = Image.fromarray(changed.astype(np.uint8) * 255, "L")
    n, total = int(changed.sum()), changed.size
    w, h = dimmed.size
    scale = fit_scale(w, h)
    if scale < 1:  # fitted to the model budget; changes are max-pooled so a 1 px change stays visible
        from .workbench import maxpool_mask
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        dimmed, mask = dimmed.resize(size, Image.LANCZOS), maxpool_mask(mask, size)
    dimmed.paste((255, 0, 0), mask=mask)
    scale_note(a.out, (0, 0, w, h), dimmed.size, what="diff (changes max-pooled, never dropped)")
    print(publish_map(dimmed, a.out))
    print(f"changed_fraction={n / total:.6f} ({n} of {total} px, threshold {a.threshold})")
    if n:
        ys, xs = np.nonzero(changed)
        print(f"changed_bbox={xs.min()},{ys.min()}-{xs.max()},{ys.max()} (inclusive)")
    else:
        print("changed_bbox=none")


def cmd_blobs(a):
    import numpy as np
    from scipy import ndimage

    from .workbench import display
    img = load_image(a.image)
    iw, ih = img.size
    if a.region:
        qx, qy, qw, qh = parse_ints(a.region, 4, "--region")
        if qw < 1 or qh < 1:
            die("--region width and height must be at least 1")
        rx, ry = max(0, qx), max(0, qy)  # intersect with the image: the far edges come from the requested region
        rw, rh = min(iw, qx + qw) - rx, min(ih, qy + qh) - ry
        if rw >= 1 and rh >= 1 and (rx, ry, rw, rh) != (qx, qy, qw, qh):
            print(f"note: region {qx},{qy},{qw},{qh} clipped to the image: {rx},{ry},{rw},{rh}", file=sys.stderr)
    else:
        rx, ry, rw, rh = 0, 0, iw, ih
    if rw < 1 or rh < 1:
        die(f"region is outside the {iw}x{ih} image")
    box = (rx, ry, rx + rw, ry + rh)
    crop = img.crop(box)
    plate = load_image(a.plate) if a.plate else None
    check_outputs([a.out])
    if plate is not None and plate.size != img.size:
        die(f"plate is {plate.size[0]}x{plate.size[1]}, image is {iw}x{ih}")
    with_alpha = transparent(crop) or (plate is not None and transparent(plate.crop(box)))
    pix = visible_array(crop, with_alpha)
    if plate is not None:
        ref = visible_array(plate.crop(box), with_alpha)
        ref_desc = f"plate {a.plate}"
    else:
        colour = parse_ints(a.bg, 3, "--bg") + ([255] if with_alpha else []) if a.bg else [int(v) for v in pix[0, 0]]
        ref = np.array(colour, dtype=np.int16)
        ref_desc = (f"bg {tuple(colour)}" + ("" if a.bg else " (top-left pixel)") +
                    (" premultiplied RGBA: colour under transparency ignored" if with_alpha else ""))
    mask = np.abs(pix - ref).max(axis=2) > a.tol
    closed = ndimage.binary_closing(np.pad(mask, 2))[2:-2, 2:-2]
    labels, count = ndimage.label(closed, structure=np.ones((3, 3), dtype=int))
    areas = np.bincount(labels.ravel(), minlength=count + 1)

    found = []
    for idx, sl in enumerate(ndimage.find_objects(labels), start=1):
        area = int(areas[idx])
        if sl is None or area < a.min_area:
            continue
        y_sl, x_sl = sl
        comp = labels[sl] == idx
        bottom = int(np.flatnonzero(comp.any(axis=1))[-1])
        cols = np.flatnonzero(comp[bottom])
        centre = int(cols[np.argmin(np.abs(cols - cols.mean()))])
        found.append({
            "l": rx + x_sl.start, "t": ry + y_sl.start, "r": rx + x_sl.stop - 1, "b": ry + y_sl.stop - 1,
            "area": area, "bx": rx + x_sl.start + centre, "by": ry + y_sl.start + bottom,
        })
    found.sort(key=lambda o: (o["t"], o["l"]))

    out = display(crop).convert("RGB")
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def font_for(width, height):
        return ImageFont.load_default(size=max(12, round(min(width, height) / 50)))

    def box_size(text, fnt):  # the label() box for text, as coordinate spans
        l0, t0, r0, b0 = probe.textbbox((0, 0), text, font=fnt)
        return r0 - l0 + 4, b0 - t0 + 4

    # Marks sit outside each object (outline 1 px out, caret below, id above, below or beside) and are never drawn
    # over a delivered pixel that shows foreground of any object (kept or under --min-area), so every detected object
    # stays fully visible. Room is reserved right of and below the picture for marks of objects on those edges.
    reserve = (3, 9 + box_size(str(len(found)), font_for(*out.size))[1] + 1) if found else (0, 0)
    sc = fit_scale(out.width, out.height, *reserve)
    if sc < 1:
        out = out.resize((max(1, round(out.width * sc)), max(1, round(out.height * sc))), Image.LANCZOS)
    pw, ph = out.size
    fnt = font_for(pw, ph)
    widest = box_size(str(len(found)), fnt)[0] if found else 0
    room_w, room_h = max(pw + reserve[0], widest + 1), ph + reserve[1]  # the largest canvas marks may use
    print(f"{len(found)} objects in region {rx},{ry},{rw},{rh} "
          f"(source coords; {ref_desc}, tol {a.tol}, min-area {a.min_area})")
    guard = pool_any(closed, pw, ph)  # delivered pixels showing any foreground: never drawn over
    geometry = []
    for o in found:
        l, r = span(o["l"] - rx, o["r"] - rx, pw, rw)
        t, b = span(o["t"] - ry, o["b"] - ry, ph, rh)
        geometry.append((l, t, r, b, min(max(cell(o["bx"] - rx, pw, rw), l), r)))
    # Each caret keeps 1 px clear of every other object's outline and of earlier carets: the largest of three sizes
    # that fits, else none (counted on stderr; bottom_xy stays in the list). It hangs from its own outline.
    frame_rows = {}
    for k, (l, t, r, b, _) in enumerate(geometry):
        for row in range((t - 2) // 32, (b + 2) // 32 + 1):
            frame_rows.setdefault(row, []).append(k)
    carets, caret_rows, no_caret = [], {}, []

    def caret_clear(own, foot):
        for row in range((foot[1] - 1) // 32, (foot[3] + 1) // 32 + 1):
            for k in frame_rows.get(row, ()):
                if k == own:
                    continue
                l, t, r, b, _ = geometry[k]
                fx0, fy0, fx1, fy1 = l - 1, t - 1, r + 1, b + 1
                inside = foot[0] > fx0 + 1 and foot[2] < fx1 - 1 and foot[1] > fy0 + 1 and foot[3] < fy1 - 1
                if near(foot, (fx0, fy0, fx1, fy1)) and not inside:
                    return False
            if any(near(foot, q) for q in caret_rows.get(row, ())):
                return False
        return True
    for k, (l, t, r, b, bx) in enumerate(geometry):
        shapes = [([(bx, b + 2), (max(bx - 2, 0), b + 6), (bx + 2, b + 6)], (max(bx - 2, 0), b + 2, bx + 2, b + 6)),
                  ([(bx, b + 2), (max(bx - 1, 0), b + 4), (bx + 1, b + 4)], (max(bx - 1, 0), b + 2, bx + 1, b + 4)),
                  ([(bx, b + 2), (bx, b + 3)], (bx, b + 2, bx, b + 3))]
        chosen = next((shape for shape in shapes if caret_clear(k, shape[1])), None)
        carets.append(chosen)
        if chosen is None:
            no_caret.append(k + 1)
        else:
            for row in range(chosen[1][1] // 32, chosen[1][3] // 32 + 1):
                caret_rows.setdefault(row, []).append(chosen[1])
    # Labels keep 1 px clear of foreground, of every outline and caret (so a label never sits on or against another
    # object's marks and reads as its label) and of each other.
    occupied = Image.new("L", (room_w, room_h), 0)
    od = ImageDraw.Draw(occupied)
    for (l, t, r, b, bx), caret in zip(geometry, carets):
        od.rectangle((l - 1, t - 1, r + 1, b + 1), outline=255)
        if caret:
            od.polygon(caret[0], fill=255) if len(caret[0]) == 3 else od.line(caret[0], fill=255)
    blocked = np.array(occupied) > 0
    blocked[:ph, :pw] |= guard
    blocked = np.asarray(Image.fromarray(blocked.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
    integral = np.zeros((room_h + 1, room_w + 1), dtype=np.int64)
    integral[1:, 1:] = blocked.cumsum(0, dtype=np.int64).cumsum(1)
    buckets = {}

    def free(x0, y0, x1, y1):  # an inclusive label box inside the room, clear of everything above and other labels
        if x0 < 0 or y0 < 0 or x1 > room_w - 1 or y1 > room_h - 1:
            return False
        if integral[y1 + 1, x1 + 1] - integral[y0, x1 + 1] - integral[y1 + 1, x0] + integral[y0, x0]:
            return False
        return not any(near((x0, y0, x1, y1), q)
                       for k in range((y0 - 1) // 32, (y1 + 1) // 32 + 1) for q in buckets.get(k, ()))
    marks, hidden = [], []
    need_w, need_h = pw, ph
    for n, (o, (l, t, r, b, bx)) in enumerate(zip(found, geometry), start=1):
        text = str(n)
        bw, bh = box_size(text, fnt)
        across = min(max(l - 1, 0), room_w - 1 - bw)
        down = min(max(t - 1, 0), room_h - 1 - bh)
        options = [(across, t - 3 - bh), (across, b + 8), (r + 3, down), (l - 3 - bw, down)]  # above, below, right, left
        spot = next(((x, y) for x, y in options if free(x, y, x + bw, y + bh)), None)
        if spot is None:  # crowded: slide along each side, within about a label's size, before giving up
            slides = [(across + d, y) for step in range(2, bw + 12, 2) for d in (step, -step)
                      for y in (t - 3 - bh, b + 8)]
            slides += [(x, down + d) for step in range(2, bh + 12, 2) for d in (step, -step)
                       for x in (r + 3, l - 3 - bw)]
            spot = next(((x, y) for x, y in slides if free(x, y, x + bw, y + bh)), None)
        if spot is None:
            hidden.append(n)
        else:
            lx, ly = spot
            for k in range(ly // 32, (ly + bh) // 32 + 1):
                buckets.setdefault(k, []).append((lx, ly, lx + bw, ly + bh))
            need_w, need_h = max(need_w, lx + bw + 1), max(need_h, ly + bh + 1)
        marks.append((n, l, t, r, b, bx, spot))
        need_w, need_h = max(need_w, r + 2, bx + 3), max(need_h, b + 7)  # outline and the whole caret footprint
        print(f"id={n} bbox=({o['l']},{o['t']})-({o['r']},{o['b']}) area={o['area']} "
              f"bottom_y={o['by']} bottom_xy=({o['bx']},{o['by']})")
    if (need_w, need_h) != (pw, ph):
        canvas = Image.new("RGB", (need_w, need_h), (40, 40, 40))
        canvas.paste(out, (0, 0))
        out = canvas
        print(f"note: {a.out}: canvas extended to {need_w}x{need_h} ({extension(pw, ph, need_w, need_h)}) so marks "
              "and ids beside edge objects fit; the picture keeps its place", file=sys.stderr)
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))  # outlines and carets, then masked off every foreground pixel
    ld = ImageDraw.Draw(layer)
    for (n, l, t, r, b, bx, _), caret in zip(marks, carets):
        ld.rectangle((l - 1, t - 1, r + 1, b + 1), outline=BOX + (255,))
        if caret:
            if len(caret[0]) == 3:
                ld.polygon(caret[0], fill=MARK + (255,))
            else:
                ld.line(caret[0], fill=MARK + (255,))
    alpha = np.array(layer.getchannel("A"))
    alpha[:ph, :pw][guard] = 0
    out.paste(layer.convert("RGB"), (0, 0), Image.fromarray(alpha, "L"))
    d = ImageDraw.Draw(out)
    for n, l, t, r, b, bx, spot in marks:
        if spot is not None:
            l0, t0, _, _ = probe.textbbox((0, 0), str(n), font=fnt)
            label(d, (spot[0] + 2 - l0, spot[1] + 2 - t0), str(n), fnt, fill_bg=BOX, fill_fg=(0, 0, 0))
    if no_caret:
        shown = ", ".join(map(str, no_caret[:20])) + (f" and {len(no_caret) - 20} more" if len(no_caret) > 20 else "")
        print(f"note: {a.out}: no caret for {len(no_caret)} object(s) whose caret would touch another object's outline "
              f"or caret (ids {shown}); their bottom_xy is in the list", file=sys.stderr)
    if hidden:
        shown = ", ".join(map(str, hidden[:20])) + (f" and {len(hidden) - 20} more" if len(hidden) > 20 else "")
        print(f"note: {a.out}: no free place beside {len(hidden)} object(s) for an id label without covering an object "
              f"or another label (ids {shown}); their outlines are drawn and every object is in the list",
              file=sys.stderr)
    scale_note(a.out, (rx, ry, rw, rh), (pw, ph), what="blob picture")
    print(publish_map(out, a.out))


GROUND_COLOURS = [(255, 0, 255), (0, 200, 255), (255, 160, 0), (0, 230, 110), (255, 255, 0)]
MAX_GROUND_RUNS = 250_000  # colour runs over all scanned columns, refused before per-run work
MAX_GROUND_COLUMNS = 64


def ground_run_count(col, tol):
    """Number of colour runs ground_segments starts from (before merging), computed without per-run records."""
    import numpy as np
    return int(np.count_nonzero(np.linalg.norm(np.diff(col.astype(float), axis=0), axis=1) >= tol)) + 1


def ground_segments(col, tol, min_len=4):
    """Colour runs down one column: a row joins the run while it differs from the row above by less than tol.

    Runs shorter than min_len rows merge into the neighbour whose mean colour is closer. col is an (n, 3) RGB or
    (n, 4) premultiplied RGBA array. Returns (start, end, mean colour) tuples with inclusive row indices.
    """
    import heapq
    import math

    import numpy as np
    px = col.astype(float)
    jumps = np.linalg.norm(np.diff(px, axis=0), axis=1) >= tol
    count = int(np.count_nonzero(jumps)) + 1
    if count > MAX_GROUND_RUNS:  # checked before any per-run record exists
        raise ValueError(f"{count} colour runs at --tol {tol:g}; ground reads at most {MAX_GROUND_RUNS}: raise --tol or "
                         "narrow the rows with --y0/--y1")
    starts = np.concatenate(([0], np.flatnonzero(jumps) + 1))
    ends = np.append(starts[1:], len(px))
    sums = np.vstack((np.zeros((1, px.shape[1])), np.cumsum(px, axis=0)))  # integer samples: exact in float64
    totals = (sums[ends] - sums[starts]).tolist()
    start, end = starts.tolist(), ends.tolist()
    before = list(range(-1, count - 1))
    after = list(range(1, count + 1))
    after[-1] = -1
    alive = [True] * count
    # Repeatedly merge the shortest short run (the topmost on ties) into the neighbour with the closer mean colour
    # (the one above on ties): a heap with stale entries skipped instead of rescanning the list after every merge.
    heap = [(end[k] - start[k], start[k], k) for k in range(count) if end[k] - start[k] < min_len]
    heapq.heapify(heap)
    while heap and count > 1:
        length, top, i = heapq.heappop(heap)
        if not alive[i] or end[i] - start[i] != length:
            continue
        mean = [v / length for v in totals[i]]
        near = [k for k in (before[i], after[i]) if k != -1]
        j = min(near, key=lambda k: math.sqrt(sum((v / (end[k] - start[k]) - m) ** 2 for v, m in zip(totals[k], mean))))
        lo, hi = (j, i) if j == before[i] else (i, j)
        end[lo] = end[hi]
        totals[lo] = [p + q for p, q in zip(totals[lo], totals[hi])]
        alive[hi] = False
        after[lo] = after[hi]
        if after[hi] != -1:
            before[after[hi]] = lo
        count -= 1
        if end[lo] - start[lo] < min_len:
            heapq.heappush(heap, (end[lo] - start[lo], start[lo], lo))
    out, k = [], 0
    while k != -1:
        n = end[k] - start[k]
        out.append((start[k], end[k] - 1, tuple(int(round(v / n)) for v in totals[k])))
        k = after[k]
    return out


def cmd_ground(a):
    if a.tol < 0:
        die("--tol must be at least 0")
    from .workbench import display
    img = load_image(a.image)
    check_outputs([a.out])
    iw, ih = img.size
    try:
        cols = [int(v) for v in a.x.split(",")]
    except ValueError:
        die(f"--x needs comma-separated integers, got {a.x!r}")
    if len(cols) > MAX_GROUND_COLUMNS:
        die(f"{len(cols)} columns given; ground scans at most {MAX_GROUND_COLUMNS} per run")
    outside = [x for x in cols if not 0 <= x < iw]
    if outside:
        die(f"columns {outside} are outside the {iw}x{ih} image")
    y0 = max(0, a.y0)
    y1 = ih - 1 if a.y1 is None else min(a.y1, ih - 1)
    if y1 < y0:
        die(f"rows {y0}-{y1} are empty")
    with_alpha = transparent(img)
    arr = visible_array(img, with_alpha)
    kind = "rgba_premultiplied" if with_alpha else "rgb"
    total = sum(ground_run_count(arr[y0:y1 + 1, x], a.tol) for x in cols)
    if total > MAX_GROUND_RUNS:
        die(f"x={','.join(map(str, cols))}, rows {y0}-{y1}: {total} colour runs at --tol {a.tol}; ground reads at most "
            f"{MAX_GROUND_RUNS} over all columns: raise --tol, narrow the rows with --y0/--y1 or scan fewer columns")
    sc = fit_scale(iw, ih)
    base = display(img)
    if sc < 1:
        base = base.resize((max(1, round(iw * sc)), max(1, round(ih * sc))), Image.LANCZOS)
    gw, gh = base.size
    fnt = ImageFont.load_default(size=max(12, round(min(gw, gh) / 70)))
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def box_of(text):  # text offset and the label() box spans
        l0, t0, r0, b0 = probe.textbbox((0, 0), text, font=fnt)
        return l0, t0, r0 - l0 + 4, b0 - t0 + 4
    _, _, bw, bh = box_of(str(y1))
    pxs = [cell(x, gw, iw) for x in cols]
    # Labels sit beside their tick (right, else left), never over any column's marker or ticks or another label. A
    # picture with room on neither side, or shorter than a label, is extended right or down (mapping unchanged).
    cw = max([gw] + [px + 8 + bw + 1 for px in pxs if px + 8 + bw > gw - 1 and px - 8 - bw < 0])
    ch = max(gh, bh + 1)
    if (cw, ch) != (gw, gh):
        canvas = Image.new("RGB", (cw, ch), (40, 40, 40))
        canvas.paste(base.convert("RGB"), (0, 0))
        base = canvas
        print(f"note: {a.out}: canvas extended to {cw}x{ch} ({extension(gw, gh, cw, ch)}) so labels fit; the "
              "picture keeps its place", file=sys.stderr)
    overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    spans = [(px - 6, px + 6) for px in pxs]
    placed = {}

    def free(x0b, y0b, x1b, y1b):
        if x0b < 0 or y0b < 0 or x1b > cw - 1 or y1b > ch - 1:
            return False
        if any(x0b <= s1 and x1b >= s0 for s0, s1 in spans):
            return False
        return not any(near((x0b, y0b, x1b, y1b), q)
                       for k in range((y0b - 1) // 32, (y1b + 1) // 32 + 1) for q in placed.get(k, ()))
    pending = []
    for n, (x, px) in enumerate(zip(cols, pxs)):  # markers and ticks first: labels are drawn last, over nothing
        colour = GROUND_COLOURS[n % len(GROUND_COLOURS)]
        try:
            segs = ground_segments(arr[y0:y1 + 1, x], a.tol)
        except ValueError as error:
            die(f"x={x}, rows {y0}-{y1}: {error}")
        print(f"x={x}: " + " | ".join(f"{y0 + s}-{y0 + e} {kind}{rgb}" for s, e, rgb in segs))
        d.line([(px, cell(y0, gh, ih)), (px, cell(y1, gh, ih))], fill=colour + (110,))
        for s, _, _ in segs[1:]:
            py = cell(y0 + s, gh, ih)
            d.line([(px - 6, py), (px + 6, py)], fill=colour + (255,))
            pending.append((x, px, py, y0 + s, colour))
    omitted = {}
    for x, px, py, y, colour in pending:
        text = str(y)
        l0, t0, w_, h_ = box_of(text)
        top = min(max(py - h_ // 2, 0), ch - 1 - h_)
        for left in (px + 8, px - 8 - w_):
            if free(left, top, left + w_, top + h_):
                for k in range(top // 32, (top + h_) // 32 + 1):
                    placed.setdefault(k, []).append((left, top, left + w_, top + h_))
                label(d, (left + 2 - l0, top + 2 - t0), text, fnt, fill_bg=colour, fill_fg=(0, 0, 0))
                break
        else:
            omitted[x] = omitted.get(x, 0) + 1
    for x, count in omitted.items():
        print(f"note: x={x}: {count} boundary labels left out of the picture where they would cover a tick, a column "
              "marker or another label (their ticks are drawn); every boundary is in the printed list",
              file=sys.stderr)
    out = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    scale_note(a.out, (0, 0, iw, ih), (gw, gh), what="ground picture")
    print(publish_map(out, a.out))


def build_parser():
    p = argparse.ArgumentParser(prog="vision-lens", description="Exact local eyes for images: read, measure, compare and check screenshots at pixel scale. `vision-lens serve` runs the MCP server; `vision-lens fetch-models` installs the text model in a source checkout.")
    sub = p.add_subparsers(dest="cmd", required=True)
    from .pack import add_parser
    add_parser(sub)
    from . import ui_layout
    ui = sub.add_parser("ui-layout", help="lint visible sprite scale, containment, HUD gaps and tab flags")
    ui.add_argument("snapshot", help="engine JSON snapshot (docs/ui-layout.md)")
    ui.add_argument("--report", help="also save the full JSON to a new file")
    ui.set_defaults(func=ui_layout.command)
    select = argparse.ArgumentParser(add_help=False)
    select.add_argument("--page", type=int, help="0-based frame/page of an animated or multipage input")
    select.add_argument("--high-bit", choices=["reject", "reduce", "stretch"], default="reduce",
                        help="16/32-bit inputs: reduce (default, 8 most significant bits) or stretch (min..max)")
    sub_add = sub.add_parser
    sub.add_parser = lambda name, **kw: sub_add(name, parents=[select], **kw)

    def budget(command):
        command.add_argument("--consumer", choices=["strict", "claude-5", "codex"], default="strict",
                             help="image budget of the model that will read the pictures (default strict: 1568 px)")

    lk = sub.add_parser("look", help="one-call look: picture, text with boxes, computed defects, magnified findings")
    lk.add_argument("images", nargs="+", help="images or videos")
    lk.add_argument("-o", "--out", help="new folder for the pictures (omit for text only)")
    lk.add_argument("--question", default="")
    lk.add_argument("--profile", choices=["ui", "world-hud", "3d-asset", "motion-frame"],
                    help="show the review checklist (use MCP for receipts)")
    lk.add_argument("--box", action="append", help="l,t,r,b to magnify instead of the whole picture (repeatable)")
    lk.add_argument("--find", action="append", help="words, or a picture of an asset, to locate (repeatable)")
    lk.add_argument("--like", action="append", help="l,t,r,b around one copy of a thing in the first image: every copy "
                    "of it (repeatable)")
    lk.add_argument("--time", action="append", type=float, help="video: second to show (repeatable)")
    lk.add_argument("--detail", choices=["auto", "overview", "full"], default="auto")
    lk.add_argument("--grid", help="also the whole picture with a grid drawn in place: auto, CxR such as 4x3 (cells A1..), "
                    "or a step in px such as 100 (lines tagged with source coordinates)")
    lk.add_argument("--cell", action="append", help="zoom on a grid cell or range, e.g. B2 or B2:C3 (repeatable; cells of "
                    "--grid, which a single CLI call needs)")
    lk.add_argument("--text-lines", type=int, default=60)
    budget(lk)
    lk.set_defaults(func=cmd_look)

    ms = sub.add_parser("measure", help="exact colours, contrast, content bounds, margins and gaps")
    ms.add_argument("image")
    ms.add_argument("--find", action="append", help="label to measure by name (repeatable)")
    ms.add_argument("--point", action="append", help="x,y (repeatable)")
    ms.add_argument("--box", action="append", help="l,t,r,b (repeatable; each is also measured against the next)")
    budget(ms)
    ms.set_defaults(func=cmd_measure)

    cm = sub.add_parser("compare", help="changed regions, words and shift between two images, with magnified pairs")
    cm.add_argument("a")
    cm.add_argument("b")
    cm.add_argument("-o", "--out", help="new folder for the pictures (omit for text only)")
    cm.add_argument("--box", help="l,t,r,b source box to compare")
    cm.add_argument("--threshold", type=int, default=24)
    budget(cm)
    cm.set_defaults(func=cmd_compare)

    g = sub.add_parser("grid", help="pixel-coordinate grid over an image")
    g.add_argument("image")
    g.add_argument("-o", "--out", required=True)
    g.add_argument("--step", type=int, default=100)
    g.set_defaults(func=cmd_grid)

    t = sub.add_parser("tiles", help="overlapping zoomed tiles with source-box headers")
    t.add_argument("image")
    t.add_argument("-o", "--out", required=True, help="output directory")
    t.add_argument("--rows", type=int, default=2)
    t.add_argument("--cols", type=int, default=3)
    t.add_argument("--zoom", type=int, default=2)
    t.add_argument("--overlap", type=float, default=0.12)
    t.set_defaults(func=cmd_tiles)

    ins = sub.add_parser("inspect", help="close-look pack: overview with tile boxes, auto-sized zoomed tiles, flags "
                                         "and the checklist")
    ins.add_argument("image")
    ins.add_argument("-o", "--out", help="output directory (default: <image stem>-inspect beside the image)")
    ins.add_argument("--tile", type=int, default=640, help="largest tile side in source px (default 640)")
    ins.add_argument("--max-tiles", type=int, default=12)
    ins.set_defaults(func=cmd_inspect)

    c = sub.add_parser("crop", help="nearest-neighbour zoomed crop with a source-pixel ruler")
    c.add_argument("image")
    c.add_argument("X", type=int)
    c.add_argument("Y", type=int)
    c.add_argument("W", type=int)
    c.add_argument("H", type=int)
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--zoom", type=int, default=3)
    c.set_defaults(func=cmd_crop)

    df = sub.add_parser("diff", help="changed pixels between two frames, painted red over a dimmed A")
    df.add_argument("a")
    df.add_argument("b")
    df.add_argument("-o", "--out", required=True)
    df.add_argument("--threshold", type=int, default=24)
    df.set_defaults(func=cmd_diff)

    b = sub.add_parser("blobs", help="foreground components against a plate or background colour")
    b.add_argument("image")
    b.add_argument("-o", "--out", required=True)
    src = b.add_mutually_exclusive_group()
    src.add_argument("--plate", help="image of the same size to compare against")
    src.add_argument("--bg", help="background colour R,G,B (default: top-left pixel of the region)")
    b.add_argument("--tol", type=int, default=30)
    b.add_argument("--min-area", type=int, default=150)
    b.add_argument("--region", help="x,y,w,h in source pixels (default: whole image)")
    b.set_defaults(func=cmd_blobs)

    sc = sub.add_parser("scan", help="computed defect candidates: clipping, overlap, contrast, alignment, artifacts, "
                                     "blank, triage (exit 1 = candidates, 3 = positive control failed)")
    sc.add_argument("image")
    sc.add_argument("--checks", help="comma-separated subset of clipping,overlap,contrast,alignment,artifacts,blank,"
                                     "triage (default all)")
    sc.add_argument("--box", help="l,t,r,b source box [left,top,right,bottom) (default whole image)")
    sc.add_argument("--tile", type=int, default=640, help="tile core side for triage (default 640)")
    sc.add_argument("--json", action="store_true")
    sc.set_defaults(func=cmd_scan)

    gd = sub.add_parser("ground", help="colour runs down chosen columns, with each boundary's y ticked")
    gd.add_argument("image")
    gd.add_argument("-o", "--out", required=True)
    gd.add_argument("--x", required=True, help="comma-separated source columns, e.g. 437,1173,1611")
    gd.add_argument("--y0", type=int, default=0, help="first row to scan (default 0)")
    gd.add_argument("--y1", type=int, help="last row to scan, inclusive (default: bottom row)")
    gd.add_argument("--tol", type=int, default=30, help="RGB distance under which neighbouring rows merge")
    gd.set_defaults(func=cmd_ground)

    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        # Read text and paths may hold characters the console cannot show. Pipes (an agent reading the output) get
        # UTF-8 unless PYTHONIOENCODING chooses otherwise; a console keeps its own encoding.
        if hasattr(stream, "reconfigure"):
            piped = not stream.isatty() and not os.environ.get("PYTHONIOENCODING")
            stream.reconfigure(**({"encoding": "utf-8"} if piped else {}), errors="replace")
    args = build_parser().parse_args(argv)
    if args.cmd == "inspect" and (args.tile < 1 or not 1 <= args.max_tiles <= MAX_TILES):
        die(f"--tile must be positive and --max-tiles 1..{MAX_TILES}")
    SELECT.update(page=getattr(args, "page", None), high_bit=getattr(args, "high_bit", "reduce") or "reduce")
    INPUTS.clear()
    PLANNED.clear()
    STAGED.clear()
    printed = io.StringIO()  # output paths and results are printed only once everything is published
    try:
        with contextlib.redirect_stdout(printed):
            args.func(args)
        publish()
    except BaseException as exc:
        staging = bool(PLANNED)  # pack commands (prepare, view) write their own new paths, not through staging
        discard()
        if isinstance(exc, (ValueError, FileExistsError)):
            die(cli_message(str(exc)))
        if isinstance(exc, ModuleNotFoundError):
            die(f"'{args.cmd}' needs {exc.name}, which this install lacks: reinstall vision-lens with its "
                f"dependencies (pip install --force-reinstall vision-lens)")
        if isinstance(exc, OSError):
            die(f"could not write the output ({exc.strerror or exc}: {exc.filename or ''})" +
                ("; nothing was published and earlier outputs are unchanged" if staging else ""))
        raise
    sys.stdout.write(printed.getvalue())
    code = getattr(args, "exit_code", 0)
    if code:
        sys.stdout.flush()
        sys.exit(code)


if __name__ == "__main__":
    main()
