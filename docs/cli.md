# Measuring and layout commands

`look`, `measure`, `compare`, `scan`, `prepare` and `view` are in the [README](../README.md). These older commands write
annotated pictures for jobs the workbench does not do: floating objects (`blobs`, `ground`), grids, tile folders.

    vision-lens <subcommand> ...

Conventions: coordinates are EXIF-oriented source-image pixels (the same image the workbench shows), origin top-left. Legacy ranges are inclusive (`x0-x1` covers pixels x0 through x1), unlike the workbench half-open boxes. Inputs go through the workbench decoder: raster formats only, 16-bit sources reduced to their 8 most significant bits with a note on stderr, errors as one-line messages. Every detail output (tiles, inspect tiles, crops) fits the model image budget: zoom is lowered, `inspect` adds tiles, or the request is refused with guidance; map outputs (`inspect` overview, grid, diff, blobs, ground) are drawn at a scale that fits the budget, with the exact mapping as integer ratios of the delivered picture size (on stderr; for the `inspect` overview in its `overview` line) (diff changes are max-pooled, so a 1 px change stays visible); blob marks and ids never cover any object's pixels, and blob ids and ground labels always stay inside the output, which is extended on the right or bottom (dark grey, noted on stderr, mapping unchanged) when they need room. Image outputs are PNG: an `-o` path must end in `.png` (other formats would change the pixels or the size: JPEG is lossy, ICO resizes), refused before any work. Outputs never replace an input: an output path that is an input image under any spelling, hard link or symbolic link, two outputs that are one path, or an output that is an existing directory is refused before anything is written; outputs are staged in temporary files created exclusively (never an existing file) and published together when the command succeeds: each is renamed into place (links are never written through), existing outputs are moved aside first and restored if any rename fails, so a failed command leaves every earlier output as it was (one that cannot be restored is named with its backup). Read-only outputs are refused, and paths and results are printed only after publication. `inspect` without `-o` writes beside the resolved source, whatever spelling was given. Transparency is kept: pictures show transparent pixels over the workbench checkerboard (noted on stderr), `inspect` flags only visible magenta, `diff` counts the largest RGBA channel difference like `lens_compare` (an opacity change counts), and `blobs`/`ground` compare visible colour (premultiplied RGBA, so colour hidden under alpha 0 never counts). Every subcommand prints the path(s) it wrote.

## Subcommands

### inspect: the close look, in one command

Writes, beside the image (`<stem>-inspect/`, or `-o DIR`):

- `overview.png`: the image with its tile cells drawn and labelled (`r0_c1`), to map findings;
- `tile_r<r>_c<c>.png`: overlapping tiles sized so each covers at most about 640 source px (`--tile`), aiming at 12 (`--max-tiles`, a target: more tiles are used, and reported, when a tile would otherwise exceed the model image budget), shown at 2x or 3x only when the tile still fits that budget, each with its source box in a header;
- `index.txt`, as for `tiles`.

It prints every path with its source box, flags pure-magenta clusters (missing textures or shaders), and ends with the close-look checklist: inventory every element the concept or brief says should show, then per tile check text, content and numbers, alignment, cut-off or covered elements, floating or clipping objects, seams and textures, and every border and corner; sweep for each defect kind you find.

    vision-lens inspect frame.png
    source 1600x900: 2x3 tiles at 2x zoom


### grid: name exact coordinates

For agents, prefer the in-place grid: `vision-lens look frame.png --grid auto --cell B2` (lettered cells and clean zooms
on them by name) or `vision-lens view frame.png --no-ruler --grid 100 -o g.png` (a line every 100 px, tagged in the
picture). Neither adds a margin, so picture pixels map to the source as printed ([README: Grids](../README.md#grids)).
The command below is kept for scripts that read its margins.

Thin translucent magenta lines every `--step` px (none at 0, so edge pixels keep their colour), with dark-on-white pixel labels and ticks in a top (x) and left (y) margin.

    vision-lens grid frame.png -o out/grid.png --step 100

Use it first on a frame to pick the regions to tile or crop, and to read off the ground line and object positions.

Every label is kept fully inside the image: a label near the right or bottom edge shifts inward, so the `1900` label on a 1920-wide frame is whole. A step that would give more than 1568 lines on an axis (more than one per delivered pixel) is refused before any planning, with the smallest step that works.

### tiles: read every region at zoom

Splits the image into `rows` x `cols` overlapping tiles, upscales each with nearest-neighbour, and adds a header strip with the tile's name and source box. Writes `tile_r<r>_c<c>.png` and `index.txt` (one line per tile, `tile_r0_c1.png  source x0,y0-x1,y1`, inclusive, the form `inspect` prints).

    vision-lens tiles frame.png -o out/tiles --rows 2 --cols 3 --zoom 2 --overlap 0.12

Look at every tile. Overlap means nothing near a tile seam is missed.

### crop: one area at high zoom with a ruler

Nearest-neighbour crop at `--zoom`, with a ruler on the top and left edges whose ticks and labels are source-pixel coordinates. A footer names the source box.

    vision-lens crop frame.png 1150 380 770 520 -o out/crop.png --zoom 3

Use it to check a single contact (a trunk's bottom, a foot on the grass) and read its exact y.

### diff: what changed between two frames

Dims A to 35% and paints pixels whose largest channel difference from B exceeds `--threshold` in red. Prints the changed fraction and the bounding box of the changed pixels. Useful for finding one-frame pops between consecutive frames.

    vision-lens diff f_048.png f_049.png -o out/diff.png --threshold 24

Output:

    changed_fraction=0.261610 (542475 of 2073600 px, threshold 24)
    changed_bbox=0,348-1919,1063 (inclusive)

A large bbox on a frame that should be still means a background is moving; check the red regions in the image.

### blobs: find each object and its lowest pixel

The foreground mask is the pixels that differ from a reference by more than `--tol`. The reference is one of:

- `--plate PLATE`: a clean image of the same size (best for scenes with mixed backgrounds);
- `--bg R,G,B`: a flat background colour;
- neither: the region's top-left pixel colour.

The mask gets a 1-px binary closing, then connected components (8-connectivity) under `--min-area` pixels are dropped. Each kept object gets a magenta box drawn 1 px outside it, a yellow caret just below it pointing up at its bottom-centre column (smaller, or left out and named on stderr, where it would touch another object's outline or caret: every caret keeps 1 px clear of them), and its number in a magenta label above it (below or beside it when there is no room), and no mark is drawn over any pixel that shows foreground of any object (outlines and carets are interrupted there; each label keeps 1 px clear of foreground, of every outline and caret, and of other labels, and one with no free place beside its object is left out and its id named on stderr), so every detected object stays fully visible; the picture is extended on the right or bottom (dark grey, noted on stderr) when an edge object's marks need room. One line is printed per object.

    vision-lens blobs frame.png -o out/blobs.png --plate clean_plate.png --region 1150,380,770,520
    vision-lens blobs frame.png -o out/blobs.png --bg 120,170,90 --tol 60 --region 1150,380,770,520

Output line format:

    id=3 bbox=(1540,672)-(1627,715) area=932 bottom_y=715 bottom_xy=(1617,715)

`bottom_y` is the lowest pixel row of the object; `bottom_xy` is the bottom-centre pixel. Coordinates are source-image coordinates even when `--region` is used (the output image is the region, drawn at the largest scale that fits the model image budget; when that is below 1 the exact mapping is printed on stderr as integer ratios).

Limits: with `--bg` on a scene with sky, mountains and grass, the whole non-matching background becomes one large object (id=1 above). Use `--plate` with a clean plate, or a region that is mostly one background.

### ground: colour runs down a column

For each column in `--x` (comma-separated), scans rows `--y0` to `--y1` (inclusive; defaults 0 and the bottom row) and splits the column into colour runs. A row joins the run above while its RGB differs from that row by less than `--tol` (Euclidean). Runs shorter than 4 px merge into the neighbour with the closer mean colour.

    vision-lens ground frame.png -o out/ground.png --x 300,770,1200 --y0 20 --y1 799 --tol 60

Output: one line per column, with inclusive row ranges and each run's mean RGB, top to bottom. The output image is the frame with each column drawn as a coloured line, each run boundary ticked and labelled with its y beside the tick (labels are drawn last and never cover a column marker, a tick or another label: one that cannot be placed is left out of the picture and counted on stderr; the printed list always has every boundary). More than 64 columns, or more than 250,000 colour runs over all scanned columns, is refused before any merging: raise `--tol`, narrow `--y0`/`--y1` or scan fewer columns.

    x=770: 20-43 rgb(24, 52, 26) | 44-55 rgb(56, 103, 63) | 56-235 rgb(33, 58, 32) | 236-283 rgb(42, 100, 76) | 284-307 rgb(62, 114, 146) | 308-523 rgb(80, 135, 65) | ...

Read a contact with it: a trunk run that ends at y=725, then a sky-coloured run from 725 to 830, then ground from 831 gives a 105 px gap. Textured foliage and pixel outlines split into many short runs at low `--tol`; raise `--tol` (60 above) to see the large runs, and use `crop` to confirm any contact.

## Floating-object check (recipe)

Objects that should rest on the ground must have their lowest pixel on or just above the ground line.

1. Find the ground line: `grid` the frame, then `crop` a ground strip and note the y where the grass or path meets the object's contact.
2. Pick one of two routes:
   - Visual: `tiles` the frame at zoom 2, then `crop` every contact (every trunk foot, every bush, every prop) at zoom 3 or more and read its bottom y off the ruler.
   - Measured: `blobs` on the region with `--plate` (a clean plate without the objects) or with `--bg`. Compare each object's `bottom_y` against the ground line. A tree trunk ending well above the ground (for example 100 px above) is floating.
3. Confirm any suspect in a `crop` with the ruler before reporting it. A blob with a canopy and no trunk can look grounded in the measurement; the crop shows the truth.
4. Report the object's source box and bottom y, and the ground y it should match.

Apply the same close look to everything, not only to floating checks: layering, clipping at tile edges, text overlap, one-frame pops (`diff`), and seams.
