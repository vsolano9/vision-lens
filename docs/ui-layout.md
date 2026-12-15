# UI layout checks

`vision-lens ui-layout` checks one resolved, visible UI state for what a screenshot cannot show: source sprite sizes,
slice centres, parent containment, HUD distances and tab styling. Run it in a build or integration test after layout.
It reads a JSON snapshot and prints one JSON result; no display, OCR or engine is needed.

```sh
vision-lens ui-layout tests/fixtures/ui-layout-pass.json      # exit 0
vision-lens ui-layout tests/fixtures/ui-layout-fail.json      # exit 1, eleven problems
vision-lens ui-layout snapshot.json --report report.json      # also write the result to a new file
```

The [clean window](../tests/fixtures/ui-layout-pass.json) exits 0. The [crowded tracker](../tests/fixtures/ui-layout-fail.json)
exits 1 with eleven problems. The [divider case](../tests/fixtures/ui-layout-divider.json) exits 1 with a single 5x
centre stretch. Invalid input exits 2. The result is `{"status", "did", "metrics", "problems": [{"what", "where", "got",
"want", "fix"}], "report"}`. From Python, `vision_lens.ui_layout.lint(snapshot)` returns the same dict without `report`
and raises `ValueError` on invalid input. Keep the report with the screenshot of the same state.

## Snapshot contract

```json
{
  "nodes": {
    "clock": {"rect": [0,0,90,22], "hud": "right"},
    "window": {"rect": [0,28,180,60], "hud": "right"},
    "title": {"rect": [0,28,174,22], "parent": "window"},
    "lock": {"rect": [154,31,16,15], "parent": "title", "uv": [16,15]},
    "a": {"rect": [4,54,80,18], "uv": [64,18], "slice": [6,0], "center": {"x": "uniform"}, "tabs": "pages", "look": {"wrap": false}},
    "b": {"rect": [90,54,80,18], "uv": [64,18], "slice": [6,0], "center": {"x": "uniform"}, "tabs": "pages", "look": {"wrap": false}}
  }
}
```

Export one visible state at a time, in one top-left logical pixel space after layout and before global DPI scaling, with
atlas density normalized too. Include each named node once. Have the exporter reject missing expected nodes, and assert
the check counts in `metrics` for each state: a passing snapshot covers only the relationships it declares.

| Field | Contract |
|---|---|
| `rect` | Required [x,y,width,height] of the rendered artwork. Use the actual occupied bounds of HUD windows and safe interiors of bars. Keep hit slop separate. |
| `uv` | Native [width,height]: declares a sprite whose scale is checked. Leave it out for intentional fills, cropped gauges, vector content and repeating backgrounds. Emit separate states for hover, pressed and disabled artwork. |
| `slice` | Optional [left/right,top/bottom] symmetric fixed borders. An axis with border 0 must stay native. A sliced axis must fit both caps and a positive centre. |
| `center` | Per sliced axis, e.g. `{"x":"tile"}`. The default `fixed` keeps the inner span at 1:1, including decorative dividers and multi-part housing art. `tile` is for real unscaled repetition and must fit a whole number of tiles. `uniform` is for a verified flat run along that axis. Both are renderer declarations: the checker cannot see texture content. |
| `tolerance` | Absolute size error allowed per unsliced axis in logical px, default 0 (e.g. 1 for 16x15 art laid out at 16x16). Boundary comparisons allow 0.000001 px of floating point error. |
| `parent` | Names the containing safe rectangle; exclude decorative caps from it. A child may give `allow_overhang` with a nonempty design reason. |
| `hud` | Names a group of independent windows. The shortest edge or corner distance between each pair must be at least 6 px; overlap and touching are distance 0. Exclude intentional layered surfaces. |
| `tabs`, `look` | Each tab names its sibling group and a nonempty map of resolved text flags. Compare the same keys, including defaults for font, wrap, outline and alignment; leave out captions and selection state. |

## Engine adapters

Each inner span is the full size minus twice its fixed border. Splitting a 128 px housing at 63 px leaves 2 px of
painted divider; a 136 px destination makes that 10 px, a 5x stretch that fails even though the caps are intact and 5
is an integer. Keep each decorative piece at native size, place the pieces independently and fill the space between
with verified repeats.

Collect geometry from the same layout pass as the capture. In a custom renderer, record destination rectangles, source
regions and slice borders at draw submission. For web controls use rendered bounding rectangles and computed text
styles plus the sprite manifest. In Godot use transformed control corners and atlas regions. In Unity transform the
four UI corners to screen space and normalize the canvas scale and vertical origin. For rotated or masked art supply the
intended visible bounds, or keep that check in the engine.

The [UI review](../README.md#ui-review) covers what only pixels show, such as seams from filtering and misleading
artwork; this checker covers the atlas and the intended parent relationships, which pixels cannot.
