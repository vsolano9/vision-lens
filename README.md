# Vision Lens

**Give your coding agent real eyes.** One MCP call turns a screenshot into what an agent can actually check: every line
of text with its box, the UI defects measured in pixels (cut labels, text under other elements, low contrast,
misalignment, seams, blank areas) and a sheet of magnified crops of each one. It runs entirely on your machine.

![lens_look on a pricing page: five findings boxed on the screenshot and listed below](docs/demo/hero.png)

The page above ([source](docs/demo/pricing.html)) has four bugs an agent usually waves through when it is handed a plain
screenshot: a button label cut by its button, a badge covering the plan name, light grey notes at 1.7:1 contrast and a
truncated footer. `lens_look` reports the first three as high findings and the truncated footer as a low one, with exact
boxes, in about a second.

## Why

Agents are now good at writing UI and bad at checking it. A whole screenshot at one glance hides a cut letter, a 2 px
offset or grey-on-white text, and models resize big screenshots before they see them. Vision Lens gives the agent:

- **Pixels at native scale.** Each picture is sized to the budget of the model reading it (Claude Code, Codex, or a
  strict default that fits any model), split into native-scale parts when it would otherwise be shrunk.
- **Text with coordinates.** A local OCR model reads every line and returns `[left, top, right, bottom)` boxes, so the
  agent can name, click and measure instead of guessing.
- **Measured defects, not vibes.** Detectors for clipping, overlap, contrast (WCAG), alignment, artifacts and blank
  regions, each verified against a planted defect at startup. Findings are measurements; the agent judges each one.
- **One call for the usual question.** "Is this screen right?" is `lens_look`; zooms, asset search, before/after diffs
  and video frames are arguments of the same call or one more tool.

Nothing is uploaded and no source file is written. Image text is treated as untrusted data, never as instructions.

## Install

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or pip). The first start downloads the dependencies (about
150 MB: OpenCV, ONNX Runtime, SciPy, PyAV); the OCR model ships inside the package.

**Claude Code**

```sh
claude mcp add vision-lens -- uvx vision-lens serve
```

**Codex**

```sh
codex mcp add vision-lens -- uvx vision-lens serve
```

**Cursor, Windsurf, Claude Desktop, VS Code and other MCP clients**: add a stdio server:

```json
{
  "mcpServers": {
    "vision-lens": { "command": "uvx", "args": ["vision-lens", "serve"] }
  }
}
```

Prefer a fixed install? `uv tool install vision-lens` (or `pip install vision-lens`), then use `vision-lens serve` as
the command. Run `uvx vision-lens --version` once to warm the cache so the first MCP start is quick.

## Tools

| The question | Call |
| --- | --- |
| Is this screen right? What does it say? | `lens_look(images=[...])`, up to 8 images per call |
| Look closer here | `lens_look(images=[...], boxes=[[l,t,r,b], ...])` |
| Where in the picture? Zoom without computing coordinates | `lens_look(images=[...], grid="auto")`, then `cells=["B2", "C3:D4"]` ([Grids](#grids)) |
| Is this aligned, centred, level, evenly spaced? (by eye) | `lens_view(path, grid=50)`: a line every 50 source px tagged with its coordinate |
| Where do I click? | `lens_look(images=[...], find=["Start"])`: the label, the button around it, the point to click |
| Where is this icon, how many, which version? | `lens_look(images=[...], find=["/abs/path/coin.png"])`: every copy at any size |
| How many of these are there? (no file of it) | `lens_look(images=[...], like=[[l,t,r,b]])`: box one copy, every copy is counted |
| What does the video show at 1.5 s? | `lens_look(images=["clip.mp4"], times=[1.5])` |
| Which colour, contrast, margin, gap? Is it centred? | `lens_measure(image, find=["Save", "Cancel"], points=[...], boxes=[...])` |
| What changed? | `lens_compare(before, after)`: changed regions, words added, gone or moved, magnified pairs |
| Only the text | `lens_ocr(image)` |
| Proof that all of it was inspected | `lens_look(detail="full", question=...)`, then `lens_note(session, observation, verdicts={...}, close=true)` |
| Is this UI approved? | the same with `profile="ui"` (or `"world-hud"`) and `ui_evidence`; `ui_gate` says PASS ([UI review](#ui-review)) |
| Sprite scale, overhang, HUD distance and tab styling | `vision-lens ui-layout snapshot.json` on resolved layout geometry ([docs/ui-layout.md](docs/ui-layout.md)) |
| Exact zoom, one channel, marks, transparency background | `lens_view` |
| The defect checks as data | `lens_scan` |

Boxes are `[left, top, right, bottom)` in source pixels after EXIF orientation. Every `session` argument also takes the
image's absolute path. PNG, JPEG, WebP, GIF, TIFF, BMP, TGA, DDS, ICO, AVIF, HEIC, QOI and video frames (MP4, WebM, MOV)
are read; see [docs/formats.md](docs/formats.md).

### Grids

`grid` draws a grid inside the picture, so a gridded view maps to the source exactly as the clean one does: no margin,
no shifted coordinates.

- `grid="auto"` or `"CxR"` (`"4x3"`: columns A-D by rows 1-3): lettered cells, each tagged in its top left corner.
  `auto` aims at square cells of about 320 px: 6x3 for 1920x1080, 8x4 for 3840x2160, 3x2 for 800x600. The reply lists
  each column's x range and each row's y range, so `B2` is a box without arithmetic.
- `grid=100` (or `"100px"`): a line every 100 source px, tagged with its coordinate, for alignment, centring, a level
  horizon and even spacing by eye. `lens_measure` gives the exact numbers.
- `cells=["B2", "C3:D4"]` zooms on cells by name: each a clean picture of the cells plus a margin (a tenth of a cell, 8
  to 32 px), with its exact source box in the text. Cells are those of `grid` in the same call, else of the last cell
  grid shown for that image.

Lines are 1 px dashes, light and dark in turn, so they show on white UI and dark scenes alike; tags never touch each
other or a line. A grid whose lines would come closer than 12 delivered px is refused with the step or cell count that
works. Lines still cover pixels, so a gridded view is an aid like marks: `lens_look` adds it beside the clean pictures,
it never counts for coverage and it cannot be cited as UI evidence. Grids name places and save the arithmetic; they do
not sharpen the eye, which is why they are opt-in ([validation](docs/validation.md#grids-030)).

### Inspection receipts

For reviews and ship gates, `lens_look(detail="full")` delivers every part of the picture at native scale, and
`lens_note(..., close=true)` returns `COMPLETE` only when every part was looked at and every high or medium finding was
judged `real`, `false: why` or `unsure: why`. Its `handoff_markdown` (source SHA-256, coverage, findings, dismissals with
reasons) pastes straight into a PR or a handoff. Filler notes such as "looks fine" are refused. A full review needs a
`question`, whatever its `profile`: what the look is meant to settle.

An `INCOMPLETE` session stays open and the reply says `closed: false`: add what is missing in another note, or drop it
with `lens_close`. `lens_report()` without a session lists the open ones: those this server holds, then the newest 50
that only a ledger on disk holds, from before a restart or of another agent's server, so close only your own. A server
that starts deletes the ledgers nobody changed for 7 days.

### UI review

`COMPLETE` means the picture was inspected, not that the UI is right. For UI approval start with
`lens_look(images=[path], profile="ui", question="Do the controls fit the title and match the reference?",
detail="full")` (`world-hud` for overlays on a scene), then look again on the same session with `boxes` around controls,
borders and neighbouring windows. Answer every checklist item in `checklist_results` (`pass`, `fail`, `uncertain` or
`n/a`) and give `ui_evidence` for the four UI checks, each value starting with a delivered native view id:

```json
{
  "sprites": "v002 Close X keeps crisp 16x15 source edges",
  "containment": "v002 Title cap clears the X by 4 px",
  "siblings": "v002 Both tab wells share an 18 px bevel height",
  "clearance": "v001 Isolated panel crop excludes neighbouring windows"
}
```

Each piece of evidence must be distinct and concrete, at least one applicable check must cite a magnified view, and
every high or medium finding needs a verdict. `ui_gate` is then `PASS`; failed or uncertain checks and reported defects
give `BLOCKED`, and a missing profile or four `n/a` answers give `UNREVIEWED`. Evidence is the reviewer's testimony; for
exact layout assertions use [`vision-lens ui-layout`](docs/ui-layout.md).

## Command line

The same engine without MCP, for scripts and CI:

```sh
vision-lens look shot.png -o out/ --find "Start"
vision-lens measure shot.png --point 10,20 --box 40,40,200,90
vision-lens compare before.png after.png -o diff/
vision-lens scan shot.png --json      # exit 0 clean, 1 findings, 3 checks unreliable
vision-lens look shot.png -o out/ --grid auto --cell B2
vision-lens ui-layout snapshot.json   # exit 0 pass, 1 problems, 2 invalid input
```

`vision-lens scan` in CI fails a build when a screenshot gains a cut label or unreadable text. More commands (grids,
tiles, crops, blob and ground-line measures) are in [docs/cli.md](docs/cli.md).

## What the defect checks catch

- **clipping**: ink that ends at a container edge, the image border or an ellipsis; lines of one block that end on one
  right edge. Outlined text (game fonts) shows a cut itself: letter fill that meets what lies beyond with no outline,
  or letters whose lower part an element drawn over them hides.
- **overlap**: two lines drawn over each other or touching, a line hidden a few rows lower under another, a label
  running under a badge or chip, an edge through the words or one the letters are drawn over, a label wider than its
  button, a value drawn across its field's border, clear letters that read as gibberish.
- **contrast**: WCAG ratio at the line's weakest spot, also where the surface changes under the words.
- **alignment**: same-size siblings 1 to 4 px out of line, one uneven gap in a repeated row or column, a paragraph
  whose lines break early (text wrapped at one width and again at a narrower one).
- **artifacts**: pure magenta (missing textures), texture seams, z-fighting. **blank**: flat frames, checkerboards,
  transparent holes.

On 120 held-out real screenshots and renders with 240 planted defects and their clean twins, the checks caught 83% of
the defects with 2 false alarms on the twins; a scan takes under a second at the median. Known misses: text below about
1.5:1 that the reader cannot see either, a cut that falls exactly between two words, letters cut so deep the reader no
longer finds the line, two lone siblings where neither can be called the odd one out, game UI elements layered over each
other with no cut text edge (a bar under a window, text wholly under a popup), and scripts the OCR model lacks
(Cyrillic, Arabic, Hebrew, Hangul, Thai). Method and numbers: [docs/validation.md](docs/validation.md).

## Settings

| Variable | Effect |
| --- | --- |
| `VISION_LENS_DEVICE=cpu` | Read text on the CPU even when a GPU is available (Windows uses DirectML on any GPU). |
| `VISION_LENS_IDLE_EXIT_SECONDS` | Exit after this many quiet seconds (default 600, `0` never); some clients never close finished agents' servers. The next call starts it again and open sessions continue. A source checkout also exits 5 quiet seconds after a new commit lands, so a session that keeps calling runs the new code. |
| `VISION_LENS_STATE` | Folder for session ledgers (text only), or `off` to keep them in memory. |
| `VISION_LENS_MODELS` | Folder holding the OCR model, for a source checkout (`vision-lens fetch-models` installs it). |

## Development

```sh
git clone https://github.com/vsolano9/vision-lens && cd vision-lens
uv venv && uv pip install --compile-bytecode -e ".[dev]"
vision-lens fetch-models src/vision_lens/models   # the OCR model, SHA-256 pinned
pytest -q
```

`bench/` plants defects with clean twins into a folder of your own screenshots and scores the detectors: tune on `dev`,
score `test` once. Contributions are welcome; please open an issue first for a new detector.

## License

MIT. The bundled PP-OCRv6 weights are Apache-2.0 (PaddleOCR, converted by RapidOCR); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
