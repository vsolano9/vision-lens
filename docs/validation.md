# How Vision Lens was measured

Everything below was measured on Windows 11 with Python 3.13 in December 2026. The real screenshots and renders behind
it are private captures and are not in this repository; `bench/` holds the scripts that plant defects with clean twins
and score the engine, so you can rerun them on your own folder of screenshots. "Before" is the previous internal version
(eleven separate tools per inspection instead of one `lens_look`).

## Defect checks, held-out split

`bench/detectors.py` on 120 real captures and renders plus 240 planted defects, each with a clean twin. Fonts, words,
images and seeds differ from the dev split that thresholds were tuned on. The engine was scored on this split six
times, each after changes tuned on dev only (local contrast windows, 1 px rim allowance, the second-baseline rule;
then the covered-text rule and unsoftened cuts at container edges; the same covered-text rule for text read as two
lines; last, 0.2.0's game UI checks). One alarm of 0.2.0's work in progress, two lines called touching across a light
panel, was diagnosed on a clean twin of this split, so its twin-alarm rate is no longer blind for that kind.

| | Before | 0.1.1 | 0.2.0 |
| --- | ---: | ---: | ---: |
| Recall on planted defects | 0.492 | 0.833 | 0.833 |
| Alarms on clean twins | 0.013 | 0.008 | 0.008 |
| High/medium candidates on untouched images | 556 | 313 | 308 |
| Untouched images with any candidate | 86 | 48 | 47 |
| Scan seconds, median / p90 | 1.72 / 3.47 | 0.67 / 2.00 | 0.68 / 1.84 |

0.1.1 and 0.2.0 were timed alternately on the same untouched images, reader included; both give the same result on every
planted defect and twin. Against Before, one loss: contrast on a panel went from 24 to 22 of 24. Both misses are text
the reader does not find, below about 1.5:1. Candidates on untouched images are not all false: many are real
low-contrast text, and cuts at a container edge are no longer softened when the reader still reads the words, because
that confidence moved with the cut's depth and the inference device. On the dev split, text inference on the CPU (Linux,
macOS, `VISION_LENS_DEVICE=cpu`) scored within 0.01 of DirectML on recall and within 4% on candidates.

## Game UI text, 0.2.0

Agents reviewing an online game's UI windows with the lens (outlined pixel fonts on textured panels; private captures)
missed obvious text defects. Among them were descenders cut by a frame, a label wider than its button, a value drawn
across its field's border, a title half hidden under a window, and help text wrapped twice. What changed:

- **The surface.** A line's background came from the two commonest tones of its middle band. In outlined fonts those
  are the letters' own fill and outline. Each line now gets an outlined-letter model (fill, outline and the surface
  around them), which contrast, edges and the checks below use.
- **clipping.**
  - Outlined letters show a clip themselves: their fill meets what lies beyond with no outline (`bare_fill`). Each
    cut side is named, down to one cut descender.
  - An element drawn over a title runs straight through the letters and the gaps between them (`hidden_feet`).
  - A line with no margin at a container edge is `flush`. Several lines of one block that end on one right edge are
    `block_cut`. A block on its container's left edge is `block_flush`, never called cut.
  - A label placed like its neighbours along a row (a hotbar's keys) is the row's layout.
- **overlap.**
  - A line hidden 2 to 4 px lower under another (outlined text); text drawn over an element edge or a frame row; a
    label wider than its button (`too_wide`); a value drawn across its field's border (`over_border`).
  - Figures with icons between them are no garbled words.
  - Leading is measured without runs of ink longer than 1.5 line heights. A panel in the letters' tone under part of
    a heading no longer makes the heading touch the panel's text.
- **alignment.** A paragraph wrapped at one width and again at a narrower one breaks its lines early (`early_break`).
  An alignment-only scan now reads the text.
- **Speed.** The outlined-letter model's passes were folded with no finding changed on the private captures. A scan
  takes as long as 0.1.1's (table above).
- **Server.** A source checkout exits once no call has run for 5 s after a new commit lands. The client starts the
  next server on the new code, and open sessions continue.

Evidence:

- 103 crops of the private captures, with the reader's lines, are regression tests in the internal copy: 95 verdict
  cases, 43 caught and 52 quiet.
- `tests/test_scan.py` here carries synthetic twins: aliased Pillow text in a 1 px outline, each defect with its clean
  twin. They pass with the text model on DirectML and on the CPU.
- A last review of 16 captures with COMPLETE receipts judged 86 high and medium findings: 84 real, 2 false.
  - Two headers side by side at two heights were called lines drawn over each other. Fixed.
  - Plain digits sitting on their field's bottom border were called cut. Listed under Known misses.

## Grids, 0.3.0

`grid.py` draws an opt-in grid in place on a copy of the picture (no margin, so `content_box` stays at the origin and
the printed mapping is unchanged). `cells=` zooms on cells by name.

**Invariants, `tests/test_grid.py`.**
- A grid moves no pixel: the only differences from the clean view are on line columns and rows and under tag chips.
- Lines keep a contrast of at least 85 on at least 45% of their pixels on black, white, grey, yellow and blue.
- Tags never touch each other or a line.
- Gridded views are never `detail_eligible`, never count for coverage and are refused as `ui_evidence`. The UI gate
  still passes on the clean views plus a cell zoom.
- A cell zoom equals the source crop byte for byte.
- A grid too dense for the delivered scale is refused before any view is booked, with a step or cell count that draws.
- `lens_look` gives the grid only a place the clean views leave free, and only after one of them was delivered. A grid
  the picture is too small for leaves that picture's look intact.
- A grid that was not drawn is not kept unless its cells were named.
- MCP refuses `true`, `false` and `100.0` as grids.
- The cell grid survives a restart, and EXIF orientation 6 resolves cells on the displayed picture.
- On 4K the grid view matches the clean overview's scale; the MCP schema and the CLI flags pass the same values.

Receipts closed COMPLETE showed every case legible with nothing shifted: a bright game HUD at 5x3, a white 3D render at
6x3, a 100 px step grid on a game UI, a near-black frame at 6x3 (a line on the frame's own cyan divider stays visible as
dashes), a clean B2 zoom of that frame and a gridded zoom of a mid-tone render.

**Grounding A/B, `bench/grounding.py`.** Fresh agents had to box 8 small emoji glyphs (16-28 px) pasted into each of
4 real screenshots, test split, 32 glyphs per arm. They worked only through `vision-lens look` and opened no pictures
any other way. Two arms had box zooms only (a, a2) and two also had `--grid` and `--cell` (b, b2).

| Round | Pictures, consumer | a | a2 | b (grid) | b2 (grid) |
| --- | --- | --- | --- | --- | --- |
| 1 | 1280x720 to 1920x1080, claude-5 | 32/32, 0.0 px, 9 calls | 32/32, 0.0 px, 8 | 32/32, 0.1 px, 8 | 32/32, 0.1 px, 8 |
| 2 | 2560x1440 to 3840x2160, strict | 32/32, 0.0 px, 9 | 32/32, 0.0 px, 8 | 32/32, 0.1 px, 9 | 32/32, 0.0 px, 10 |

Each cell gives glyphs placed, then mean centre error, then look calls. The grid gave no measured accuracy uplift: both
rounds hit the ceiling. Grid agents drew one grid per run and never used `--cell`. On 4K every agent found the glyphs in
the native parts of `--detail full` and set edges from batched box zooms, whose printed mapping already makes source
coordinates exact. Grids therefore stay opt-in and the default call is unchanged: they are for naming regions in
conversation and receipts ("C3"), for zooming on a named cell without arithmetic, and for checking alignment against a
step grid.

## UI review gate, 0.3.0

A full look on a game window once closed COMPLETE with an empty question, an optional checklist and no finding on the
crops, although the window's lock icon was drawn at 24x24 for 16x15 art, its tab housing's fixed centre was stretched
and the window sat 2 px under a clock. Coverage was right; approval was never asked. Since 0.3.0 the `ui` and `world-hud` profiles add four
checks (sprites, containment, siblings, clearance), a full review needs a question (since 0.3.1 also with the
`3d-asset` and `motion-frame` profiles, which could close COMPLETE without one), each UI check needs `ui_evidence`
citing a delivered native view, at least one applicable check must cite a magnified view, and `ui_gate` reports
PASS, BLOCKED or UNREVIEWED apart from coverage. `tests/test_look.py` replays that flow over stdio on synthetic windows
and a synthetic HUD: no question leaves the gate UNREVIEWED; shallow notes, repeated or boilerplate evidence and
gridded views are refused; the clean windows PASS and the crowded tracker is BLOCKED. Evidence survives a restart.

`vision-lens ui-layout` checks what a screenshot cannot show: source sprite sizes, slice centres, parents and HUD
distances from resolved layout geometry. `tests/test_ui_layout.py` covers the same crowded tracker (five unsliced axes
off native size, three resized fixed centres, one overhang, one 2 px HUD gap, one tab style mismatch), a 5x divider
stretch at an integer ratio, a clean window and invalid input.

## Sessions on disk, 0.3.1

All servers of one user share a ledger folder, and since 0.3.1 `lens_report()` reads the ledgers of other servers too.
Windows refuses to replace a file while it is open, and to read one while it is being replaced. So a refused file action
on a ledger is tried again up to seven times, with 0.8 s of waiting in all. Fourteen runs of 30 s each way on a fully
loaded machine: one process saves a ledger in a loop, as every view and note does, and two others list in a loop.

| | One try | 0.3.1 |
| --- | ---: | ---: |
| Saves refused, each a failed tool call | 27.3% of 196,665 | 1 of 138,076 |
| Listings without the healthy session | 17.2% of 449,233 | 5 of 172,383 |

Those five came at the instant of a replacement, when Windows can show neither the old file nor the new one. All ledgers
of one listing share the 0.8 s: with 1, 20 and 200 ledgers locked by another program, a listing on the same machine
took 1.2, 1.0 and 1.0 s (medians).

`tests/test_look.py` keeps a ledger open during a note and a close and refuses its first reads. It also checks that an
evicted session leaves its ledger behind when another server opened or changed it or something was noted in it, that a
listing or a report loads nothing, that a damaged ledger or a folder that cannot be listed spoils no listing and is
named in it, and that a restarted server can note in and close what the last one left open.

## A full inspection through stdio

The same 20 real images, machine about half loaded by other work, two runs each (second run shown).
Before: open, scan, overview, every tile, every candidate, report, close. Now: one `lens_look`.

| Per image | Before | Now |
| --- | ---: | ---: |
| Calls, median | 11 | 1 |
| Tool time, median / p90 | 1.45 / 3.34 s | 0.65 / 1.87 s |
| Reply text, median | 14,940 characters | 441 characters |
| Pictures, median | 7 | 1 |

First answer after a cold start: 2.9 and 3.9 s before, 4.6 and 2.1 s now (it varies with machine load).

## Agents doing the work

The same prompts, pictures and model for both servers, headless sessions.

Finding defects : 10 planted defects and 3 clean twins from the held-out material.

| | Before | Now |
| --- | ---: | ---: |
| Plants found | 10 of 10 | 9 of 10 |
| Twins accused at the plant's place | 1 of 3 | 1 of 3 |
| Tool calls, median | 5 | 2 |
| Input tokens, median | 202,000 | 113,000 |
| Time, median | 20 s | 18 s |

The miss is a seam inside a contact sheet of many small pictures. The accused twin holds a real chip over its text. The
sample is too small to call either server better at finding defects; the saving in calls and tokens is clear.

Everyday questions : click target, spacing and contrast, what changed, a moment in a video, 3 runs
each, with Bash and Read allowed as well.

| | Before | Now |
| --- | ---: | ---: |
| Right answers | 12 of 12 | 12 of 12 |
| Tool calls in total | 31 | 16 |
| Output tokens in total | 10,900 | 6,000 |
| Time in total | 214 s | 178 s |

The video question went from 4-6 calls to 1. Where one plain Read or one script already answered (click, changes), the
new tool is no faster. The first build answered 6 of 8: `find` gave the label's centre instead of the button's, fixed.
Dollar costs are left out because prompt-cache misses on the first runs dominate them.

## Finding an asset

`bench/assets.py`: colour glyphs of the system emoji font at 14 to 60 px in real captures, every fourth copy dimmed to
50, 65 or 80%, six copies of a second glyph in each picture, 60 pictures per split. Every second code point belongs to
`dev`, the others to `test`, and the captures and seeds differ too. The matcher was finished before this benchmark existed
and was tuned on neither split.

| | Copies found | Wrong places | Time per asset, median / longest |
| --- | ---: | ---: | ---: |
| `dev`, 60 pictures | 508 of 538 | 21 | 2.9 / 11.1 s |
| `test`, 60 pictures | 470 of 498 | 4 | 2.7 / 8.8 s |
| 24 item icons of a real game in three inventory screenshots, looked at while building | 93 of 93 | 0 | |
| 60 real game icons never used before, searched in three real screenshots that do not show them | none to find | 0 (3 unsure) | |

By brightness, on `test`: 390 of 395 copies at full brightness, 37 of 40 at 80%, 23 of 29 at 65%, 20 of 34 at half. Up to
1 GB while it runs, with the machine nearly fully loaded. The true one of five versions of an icon was about 2 levels of
255 off in colour, the nearest rival 8 to 12.

The rules were first set on 24 named glyphs over dev captures and scored on held-out seeds of the same glyphs (268 of 269);
that set was too easy, so `bench/assets.py` replaced it. Tried and not kept: a score that lays the asset over its own
background at one brightness, in closed form. On `dev` it found 514 of 538 with 3 wrong in 1.8 s; on `test` only 457 of
498. Retrying darker places from a lower score found 1 more copy in 264.

Agents (one fixed model, Bash and Read allowed, the paths of the picture and the asset given). "Before" is commit b584f25, run
from its own environment.

| Count every copy, four 4K pictures, 106 copies, built while developing | No tool | Before | Now |
| --- | ---: | ---: | ---: |
| Copies found | 96 | 81 | 105 |
| Tool calls in total | 18 | 47 | 8 |
| Input tokens in total | 768,000 | 2,015,000 | 474,000 |
| Time in total | 236 s | 1,313 s | 91 s |

One run on the old server ended without an answer after 590 s. The first build of the matcher made agents worse at 1080p
(37 of 43): it said how far the colours of a dimmed copy were off but not why, so they threw true copies out. It now says
"shown darker (0.80x), otherwise the same".

A fresh set made after the matcher was finished: four 4K pictures of `test` captures, copies of 14 to 30 px, glyphs no
rule was set on (a coin among medals, a parcel among gifts, a wrench among gears, bees among butterflies), 122 copies,
every fifth dimmed to 70%.

| Count every copy, held out | No tool | Before | Now |
| --- | ---: | ---: | ---: |
| Copies found | 113 | 119 | 113 |
| Tool calls in total | 33 | 25 | 9 |
| Tokens in total | 1,186,000 | 1,079,000 | 533,000 |
| Time in total | 693 s | 633 s | 122 s |

Five times faster and half the tokens, but not more accurate here: on the wrench the matcher found 26 of 33 thin copies and
the agent took its count, where agents scripting their own search found 30 and 31.

## Naming small things

Twelve unrelated glyphs of 14 to 26 px hidden in each 4K picture; the agent has to notice, name and place them.

| | No tool | Before | Now |
| --- | ---: | ---: | ---: |
| Four pictures, 48 glyphs, built while developing: named and placed | 32 | 36 | 38 |
| Tool calls in total | 15 | 38 | 12 |
| Six pictures of `test` captures, 72 glyphs, held out: named and placed | 63 | 67 | 69 |
| Tool calls in total | 19 | 190 | 19 |
| Tokens in total | 1,026,000 | 5,124,000 | 1,280,000 |
| Time in total | 149 s | 340 s | 211 s |

The naming is a little better and ten times fewer calls than before. A magnified look of every small thing found was tried
on the held-out set and did worse (56 of 72). Agents read positions straight off the pixels, so the 41 px ruler margin
shifted their boxes: looks come without rulers now. Smooth instead of blocky magnification made no difference.

## Counting by example, 2026-12-12

`lens_look(like=[box])` takes a box around one copy instead of an asset file, cuts the thing from its backdrop (GrabCut)
and searches it like an asset.

`bench/assets.py --example`: the asset benchmark above, but the matcher gets a rough box around one copy, the way an agent
draws it: a full-brightness copy of at least 24 px, each side loosened by up to a quarter of its size. "Loosely placed"
counts a copy whose centre is within a quarter of its width plus height (at least 6 px).

| | Copies found | Wrong places | Loosely placed: found, wrong | Time per example, median / longest |
| --- | ---: | ---: | ---: | ---: |
| `dev`, 60 pictures | 491 of 538 | 27 | 509, 9 | 3.7 / 16.6 s |
| `test`, 60 pictures | 469 of 498 | 10 | 479, 0 | 4.5 / 18.5 s |
| `test` with the asset file instead | 470 of 498 | 4 | 470, 4 | 2.7 / 9.0 s |

Every wrong place on `test` is a true copy with its box too tight or too loose. A cut is less exact than a file: parts in
the backdrop's colours are not compared, so a box can come out short.

`test` was scored three times. The first time it found 470 copies but put 71 in wrong places, 63 of them on one picture:
specks below the smallest size searched counted as copies and voted the example's own parts out. Three guards were then
set on `dev`: no copy below the smallest size searched; only copies drawn alike or darker vote on what repeats; and a
copy whose colours are more than 18 levels off counts as unsure (on `dev`, 99% of true copies were within 16). The second
score was 468 found, 10 wrong. The third came after the agent run below exposed a fault: 469 found, 10 wrong.

Agents (one fixed model, Bash and Read allowed, given the picture's path and the box). The first set is six pictures of `test`
captures, made after the matcher was finished: four at 4K and two at 1080p, 121 copies of 16 to 40 px, every fifth
dimmed to 70%, and a second glyph placed as a decoy. Its first run found 110 of 121. On one picture the boxed white bunny
sat on a pale panel, and its own face was taken for backdrop showing through and left out of the comparison (12 of 22
found). The rule now needs at least half of the thing to differ from the backdrop, and the boxed copy always counts. That
set is no longer held out, so a second set was made after the fix with another seed.

| | First set, 121 copies, No tool | Now | Second set, 131 copies, held out, No tool | Now |
| --- | ---: | ---: | ---: | ---: |
| Copies found | 119 | 115 | 129 | 129 |
| Extra boxes | 2 | 0 | 0 | 0 |
| Tool calls in total, one tool search per run included | 47 | 12 | 14 | 12 |
| Tokens in total | 2,003,000 | 744,000 | 767,000 | 744,000 |
| Time in total / longest picture | 1,031 / 651 s | 140 / 33 s | 141 / 66 s | 138 / 27 s |

On a clear picture the model's own eyes are enough: on the second set, four of the six no-tool runs answered after a
single Read. The tool pays off where agents start scripting, which took 4.5 and 11 minutes on two pictures of the first set;
the tool took 33 s at most and drew no extra boxes. Accuracy is not better: the bunny picture is still at 17 of 22.

Known misses, by example: parts of the thing in its backdrop's colours, which shorten its box (a bulb's grey base); thin
or blended edges (a knot); everything the asset file misses as well (a plunger on `dev`). When most copies come back
unsure, boxing a copy that stands out from its backdrop helps.

## Memory per server process

Committed before: up to 3.5 GB. Now 66 MB at start, about 370 MB at rest, about 2.8 GB only while reading text on the
GPU; the models are released after 60 s without a call. On the CPU path about 244 MB.

## Known misses

Assets: a turned, mirrored, half covered or recoloured copy, a copy that hardly differs from what is behind it, one shown
at half brightness or darker (20 of 34 found), a thin one on a busy background, one below 12 px. Defects: text below about 1.5:1 contrast that the reader cannot see either, a line cut to less than half its height, a cut
exactly between two words, a flat hole inside flat UI. Cyrillic, Arabic, Hebrew, Hangul and Thai text is not read.

Game UI:
- Elements layered over each other without a cut text edge (a bar half under a window, a timer on a frame).
- Text wholly under a popup.
- A box's last line cut to its letter tops, which is never read.
- A label drawn over its own radio circle.
- A translucent tooltip showing what lies behind it.
- Plain digits on their field's bottom border, which read as cut there.
- With text inference on the CPU, the outlined-letter model can refuse a 60-64 px heading on a busy scene when the
  reader's box hugs its letters.

