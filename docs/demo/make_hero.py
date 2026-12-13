"""Draw docs/demo/hero.png from a real `lens_look` reply on docs/demo/pricing.png: the screenshot with each high or
medium finding boxed and numbered, beside the findings exactly as the tool printed them.

    python docs/demo/make_hero.py
"""
from pathlib import Path
import re
import textwrap

from PIL import Image, ImageDraw, ImageFont

from vision_lens import look
from vision_lens.workbench import Workbench

HERE = Path(__file__).resolve().parent
SHOT, OUT = HERE / "pricing.png", HERE / "hero.png"
RED, INK, DIM, PANEL = (232, 60, 60), (226, 230, 238), (140, 148, 166), (22, 25, 33)


def mono(size):
    for name in ("consola.ttf", "Menlo.ttc", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def findings():
    text = "\n".join(b["text"] for b in look.look(Workbench(), [str(SHOT)]) if b.get("type") == "text")
    rows = re.findall(r"^(c\d+) (high|medium) (\w+) \[(\d+), (\d+), (\d+), (\d+)\] (.*)$", text, re.M)
    return text, [(cid, sev, check, tuple(map(int, box)), rest) for cid, sev, check, *box, rest in rows]


def main():
    text, rows = findings()
    shot = Image.open(SHOT).convert("RGB")
    d = ImageDraw.Draw(shot)
    tag = mono(22)
    for n, (_, _, _, (l, t, r, b), _) in enumerate(rows, 1):
        d.rectangle([l - 4, t - 4, r + 4, b + 4], outline=RED, width=2)
        cy, x = (t + b) // 2, r + 10                       # the number sits outside the box, to its right
        d.ellipse([x, cy - 14, x + 28, cy + 14], fill=RED)
        d.text((x + 14, cy), str(n), font=tag, fill=(255, 255, 255), anchor="mm")
    shot = shot.crop((0, 100, shot.width, 640))           # the headline and the three plans
    head, body, small = mono(30), mono(26), mono(23)
    lines = [(head, INK, '> lens_look(images=["pricing.png"])'), (small, DIM, text.splitlines()[0]), None,
             (body, INK, f"FINDINGS: {len(rows)} to judge")]
    for n, (cid, sev, check, box, rest) in enumerate(rows, 1):
        lines.append((body, INK, f"({n}) {cid} {sev} {check} {list(box)}"))
        lines.extend((small, DIM, "    " + part) for part in textwrap.wrap(rest, 84))
    lines += [None, (small, DIM, "+ every text line with its box, the picture at native scale,"),
              (small, DIM, "  and one sheet of magnified crops of the findings")]
    height = 40 + sum(16 if ln is None else ln[0].size + 12 for ln in lines) + 30
    panel = Image.new("RGB", (shot.width, height), PANEL)
    p = ImageDraw.Draw(panel)
    y = 40
    for ln in lines:
        if ln is None:
            y += 16
            continue
        font, colour, words = ln
        p.text((48, y), words, font=font, fill=colour)
        y += font.size + 12
    hero = Image.new("RGB", (shot.width, shot.height + height), PANEL)
    hero.paste(shot, (0, 0))
    hero.paste(panel, (0, shot.height))
    hero.save(OUT, optimize=True)
    print(f"wrote {OUT} with {len(rows)} findings")


if __name__ == "__main__":
    main()
