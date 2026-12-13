"""Plant known defects into real images, each with a clean twin: the recall half of the detector benchmark.

`cases(folder, seed)` yields (name, check, defective RGB, clean RGB, defect box). Text is drawn with installed Windows
fonts over real captures, either on a panel or straight on the scene. Dev and test splits use different images, fonts,
words and seeds, so a threshold tuned on dev is measured on material it never saw.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = {"dev": ("segoeui.ttf", "arialbd.ttf", "verdana.ttf", "consola.ttf"),
         "test": ("tahoma.ttf", "calibri.ttf", "georgia.ttf", "trebucbd.ttf", "seguisb.ttf")}
WORDS = {"dev": ("Settings", "Start game", "Health 87/100", "Inventory full", "Press E to open", "Quest updated",
                 "Score 12,450", "Level 4", "Continue", "Audio and video"),
         "test": ("Options menu", "New journey", "Ammo 24 / 90", "Checkpoint reached", "Hold F to mount", "Bag is full",
                  "Best time 01:42", "Stage 7 of 9", "Return to town", "Export as PNG")}
KINDS = ("contrast", "contrast_scene", "clip_panel", "clip_border", "overlap", "align", "magenta", "seam", "hole",
         "checker")
CHECK = {"contrast": "contrast", "contrast_scene": "contrast", "clip_panel": "clipping", "clip_border": "clipping",
         "overlap": "overlap", "align": "alignment", "magenta": "artifacts", "seam": "artifacts", "hole": "blank",
         "checker": "blank"}


def _lin(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])


def ratio(a, b):
    a, b = float(_lin(a)), float(_lin(b))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _toward(bg, target, rng):
    """A grey-ish text colour whose WCAG ratio against bg is close to `target`."""
    bg = np.asarray(bg, float)
    end = np.full(3, 255.0) if _lin(bg) < 0.18 else np.zeros(3)
    best = min((bg + (end - bg) * t for t in np.linspace(0, 1, 201)), key=lambda c: abs(ratio(c, bg) - target))
    return tuple(int(v) for v in best)


def _size(font, text):
    l, t, r, b = font.getbbox(text)
    return l, t, r, b


def _spot(rng, w, h, bw, bh, margin=24):
    return rng.randint(margin, max(margin, w - bw - margin)), rng.randint(margin, max(margin, h - bh - margin))


def hole_shows(arr, x, y, s, colour):
    """A black square on black is no visible defect: all four sides must differ from the hole."""
    sides = (arr[y - 8:y, x:x + s], arr[y + s:y + s + 8, x:x + s], arr[y:y + s, x - 8:x], arr[y:y + s, x + s:x + s + 8])
    return all(abs(float(np.median(side)) - colour[0]) > 30 for side in sides)


def make(kind, im, rng, split):
    """(bad, clean, box) or None when the image has no room."""
    w, h = im.size
    font = ImageFont.truetype(rng.choice(FONTS[split]), rng.choice((14, 16, 18, 22, 28, 36)))
    text = rng.choice(WORDS[split])
    l, t, r, b = _size(font, text)
    tw, th = r - l, b - t
    bad, clean = im.copy(), im.copy()
    if kind in ("contrast", "overlap", "clip_panel"):
        pw, ph = tw + 40, th + 34
        if kind == "overlap":
            ph = 2 * th + 50
        if pw + 48 > w or ph + 48 > h:
            return None
        x, y = _spot(rng, w, h, pw, ph)
        dark = rng.random() < 0.6
        panel = tuple(rng.randint(18, 60) if dark else rng.randint(215, 250) for _ in range(3))
        ink = _toward(panel, rng.uniform(9, 14), rng)
        for dst in (bad, clean):
            ImageDraw.Draw(dst).rectangle([x, y, x + pw - 1, y + ph - 1], fill=panel)
        at = (x + 20 - l, y + 16 - t)
        if kind == "contrast":
            ImageDraw.Draw(bad).text(at, text, font=font, fill=_toward(panel, rng.uniform(1.5, 2.4), rng))
            ImageDraw.Draw(clean).text(at, text, font=font, fill=ink)
            return bad, clean, [x + 20, y + 16, x + 20 + tw, y + 16 + th]
        if kind == "overlap":
            other = rng.choice([q for q in WORDS[split] if q != text])
            _, t2, r2, b2 = _size(font, other)
            ImageDraw.Draw(bad).text(at, text, font=font, fill=ink)
            dy = rng.uniform(0.35, 0.6) * th
            ImageDraw.Draw(bad).text((at[0] + rng.randint(0, 12), at[1] + dy), other, font=font, fill=ink)
            ImageDraw.Draw(clean).text(at, text, font=font, fill=ink)
            ImageDraw.Draw(clean).text((at[0], at[1] + th + 14), other, font=font, fill=ink)
            return bad, clean, [x + 20, y + 16, min(x + pw, x + 20 + max(tw, r2)), int(y + 16 + th + dy)]
        # clip_panel: the text is laid out wider than its panel and cut at the right (or bottom) edge.
        layer = Image.new("RGB", (pw, ph), panel)
        if rng.random() < 0.7:
            shift = rng.randint(20 + font.size // 2, 20 + max(font.size // 2 + 1, int(tw * 0.35)))
            ImageDraw.Draw(layer).text((pw - tw - 20 + shift - l, 16 - t), text, font=font, fill=ink)
            box = [x + pw - tw - 20 + shift, y + 16, x + pw, y + 16 + th]
        else:
            ImageDraw.Draw(layer).text((20 - l, ph - int(th * 0.6) - t), text, font=font, fill=ink)
            box = [x + 20, y + ph - int(th * 0.6), x + 20 + tw, y + ph]
        bad.paste(layer, (x, y))
        ImageDraw.Draw(clean).text(at, text, font=font, fill=ink)
        return bad, clean, box
    if kind == "contrast_scene":
        if tw + 48 > w or th + 48 > h:
            return None
        for _ in range(30):   # a fairly even patch, as a HUD designer would choose
            x, y = _spot(rng, w, h, tw, th)
            patch = np.asarray(im.crop((x, y, x + tw, y + th)), float).reshape(-1, 3)
            if patch.std(0).max() < 22:
                break
        else:
            return None
        bg = np.median(patch, 0)
        ImageDraw.Draw(bad).text((x - l, y - t), text, font=font, fill=_toward(bg, rng.uniform(1.5, 2.2), rng))
        top = max(ratio((255,) * 3, bg), ratio((0,) * 3, bg))
        if top < 6.5:
            return None
        ImageDraw.Draw(clean).text((x - l, y - t), text, font=font, fill=_toward(bg, top, rng))
        return bad, clean, [x, y, x + tw, y + th]
    if kind == "clip_border":
        if tw + 48 > w or th + 48 > h:
            return None
        _, y = _spot(rng, w, h, tw, th)
        panel = tuple(rng.randint(18, 60) for _ in range(3))
        ink = _toward(panel, 12, rng)
        cut = rng.randint(max(6, font.size // 2), max(7, int(tw * 0.35)))
        x = w - tw + cut
        for dst, px in ((bad, x), (clean, w - tw - 24)):
            ImageDraw.Draw(dst).rectangle([px - 16, y - 10, w, y + th + 10], fill=panel)
            ImageDraw.Draw(dst).text((px - l, y - t), text, font=font, fill=ink)
        return bad, clean, [x, y, w, y + th]
    if kind == "align":
        bw, bh, gap = rng.randint(110, 220), rng.randint(28, 46), rng.randint(8, 18)
        n = 5
        if bw + 100 > w or n * (bh + gap) + 80 > h:
            return None
        x, y = _spot(rng, w, h, bw + 40, n * (bh + gap) + 24)
        back = tuple(rng.randint(225, 245) for _ in range(3))
        fill = (rng.randint(40, 90), rng.randint(80, 130), rng.randint(150, 210))
        off, k = rng.choice((-3, -2, 2, 3)), rng.randint(1, n - 2)
        for dst, o in ((bad, off), (clean, 0)):
            d = ImageDraw.Draw(dst)
            d.rectangle([x, y, x + bw + 39, y + n * (bh + gap) + 23], fill=back)
            for i in range(n):
                bx, by = x + 20 + (o if i == k else 0), y + 16 + i * (bh + gap)
                d.rectangle([bx, by, bx + bw - 1, by + bh - 1], fill=fill)
        by = y + 16 + k * (bh + gap)
        return bad, clean, [x + 20 + off, by, x + 20 + off + bw, by + bh]
    if kind == "magenta":
        s = rng.randint(6, 60)
        x, y = _spot(rng, w, h, s, s)
        ImageDraw.Draw(bad).rectangle([x, y, x + s - 1, y + s - 1], fill=(255, 0, 255))
        return bad, clean, [x, y, x + s, y + s]
    arr = np.asarray(im).astype(np.int16)
    if kind == "seam":
        # A brightness step down a textured area: needs texture on both sides.
        best = None
        for _ in range(40):
            x, y = _spot(rng, w, h, 8, h // 2, 40)
            zone = arr[y:y + h // 2, x - 30:x + 30].mean(-1)
            if zone.shape[0] < 120:
                return None
            rough = np.abs(np.diff(zone, axis=1))
            tex = float(rough.mean())
            even = [float(rough[i:i + 32].mean()) for i in range(0, zone.shape[0] - 31, 32)]
            if tex > 2 and np.mean([v > 1.5 for v in even]) >= 0.9 and zone.mean() < 200 and \
                    (best is None or abs(tex - 5) < abs(best[2] - 5)):
                best = (x, y, tex)
        if best is None:
            return None
        x, y, tex = best
        a = arr.copy()
        a[y:y + h // 2, x:] += int(max(24, 5 * tex))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), clean, [x - 3, y, x + 3, y + h // 2]
    s = rng.randint(64, 160)
    if s + 60 > min(w, h):
        return None
    colour = rng.choice([(0, 0, 0), (255, 255, 255), (128, 128, 128)])
    for _ in range(30):   # a hole only stands out inside busy content
        x, y = _spot(rng, w, h, s, s)
        ring = arr[max(0, y - 20):y + s + 20, max(0, x - 20):x + s + 20].mean(-1)
        if ring.std() > 12 and (kind == "checker" or hole_shows(arr, x, y, s, colour)):
            break
    else:
        return None
    if kind == "hole":
        ImageDraw.Draw(bad).rectangle([x, y, x + s - 1, y + s - 1], fill=colour)
    else:
        c = rng.choice((8, 16))
        yy, xx = np.mgrid[0:s, 0:s]
        tile = np.where((((xx // c) + (yy // c)) % 2)[..., None] == 0, (255, 0, 220), (20, 20, 20)).astype(np.uint8) \
            if rng.random() < 0.5 else \
            np.where((((xx // c) + (yy // c)) % 2)[..., None] == 0, (200, 200, 200), (110, 110, 110)).astype(np.uint8)
        bad.paste(Image.fromarray(tile), (x, y))
    return bad, clean, [x, y, x + s, y + s]


def cases(folder, split, seed=20261211, per_kind=24):
    rng = random.Random(f"{seed}-{split}")
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    for kind in KINDS:
        made = 0
        for path in rng.sample(files, len(files)):
            if made >= per_kind:
                break
            with Image.open(path) as src:
                im = src.convert("RGB")
            out = make(kind, im, rng, split)
            if out is None:
                continue
            made += 1
            yield f"{kind}:{path.name}", CHECK[kind], *out
