"""Tests never read or write the real session ledgers."""
import os

import pytest

os.environ["VISION_LENS_STATE"] = "off"


def _window(d, box, title, tabs, rows, font):
    """A game window: framed panel, title bar with a close icon, a row of tabs and lines of body text."""
    from PIL import ImageFont
    l, t, r, b = box
    small = ImageFont.load_default(size=11)
    d.rectangle([l, t, r - 1, b - 1], fill=(46, 40, 34), outline=(150, 120, 70), width=2)
    d.rectangle([l + 2, t + 2, r - 3, t + 22], fill=(84, 64, 38))
    d.text((l + 10, t + 5), title, font=font, fill=(250, 240, 220))
    x = r - 22
    d.rectangle([x, t + 5, x + 15, t + 19], fill=(150, 40, 36))
    d.line([x + 4, t + 9, x + 11, t + 16], fill=(255, 255, 255), width=2)
    d.line([x + 11, t + 9, x + 4, t + 16], fill=(255, 255, 255), width=2)
    for n, tab in enumerate(tabs):
        tx = l + 12 + n * 76
        d.rectangle([tx, t + 30, tx + 69, t + 49], fill=(70, 58, 44), outline=(104, 86, 62))
        d.text((tx + 8, t + 34), tab, font=small, fill=(250, 240, 220))
    for n, row in enumerate(rows):
        d.text((l + 14, t + 66 + n * 24), row, font=font, fill=(235, 235, 235))


@pytest.fixture(scope="session")
def ui_captures(tmp_path_factory):
    """Synthetic UI screenshots for the review flow, drawn fresh: three windows that pass, and a quest tracker that does
    not (alone collapsed, as a window crop, and on a full HUD screen with one label nobody can read)."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=13)
    root = tmp_path_factory.mktemp("ui-review")
    for name, title, tabs, rows in (
            ("window-details", "Workshop", ("Items", "Craft", "Trade"), ("Iron ingot x4", "Oak plank x12", "Rope x2")),
            ("window-duel", "Arena", ("Duel", "Teams", "Ranks"), ("Next match in 2:00", "Wins 14", "Losses 3")),
            ("window-scene", "Garden", ("Plots", "Seeds", "Tools"), ("Carrots ready", "Beans 2 days", "Water 80%"))):
        im = Image.new("RGB", (260, 426), (24, 26, 32))
        _window(ImageDraw.Draw(im), (0, 0, 260, 426), title, tabs, rows, font)
        im.save(root / f"{name}.png")
    im = Image.new("RGB", (50, 40), (24, 26, 32))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 49, 22], fill=(84, 64, 38), outline=(150, 120, 70))
    d.rectangle([26, 3, 45, 21], fill=(200, 170, 60))                  # a lock icon drawn too large
    im.save(root / "tracker-collapsed-window.png")
    tracker = ("Quests", ("Main", "Side", "Daily"), ("Find the lost key", "Talk to the smith"))
    im = Image.new("RGB", (256, 131), (24, 26, 32))
    _window(ImageDraw.Draw(im), (0, 0, 240, 115), *tracker, font)
    im.save(root / "tracker-quests-window.png")
    im = Image.new("RGB", (1600, 900), (24, 26, 32))
    d = ImageDraw.Draw(im)
    d.text((1490, 190), "12:00", font=font, fill=(240, 240, 240))       # a clock two pixels above the tracker
    _window(d, (1348, 212, 1588, 327), *tracker, font)
    d.rectangle([60, 760, 319, 807], fill=(52, 60, 80))
    d.text((84, 771), "Open the map", font=ImageFont.load_default(size=20), fill=(84, 92, 112))
    im.save(root / "tracker-quests-900p.png")
    return root
