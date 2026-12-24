"""The one-call layer: what lens_look, lens_measure, lens_compare and lens_ocr tell an agent must match the pixels, and one
note with verdicts must turn a look into a complete receipt."""
import asyncio
import base64
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Implementation
from PIL import Image, ImageDraw

from vision_lens import (
    look,  # noqa: E402
    scan,  # noqa: E402
    video,  # noqa: E402
)
from vision_lens import workbench as wb  # noqa: E402
from vision_lens.workbench import Workbench  # noqa: E402

FONT = scan._font(20)


def menu(path, size=(900, 500), washed=False, start=(60, 60)):
    """A dark menu with three buttons; `washed` gives the last label a contrast nobody can read."""
    im = Image.new("RGB", size, (24, 26, 32))
    d = ImageDraw.Draw(im)
    for n, text in enumerate(("Start Game", "Options", "Quit to Desktop")):
        x, y = start[0], start[1] + n * 70
        d.rectangle([x, y, x + 259, y + 47], fill=(52, 60, 80))
        d.text((x + 24, y + 11), text, font=FONT, fill=(84, 92, 112) if washed and n == 2 else (240, 240, 240))
    im.save(path)
    return str(path)


def words(blocks):
    return "\n".join(b["text"] for b in blocks if b["type"] == "text")


def images(blocks):
    return [Image.open(io.BytesIO(b["data"])) for b in blocks if b["type"] == "image"]


def clip(path, frames=12, fps=10, size=(160, 120)):
    """A clip whose every frame is one flat grey: frame n shows 20 + 15 n."""
    import av
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.options = *size, "yuv420p", {"crf": "4", "g": "5"}
        for n in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((size[1], size[0], 3), 20 + 15 * n, np.uint8), format="rgb24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return str(path)


# ---------------------------------------------------------------- look

def test_one_look_shows_reads_and_judges_a_screen(tmp_path):
    b = Workbench()
    blocks = look.look(b, [menu(tmp_path / "m.png", washed=True)], "is every label readable?")
    text, shown = words(blocks), images(blocks)
    assert "Options" in text and "1 to judge" in text and "contrast" in text
    assert len(shown) == 2 and shown[0].width >= 900                                # the whole, then the finding enlarged
    sid = next(iter(b.sessions))
    s = b.get(sid)
    assert s.goal == "is every label readable?"
    cid, = b._pending_candidates(s)
    assert f"{sid}: {cid}" in text
    crop = next(v for v in s.views.values() if v["kind"] == "finding")
    l, t, r, bt = crop["content_box"]
    region = Image.open(tmp_path / "m.png").crop(crop["box"]).resize((r - l, bt - t), Image.Resampling.NEAREST)
    assert np.array_equal(np.asarray(shown[1].crop((l, t, r, bt)).convert("RGB")), np.asarray(region))   # real pixels


def test_clean_screen_raises_nothing_and_costs_one_picture(tmp_path):
    blocks = look.look(Workbench(), [menu(tmp_path / "m.png")])
    assert "none computed" in words(blocks) and len(images(blocks)) == 1


def test_boxes_return_exact_magnified_crops(tmp_path):
    path = menu(tmp_path / "m.png")
    blocks = look.look(Workbench(), [path], boxes=[[60, 60, 320, 108], [60, 200, 2000, 248]])
    assert len(images(blocks)) == 2 and "Start Game" in words(blocks) and "Options" not in words(blocks)
    assert "[60, 200, 900, 248]" in words(blocks)                                   # overshoot clipped, not refused


def test_a_position_in_a_picture_maps_to_the_source_as_the_reply_says(tmp_path):
    """2026-12-11: a ruler margin of 41 px moved half of the boxes agents gave by 41 px."""
    path, b = menu(tmp_path / "m.png"), Workbench()
    source = np.asarray(Image.open(path))
    blocks = look.look(b, [path], checks=[])
    assert "v001 whole picture at 1x (source = pixel)" in words(blocks) and (np.asarray(images(blocks)[0]) == source).all()
    blocks = look.look(b, [path], boxes=[[60, 60, 320, 108], [400, 100, 900, 500]])
    assert "(source = (60, 60) + pixel / 2)" in words(blocks) and "(source = pixel + (400, 100))" in words(blocks)
    near, plain = (np.asarray(i) for i in images(blocks))
    assert (near[::2, ::2] == source[60:108, 60:320]).all() and (plain == source[100:500, 400:900]).all()


def test_a_large_picture_says_it_is_below_native_and_full_detail_covers_it(tmp_path):
    path = menu(tmp_path / "big.png", size=(3200, 1400))
    b = Workbench()
    assert "below native" in words(look.look(b, [path], detail="overview"))
    blocks = look.look(b, [path], detail="full")
    sid = next(iter(b.sessions))
    assert len(b.sessions) == 1 and len(images(blocks)) == 1 + len(wb.native_parts((3200, 1400)))
    b.note(sid, None, "Dark menu, three buttons at the top left reading Start Game, Options and Quit to Desktop.")
    assert b.report(sid)["status"] == "INCOMPLETE"
    look.look(b, [sid], question="Which menu actions are available?", boxes=[[0, 0, 90, 50]])
    assert b.report(sid)["status"] == "COMPLETE"


@pytest.mark.parametrize("profile", [None, "3d-asset", "motion-frame"])
def test_a_full_review_needs_a_question_whatever_its_profile(tmp_path, profile):
    b, path, plain = Workbench(), menu(tmp_path / "asset.png"), dict(checks=[], text_lines=0)
    asks = "Full receipt needs a specific question."
    assert asks in words(look.look(b, [path], profile=profile, detail="full", **plain))
    sid = next(iter(b.sessions))
    b.note(sid, None, "Three dark menu buttons rendered cleanly at native scale.",
           checklist_results=dict.fromkeys(wb.PROFILES[profile], "pass") if profile else None)
    assert asks in words(look.look(b, [sid], question="Looks good?", **plain))      # filler asks nothing
    reason, = b.report(sid)["status_reasons"]
    assert "question" in reason and ("profile=" in reason) == (profile is None)
    asked = words(look.look(b, [sid], question="Do the button edges match the reference?", **plain))
    assert asks not in asked and ("UI unreviewed" in asked) == (profile is None)
    assert b.report(sid)["status"] == "COMPLETE"


def test_several_images_keep_their_own_answers_and_one_bad_path_spoils_nothing(tmp_path):
    one, two = menu(tmp_path / "a.png"), menu(tmp_path / "b.png", washed=True)
    blocks = look.look(Workbench(), [one, two, str(tmp_path / "c.png")])
    assert len(images(blocks)) == 3 and "a.png 900x500" in words(blocks) and "b.png 900x500" in words(blocks)
    assert "FAILED" in words(blocks) and "no such file" in words(blocks)
    with pytest.raises(ValueError, match="no such file"):
        look.look(Workbench(), [str(tmp_path / "c.png")])


def test_one_reply_stays_under_the_client_message_cap(tmp_path):
    """Claude Code drops the whole server on a stdio message over 16 MB (2026-12-13: four busy starfield frames in one
    look). Each picture is held to its share of the reply, lossy only where it must be, and one that cannot fit is named."""
    rng = np.random.default_rng(3)
    paths = []
    for n in range(8):
        px = rng.integers(0, 256, (760, 1500, 3), np.uint8)
        if n % 2:
            px[rng.random((760, 1500)) < 0.9] = 0  # a starfield: black with dense specks
        Image.fromarray(px).save(tmp_path / f"f{n}.png")
        paths.append(str(tmp_path / f"f{n}.png"))
    blocks = look.look(Workbench(), paths, detail="overview", checks=[], text_lines=0)
    pictures = [b for b in blocks if b["type"] == "image"]
    sent = sum(len(base64.b64encode(b["data"])) for b in pictures) + sum(len(b["text"]) for b in blocks if b["type"] == "text")
    assert sum(len(b["data"]) for b in pictures) <= wb.MAX_REPLY_BYTES and sent < 15_000_000
    text = words(blocks)
    assert len(pictures) + text.count("Not delivered") >= 8 and "JPEG" in text


def test_a_near_miss_path_names_the_file_that_exists(tmp_path):
    menu(tmp_path / "menu-final.png")
    with pytest.raises(ValueError, match="menu-final.png"):
        look.look(Workbench(), [str(tmp_path / "menu_final.png")])


def test_found_words_give_the_button_to_click_and_a_close_view(tmp_path):
    blocks = look.look(Workbench(), [menu(tmp_path / "m.png")], find=["start game"])
    text, shown = words(blocks), images(blocks)
    assert "on element [60, 60, 320, 108] centre (190, 84)" in text     # the button, exact to the pixel
    box = [int(v) for v in text.split('FOUND "start game": [')[1].split("]")[0].split(", ")]
    ink = np.asarray(Image.open(tmp_path / "m.png"))[60:108, 60:320].max(-1) > 110
    ys, xs = np.nonzero(ink)
    tight = [60 + xs.min(), 60 + ys.min(), 61 + xs.max(), 61 + ys.max()]
    assert all(abs(a - b) <= 1 for a, b in zip(box, tight))             # the words, tight
    assert len(shown) == 1 and "Options" not in text and "box [0, 0, 400, 168] at" in text


def test_missing_words_name_the_closest_line(tmp_path):
    text = words(look.look(Workbench(), [menu(tmp_path / "m.png")], find=["Option", "Optoins", "Multiplayer"]))
    assert 'in "Options"' in text and 'NOT FOUND "Optoins"; closest: "Options"' in text
    assert 'NOT FOUND "Multiplayer"' in text


def test_changed_file_is_seen_again_not_answered_from_memory(tmp_path):
    b, path = Workbench(), tmp_path / "m.png"
    assert "none computed" in words(look.look(b, [menu(path)]))
    assert "1 to judge" in words(look.look(b, [menu(path, washed=True)]))


# ---------------------------------------------------------------- verdicts

def test_one_note_with_verdicts_completes_the_inspection(tmp_path):
    b = Workbench()
    look.look(b, [menu(tmp_path / "m.png", washed=True)])
    sid = next(iter(b.sessions))
    cid, = b._pending_candidates(b.get(sid))
    b.note(sid, None, "Menu with Start Game and Options clear; the third label is nearly invisible on its button.")
    assert b.report(sid)["status"] == "INCOMPLETE"                  # seen enlarged, but nobody said what it is
    for bad in ({"c999": "real"}, {cid: "maybe"}, {cid: "false"}):
        with pytest.raises(ValueError):
            b.note(sid, None, "The third label is nearly invisible on its button.", verdicts=bad)
    b.note(sid, None, "The third label is nearly invisible on its button.", verdicts={cid: "real"})
    report = b.report(sid)
    assert report["status"] == "COMPLETE" and "Quit to Desktop" in report["handoff_markdown"]


def test_the_image_path_works_as_the_session_of_notes_reports_and_closes(tmp_path):
    b, path = Workbench(), menu(tmp_path / "m.png")
    with pytest.raises(ValueError, match="lens_look at it first"):
        b.note(path, None, "Menu with three buttons, every label clear.")
    look.look(b, [path])
    sid = next(iter(b.sessions))
    slashes = path.replace("\\", "/")
    assert b.note(slashes, None, "Menu with three buttons, every label clear.")["session"] == sid
    assert b.report(slashes)["session"] == sid and b.close(slashes)["closed"] == sid and not b.sessions
    moments = clip(tmp_path / "c.mp4")
    look.look(b, [moments], times=[0.2, 0.8])
    with pytest.raises(ValueError, match="2 open sessions") as told:
        b.report(moments)
    assert all(sid in str(told.value) for sid in b.sessions)


def test_a_look_after_open_keeps_the_checklist(tmp_path):
    b, path = Workbench(), menu(tmp_path / "m.png")
    sid = b.open(path, profile="ui")["session"]
    look.look(b, [path])
    assert list(b.sessions) == [sid]
    b.note(path, None, "Menu with three buttons, every label clear.")
    assert b.report(path)["status"] == "INCOMPLETE"                 # the checklist is still unanswered
    b.note(path, None, "Menu with three buttons, every label clear.",
           checklist_results={item: "pass" for item in b.get(sid).checklist})
    assert b.report(path)["status"] == "INCOMPLETE"
    look.look(b, [sid], question="Do the three menu actions fit?", boxes=[[0, 0, 225, 125]])
    b.note(sid, None, "The buttons form one column with aligned labels.",
           checklist_results={item: "pass" for item in wb.UI_CHECKS},
           ui_evidence_by_item={"sprites": "v002 Button edges stay crisp at the corners",
                                "containment": "v001 All actions are inside the menu",
                                "siblings": "v001 Three actions share one label inset",
                                "clearance": "v001 Empty dark space surrounds the column"})
    assert b.report(path)["status"] == "COMPLETE"


def test_a_dismissed_finding_stays_visible_in_the_receipt(tmp_path):
    b = Workbench()
    look.look(b, [menu(tmp_path / "m.png", washed=True)])
    sid = next(iter(b.sessions))
    cid, = b._pending_candidates(b.get(sid))
    b.note(sid, None, "Third button is drawn as disabled, its label greyed out on purpose.",
           verdicts={cid: "false: disabled button, greyed on purpose"})
    report = b.report(sid)
    assert report["status"] == "COMPLETE" and "greyed on purpose" in report["handoff_markdown"]


def test_a_verdict_needs_the_finding_to_have_been_shown(tmp_path):
    b = Workbench()
    sid = b.open(menu(tmp_path / "m.png", washed=True))["session"]
    cid, = b.scan(sid)["pending_candidates"]
    with pytest.raises(ValueError):
        b.note(sid, None, "The third label is nearly invisible on its button.", verdicts={cid: "real"})


def test_ledger_survives_a_restart(tmp_path):
    state = str(tmp_path / "state")
    first = Workbench(state)
    look.look(first, [menu(tmp_path / "m.png", washed=True)])
    sid = next(iter(first.sessions))
    second = Workbench(state)                                       # the server after an idle exit
    cid, = second._pending_candidates(second.get(sid))
    second.note(sid, None, "The third label is nearly invisible on its button.", verdicts={cid: "real"})
    assert second.report(sid)["status"] == "COMPLETE"
    second.close(sid)
    with pytest.raises(ValueError, match="unknown session"):
        Workbench(state).report(sid)


# ---------------------------------------------------------------- sessions on disk

SEEN = "Three dark menu buttons with white labels rendered cleanly."


def test_an_evicted_session_leaves_a_ledger_only_when_something_was_noted(tmp_path, monkeypatch):
    monkeypatch.setattr(wb, "MAX_SESSIONS", 3)
    state, path = tmp_path / "state", menu(tmp_path / "m.png")
    b = Workbench(state)
    ids = [b.open(path)["session"] for _ in range(4)]
    assert list(b.sessions) == ids[1:] and {p.stem for p in state.iterdir()} == set(ids[1:])
    with pytest.raises(ValueError, match="unknown session"):
        b.report(ids[0])
    restarted = Workbench(state).report()
    assert {row["session"] for row in restarted["sessions"]} == set(ids[1:])
    assert restarted["counts"] == {"in_memory": 0, "disk_persisted": 3, "disk_listed": 3, "disk_omitted": 0,
                                   "total_unclosed": 3}

    noted = b.open(path)["session"]
    b.view(noted)
    b.note(noted, None, SEEN)
    live = [b.open(path)["session"] for _ in range(3)]
    assert list(b.sessions) == live
    assert [(r["session"], r["in_memory"], r["storage"], r["notes"]) for r in b.report()["sessions"]] == [
        *((sid, True, "memory", 0) for sid in reversed(live)), (noted, False, "disk", 1)]
    closed = b.close(noted)
    assert closed["closed"] == noted and closed["storage"] == "disk" and SEEN in closed["handoff_markdown"]
    assert not (state / f"{noted}.json").exists() and list(b.sessions) == live      # it pushed no live one out


def test_a_session_read_back_from_disk_counts_against_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(wb, "MAX_SESSIONS", 2)
    state, path = tmp_path / "state", menu(tmp_path / "m.png")
    stored = Workbench(state).open(path)["session"]
    b = Workbench(state)
    live = [b.open(path)["session"] for _ in range(2)]
    b.view(stored)
    assert list(b.sessions) == [live[1], stored]


def test_eviction_keeps_a_ledger_another_server_noted_on(tmp_path, monkeypatch):
    """A session id may be handed to another agent's server: this one's copy has no note then, the file has."""
    monkeypatch.setattr(wb, "MAX_SESSIONS", 1)
    state, path = tmp_path / "state", menu(tmp_path / "m.png")
    b, other = Workbench(state), Workbench(state)
    sid = b.open(path)["session"]
    other.view(sid)
    other.note(sid, None, SEEN)
    b.open(path)
    assert sid not in b.sessions and SEEN in Workbench(state).report(sid)["handoff_markdown"]


def test_a_note_another_server_saves_right_after_this_ones_save_is_seen(tmp_path, monkeypatch):
    state, path, replace = tmp_path / "state", menu(tmp_path / "m.png"), os.replace
    b, other = Workbench(state), Workbench(state)
    sid = b.open(path)["session"]

    def then_the_other_notes(source, target):
        monkeypatch.setattr(os, "replace", replace)
        replace(source, target)
        other.note(sid, None, SEEN)
        later = time.time_ns() + 10**9
        os.utime(target, ns=(later, later))

    monkeypatch.setattr(os, "replace", then_the_other_notes)
    b.view(sid)
    assert SEEN in b.report(sid)["handoff_markdown"]


def test_another_servers_session_is_read_without_taking_it_over_and_outlives_its_use_here(tmp_path, monkeypatch):
    """Nothing is noted in either session yet: only the server that opened one may let its ledger go."""
    monkeypatch.setattr(wb, "MAX_SESSIONS", 2)
    state, path = tmp_path / "state", menu(tmp_path / "m.png")
    b, other = Workbench(state), Workbench(state)
    read, used = (other.open(path)["session"] for _ in range(2))
    other.view(read)
    assert b.report(read)["coverage"]["delivered_views"] == 1 and not b.sessions
    assert {row["session"]: row["storage"] for row in b.report()["sessions"]} == {read: "disk", used: "disk"}
    b.view(used)
    live = [b.open(path)["session"] for _ in range(2)]
    assert list(b.sessions) == live
    restarted = Workbench(state)
    for sid in (read, used):
        assert restarted.note(sid, None, SEEN)["session"] == sid


def test_the_listing_adds_sessions_only_the_disk_holds_newest_first(tmp_path, monkeypatch):
    state, path = tmp_path / "state", menu(tmp_path / "m.png")
    first = Workbench(state)
    ids = [first.open(path)["session"] for _ in range(4)]
    later = state / f"{ids[0]}.json"                                # from a version that stores one field more
    later.write_text(json.dumps(json.loads(later.read_text("utf-8")) | {"not_known_yet": 1}), "utf-8")
    now = time.time_ns()
    for sid, seconds_ago in zip(ids, (10, 8, 8, 5)):
        os.utime(state / f"{sid}.json", ns=(now - seconds_ago * 10**9,) * 2)

    b = Workbench(state)
    live, stored = b.open(path)["session"], [ids[3], *sorted(ids[1:3]), ids[0]]
    listing = b.report()
    assert [row["session"] for row in listing["sessions"]] == [live, *stored]
    assert list(b.sessions) == [live]                               # read for the listing, not loaded
    assert all(row["storage"] == "disk" and row["age_seconds"] >= 5 for row in listing["sessions"][1:])
    assert listing["counts"] == {"in_memory": 1, "disk_persisted": 4, "disk_listed": 4, "disk_omitted": 0,
                                 "total_unclosed": 5}
    assert not (listing["corrupt_ledgers"] or listing["unreadable_ledgers"] or listing["folder_problem"])

    monkeypatch.setattr(wb, "MAX_REPORT_DISK_SESSIONS", 2)
    capped = b.report()
    assert [row["session"] for row in capped["sessions"]] == [live, *stored[:2]]
    assert [capped["counts"][k] for k in ("disk_persisted", "disk_listed", "disk_omitted")] == [4, 2, 2]


@pytest.mark.parametrize("damage", [
    pytest.param(lambda ledger: json.dumps(ledger)[:-1], id="cut off"),
    pytest.param(lambda ledger: "[]", id="another file"),
    pytest.param(lambda ledger: "[" * 100_000, id="nested too deep"),
    pytest.param(lambda ledger: json.dumps(ledger | {"id": "0" * 16}), id="of another session"),
    pytest.param(lambda ledger: json.dumps({k: v for k, v in ledger.items() if k != "tiles"}), id="no tiles"),
    pytest.param(lambda ledger: json.dumps(ledger | {"tiles": [{"id": "r0c0"}]}), id="a tile without its core"),
    pytest.param(lambda ledger: json.dumps(ledger | {"views": None}), id="null for the views"),
    pytest.param(lambda ledger: json.dumps(ledger | {"goal": 5}), id="a number for the goal"),
    pytest.param(lambda ledger: json.dumps(ledger | {"source": {"path": "m.png"}}), id="a picture without its size"),
    pytest.param(lambda ledger: json.dumps(ledger | {"source": {name: value for name, value in ledger["source"].items()
                                                               if name != "page"}}), id="a picture without its page"),
])
def test_a_file_that_is_no_ledger_spoils_no_listing_and_can_be_closed(tmp_path, damage):
    state, path = tmp_path / "state", menu(tmp_path / "m.png")
    other = Workbench(state)
    healthy, sid = (other.open(path)["session"] for _ in range(2))
    ledger = state / f"{sid}.json"
    ledger.write_text(damage(json.loads(ledger.read_text("utf-8"))), "utf-8")
    b = Workbench(state)
    listing = b.report()
    assert [row["session"] for row in listing["sessions"]] == [healthy] and listing["counts"]["total_unclosed"] == 1
    assert listing["corrupt_ledgers"] == [sid] and not listing["unreadable_ledgers"]
    for use in (b.report, b.view):
        with pytest.raises(ValueError, match="no session ledger"):
            use(sid)
    assert b.close(sid)["status"] == "CORRUPT" and [p.stem for p in state.iterdir()] == [healthy]
    for gone in (b.report, b.close):
        with pytest.raises(ValueError, match="unknown session"):
            gone(sid)


def test_a_folder_that_cannot_be_listed_spoils_no_listing(tmp_path, monkeypatch):
    b = Workbench(tmp_path / "state")
    live = b.open(menu(tmp_path / "m.png"))["session"]

    def refused(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(os, "scandir", refused)
    listing = b.report()
    assert [row["session"] for row in listing["sessions"]] == [live]
    assert "cannot be listed" in listing["folder_problem"] and "Permission denied" in listing["folder_problem"]


def test_a_listing_waits_for_all_busy_ledgers_no_longer_than_for_one(tmp_path, monkeypatch):
    """It holds the server's lock meanwhile, so every other call waits too."""
    state, path, read_text, waited = tmp_path / "state", menu(tmp_path / "m.png"), Path.read_text, []
    other, now = Workbench(state), time.time_ns()
    ids = [other.open(path)["session"] for _ in range(8)]
    for age, sid in enumerate(ids):
        os.utime(state / f"{sid}.json", ns=(now - age * 10**9,) * 2)

    def locked(self, *args, **kwargs):
        if self.stem != ids[5]:
            raise PermissionError(13, "Permission denied", str(self))
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    monkeypatch.setattr(wb, "clock", SimpleNamespace(time=time.time, sleep=waited.append))
    monkeypatch.setattr(wb, "MAX_REPORT_DISK_SESSIONS", 6)
    listing = Workbench(state).report()
    assert [row["session"] for row in listing["sessions"]] == [ids[5]]
    assert listing["unreadable_ledgers"] == ids[:5] and not listing["corrupt_ledgers"]
    assert listing["counts"] == {"in_memory": 0, "disk_persisted": 8, "disk_listed": 1, "disk_omitted": 2,
                                 "total_unclosed": 8}
    assert waited == list(wb.LEDGER_WAITS) and sum(waited) < 1


@pytest.mark.parametrize("failure", [PermissionError(13, "Permission denied"), KeyboardInterrupt()],
                         ids=["refused", "interrupted"])
def test_a_failed_save_leaves_no_temporary_file(tmp_path, monkeypatch, failure):
    state = tmp_path / "state"
    b = Workbench(state)
    sid = b.open(menu(tmp_path / "m.png"))["session"]

    def fail(source, target):
        raise failure

    monkeypatch.setattr(wb, "LEDGER_WAITS", ())
    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(type(failure)):
        b.view(sid)
    assert [p.name for p in state.iterdir()] == [f"{sid}.json"]


def test_a_server_that_starts_deletes_old_ledgers_and_no_other_file(tmp_path):
    state = tmp_path / "state"
    b = Workbench(state)
    old, young = (b.open(menu(tmp_path / "m.png"))["session"] for _ in range(2))
    temp, others = f"{old}.{'ab' * 4}.tmp", {"options.json", "download.tmp", f"{old}.txt"}
    for name in (temp, *others):
        (state / name).touch()
    long_ago = time.time() - (wb.LEDGER_DAYS + 1) * 86400
    for name in (f"{old}.json", temp, *others):
        os.utime(state / name, (long_ago, long_ago))
    Workbench(state)
    assert {p.name for p in state.iterdir()} == {f"{young}.json", *others}


def test_a_ledger_another_server_is_reading_can_still_be_saved_and_closed(tmp_path):
    """Windows refuses to replace or remove an open file, and every listing opens the ledgers of all servers: without a
    second try one agent's listing makes another agent's note fail."""
    state, path = tmp_path / "state", menu(tmp_path / "m.png")
    b = Workbench(state)
    sid = b.open(path)["session"]
    b.view(sid)

    def read_for_a_moment():
        threading.Timer(0.15, open(state / f"{sid}.json", encoding="utf-8").close).start()

    read_for_a_moment()
    b.note(sid, None, SEEN)
    assert SEEN in Workbench(state).report(sid)["handoff_markdown"]
    read_for_a_moment()
    assert b.close(sid)["closed"] == sid and not list(state.iterdir())


def test_a_ledger_that_is_being_replaced_is_no_corrupt_one(tmp_path, monkeypatch):
    """Windows refuses to read a file while another server replaces it, for some milliseconds."""
    state, refusals, read_text = tmp_path / "state", [0], Path.read_text
    sid = Workbench(state).open(menu(tmp_path / "m.png"))["session"]

    def busy(self, *args, **kwargs):
        if refusals[0]:
            refusals[0] -= 1
            raise PermissionError(13, "Permission denied", str(self))
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", busy)
    refusals[0] = 3
    listing = Workbench(state).report()
    assert [row["session"] for row in listing["sessions"]] == [sid] and not listing["unreadable_ledgers"]
    refusals[0] = 1000                                              # one that stays locked is not thrown away either
    listing = Workbench(state).report()
    assert listing["unreadable_ledgers"] == [sid] and not listing["corrupt_ledgers"]
    with pytest.raises(PermissionError):
        Workbench(state).close(sid)
    refusals[0] = 3
    assert Workbench(state).close(sid)["status"] == "INCOMPLETE" and not list(state.iterdir())


# ---------------------------------------------------------------- measure

def test_measure_gives_exact_numbers(tmp_path):
    im = Image.new("RGB", (400, 200), (255, 255, 255))
    im.paste((0, 0, 0), (50, 40, 150, 80))
    im.paste((118, 118, 118), (50, 93, 153, 133))
    im.save(tmp_path / "m.png")
    b = Workbench()
    text = look.measure(b, str(tmp_path / "m.png"), [[0, 0], [60, 50]], [[40, 30, 160, 90], [50, 93, 153, 133]])
    assert "#ffffff" in text and "#000000" in text and "contrast of the two points: 21.00:1" in text
    assert "content [50, 40, 150, 80] = 100x40 px; margins left 10, top 10, right 10, bottom 10" in text
    assert "vertical gap 3 px" in text and "one flat colour" in text
    for bad in (dict(points=[[400, 0]]), dict(points=[[1.5, 2]]), dict(boxes=[[500, 0, 600, 10]]), {}):
        with pytest.raises(ValueError):
            look.measure(b, str(tmp_path / "m.png"), **bad)


def test_measure_by_label_finds_buttons_gap_and_contrast(tmp_path):
    text = look.measure(Workbench(), menu(tmp_path / "m.png", washed=True), find=["Start Game", "Quit to Desktop", "Nope"])
    assert "on element [60, 60, 320, 108]" in text and "on element [60, 200, 320, 248]" in text
    assert "vertical gap 92 px" in text and 'NOT FOUND "Nope"' in text
    ratio = scan.contrast_ratio((84, 92, 112), (52, 60, 80))
    assert f"= {ratio:.2f}:1 at its weakest spot" in text


# ---------------------------------------------------------------- compare

def test_compare_names_changed_words_and_ignores_unchanged_ones(tmp_path):
    a = menu(tmp_path / "a.png")
    im = Image.open(a)
    d = ImageDraw.Draw(im)
    d.rectangle([60, 130, 319, 177], fill=(52, 60, 80))
    d.text((84, 141), "Settings", font=FONT, fill=(240, 240, 240))
    im.save(tmp_path / "b.png")
    blocks, meta = look.compare(Workbench(), a, str(tmp_path / "b.png"))
    text = words(blocks)
    assert 'changed: "Options" -> "Settings"' in text and "Start Game" not in text
    assert meta["regions_total"] >= 1 and len(images(blocks)) == 2


def test_compare_recognises_a_shift(tmp_path):
    rng = np.random.default_rng(3)
    tiles = np.kron(rng.integers(0, 255, (30, 40, 3), np.uint8), np.ones((10, 10, 1), np.uint8))
    Image.fromarray(tiles[:280, :380]).save(tmp_path / "a.png")
    Image.fromarray(tiles[12:292, 5:385]).save(tmp_path / "b.png")
    blocks, meta = look.compare(Workbench(), str(tmp_path / "a.png"), str(tmp_path / "b.png"))
    assert meta["shift"] == [-5, -12] and "moved by -5,-12 px" in words(blocks)


def test_compare_of_a_longer_page_uses_the_shared_area(tmp_path):
    a, z = menu(tmp_path / "a.png"), menu(tmp_path / "b.png", size=(900, 700))
    blocks, meta = look.compare(Workbench(), a, z)
    assert meta["changed_pixels"] == 0 and "shared top-left 900x500" in words(blocks) and not images(blocks)


# ---------------------------------------------------------------- video

def test_video_frames_are_the_ones_shown_at_those_seconds(tmp_path):
    path = clip(tmp_path / "c.mp4")
    for at, n in ((0, 0), (0.1, 1), (0.37, 3), (0.75, 7), (9, 11)):
        img, seconds = video.frame_at(path, at)
        assert abs(seconds - n / 10) < 1e-6 and abs(int(np.asarray(img).mean()) - (20 + 15 * n)) <= 3, (at, n)


def test_look_at_a_video_gives_one_exact_picture_per_moment(tmp_path):
    b, path = Workbench(), clip(tmp_path / "c.mp4")
    blocks = look.look(b, [path], times=[0.2, 0.8])
    shown = [v for s in b.sessions.values() for v in s.views.values() if v["kind"] == "overview"]
    assert len(shown) == 2 and "frame at 0.2 s of 1.2 s" in words(blocks)
    assert {s.source["video"]["frame_seconds"] for s in b.sessions.values()} == {0.2, 0.8}
    assert words(look.look(b, [path])).count("frame at") == 4       # no times: spread over the clip
    with pytest.raises(ValueError, match="times applies to video"):
        look.look(b, [menu(tmp_path / "m.png")], times=[1])
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError, match="cannot open video"):
        look.look(b, [str(tmp_path / "broken.mp4")])


# ---------------------------------------------------------------- through the real server

def call(client_name, body, **env):
    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-B", "-m", "vision_lens.server"],
                                       env={"VISION_LENS_STATE": "off", **env})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write, client_info=Implementation(name=client_name, version="1")) as client:
                await client.initialize()
                return await body(client)
    return asyncio.run(run())


def text_of(result):
    return "\n".join(c.text for c in result.content if c.type == "text")


def test_ui_crop_does_not_dismiss_a_candidate(tmp_path):
    b = Workbench()
    look.look(b, [menu(tmp_path / "m.png", washed=True)], profile="ui", question="Are labels legible?")
    sid = next(iter(b.sessions))
    cid, = b.get(sid).candidates
    look.look(b, [sid], boxes=[b.get(sid).candidates[cid]["box"]])
    b.note(sid, None, "Third button has a pale label.")
    assert b.report(sid)["coverage"]["pending_candidates"] == [cid]


def test_ui_captures_over_stdio(ui_captures):
    """A full look without a question leaves the UI unreviewed; the same session then passes or blocks the gate on
    pixel-specific evidence."""
    async def body(client):
        async def invoke(name, **args):
            reply = await client.call_tool(name, args)
            assert not reply.is_error, text_of(reply)
            return text_of(reply) if name == "lens_look" else reply.structured_content

        paths = sorted(ui_captures.glob("*.png"))
        assert len(paths) == 6
        for path in paths:
            bad = path.name.startswith("tracker")
            collapsed = "collapsed" in path.name
            full = path.name.endswith("900p.png")
            text = await invoke("lens_look", images=[str(path)], detail="full", text_lines=0, consumer="codex")
            sid = text.split(" session ")[1].split()[0]
            assert "UI unreviewed" in text
            assert ("1 to judge" in text if full else "none computed" in text or "0 to judge" in text)
            note = dict(session=sid, close=True, observation="Main, Side and Daily tabs do not intersect, 12 px from right."
                        if bad else "The close button sits at the right end of the title bar.")
            if full:
                note["verdicts"] = {"c001": "real: Open the map is grey on a grey button"}
            early = await invoke("lens_note", **note)
            assert early["status"] == "INCOMPLETE" and early["ui_gate"] == "UNREVIEWED"
            assert "question" in " ".join(early["missing"])
            profile = "world-hud" if bad else "ui"
            box = [1338, 182, 1598, 336] if full else [0, 0, 50, 40] if collapsed else [3, 0, 254, 66]
            text = await invoke("lens_look", images=[sid], boxes=[box], profile=profile, text_lines=0,
                                question="Check the title and tabs against the layout and inspect nearby HUD edges.")
            assert all(key in text for key in wb.UI_CHECKS)
            vid = text.split("Pictures below: ")[1].split()[0]
            checks = dict.fromkeys(wb.PROFILES[profile], "pass")
            shallow = await invoke("lens_note", **note, checklist_results=checks)
            assert shallow["status"] == "INCOMPLETE" and "ui_evidence" in " ".join(shallow["missing"])
            if bad:
                checks.update(sprites="fail", containment="n/a" if collapsed else "fail",
                              siblings="n/a" if collapsed else "fail", clearance="fail")
                evidence = dict(sprites="Lock enlarged from 16x15 to a soft 20x19 square",
                                containment="Collapsed lock hides the title frame" if collapsed else
                                "Close icon crosses the title base by two pixels",
                                siblings="Tabs hidden in collapsed state" if collapsed else
                                "Daily well has a doubled bevel beside Side",
                                clearance="Only two pixels between the clock and tracker")
                note["observation"] = "Lock is enlarged and crowded against the clock."
            else:
                checks.update(clearance="n/a")
                evidence = dict(sprites="Close X crisp within one pixel of native size",
                                containment="Title text stays clear of the X at right",
                                siblings="All three tabs share matching bevel heights",
                                clearance="Isolated window crop excludes exterior HUD neighbours")
                note["observation"] = "The window has three level tabs and a compact close icon."
            final = await invoke("lens_note", **note, checklist_results=checks,
                                 ui_evidence={k: f"{vid} {v}" for k, v in evidence.items()})
            assert final["status"] == "COMPLETE" and final["closed"]
            assert final["ui_gate"] == ("BLOCKED" if bad else "PASS")
            assert evidence["siblings"] in final["handoff_markdown"]

    call("codex-mcp-client", body)


def test_ui_evidence_is_specific_and_survives_restart(tmp_path, ui_captures):
    b = Workbench(str(tmp_path))
    path = str(ui_captures / "window-scene.png")
    look.look(b, [path], profile="ui", question="Is the header intact?", checks=[], text_lines=0)
    sid = next(iter(b.sessions))
    b = Workbench(str(tmp_path))
    with pytest.raises(ValueError, match="separate session"):
        look.look(b, [sid], profile="motion-frame")
    with pytest.raises(ValueError, match="20 characters"):
        b.note(sid, None, "x")
    note = "The Garden title bar sits above the tab strip."
    results = dict.fromkeys(wb.PROFILES["ui"], "pass")
    for bad in ["v001 looks good", "v404 This view was never delivered", "v001 11111 22222 333333"]:
        with pytest.raises(ValueError):
            b.note(sid, None, note, checklist_results=results, ui_evidence_by_item={"sprites": bad})
    with pytest.raises(ValueError, match="distinct"):
        b.note(sid, None, note, checklist_results=results,
               ui_evidence_by_item=dict.fromkeys(wb.UI_CHECKS, "v001 Same text for every check"))
    assert not b.get(sid).checklist_results
    evidence = dict(sprites="v001 Close icon has crisp edges", containment="v001 Title stays inside the frame",
                    siblings="v001 All three tabs match in height", clearance="v001 Neighbour HUD outside this crop")
    b.note(sid, None, note, checklist_results=results, ui_evidence_by_item=evidence)
    assert "magnified" in " ".join(b.report(sid)["status_reasons"])
    look.look(b, [sid], boxes=[[3, 0, 254, 60]], checks=[], text_lines=0)
    b.note(sid, None, note, checklist_results={"clearance": "n/a"},
           ui_evidence_by_item={"clearance": "v002 Neighbour HUD outside this crop"})
    assert "magnified" in " ".join(b.report(sid)["status_reasons"])
    b.note(sid, None, note, checklist_results={"sprites": "uncertain"},
           ui_evidence_by_item={"sprites": "v002 Close texture lacks a source reference"})
    assert b.report(sid)["ui_gate"] == "BLOCKED"
    b.note(sid, None, note, checklist_results={"sprites": "pass"},
           ui_evidence_by_item={"sprites": "v002 Close texture has native dimensions"})
    assert Workbench(str(tmp_path)).report(sid)["ui_gate"] == "PASS"
    for ref in (path, sid):
        with pytest.raises(ValueError, match="different question"):
            look.look(b, [ref], question="Is the bottom row clipped?")
    assert b.report(sid)["goal"] == "Is the header intact?"
    assert b.report()["sessions"][0]["ui_gate"] == "PASS"
    b.note(sid, None, note, findings=[dict(box=[0, 0, 32, 32], text="Border uncertain", confidence="uncertain")])
    assert b.report(sid)["ui_gate"] == "BLOCKED"
    assert b.close(sid)["ui_gate"] == "BLOCKED"


@pytest.mark.parametrize("client_name, widest", [("claude-code", 2000), ("codex-mcp-client", 2048), ("other", 1568)])
def test_pictures_fit_the_model_behind_the_client(tmp_path, client_name, widest):
    path = menu(tmp_path / "big.png", size=(3000, 900))

    async def body(client):
        result = await client.call_tool("lens_look", {"images": [path], "detail": "overview"})
        assert not result.is_error, text_of(result)
        return [Image.open(io.BytesIO(base64.b64decode(c.data))).width for c in result.content if c.type == "image"]
    assert 0.95 * widest < max(call(client_name, body)) <= widest


def test_look_then_one_note_over_stdio(tmp_path):
    path = menu(tmp_path / "m.png", washed=True)

    async def body(client):
        looked = await client.call_tool("lens_look", {"images": [path], "question": "labels readable?"})
        assert not looked.is_error, text_of(looked)
        sid, cid = text_of(looked).rsplit("verdicts for ", 1)[1].split(",")[0].split(": ")
        early = await client.call_tool("lens_note", {"session": sid, "observation": "Three buttons, the last label is "
                                                     "nearly invisible.", "close": True})
        assert early.structured_content["status"] == "INCOMPLETE" and early.structured_content["closed"] is False
        assert "close=true" in early.structured_content["next"] and "lens_close" in early.structured_content["next"]
        still_open = (await client.call_tool("lens_report", {})).structured_content["sessions"]
        assert [row["session"] for row in still_open] == [sid]
        done = await client.call_tool("lens_note", {"session": sid, "observation": "The last label is nearly invisible.",
                                                    "verdicts": {cid: "real"}, "close": True})
        assert done.structured_content["status"] == "COMPLETE" and done.structured_content["closed"] is True
        assert "next" not in done.structured_content
        assert "Quit to Desktop" in done.structured_content["handoff_markdown"]
        read = await client.call_tool("lens_ocr", {"session": path, "find": ["Options"]})
        assert 'FOUND "Options"' in text_of(read) and "Quit to Desktop" in text_of(read)
        measured = await client.call_tool("lens_measure", {"image": path, "points": [[0, 0]]})
        assert "#181a20" in text_of(measured)
        same = await client.call_tool("lens_compare", {"session": path, "other_session": path})
        assert "IDENTICAL" in text_of(same)
        relative = await client.call_tool("lens_look", {"images": ["m.png"]})
        assert relative.is_error and "absolute path" in text_of(relative)
    call("claude-code", body)


def test_a_restarted_server_lists_notes_and_closes_what_the_last_one_left_open(tmp_path):
    state = tmp_path / "state"
    paths = [menu(tmp_path / name) for name in ("a.png", "b.png")]

    async def look_at_both(client):
        replies = [await client.call_tool("lens_look", {"images": [path], "checks": []}) for path in paths]
        return [text_of(reply).split(" session ")[1].split()[0] for reply in replies]

    async def finish(client):
        async def invoke(name, **args):
            reply = await client.call_tool(name, args)
            assert not reply.is_error, text_of(reply)
            return reply.structured_content

        listing = await invoke("lens_report")
        assert {row["session"]: row["storage"] for row in listing["sessions"]} == dict.fromkeys(ids, "disk")
        noted = await invoke("lens_note", session=ids[0], close=True, observation=SEEN)
        assert noted["status"] == "COMPLETE" and noted["closed"] is True
        closed = await invoke("lens_close", session=ids[1])
        assert closed["closed"] == ids[1] and closed["storage"] == "disk"
        assert (await invoke("lens_report"))["counts"]["total_unclosed"] == 0

    ids = call("claude-code", look_at_both, VISION_LENS_STATE=str(state))
    assert {p.stem for p in state.iterdir()} == set(ids)
    call("claude-code", finish, VISION_LENS_STATE=str(state))
    assert not list(state.iterdir())


# ---------------------------------------------------------------- native parts, judging ranges, memory at rest

@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160), (1290, 9000), (6000, 800), (5000, 4000), (40, 40)])
@pytest.mark.parametrize("consumer", list(wb.CONSUMERS))
def test_native_parts_cover_every_pixel_within_budget(size, consumer):
    boxes = wb.native_parts(size, consumer)
    assert wb.union_area(boxes) == size[0] * size[1]
    for b in boxes:
        assert wb.choose_scale(b[2] - b[0], b[3] - b[1], 0, 0, None, consumer)[0] >= 1
    if size == (3840, 2160) and consumer != "strict":
        assert len(boxes) <= 4                                        # not two dozen 640 px tiles


def test_several_findings_can_be_judged_in_one_key():
    each = list(Workbench._each_finding({"c001": "real", "c003-c005, c009": "false: greyed on purpose"}))
    assert [c for c, _ in each] == ["c001", "c003", "c004", "c005", "c009"] and each[1][1].startswith("false")
    assert look.id_ranges(["c009", "c003", "c004", "c005", "c001"]) == "c001, c003-c005, c009"


def test_model_memory_is_given_back_and_reading_still_works(tmp_path):
    from vision_lens import server
    from vision_lens.reader import reader
    path = menu(tmp_path / "m.png")
    b = Workbench()
    look.read(b, path)
    assert reader._runs
    server.rest()
    assert not reader._runs and "Options" in look.read(Workbench(), path)


def test_rest_comes_once_per_quiet_spell_and_never_mid_call():
    from vision_lens import server
    rests = []
    idle = server.IdleExit(4, exit_fn=lambda code: None, rest_fn=lambda: rests.append(1), rest_after=0.3)
    idle.begin()
    idle.start()
    time.sleep(1.5)
    assert not rests                                                  # a call is running
    idle.end()
    time.sleep(1.5 + 1.2)
    assert len(rests) == 1
