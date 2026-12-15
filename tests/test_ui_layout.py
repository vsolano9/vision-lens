import json
import subprocess
import sys
from pathlib import Path

import pytest

from vision_lens.ui_layout import lint

FIXTURES = Path(__file__).parent / "fixtures"


def test_a_crowded_tracker_fails_every_check():
    problems = lint(json.loads((FIXTURES / "ui-layout-fail.json").read_text()))["problems"]
    assert [(p["where"], p["got"], p["want"]) for p in problems if p["what"] == "sprite_scale"] == [
        ("lock.x", 24, 16), ("lock.y", 24, 15), ("tab_housing.y", 34, 20), ("tab_main.y", 30, 18),
        ("tab_side.y", 30, 18)]
    assert [p["what"] for p in problems if p["what"] != "sprite_scale"] == [
        "overhang", "slice_center", "slice_center", "slice_center", "hud_clearance", "tab_look"]
    assert problems[-2]["got"] == 2


def test_a_clean_window_and_opt_in():
    snapshot = json.loads((FIXTURES / "ui-layout-pass.json").read_text())
    assert lint(snapshot)["problems"] == []
    button = snapshot["nodes"]["close"]
    button["rect"][0] = -1
    assert lint(snapshot)["problems"][0]["what"] == "overhang"
    button["allow_overhang"] = "Decorative bleed"
    assert lint(snapshot)["metrics"]["exceptions"] == 1 and not lint(snapshot)["problems"]
    del button["tolerance"]
    assert lint(snapshot)["problems"][0]["where"] == "close.y"


@pytest.mark.parametrize("x,y,ok", [(2, 2, False), (10, 0, False), (15.99, 0, False), (0, 16, True),
                                    (-16, 0, True), (14, 14, False), (14, 15, True)])
def test_hud_distance(x, y, ok):
    result = lint({"nodes": {"a": {"rect": [0, 0, 10, 10], "hud": "hud"},
                             "b": {"rect": [x, y, 10, 10], "hud": "hud"}}})
    assert (result["status"] == "PASS") == ok


@pytest.mark.parametrize("extra", [{"uv": [0, 1]}, {"uv": [16, 15], "slice": [8, 0]}, {"slice": [0, 0]},
                                    {"parent": "gone"}, {"tabs": "t"}, {"look": {}}, {"allow_overhang": True},
                                    {"uv": [True, 1]}, {"uV": [10, 10]}, {"uv": [float("nan"), 1]}, {}])
def test_bad_data_cannot_pass(extra):
    with pytest.raises(ValueError):
        lint({"nodes": {"button": {"rect": [0, 0, 10, 10], **extra}}})


def test_valid_sliced_axis_and_caps():
    node = {"rect": [0, 0, 16, 100], "uv": [16, 15], "slice": [0, 4], "center": {"y": "uniform"}}
    snapshot = {"nodes": {"strip": node}}
    assert not lint(snapshot)["problems"]
    node["rect"][2:] = [18, 7]
    assert [p["what"] for p in lint(snapshot)["problems"]] == ["sprite_scale", "slice_caps"]


def test_a_divider_is_art_even_at_an_integer_scale():
    snapshot = json.loads((FIXTURES / "ui-layout-divider.json").read_text())
    problem, = lint(snapshot)["problems"]
    assert problem["what"] == "slice_center" and problem["where"] == "tab_housing.x"
    assert problem["got"] == {"span": 10, "scale": 5} and problem["want"] == 2
    housing = snapshot["nodes"]["tab_housing"]
    housing["rect"][2] = 128
    assert not lint(snapshot)["problems"]
    housing["rect"][2] = 126
    assert lint(snapshot)["problems"][0]["what"] == "slice_caps"


def test_only_declared_repeatable_or_uniform_centers_can_resize():
    strip = {"rect": [0, 0, 20, 10], "uv": [12, 10], "slice": [4, 0]}
    snapshot = {"nodes": {"strip": strip}}
    assert lint(snapshot)["problems"][0]["what"] == "slice_center"
    strip["center"] = {"x": "tile"}
    assert not lint(snapshot)["problems"]
    strip["rect"][2] = 21
    assert lint(snapshot)["problems"][0]["what"] == "partial_tile"
    strip["center"] = {"x": "uniform"}
    assert not lint(snapshot)["problems"]
    for bad in [{"y": "tile"}, {"x": "stretch"}, "fixed"]:
        strip["center"] = bad
        with pytest.raises(ValueError, match="center"):
            lint(snapshot)


def test_fractional_edges_and_invalid_groups():
    nodes = {"a": {"rect": [0.2, 0, 0.4, 10], "hud": "h"},
             "b": {"rect": [6.6, 0, 1, 10], "hud": "h"},
             "p": {"rect": [0, 0, 0.3, 10]},
             "c": {"rect": [0.1, 0, 0.2, 10], "parent": "p"}}
    assert lint({"nodes": nodes})["status"] == "PASS"
    nodes["b"]["hud"] = "h "
    with pytest.raises(ValueError, match="hud"):
        lint({"nodes": nodes})
    nodes["b"]["hud"] = "h"
    nodes["p"]["parent"] = "c"
    with pytest.raises(ValueError, match="cyclic"):
        lint({"nodes": nodes})


def test_cli(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"nodes": {}, "nodes": {}}')
    for code, path in enumerate([FIXTURES / "ui-layout-pass.json", FIXTURES / "ui-layout-fail.json", duplicate]):
        report = tmp_path / f"{code}.json"
        p = subprocess.run([sys.executable, "-B", "-m", "vision_lens.lens", "ui-layout", str(path),
                            "--report", str(report)], capture_output=True, text=True)
        assert p.returncode == code, p.stderr
        assert json.loads(p.stdout) == json.loads(report.read_text())
