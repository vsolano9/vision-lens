"""Deterministic lint for one visible UI state, in a common logical pixel space."""
import json
import math
from itertools import combinations
from pathlib import Path

# Fractional layout coordinates accumulate sub-pixel rounding error in edge sums.
EPS = 1e-6


def _fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _number(x):
    return type(x) in (int, float) and abs(x) <= 1e9


def _vector(v, length):
    return isinstance(v, list) and len(v) == length and all(_number(x) for x in v)


def _validate(name, node, nodes):
    fields = {"rect", "uv", "slice", "center", "tolerance", "parent", "allow_overhang", "hud", "tabs", "look"}
    if not isinstance(name, str) or not name or name.strip() != name or not isinstance(node, dict) or node.keys() - fields:
        raise ValueError(f"{name!r}: expected a named node with only {sorted(fields)}")
    if not _vector(node.get("rect"), 4) or min(node["rect"][2:]) <= 0:
        raise ValueError(f"{name}: expected rect [x,y,width,height] with positive size")
    for key in ("parent", "allow_overhang", "hud", "tabs"):
        if key in node and (not isinstance(node[key], str) or not node[key] or node[key].strip() != node[key]):
            raise ValueError(f"{name}: {key} must be a nonempty string")
    if "parent" in node or "allow_overhang" in node:
        if node.get("parent") not in nodes or node["parent"] == name:
            raise ValueError(f"{name}: parent must name another visible node")
    if node.keys() & {"uv", "slice", "center", "tolerance"}:
        uv, borders, tolerance = node.get("uv"), node.get("slice", [0, 0]), node.get("tolerance", 0)
        if not _vector(uv, 2) or min(uv) <= 0 or not _vector(borders, 2) or min(borders) < 0:
            raise ValueError(f"{name}: provide positive uv [w,h] and nonnegative slice [x,y]")
        if any(2 * border >= size for border, size in zip(borders, uv)):
            raise ValueError(f"{name}: slice leaves no source centre")
        center = node.get("center", {})
        if not isinstance(center, dict) or any(
                axis not in ("x", "y") or not borders["xy".index(axis)] or mode not in ("fixed", "tile", "uniform")
                for axis, mode in center.items()):
            raise ValueError(f"{name}: center maps sliced axes x/y to fixed, tile or uniform")
        if not _number(tolerance) or tolerance < 0:
            raise ValueError(f"{name}: invalid pixel tolerance")
    if "tabs" in node or "look" in node:
        look = node.get("look")
        if "tabs" not in node or not isinstance(look, dict) or not look or not all(
                isinstance(k, str) and k.strip() and (isinstance(v, (str, bool)) or _number(v))
                for k, v in look.items()):
            raise ValueError(f"{name}: tabs require a nonempty look object with resolved scalar flags")


def lint(snapshot):
    if not isinstance(snapshot, dict) or set(snapshot) != {"nodes"} or not isinstance(snapshot["nodes"], dict):
        raise ValueError("expected an object containing nodes keyed by visible control name")
    nodes = snapshot["nodes"]
    for name, node in nodes.items():
        _validate(name, node, nodes)
    resolved = set()
    for name in nodes:
        chain = set()
        while name and name not in resolved:
            if name in chain:
                raise ValueError(f"{name}: cyclic parent relationship")
            chain.add(name)
            name = nodes[name].get("parent")
        resolved.update(chain)
    problems = []
    metrics = dict(nodes=len(nodes), sprites=0, containment=0, exceptions=0, hud_pairs=0, tab_pairs=0)

    def issue(what, where, got, want, fix):
        problems.append(dict(what=what, where=where, got=got, want=want, fix=fix))

    groups = {"tabs": {}, "hud": {}}
    for name, node in nodes.items():
        x, y, w, h = node["rect"]
        if "uv" in node:
            metrics["sprites"] += 1
            for axis, actual, native, border in zip("xy", (w, h), node["uv"], node.get("slice", [0, 0])):
                if not border and abs(actual - native) > node.get("tolerance", 0) + EPS:
                    issue("sprite_scale", f"{name}.{axis}", actual, native, "restore native size on this unsliced axis")
                if not border:
                    continue
                source, drawn = native - 2 * border, actual - 2 * border
                mode = node.get("center", {}).get(axis, "fixed")
                if drawn <= EPS:
                    issue("slice_caps", f"{name}.{axis}", actual, f"> {2 * border}", "leave room between fixed borders")
                elif mode == "fixed" and abs(drawn - source) > EPS:
                    issue("slice_center", f"{name}.{axis}", {"span": drawn, "scale": drawn / source}, source,
                          "keep the decorative centre native or fit separate pieces around it")
                elif mode == "tile" and (drawn < source - EPS or abs(math.remainder(drawn, source)) > EPS):
                    issue("partial_tile", f"{name}.{axis}", drawn, f"whole repeats of {source}",
                          "fit an integer number of unscaled tiles")
        if "parent" in node:
            parent = node["parent"]
            px, py, pw, ph = nodes[parent]["rect"]
            metrics["containment"] += 1
            if "allow_overhang" in node:
                metrics["exceptions"] += 1
            elif x < px - EPS or y < py - EPS or x + w > px + pw + EPS or y + h > py + ph + EPS:
                issue("overhang", name, node["rect"], nodes[parent]["rect"], f"fit within {parent} or declare intentional bleed")
        for kind, by_group in groups.items():
            if kind in node:
                by_group.setdefault(node[kind], []).append(name)

    for names in groups["hud"].values():
        for a, b in combinations(names, 2):
            metrics["hud_pairs"] += 1
            x, y, w, h = nodes[a]["rect"]
            u, v, r, s = nodes[b]["rect"]
            gap = math.hypot(max(0, u - x - w, x - u - r), max(0, v - y - h, y - v - s))
            if gap < 6 - EPS:
                issue("hud_clearance", [a, b], gap, 6, "separate visible bounds by at least 6 logical pixels")
    for names in groups["tabs"].values():
        first = nodes[names[0]]["look"]
        for name in names[1:]:
            metrics["tab_pairs"] += 1
            other = nodes[name]["look"]
            if other != first or any(isinstance(v, bool) != isinstance(first[k], bool) for k, v in other.items()):
                issue("tab_look", [names[0], name], other, first, "match resolved text and look flags within the tab set")
    if not any(v for k, v in metrics.items() if k != "nodes"):
        raise ValueError("no checks requested: supply sprites, parents or sibling groups")
    return dict(status="FAIL" if problems else "PASS", did="ui-layout", metrics=metrics, problems=problems)


def command(args):
    try:
        path = Path(args.snapshot).resolve()
        result = lint(json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_fields))
    except (OSError, ValueError) as exc:
        result = dict(status="INVALID", did="ui-layout", metrics={}, problems=[
            dict(what="input", where=args.snapshot, got=str(exc), want="valid UI snapshot",
                 fix="see https://github.com/vsolano9/vision-lens/blob/main/docs/ui-layout.md")])
    args.exit_code = {"PASS": 0, "FAIL": 1, "INVALID": 2}[result["status"]]
    result["report"] = str(Path(args.report).resolve()) if args.report else None
    if args.report:
        with Path(args.report).open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
    print(json.dumps(result))
