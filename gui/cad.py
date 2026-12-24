"""Stage snapshots, structure instances, region assignments and surface conditions."""

from copy import deepcopy
from itertools import count

from soil_regions import edges, validate_polygon

CONDITIONS = {
    "load": ("Surface load", "Left · psf", "Right · psf"),
    "pond": ("Pond", "Pool EL · ft", None),
    "head": ("Fixed head", "Total head · ft", None),
    "flux": ("Recharge", "Inflow · ft/day", None),
}


def options():
    return {
        "flow": "line",
        "days": 1.0,
        "steps": 2,
        "mesh": 30,
        "plastic": False,
        "interaction": True,
        "coupled": True,
    }


def defaults():
    return {
        "analysis": options(),
        "regions": [],
        "conditions": [],
        "materials": [],
        "targets": {},
        "stages": [{"name": "Existing ground", "state": None}],
    }


def stage_index(s):
    return next(i for i, d in enumerate(s["stages"]) if d["state"] is None)


def switch(s, i):
    j = stage_index(s)
    if i == j:
        return
    stages = s["stages"]
    stages[j]["state"] = {k: v for k, v in s.items() if k not in ("name", "stages")}
    state = stages[i]["state"]
    stages[i]["state"] = None
    name = s["name"]
    s.clear()
    s.update(state, name=name, stages=stages)


def advance(s):
    i = stage_index(s)
    old = s["stages"][i]
    old["state"] = deepcopy({k: v for k, v in s.items() if k not in ("name", "stages")})
    names = {d["name"] for d in s["stages"]}
    name = next(f"Stage {n}" for n in count(i + 2) if f"Stage {n}" not in names)
    s["stages"].insert(i + 1, {"name": name, "state": None})


def sync_borings(s):
    for d in s["stages"]:
        t = d["state"]
        if t is not None:
            t["borings"] = {
                k: t["borings"].get(k, min(t["x"][-1], max(t["x"][0], x)))
                for k, x in s["borings"].items()
            }


def kind(key):
    return key.split(":")[0]


def title(key):
    return key.replace(":", " ").title()


def target(s, k):
    if k == "anchor":
        return target(s, "wall").replace("wall", "anchor")
    return s["targets"].get(k, k)


def duplicate(s, key):
    k = kind(key)
    if k == "anchor":
        key = key.replace("anchor", "wall")
        k = "wall"
    new = next(f"{k}:{n}" for n in count(2) if f"{k}:{n}" not in s["enabled"])
    obj = s[new] = deepcopy(s[key])
    span = obj.get("width", obj.get("diameter"))
    lo, hi = s["x"][0] + span / 2, s["x"][-1] - span / 2
    step = max(span + 3, 10)
    obj["x"] = next(
        (a for a in (obj["x"] + step, obj["x"] - step, (lo + hi) / 2) if lo <= a <= hi),
        lo,
    )
    s["enabled"][new] = True
    if k == "wall":
        old = key.replace("wall", "anchor")
        a = new.replace("wall", "anchor")
        s[a] = deepcopy(s[old])
        s["enabled"][a] = s["enabled"][old]
    if k != "strip":
        s["targets"][k] = new
    return new


def remove_copy(s, key):
    if ":" not in key:
        raise ValueError("Disable the original object instead.")
    key = key.replace("anchor", "wall")
    if target(s, kind(key)) == key:
        s["targets"].pop(kind(key))
    for k in [key] + ([key.replace("wall", "anchor")] if kind(key) == "wall" else []):
        del s[k], s["enabled"][k]


def palette(s):
    return s["layers"] + s["materials"]


def validate_cad(s, number, at):
    a = s["analysis"]
    if (
        not isinstance(a, dict)
        or a.keys() != options().keys()
        or a["flow"] not in ("line", "darcy", "steady", "transient")
        or type(a["mesh"]) is not int
        or a["mesh"] not in (16, 30, 60, 120)
        or type(a["steps"]) is not int
        or any(type(a[k]) is not bool for k in ("plastic", "interaction", "coupled"))
    ):
        raise ValueError("Invalid stage analysis options.")
    number(a["steps"], 1, 100, "Stage steps")
    number(a["days"], 0.00001, 1e6, "Duration")
    for k, v in s["targets"].items():
        if (
            k not in ("footing", "pile", "wall")
            or v not in s["enabled"]
            or kind(v) != k
        ):
            raise ValueError("Unknown analysis target.")
    for key in ("conditions", "regions", "materials", "stages"):
        if not isinstance(s[key], list) or len(s[key]) > 100:
            raise ValueError(f"Use at most 100 {key}.")
    for r in s["regions"]:
        if (
            set(r) != {"points", "material"}
            or type(r["material"]) is not int
            or not 0 <= r["material"] < len(palette(s))
        ):
            raise ValueError("Select a material for each region.")
        validate_polygon(r["points"])
        for (a, y), (b, z) in edges(r["points"]):
            number(a, s["x"][0], s["x"][-1], "Region station")
            # A straight edge may emerge above a concave grade between its vertices.
            for x in [a] + [v for v in s["x"] if min(a, b) < v < max(a, b)]:
                el = y if a == b else y + (z - y) * (x - a) / (b - a)
                number(
                    el,
                    at(s, s["layers"][-1]["bottom"], x) - 1e-8,
                    at(s, s["ground"], x) + 1e-8,
                    "Region elevation",
                )
    spans = {"pond": [], "head": []}
    for b in s["conditions"]:
        k = b["kind"]
        if k not in CONDITIONS or set(b) != {"kind", "left", "right", "value", "end"}:
            raise ValueError("Invalid boundary condition.")
        number(b["left"], s["x"][0], s["x"][-1], "Left station")
        number(b["right"], b["left"] + 0.01, s["x"][-1], "Right station")
        number(b["value"], 0 if k == "load" else -1e5, 1e6, CONDITIONS[k][1])
        number(b["end"], 0, 1e6, "End pressure")
        if k in spans:
            for a, c in spans[k]:
                if (
                    b["left"] < c
                    and b["right"] > a
                    or k == "head"
                    and (b["left"] == c or b["right"] == a)
                ):
                    raise ValueError("Separate overlapping ponds or fixed heads.")
            spans[k].append((b["left"], b["right"]))
