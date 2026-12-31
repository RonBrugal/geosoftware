"""Stage snapshots, structure instances, region assignments and surface conditions."""

from copy import deepcopy
from itertools import count

from soil_regions import edges, validate_polygon

LAWS = [
    ("Elastic", False),
    ("Drucker–Prager", True),
    ("Mohr–Coulomb", "mc"),
    ("Modified Cam-Clay", "mcc"),
    ("Hardening soil", "hs"),
    ("Hardening soil · small strain", "hss"),
    ("Soft soil", "soft"),
    ("Soft soil · creep", "ssc"),
    ("Anisotropic clay · ADP", "adp"),
    ("Cyclic sand", "cyclic"),
    ("Sekiguchi–Ohta", "so"),
    ("Sekiguchi–Ohta · creep", "sov"),
    ("Ageing concrete", "concrete"),
    ("Kelvin creep", "creep"),
    ("Hoek–Brown", "hb"),
    ("Jointed rock", "joint"),
    ("Undrained Su", "su"),
]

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
        "initial": "gravity",
        "k0": 0.5,
        "weight": True,
        "left": "x",
        "right": "x",
        "base": "xy",
        "top": "free",
        "drain": "top",
        "ramp": 1.0,
        "order": 1,
        "adapt": 0,
        "retries": 0,
        "radial": False,
        "finite": False,
        "thermal": "off",
        "temp": 10.0,
        "temp_top": 10.0,
        "temp_base": 10.0,
        "water_expansion": 0.0,
        "dynamic": False,
        "seconds": 1.0,
        "frequency": 1.0,
        "accel": 0.0,
        "axis": "x",
        "alpha_mass": 0.0,
        "beta_stiff": 0.0,
        "viscous": "none",
        "motion": [],
        "motion_secondary": [],
        "drains": [],
        "reinforcement": [],
        "top_shift": 0.0,
        "suction": False,
        "change_k": False,
        "tolerance": 0.025,
        "iterations": 800,
        "confirm_flow": False,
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
        or a["flow"] not in ("line", "darcy", "steady", "transient", "richards_biot")
        or type(a["mesh"]) is not int
        or a["mesh"] not in (16, 30, 60, 120)
        or type(a["steps"]) is not int
        or type(a["coupled"]) is not bool
        or type(a["weight"]) is not bool
        or not (
            type(a["plastic"]) is bool
            or isinstance(a["plastic"], str)
            and a["plastic"] in [v for _, v in LAWS] + ["mixed"]
        )
        or not (type(a["interaction"]) is bool or a["interaction"] == "contact")
        or a["initial"] not in ("gravity", "k0", "zero")
        or any(
            a[k] not in ("free", "x", "y", "xy")
            for k in ("left", "right", "base", "top")
        )
        or a["drain"] not in ("top", "base", "both", "sides", "all", "sealed")
        or type(a["order"]) is not int
        or a["order"] not in (1, 2, 4)
        or any(
            type(a[k]) is not bool
            for k in ("radial", "finite", "dynamic", "suction", "change_k")
        )
        or a["thermal"] not in ("off", "steady", "transient", "advection", "freezing")
        or a["axis"] not in ("x", "y")
        or a["viscous"] not in ("none", "sides", "base", "both", "free_field")
        or type(a["retries"]) is not int
        or not 0 <= a["retries"] <= 5
        or type(a["adapt"]) is not int
        or not 0 <= a["adapt"] <= 2
        or type(a["confirm_flow"]) is not bool
        or type(a["iterations"]) is not int
    ):
        raise ValueError("Invalid stage analysis options.")
    number(a["steps"], 1, 20000, "Stage steps")
    for k in ("temp", "temp_top", "temp_base"):
        number(a[k], -273, 1000, k)
    number(a["water_expansion"], 0, 10000, "Fluid thermal expansion")
    number(a["top_shift"], -1000, 1000, "Top displacement")
    number(a["seconds"], 1e-6, 1e5, "Dynamic duration")
    number(a["frequency"], 0, 1e5, "Frequency")
    number(a["accel"], -100, 100, "Acceleration")
    number(a["alpha_mass"], 0, 1e5, "Mass damping")
    number(a["beta_stiff"], 0, 1e5, "Stiffness damping")
    if not isinstance(a["motion"], list) or len(a["motion"]) not in (0, a["steps"] + 1):
        raise ValueError(
            "Acceleration record must contain steps + 1 equally spaced samples."
        )
    for v in a["motion"]:
        number(v, -100, 100, "Motion in g")
    if not isinstance(a["reinforcement"], list):
        raise TypeError("Reinforcement must be a list.")
    if not isinstance(a["motion_secondary"], list) or len(
        a["motion_secondary"]
    ) not in (0, a["steps"] + 1):
        raise ValueError("The second acceleration record needs steps + 1 samples.")
    for v in a["motion_secondary"]:
        number(v, -100, 100, "Second motion in g")
    if not isinstance(a["drains"], list) or len(a["drains"]) > 200:
        raise ValueError("Use a list of at most 200 vertical drains.")
    for drain in a["drains"]:
        if not isinstance(drain, list) or len(drain) != 4:
            raise ValueError(
                "Use station, lower and upper elevation and fixed total head for each drain."
            )
        x, low, high, head = drain
        number(x, s["x"][0], s["x"][-1], "Drain station")
        number(
            low,
            at(s, s["layers"][-1]["bottom"], x),
            at(s, s["ground"], x),
            "Drain bottom",
        )
        number(high, low, at(s, s["ground"], x), "Drain top")
        number(head, -1e6, 1e6, "Internal head")
    names = set()
    for bar in a["reinforcement"]:
        if (
            not isinstance(bar, dict)
            or set(bar) - {"bond_stiffness", "bond_strength"}
            != {"points", "EA", "capacity", "prestress", "name"}
            or not isinstance(bar["name"], str)
            or not bar["name"].strip()
            or bar["name"] in names
        ):
            raise ValueError("Define uniquely named reinforcement.")
        names.add(bar["name"])
        if "bond_stiffness" in bar or "bond_strength" in bar:
            for key in ("bond_stiffness", "bond_strength"):
                number(bar.get(key), 1e-10, 1e15, key)
        number(bar["EA"], 1e-6, 1e13, "Reinforcement EA")
        number(bar["capacity"], 1e-6, 1e12, "Tensile capacity")
        number(bar["prestress"], 0, bar["capacity"], "Prestress")
        if not isinstance(bar["points"], list) or not 2 <= len(bar["points"]) <= 2000:
            raise ValueError("Use 2 to 2000 reinforcement points.")
        prev = None
        for point in bar["points"]:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Reinforcement points must be coordinate pairs.")
            x, y = point
            number(x, s["x"][0], s["x"][-1], "Tie station")
            number(
                y,
                at(s, s["layers"][-1]["bottom"], x),
                at(s, s["ground"], x),
                "Tie elevation",
            )
            if prev is not None and (x - prev[0]) ** 2 + (y - prev[1]) ** 2 < 1e-12:
                raise ValueError("Coincident reinforcement points.")
            prev = point
    number(a["iterations"], 20, 16000, "SSR iterations")
    number(a["tolerance"], 0.002, 0.1, "Factor tolerance")
    number(a["k0"], 0, 5, "K₀")
    number(a["ramp"], 0, 1, "Ramp fraction")
    number(a["days"], 1e-9, 1e6, "Duration")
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
