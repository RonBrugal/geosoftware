"""Cross-section geometry shared by the desktop calculators. Feet, pcf and psf."""

import itertools
import math
from bisect import bisect_right
from copy import deepcopy

from gui import cad
from soil_profile import SoilColumn
from soil_regions import intervals, material_index

COLORS = ["#E7BF74", "#A5BFD1", "#89BEAB", "#D9957A", "#B4A7D5", "#C7C48A"]
# key, display label, minimum, maximum
FLOW_SOIL = {
    "nu": 0.3,
    "alpha": 0.12,
    "vg_n": 1.6,
    "theta_r": 0.06,
    "theta_s": 0.42,
    "ss": 0.0001,
}
SOIL = [
    ("nu", "Poisson ν", 0, 0.48),
    ("ss", "Storage · 1/ft", 1e-8, 0.1),
    ("alpha", "VG α · 1/ft", 1e-5, 100),
    ("vg_n", "VG n", 1.01, 10),
    ("theta_r", "Residual θ", 0, 0.99),
    ("theta_s", "Saturated θ", 0.01, 1),
    ("k", "Darcy k · ft/day", 1e-6, 1e5),
    ("gamma", "Bulk γ · pcf", 65, 200),
    ("sat", "Saturated γ · pcf", 65, 200),
    ("phi", "Friction φ′ · °", 0, 50),
    ("c", "Cohesion c′ · psf", 0, 100000),
    ("E", "Modulus E · ksf", 0.01, 1e6),
    ("su", "Clay Su · psf", 1, 1e6),
    ("e50", "Clay ε₅₀", 0.0001, 0.2),
    ("e0", "Void ratio e₀", 0.1, 4),
    ("Cc", "Compression Cc", 0.01, 2),
    ("Cv", "Cv · ft²/day", 0.0001, 10),
]
POSITION = ("x", "Station · ft", -1e5, 1e5)
OBJECTS = {
    "footing": [
        POSITION,
        ("width", "Width B · ft", 1, 200),
        ("length", "Length L · ft", 1, 500),
        ("depth", "Embedment · ft", 0, 200),
        ("q", "Gross load · psf", 0, 1e6),
    ],
    "pile": [
        POSITION,
        ("diameter", "Diameter · ft", 0.1, 20),
        ("length", "Length · ft", 1, 500),
        ("shear", "Head shear · lb", 0, 1e7),
    ],
    "wall": [
        POSITION,
        ("height", "Height · ft", 1, 200),
        ("width", "Width · ft", 0.5, 100),
        ("cover", "Front cover · ft", 0, 100),
        ("q", "Surcharge · psf", 0, 1e5),
    ],
    "anchor": [
        ("length", "Bond length · ft", 1, 200),
        ("diameter", "Diameter · in", 1, 24),
        ("angle", "Inclination · °", 0, 60),
        ("code", "Bond soil code", 1, 6),
    ],
    "strip": [
        POSITION,
        ("width", "Width · ft", 0.1, 500),
        ("q", "Slope load · psf", 0, 1e6),
    ],
}


MEMBERS = {
    "pile": {"ea": 900000, "ei": 120000, "spacing": 8},
    "wall": {"ea": 500000, "ei": 42000},
    "anchor": {"ea": 25000, "spacing": 6},
    "footing": {"ea": 500000, "ei": 42000},
}
for kind, spec in MEMBERS.items():
    OBJECTS[kind].append(("ea", "EA · kip", 0.01, 1e9))
    if "ei" in spec:
        OBJECTS[kind].append(("ei", "EI · kip ft²", 0.01, 1e10))
    if "spacing" in spec:
        OBJECTS[kind].append(("spacing", "Spacing · ft", 0.1, 1e4))


def upgrade(s):
    """Add analysis defaults to legacy stages."""
    for d in [s] + [t["state"] for t in s["stages"] if t["state"] is not None]:
        d.setdefault("analysis", cad.options())
        for m in cad.palette(d):
            for k, v in FLOW_SOIL.items():
                m.setdefault(k, v)
        for key in d["enabled"]:
            for k, v in MEMBERS.get(cad.kind(key), {}).items():
                d[key].setdefault(k, v)


def soil(name, kind, bottom, color, gamma=115, sat=125, phi=32, c=0, E=350):
    return {
        "name": name,
        "k": 1.0,
        **FLOW_SOIL,
        "kind": kind,
        "bottom": bottom,
        "color": color,
        "gamma": gamma,
        "sat": sat,
        "phi": phi,
        "c": c,
        "E": E,
        "su": 900,
        "e50": 0.01,
        "e0": 0.9,
        "Cc": 0.3,
        "Cv": 0.05,
    }


def initial_site(example=True):
    site = {
        **cad.defaults(),
        "enabled": {k: example for k in OBJECTS},
        "name": "Terrace study" if example else "Untitled site",
        "x": [0, 25, 45, 65, 90, 120],
        "ground": [22, 22, 32, 42, 42, 42],
        "water": [17, 18, 22, 28, 32, 33],
        "layers": [
            soil("Sandy fill", "sand", [11, 11, 18, 28, 29, 28], 0, c=65),
            soil(
                "Silty clay", "clay", [-3, -2, 3, 10, 12, 10], 1, 110, 120, 24, 160, 180
            ),
            soil("Dense sand", "sand", [-19] * 6, 2, 124, 132, 38, 0, 620),
        ],
        "footing": {"x": 86, "width": 8, "length": 12, "depth": 3, "q": 3000},
        "pile": {"x": 108, "diameter": 1.5, "length": 40, "shear": 15000},
        "wall": {"x": 12, "height": 10, "width": 5, "cover": 2, "q": 0},
        "anchor": {"length": 16, "diameter": 6, "angle": 15, "code": 1},
        "strip": {"x": 72, "width": 10, "q": 350},
        "borings": {"B-1": 96},
    }
    if not example:
        site.update(
            ground=[30] * 6,
            water=[20] * 6,
            layers=[soil("Soil 1", "sand", [-20] * 6, 0)],
        )

    upgrade(site)
    return site


def number(v, low, high, label):
    if type(v) not in (int, float) or not low <= v <= high:
        raise ValueError(f"{label} must be between {low:g} and {high:g}.")


def validate(s):
    _validate_section(s)
    stages = s["stages"]
    if sum(t["state"] is None for t in stages) != 1:
        raise ValueError("Select exactly one active stage.")
    for t in stages:
        if (
            set(t) != {"state", "name"}
            or not isinstance(t["name"], str)
            or not 1 <= len(t["name"].strip()) <= 48
        ):
            raise ValueError("Use a stage name of 1 to 48 characters.")
        state = t["state"]
        if state is not None:
            if (
                "stages" in state
                or "name" in state
                or state["borings"].keys() != s["borings"].keys()
            ):
                raise ValueError("Invalid stored stage or boring IDs.")
            _validate_section(dict(state, stages=[], name=s["name"]))


def _validate_section(s):
    def title(v):
        if not isinstance(v, str) or not v.strip() or len(v) > 60:
            raise ValueError("Use a name of 1 to 60 characters.")

    def fields(obj, keys):
        for k, name, lo, hi in keys:
            number(obj[k], lo, hi, name)

    def line(v):
        if not isinstance(v, list) or len(v) != len(xs):
            raise ValueError("Each boundary needs one elevation at every station.")
        for z in v:
            number(z, -1e5, 1e5, "Elevation")

    title(s["name"])
    if set(s) != set(initial_site()) | set(s["enabled"]):
        raise ValueError("Unexpected site fields.")
    xs = s["x"]
    if not isinstance(xs, list) or not 2 <= len(xs) <= 250:
        raise ValueError("Use 2 to 250 section stations.")
    line(xs)
    if any(b - a < 0.01 for a, b in itertools.pairwise(xs)):
        raise ValueError("Stations must increase by at least 0.01 ft.")
    top = s["ground"]
    line(top)
    line(s["water"])
    if any(w > g for w, g in zip(s["water"], top)):
        raise ValueError("Keep the water table at or below grade.")
    if not isinstance(s["layers"], list) or not 1 <= len(s["layers"]) <= 30:
        raise ValueError("Use 1 to 30 soil layers.")
    for i, lay in enumerate(cad.palette(s)):
        if set(lay) != set(soil("", "sand", [], 0)):
            raise ValueError("Check material fields.")
        title(lay["name"])
        fields(lay, SOIL)
        if lay["theta_r"] >= lay["theta_s"]:
            raise ValueError("Saturated water content must exceed residual.")
        if (
            lay["kind"] not in ("sand", "clay")
            or type(lay["color"]) is not int
            or not 0 <= lay["color"] < len(COLORS)
        ):
            raise ValueError("Check material type and color.")
        if i >= len(s["layers"]):
            if lay["bottom"] != []:
                raise ValueError("Region materials have no bottom profile.")
            continue
        line(lay["bottom"])
        if any(a - b < 0.05 for a, b in zip(top, lay["bottom"])):
            raise ValueError("Layers must stay in order and be at least 0.05 ft thick.")
        top = lay["bottom"]
    enabled = s["enabled"]
    if (
        not isinstance(enabled, dict)
        or not OBJECTS.keys() <= enabled.keys()
        or len(enabled) > 200
        or any(type(x) is not bool for x in enabled.values())
    ):
        raise ValueError("Invalid section object list.")
    if not isinstance(s["targets"], dict) or len(s["targets"]) > 3:
        raise ValueError("Invalid analysis targets.")
    cad.validate_cad(s, number, at)
    for key, item_enabled in enabled.items():
        k = cad.kind(key)
        if k not in OBJECTS or (
            key != k
            and (not key.startswith(k + ":") or not key[len(k) + 1 :].isdigit())
        ):
            raise ValueError("Invalid structure name.")
        if k in ("wall", "anchor"):
            wall = key.replace("anchor", "wall")
            anchor = key.replace("wall", "anchor")
            if (
                wall not in enabled
                or anchor not in enabled
                or (enabled[anchor] and not enabled[wall])
            ):
                raise ValueError("The anchor needs a wall.")
        spec = OBJECTS[k]
        item = s[key]
        if not isinstance(item, dict) or set(item) != {k for k, _, _, _ in spec}:
            raise ValueError("Check section object fields.")
        fields(item, spec)
        if k != "anchor" and item_enabled:
            half = item.get("width", item.get("diameter", 0)) / 2
            number(item["x"], xs[0] + half, xs[-1] - half, key.title() + " center")
        if k == "wall" and item["cover"] >= item["height"]:
            raise ValueError("Front cover must be less than wall height.")
        if k == "anchor" and type(item["code"]) is not int:
            raise ValueError("Use an integer bond soil code.")
    if not isinstance(s["borings"], dict) or not s["borings"]:
        raise ValueError("Keep at least one boring location.")
    for bid, x in s["borings"].items():
        title(bid)
        number(x, xs[0], xs[-1], "Boring station")


def lines(s):
    return [s["ground"], s["water"], *[a["bottom"] for a in s["layers"]]]


def at(s, line, x):
    xs = s["x"]
    j = min(len(xs) - 1, max(1, bisect_right(xs, x)))
    return line[j - 1] + (line[j] - line[j - 1]) * (
        (x - xs[j - 1]) / (xs[j] - xs[j - 1])
    )


def insert_station(s, x):
    number(x, s["x"][0], s["x"][-1], "Station")
    i = bisect_right(s["x"], x)
    for line in lines(s):
        line.insert(i, at(s, line, x))
    s["x"].insert(i, x)
    return i


def split_layer(s, i):
    old = s["layers"][i]
    new = deepcopy(old)
    new.update(
        name=f"Soil {len(s['layers']) + 1}", color=(old["color"] + 1) % len(COLORS)
    )
    top = s["ground"] if i == 0 else s["layers"][i - 1]["bottom"]
    old["bottom"] = [(a + b) / 2 for a, b in zip(top, old["bottom"])]
    s["layers"].insert(i + 1, new)
    for r in s["regions"]:
        if r["material"] > i:
            r["material"] += 1


class Column:
    """Interpolate interfaces at a station, with a semi-infinite basal material."""

    def __init__(self, s, x, gwt=None):
        self.ground = at(s, s["ground"], x)
        self.gwt = self.ground - at(s, s["water"], x) if gwt is None else gwt
        self.layers = s["layers"]
        self.depths = [0.0] + [self.ground - at(s, l["bottom"], x) for l in self.layers]
        if s["regions"]:
            xx = math.nextafter(x, -math.inf) if x == s["x"][-1] else x
            cuts = set(self.depths)
            for r in s["regions"]:
                for pair in intervals(r["points"], xx):
                    for z in pair:
                        d = self.ground - z
                        if 0 < d < self.depths[-1] and all(
                            abs(d - v) > 1e-8 for v in cuts
                        ):
                            cuts.add(d)
            layers, depths = [], [0.0]
            for a, b in itertools.pairwise(sorted(cuts)):
                mid = (a + b) / 2
                idx = material_index(s["regions"], xx, self.ground - mid)
                soil = self.material(mid) if idx is None else cad.palette(s)[idx]
                if layers and layers[-1] is soil:
                    depths[-1] = b
                else:
                    layers.append(soil)
                    depths.append(b)
            # Inclusions stop at the drawn floor. The basal band continues below it.
            if layers[-1] is not self.layers[-1]:
                layers.append(self.layers[-1])
                depths.append(depths[-1])
            self.depths, self.layers = depths, layers
        breaks = sorted(set(self.depths[:-1] + [self.gwt]))
        self.weights = [
            (d, self.material(d)["gamma" if d < self.gwt else "sat"]) for d in breaks
        ]
        self.column = SoilColumn(self.gwt, self.weights[0][1], self.weights)

    def material(self, d):
        return self.layers[bisect_right(self.depths[1:-1], d)]

    def pile_layers(self, length, lateral=False):
        out = []
        for i, lay in enumerate(self.layers):
            # Carry layers below the toe to resolve an exact tip contact.
            dz = self.depths[i + 1] - self.depths[i]
            if i == len(self.layers) - 1:
                dz = max(dz, length - self.depths[i] + 1)
            clay = lay["kind"] == "clay"
            a = {
                "thickness": dz,
                "gamma": lay["gamma"],
                "gamma_sat": lay["sat"],
                "c": lay["su"] if clay else 0,
                "phi": 0 if clay else lay["phi"],
            }
            if not clay and lay["phi"] < 1:
                raise ValueError(
                    "Provide sand friction ≥ 1° or select a clay pile model."
                )
            if lateral:
                a.update(
                    model="soft_clay" if clay else "api_sand", epsilon50=lay["e50"]
                )
            else:
                a.update(kind=lay["kind"])
            out.append(a)
        return out


def slope_datum(s):
    # Translate the lowest point to the solver's toe datum. Orient downhill to the left.
    z = min(s["ground"])
    h = max(s["ground"]) - z
    if h < 1:
        raise ValueError(
            "Slope stability needs at least 1 ft of relief. Edit the ground line."
        )
    crest = max(s["ground"])
    peaks = [i for i, v in enumerate(s["ground"]) if v == crest]
    toes = [i for i, v in enumerate(s["ground"]) if v == z]
    dist, i, j = min((abs(s["x"][i] - s["x"][j]), i, j) for i in toes for j in peaks)
    sign = 1 if j > i else -1

    return s["x"][i], z, sign, h, dist


def slope_inputs(s):
    origin, z, sign, h, dist = slope_datum(s)

    def station(x):
        return (x - origin) * sign

    def coords(line):
        return sorted((station(x), v - z) for x, v in zip(s["x"], line))

    angle = math.degrees(math.atan2(h, dist))
    layers = []
    for k, l in enumerate(s["layers"]):
        d = {"gamma": l["gamma"], "gamma_sat": l["sat"], "phi": l["phi"], "c": l["c"]}
        if k + 1 < len(s["layers"]):
            d["boundary"] = coords(l["bottom"])
        else:
            d["bottom_elev"] = min(coords(l["bottom"]), key=lambda p: p[1])[1]
        layers.append(d)
    loads = []
    ponds = []
    for key, on in s["enabled"].items():
        if cad.kind(key) == "strip" and on and s[key]["q"]:
            q = s[key]
            x = station(q["x"])
            loads.append((x - q["width"] / 2, x + q["width"] / 2, q["q"]))
    for bc in s["conditions"]:
        a, b = sorted((station(bc["left"]), station(bc["right"])))
        if bc["kind"] == "load":
            loads.append((a, b, *[bc["value"], bc["end"]][::sign]))
        if bc["kind"] == "pond":
            ponds.append((a, b, bc["value"] - z))
    regions = []
    for r in s["regions"]:
        m = cad.palette(s)[r["material"]]
        regions.append(
            {
                "points": [[station(x), y - z] for x, y in r["points"]],
                "soil": {
                    "gamma": m["gamma"],
                    "gamma_sat": m["sat"],
                    "phi": m["phi"],
                    "c": m["c"],
                },
            }
        )
    advanced = {
        "ground": coords(s["ground"]),
        "water_line": coords(s["water"]),
        "layers": layers,
        "surcharges": loads,
        "ponds": ponds,
        "regions": regions,
    }
    return (
        {
            "slope_height": h,
            "slope_angle_deg": angle,
            "water": "line",
            "gwt_depth": 0,
            "gamma": layers[0]["gamma"],
            "gamma_sat": layers[0]["gamma_sat"],
            "phi": layers[0]["phi"],
            "cohesion": layers[0]["c"],
        },
        advanced,
        (
            f"Toe at X {origin:g}, EL {z:g} ft. {'Mirrored. ' if sign < 0 else ''}"
            "Bands, regions, water line, strips, loads and ponds. Structures and Darcy flow are separate. Check slice resolution."
        ),
    )


ANALYSIS_OBJECT = {
    "BearingPanel": "footing",
    "SettlementPanel": "footing",
    "FootingSettlementPanel": "footing",
    "ConsolidationPanel": "footing",
    "PileCapacityPanel": "pile",
    "LateralPilePanel": "pile",
    "WallPanel": "wall",
    "LateralPanel": "wall",
    "LogSpiralPanel": "wall",
    "TiebackPanel": "anchor",
}


def selected_site(s):
    out = dict(s, enabled=s["enabled"].copy())
    for k in ("footing", "pile", "wall", "anchor"):
        chosen = cad.target(s, k)
        out[k] = s[chosen]
        out["enabled"][k] = s["enabled"][chosen]
    return out


def analysis_inputs(s, key):
    """Return form fields, structured data and the extent of the transfer."""
    validate(s)
    if key == "SlopePanel":
        return slope_inputs(s)
    s = selected_site(s)
    required = ANALYSIS_OBJECT.get(key)
    if required and not s["enabled"][required]:
        raise ValueError(
            f"Enable the {required} analysis target in Site model › Objects or select another instance."
        )
    f, p, w, a = [s[k] for k in ("footing", "pile", "wall", "anchor")]
    B, L, D, q = f["width"], f["length"], f["depth"], f["q"]
    col = Column(s, f["x"] if required == "footing" else s["x"][0])
    base = col.material(D)
    start = f"Footing at {f['x']:g} ft · "
    if key == "BearingPanel":
        return (
            {
                "foundation_width": B,
                "foundation_length": L,
                "foundation_depth": D,
                "vertical_load": q * B * L,
                "unit_weight": base["gamma"],
                "gamma_sat": base["sat"],
                "friction_angle": base["phi"],
                "cohesion": base["c"],
                "gwt_depth": col.gwt,
            },
            None,
            start
            + f"Uniform bearing soil from {base['name']} at base. Gross q × area. Check inclinations.",
        )
    if key == "FootingSettlementPanel":
        return (
            {
                "footing_shape": "rectangular",
                "footing_width": B,
                "footing_length": L,
                "footing_depth": D,
                "gross_pressure": q,
                "gwt_depth": col.gwt,
            },
            None,
            start
            + "Gross pressure and local water. Select representative sand SPT data for stiffness.",
        )
    if key in ("ConsolidationPanel", "SettlementPanel"):
        net = q - col.column.stresses(D)[0]
        if net < 0:
            raise ValueError(
                "Gross footing pressure is below excavated overburden. Check the load."
            )
        if key == "SettlementPanel":
            return (
                {
                    "width": B,
                    "length": L,
                    "depth": D,
                    "uniform_load": net,
                    "modulus": base["E"],
                    "radius": B / 2,
                },
                None,
                (
                    start
                    + "Net q after excavation. Flexible uses selected SPT. Rigid uses base E and ignores embedment. Circle uses B as diameter."
                ),
            )
        for i, lay in enumerate(col.layers):
            top, bottom = col.depths[i : i + 2]
            if lay["kind"] == "clay" and bottom > D:
                top = max(top, D)
                gamma = col.column.stresses(top)[0] / top if top else lay["gamma"]
                return (
                    {
                        "clay_top_depth": top,
                        "clay_thickness": bottom - top,
                        "gamma_clay": lay["gamma"],
                        "gamma_above": gamma,
                        "gwt_depth": col.gwt,
                        "load_type": "footing",
                        "Cv": lay["Cv"],
                        "Cc": lay["Cc"],
                        "e0": lay["e0"],
                        "applied_pressure": net,
                        "footing_B": B,
                        "footing_L": L,
                        "footing_depth": D,
                    },
                    None,
                    start
                    + f"First clay below base ({lay['name']}) to drawn bottom. Single bulk clay weight. Check drainage.",
                )
        raise ValueError("No clay below footing. Select a clay material in Site model.")
    if key in ("PileCapacityPanel", "LateralPilePanel"):
        lat = key == "LateralPilePanel"
        col = Column(s, p["x"])
        args = {
            "source": "manual" if lat else "layers",
            "water": "depth",
            "gwt_depth": col.gwt,
            "pile_diameter": p["diameter"],
        }
        if lat:
            args.update(pile_length=p["length"], free_length=0, lateral_load=p["shear"])
        else:
            args.update(embedded_length=p["length"], head_depth=0, shape="circular")
        msg = f"Pile at {p['x']:g} ft · Sand uses φ′ only, clay uses Su. "
        if lat:
            msg += "API sand / Matlock soft clay. Check p-y laws. "
        if p["length"] > col.depths[-1]:
            msg += "Toe below section. Last layer extrapolated."
        return args, col.pile_layers(p["length"], lat), msg
    if key == "LiquefactionPanel":
        return (
            {},
            None,
            "Water and bulk weight profile at the selected boring. Check sample classifications and earthquake demand.",
        )
    if key == "TiebackPanel":
        return (
            {
                "bond_length": a["length"],
                "bond_diameter": a["diameter"],
                "inclination_deg": a["angle"],
                "soil_type": a["code"],
            },
            None,
            "Anchor dimensions and assigned bond code. Confirm bond material and tendon properties independently.",
        )
    col = Column(s, w["x"])
    fill = col.layers[0]
    h = w["height"]
    start = f"Wall at {w['x']:g} ft · "
    if key in ("LateralPanel", "LogSpiralPanel"):
        args = {
            "wall_height": h,
            "gamma": fill["gamma"],
            "phi": fill["phi"],
            "cohesion": fill["c"],
        }
        args["uniform_q" if key == "LateralPanel" else "surcharge"] = w["q"]
        return (
            args,
            None,
            start
            + "Uniform surface soil. Check water separately. "
            + (
                "Wall surcharge applies only in FHWA mode."
                if key == "LateralPanel"
                else "Dry passive wedge."
            ),
        )
    if key == "WallPanel":
        b = col.material(h)
        heel = max(0, h - col.gwt)
        toe = min(heel, w["cover"])
        front = col.material(h - w["cover"])
        return (
            {
                "units": "US",
                "height": h,
                "width": w["width"],
                "depth": w["cover"],
                "q": w["q"],
                "fill": fill["gamma"],
                "sat": fill["sat"],
                "phi": fill["phi"],
                "front": front["gamma"],
                "front_sat": front["sat"],
                "front_phi": front["phi"],
                "effective": b["gamma"],
                "soil_phi": b["phi"],
                "soil_sat": b["sat"],
                "cohesion": b["c"],
                "water": "linear" if heel else "",
                "heel_head": heel,
                "toe_head": toe,
                "water_weight": 62.4,
            },
            None,
            start
            + (
                "Level grades. Rear water at wall center, front head capped at cover. Verify drainage, friction and base geometry."
            ),
        )
    raise ValueError("No site inputs for this calculator.")
