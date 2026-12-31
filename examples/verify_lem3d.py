"""Public Slide3 and DeepEX slope examples. Run from the project root with
OPENBLAS_NUM_THREADS=1 python -m examples.verify_lem3d --jobs 4
"""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from examples.lem3d_cases import pile_fan, swept, zones
from examples.verify_fem3d_horizons import horizon_inputs
from examples.verify_fem3d_limits import profiles
from examples.verify_fem3d_profiles import CASES, DATA, SCALE, ZONES
from examples.verify_fem3d_terrain import dams
from lem3d import Ellipsoid, Grid, InvalidSurface, search, search_plan, section
from lem3d_geometry import loft

HERE = Path(__file__).parent
OUT = HERE / "lem3d"
REFERENCES = json.loads((OUT / "references.json").read_text())
WIDTH = (
    [0]
    + [50] * 6
    + [
        64,
        66,
        66,
        96,
        96,
        200,
        200,
        40,
        40,
        40,
        40,
        10,
        100,
        200,
        60,
        50,
        80,
        80,
        80,
        80,
        140,
        140,
        700,
        255,
        255,
        1241,
        1241,
        240,
        240,
        280,
        280,
    ]
)
SPHERES = {1, 3, 5, 8, 10, 27, 29, 30, 32, 34, 36}
SECTIONS = {}
for group, ids, _, note, kw in profiles():
    for i in ids:
        key = {"2D-Extruded": "E", "2D-Swept": "S", "3D": "D"}[group] + str(i)
        SECTIONS[key] = (note, kw)


def plane(x0, z0, slope):
    return lambda x, y: (z0 + (x - x0) * slope, slope, 0.0)


def deep(case, n):
    i = int(case[1])
    reverse = case[-1] == "R"
    opts = dict(SECTIONS["E3" if i == 4 else "E1"][1])
    params = {"family": "cylinder"}
    scope = "section"
    note = [
        "dry ACADS",
        "crack depth from printed formula and table",
        "piezometric line, loaded, composite seam search",
        "three soils, half-sine",
    ][i - 1]
    if i == 2:
        opts["materials"] = [(3, 10, 20)]
        s = math.sin(math.radians(10))
        params["crack"] = 6 / (20 * math.sqrt((1 - s) / (1 + s)))
        scope = "conflicting inputs"
    if i == 4:
        opts["materials"] = opts["materials"][:2] + [(7.2, 20, 19)]
    if i == 3:
        soil = (28.5, 20, 18.84)
        opts = {
            "surface": SECTIONS["E7"][1]["surface"],
            "materials": [soil, (0, 10, 18.84), soil],
            "base": 15,
            "layers": [[(20, 18.88), (84, 36.8)], [(20, 18.26), (84, 36.2)]],
            "water": [
                (20, 27.75),
                (43, 27.75),
                (49, 29.8),
                (60, 34),
                (66, 35.8),
                (74, 37.6),
                (80, 38.4),
                (84, 38.4),
            ],
        }

        def load(x, y):
            u = 104 - x if reverse else x
            return np.where(
                (23 <= u) & (u <= 43),
                20,
                np.where((70 <= u) & (u <= 80), 20 + 2 * (u - 70), 0),
            )

        opts["load"] = load
        params["floor"] = plane(
            84 if reverse else 20, 18.57, -0.28 if reverse else 0.28
        )
    if reverse:

        def flip(points):
            return [(-x, z) for x, z in points[::-1]]

        # Reflect around the midpoint so the strip coordinates stay in bounds.
        span = opts["surface"][0][0] + opts["surface"][-1][0]

        def mirror(points):
            return [(span + x, z) for x, z in flip(points)]

        for name in ("surface", "water"):
            if name in opts:
                opts[name] = mirror(opts[name])
        opts["layers"] = [mirror(p) for p in opts.get("layers", [])]
    return section(**opts, width=1, shape=(n * 3, 1)), params, scope, note


def terrain(i, shape):
    if i == 1:
        # Local x along the valley, y across it.
        def top(x, y):
            return np.maximum(
                np.interp(y, [95, 145, 215, 265], [100, 75, 75, 100]),
                np.interp(
                    x,
                    [47.5, 73.5, 97.5, 102.5, 132.5, 177.5],
                    [75, 87, 100, 100, 90, 75],
                ),
            )

        def core(x, y):
            return np.interp(x, [73.5, 97.5, 102.5, 132.5], [75, 100, 100, 75])

        return Grid.build(
            (0, 225, 0, 360),
            shape,
            top,
            [(70, 0, 18.15), (10, 35, 18.15), (35, 15, 18.15), (150, 45, 21.58)],
            [lambda x, y: np.where(x <= 102.5, top(x, y), core(x, y)), core, 75],
            70,
            lambda x, y: np.interp(x, [47.5, 117.5], [75, 97]),
        ), "reconstructed valley and assumed zone transitions"
    if i == 13:
        data = np.loadtxt(
            HERE / "fem3d_review/catchment.csv", delimiter=",", skiprows=1
        )

        def surface(points):
            profiles = []
            for y in np.unique(points[:, 1]):
                pts = points[points[:, 1] == y]
                stations = np.unique(pts[:, 0])
                profiles.append(
                    (y, [(x, pts[pts[:, 0] == x, 2].max()) for x in stations])
                )
            return loft(profiles)

        ground = data[(data[:, 0] == 0) & (data[:, 3] > 245), 1:]
        wt = data[data[:, 0] == 1, 1:]
        return Grid.build(
            (ground[:, 0].min(), ground[:, 0].max(), 0, 28),
            shape,
            surface(ground),
            [(22, 40, 13.73)],
            bottom=245,
            head=surface(wt),
        ), "published profiles lofted between stations, edge extensions"
    if i == 6:
        # Figures 6.1–6.3. Local axes point along and across the bisector.
        # Interpolate the three radial profiles at 0, 45 and 90 degrees.
        def profile(x, y, rock):
            r = np.hypot(230 - x, y)
            t = np.clip(np.arctan2(y, 230 - x) * 4 / np.pi, -1, 1)
            first = np.interp(
                230 - r,
                [-25, 0, 25, 100, 155, 230],
                [100, 100, 105, 141, 181, 194]
                if rock
                else [104, 109, 109, 180, 197, 200],
            )
            mid = np.interp(
                180 - r,
                [-25, 0, 25, 80, 115, 180],
                [110, 110, 110, 125, 135, 194]
                if rock
                else [115, 115, 133, 176, 180, 200],
            )
            last = np.interp(
                165 - r,
                [-25, 0, 30, 85, 165],
                [113, 113, 128, 149, 194] if rock else [118, 118, 173, 186, 200],
            )
            return mid * (1 - abs(t)) + np.where(t < 0, first, last) * abs(t)

        return Grid.build(
            (-25, 230, -180, 180),
            shape,
            lambda x, y: profile(x, y, False),
            [(2, 25, 19), (6000, 40, 21)],
            [lambda x, y: profile(x, y, True)],
            90,
        ), "three radial profiles, approximate loft and end extensions"
    if i == 8:
        points = np.array(
            [
                (0, 0, 5),
                (4, 0, 5),
                (20, 0, 10),
                (30, 0, 15),
                (60, 0, 20),
                (0, 4, 5),
                (0, 10, 10),
                (0, 25, 20),
                (0, 35, 25),
                (0, 50, 30),
                (2, 2, 5),
                (12, 10.5, 10),
                (25, 21, 15),
                (30, 25, 20),
                (32, 27, 25),
                (38, 32, 30),
                (48, 40, 35),
                (60, 50, 35),
            ]
        )
        return Grid.build(
            (0, 60, 0, 50),
            shape,
            LinearNDInterpolator(points[:, :2], points[:, 2]),
            [(15, 20, 19)],
        ), "three published profiles, linear triangulation between lofts"
    if i == 11:
        return Grid.build(
            (0, 30, 0, 20),
            shape,
            lambda x, y: np.where(
                y < 5, 5, np.interp(x, [0, 10, 20, 30], [5, 15, 15, 5])
            ),
            [(10, 18, 15)],
        ), "vertical end cut and both embankment faces"
    if i in (7, 26):
        width, x, h, wt, _ = horizon_inputs(i)
        span = width * (0.8 if i == 7 else 1)

        def top(u, v):
            edge = (
                np.interp(u, [0, width], [23, 3]) * abs(2 * v / span - 1)
                if i == 26
                else 0.0
            )
            return np.interp(u, x, h[-1]) - edge

        return Grid.build(
            (0, width, 0, span),
            shape,
            top,
            ZONES[i][1][::-1],
            [lambda u, v, z=z: np.interp(u, x, z) for z in h[:-1][::-1]],
            head=lambda u, v: np.interp(u, x, wt) + top(u, v) - np.interp(u, x, h[-1]),
            gamma_w=62.4 if i == 7 else 9.81,
        ), "digitized horizons, estimated transverse shape and head"
    if i == 32:
        return (
            Grid.build(
                (0, 50, 0, 50),
                shape,
                lambda x, y: np.interp(np.hypot(x, y), [15, 35], [10, 20]),
                [(20, 18, 20)],
            ),
            "45 pile fan, assumed radial stations, embedment, interactions and displacement",
        )


def digitized(i, shape):
    _, length, profile, _ = DATA[i]
    key = ("E" if i >= 39 else "3D") + str(i)
    x = np.linspace(0, length, len(profile))
    z = np.asarray(profile) * length / SCALE[i] / (6 if i == 2 else 1)
    width = {39: 300, 44: 100, 45: 264, 46: 200}.get(i, 0.25 * length)
    breaks, materials = ZONES.get(i, ([], [CASES.get(key)]))
    note = "digitized section, assumed plan and zones"
    if i in (20, 22, 30, 31, 46):
        breaks, materials = zones(i)
        note += ", joint envelope" if i in (20, 22) else ", variable rock envelope"
    if i == 45:
        note += ", MC subset, missing silt-clay zone"
    if i == 2:
        note += ", normalized, no liner"
    water = None
    if i in (7, 9, 24, 26, 39):
        water = list(zip(x, z * {7: 0.95, 9: 0.6, 24: 0.85, 26: 0.95, 39: 0.45}[i]))
        note += ", assumed head"
    return section(
        list(zip(x, z)),
        materials[::-1],
        width,
        shape=shape,
        layers=[list(zip(x, z * t)) for t in breaks[::-1]],
        water=water,
        gw=62.4 if i in (5, 7) else 9.81,
        kh=0.2 if i in (16, 17) else 0.1015 if i == 45 else 0,
        ru=0.3 if i in (15, 17) else 0,
    ), note


def model(case, n):
    if case.startswith("X"):
        return deep(case, n)
    group, i = case[0], int(case[1:])
    shape = (n, 2 * n // 3)
    params = {}
    scope = "reconstruction"
    if group == "E":
        if i in SPHERES:
            params["family"] = "sphere"
        if i == 38:
            return (
                Grid.build((0, 4, 0, 2), shape, 4, [(0, 32, 20)]),
                {},
                "prescribed",
                "planar wedge",
            )
        if i in (23, 24, 25, 26):
            kw = dict(SECTIONS[case][1])
            level = kw["water"][0][1]
            kw["water"] = [(0, 6), (9, 6), (9 + level - 6, level), (35, level)]
            return (
                section(**kw, width=69, shape=(5 * n, 20)),
                {},
                "reconstruction",
                "weak plane, rear cut and integrated at-rest end shear",
            )
        if i <= 37:
            note, kw = SECTIONS[case]
            if i in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 14, 17, 19, 21):
                scope = "section"
            if i == 7 or i in (15, 16):
                params["floor"] = plane(0, kw["base"] + 0.01, 0)
            if i == 14:
                note = "homogeneous baseline"
            if i == 17:
                kw = dict(kw, materials=kw["materials"][::-1])
            if i in (10, 11):
                kw = dict(kw, materials=kw["materials"][:2] + [(10000, 65, 18.82)])
                if i == 11:
                    params["floor"] = plane(0, 3.01, 1 / 3)
            if i == 22:
                note = "active pile shear at crossings, horizontal projection assumed"
                params["supports"] = [
                    (
                        (30.625, y, 39.375),
                        (30.625 - 5 / math.sqrt(2), y, 39.375 - 5 / math.sqrt(2)),
                        (-20, 0, 0),
                    )
                    for y in (6.25, 18.75, 31.25, 43.75)
                ]
            return section(**kw, width=WIDTH[i], shape=shape), params, scope, note
        if 40 <= i <= 43:
            _, _, width, kw = next(row for row in dams() if row[0] == i)
            return (
                section(**kw, width=width, shape=shape),
                params,
                scope,
                "dam section, static only, approximate zones and water",
            )
    if group == "S":
        _, opts = SECTIONS[case]
        kw = dict(opts)
        kw.pop("axis", None)
        if i == 10:
            return (
                Grid.build(
                    (-21, 21, -21, 21),
                    shape,
                    lambda x, y: np.interp(np.hypot(x, y), [7.5, 19.5], [6, 0]),
                    kw["materials"],
                ),
                {"family": "sphere", "limits": (0, 21)},
                scope,
                "radial cone, base at stadium",
            )
        width = (
            95
            if i <= 6
            else 200
            if i in (12, 13)
            else 20
            if i in (18, 19, 20)
            else 60
            if i in (15, 16, 17)
            else 40
        )
        if i in (1, 7, 12, 15, 18):
            note = "straight extrusion"
            if i in (7, 15, 18):
                scope = "section"
        else:
            grid, params, note = swept(i, kw, shape)
            return grid, params, scope, note
        return section(**kw, width=width, shape=shape), params, scope, note
    if group == "D":
        if i in (5, 6, 14, 15, 16, 17):
            params["family"] = "sphere"
        if i in (1, 6, 7, 8, 11, 13, 26, 32):
            grid, note = terrain(i, shape)
            return grid, params, scope, note
    grid, note = digitized(i, shape)
    return grid, params, scope, note


def fixed(case, g):
    if case == "E38":
        return g.columns(lambda x, y: (4 - x + 2 * y, -1, 2), center=(0, 0, 6))
    if case == "D32":
        return g.columns(
            Ellipsoid((13, 33, 33), (20, 20, 24), -45), supports=pile_fan()
        )

    def planes(x, y):
        weak = 6 + (x - 9) * 6 / 23
        rear = 12 + (x - 17.5) / 0.798636
        return (
            np.maximum(6, np.maximum(weak, rear)),
            np.where(weak >= rear, 6 / 23, 1 / 0.798636),
            0,
        )

    def strength(x, y, z, c, phi):
        weak = abs(z - 6 - (x - 9) * 6 / 23) < 1e-6
        return np.where(weak, 10, 20), np.where(weak, 10, 15)

    m = g.columns(planes, (9, 34.5, 18), strength=strength)
    # Integrate the two near-vertical end planes. The prismatic reduction
    # distributes their total resistance over the parallel rows.
    h = g.top[m.mask] - m.z
    wet = np.maximum(0, np.minimum(g.head[m.mask], g.top[m.mask]) - m.z)
    lateral = (1 - np.sin(np.radians(15))) * 0.5 * (20 * h * h - g.gamma_w * wet * wet)
    m.C += 2 * g.dx * (20 * h + np.tan(np.radians(15)) * lateral) / len(g.x)
    return m


def run(case, n, samples, keep):
    page, refs = REFERENCES[case]
    results = {}
    g, params, scope, note = model(case, n)
    if case[0] != "X" and case != "S26":
        params["alter"] = True
        params.setdefault("rotate", case in ("D1", "D6", "D8", "D11", "D13"))
        params["free_y"] = params["rotate"]

    if params.get("family", "ellipsoid") == "ellipsoid" and case != "S26":
        params["freeform"] = 3
        if case in (
            "E7",
            "E11",
            "E15",
            "E16",
            "D7",
            "D18",
            "D31",
            "E39",
            "E20",
            "S1",
            "S2",
            "S3",
            "S4",
            "S5",
            "S6",
            "S12",
            "S13",
        ):
            params["seams"] = {"E39": (4,), "E20": (3,)}.get(case, (1,))
    if case.startswith("X3"):
        params["freeform"] = 3
    try:
        if case in ("E38", "E23", "E24", "E25", "E26", "D32"):
            mass = fixed(case, g)
            for method in refs:
                try:
                    results[method] = mass.solve(method)
                except InvalidSurface:
                    pass
        else:
            solve = search_plan if case in ("D6", "D8", "D11", "D13") else search
            results = solve(g, tuple(refs), samples=samples, keep=keep, **params)
    except InvalidSurface as exc:
        note += ", " + str(exc)
    rows = []
    for method, ref in refs.items():
        sol = results.get(method)
        vals = [""] * 10
        if sol:
            diff = (sol.fs / ref - 1) * 100
            vals = [
                f"{sol.fs:.6f}",
                f"{diff:+.3f}",
                int((sol.fs >= 1) != (ref >= 1)),
                sol.columns,
                f"{sol.error:.2e}",
                f"{sol.tensile_fraction:.4f}",
                f"{sol.azimuth:.2f}",
                f"{sol.contact_limited:.4f}",
                f"{sol.strength_error:.2e}",
                len(sol.support_forces[0]) if sol.support_forces else 0,
            ]
        rows.append([case, page, scope, method, ref, *vals, note])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="*")
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--samples", type=int, default=768)
    p.add_argument("--keep", type=int, default=10)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, default=OUT / "comparison.csv")
    a = p.parse_args()
    with a.out.open("w") as f, ProcessPoolExecutor(a.jobs) as pool:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "page",
                "scope",
                "method",
                "reference",
                "geo_fs",
                "difference_pct",
                "crosses_one",
                "columns",
                "residual",
                "tension_fraction",
                "azimuth_deg",
                "limited_fraction",
                "strength_error",
                "member_crossings",
                "notes",
            ]
        )
        for rows in pool.map(
            partial(run, n=a.n, samples=a.samples, keep=a.keep),
            a.cases or list(REFERENCES),
        ):
            writer.writerows(rows)
            f.flush()
