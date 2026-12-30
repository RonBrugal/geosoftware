"""Revisit Slide2 63, 95-99 and 106 using separate stage and search controls.

Numerical geometry and seeds for 63 and 106 are transcribed from the VP
workbooks at the revision cited in FEM_SECTIONS.md. Slide2 tables provide
the references. The search uses no reference factors or circle radii.
"""

import csv
import itertools
import json
import math
import sys

from slope_stability import BishopSimplifiedMethod, ModifiedSwedishMethod, SpencerMethod
from slope_water import rapid_drawdown


def layer(g, c, p, z=-math.inf, **kw):
    geometry = {"boundary": z} if isinstance(z, list) else {"bottom_elev": z}
    return dict(gamma=g, c=c, phi=p, **geometry, **kw)


def result(key, method, r, scope, **values):
    if not r.get("converged") or not r.get("FS"):
        raise ArithmeticError(f"{key} {method} failed equilibrium")
    return {
        "id": key,
        "test": method,
        "geo": r["FS"],
        "scope": scope,
        "warning": " ".join(r.get("warnings", [])),
        "force_residual": r.get("force_residual"),
        "moment_residual": r.get("moment_residual"),
        "details": json.dumps(values),
    }


def seismic(enrich=False):
    p = SpencerMethod(
        35,
        math.degrees(math.atan(35 / 89.5)),
        num_slices=100,
        ground=[
            (-30, 20),
            (20, 20),
            (35.8, 27.9),
            (60, 40),
            (72, 40),
            (74.7, 41.08),
            (109.5, 55),
            (150, 55),
        ],
        layers=[
            layer(17, 4, 30, [(74.7, 41.08), (150, 44.5)]),
            layer(19, 25, 15, [(35.8, 27.9), (150, 33.09)]),
            layer(19, 15, 45, -25),
        ],
        kh=0.155,
    )
    seed = [(35.8, 27.9), (55, 30), (75, 34), (95, 42), (118, 55)]
    r = p.refine_surface(
        seed, iterations=900, resolve_layers=True, horizontal_only=True
    )
    if enrich:
        # Preserve surface corners and introduce internal degrees of freedom
        # by bisecting each segment. No reference value enters the objective.
        path = r["path"]
        seed = []
        for (x, y), (u, v) in itertools.pairwise(path):
            seed.extend([(x, y), ((x + u) / 2, (y + v) / 2)])
        r = p.refine_surface(seed + [path[-1]], iterations=6000, resolve_layers=True)
    fine = p.analyze_surface(r["path"], 320, resolve_layers=True)
    scope = "VP63 reconstructed contacts, free daylight points, 320 slices, " + (
        "bisected path with free interior vertices"
        if enrich
        else "horizontal interior movement"
    )
    yield result(
        "S63",
        "Spencer · local path",
        fine,
        scope,
        path=r["path"],
        coarse=r["FS"],
        optimizer=r.get("refinement_converged"),
        enriched=enrich,
    )


def piles():
    for ratio in (0, 2, 3, 4, 6):
        # No structural limit is specified. Check that soil arching governs.
        pile = {
            "x": 17.5,
            "y": 5,
            "length": 15,
            "angle": 90,
            "spacing": ratio * 0.8,
            "ito_diameter": 0.8,
            "capacity": 1.0e9,
            "mode": "passive",
        }
        slope = BishopSimplifiedMethod(
            10,
            math.degrees(math.atan2(10, 15)),
            gamma=20,
            cohesion=10,
            phi=20,
            num_slices=60,
            ground=[(0, 0), (10, 0), (17.5, 5), (25, 10), (35, 10)],
            supports=[pile] if ratio else [],
        )
        r = slope.search_critical_circle(
            xc_range=(-10, 30),
            yc_range=(10.01, 50),
            max_depth_below_toe=10,
            n_centers=14,
            n_radii=10,
        )["critical"]
        support = r.get("support_results", [])
        if support and support[0]["governing"] != "arching":
            raise ArithmeticError("Artificial structural limit controlled")
        yield result(
            "S106",
            "Bishop, " + (f"S/D = {ratio}" if ratio else "no pile"),
            r,
            "Slide2 Table 106.1, VP106 geometry, passive Ito-Matsui arching at slip plane",
            circle=[r[k] for k in ("xc", "yc", "R")],
            entry=r["x_entry"],
            exit=r["x_exit"],
            depth=5 - support[0]["y"] if support else 0,
            force=support[0]["force"] if support else 0,
        )


def drawdown():
    # Same circles and section geometries as the prior comparison.
    # The Corps reference is an independent two-stage solve.
    us = [(0, 0), (222, 74), (314, 110), (400, 110)]
    u = [layer(135, 0, 30, r_envelope=(1200, 16))]
    p = [(0, 0), (145, 58), (205, 78), (240, 78)]
    psoil = [layer(135, 0, 45, r_envelope=(60, 23))]
    w = [(0, 0), (100, 40), (140, 60), (180, 60)]
    wsoil = [
        layer(125, 0, 40, [(0, 0), (100, 40), (140, 57), (145, 60)], drained=True),
        layer(
            128,
            240,
            32.7,
            [(0, 0), (92, 30), (121, 36), (158, 51), (180, 51)],
            r_envelope=(650, 13),
        ),
        layer(123, 220, 22.5, [(0, 0), (92, 30), (180, 30)], r_envelope=(450, 11)),
        layer(124, 180, 19, [(0, 0), (58, 17), (180, 17)], r_envelope=(180, 13)),
        layer(125, 0, 40, drained=True),
    ]
    q = [
        (0, 0),
        (185, 60),
        (235, 60),
        (404, 120),
        (480, 120),
        (620, 170),
        (675, 170),
        (930, 285),
        (960, 285),
        (1800, 0),
    ]
    qsoil = [
        layer(
            142,
            0,
            37,
            [*q[:4], (762, 120), (930, 285), (960, 285), (1290, 0)],
            drained=True,
        ),
        layer(140, 0, 36, r_envelope=(2000, 18)),
    ]
    for key, G, layers, circle, hi, lo, ang in [
        ("S95", us, u, (169.5, 210, 210), 110, 24, 16.96),
        (
            "S97",
            p,
            psoil,
            (86.199, 181.025, 148.565),
            72,
            37,
            None,
        ),
        (
            "S98",
            w,
            wsoil,
            (81.067, 104.449, 87.285),
            47,
            15,
            None,
        ),
        (
            "S99",
            q,
            qsoil,
            (626.287, 523.417, 447.829),
            285,
            120,
            17.5,
        ),
    ]:
        m = (BishopSimplifiedMethod if ang is None else ModifiedSwedishMethod)(
            max(y for x, y in G),
            20,
            ground=G,
            layers=layers,
            num_slices=50,
            interslice_angle_deg=ang,
        )
        stage = rapid_drawdown(m, circle, hi, lo, method="two_stage")
        yield result(
            key,
            ("Bishop" if ang is None else "Swedish chord") + " second",
            stage["second"],
            "Independent Corps two-stage calculation, reconstructed fixed circle and R envelope",
            circle=circle,
            initial=stage["initial"]["FS"],
        )


if __name__ == "__main__":
    w = None
    for function in (drawdown, seismic, piles):
        for row in function():
            if w is None:
                w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            sys.stdout.flush()
