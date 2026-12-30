"""Slide2 72(a), reflected VP072a geometry with independent Richards flow."""

import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize

from examples.verify_reversal_slopes import layer, result
from slope_seepage import RichardsMesh
from slope_stability import BishopSimplifiedMethod, SpencerMethod


def field(path):
    with ZipFile(path) as z:
        m = json.loads(
            z.read(next(k for k in z.namelist() if k.endswith("_mesh.json")))
        )
    if set(m["element_types"]) != {3} or set(m["element_materials"]) != {1, 2, 3, 4}:
        raise ValueError("Check VP72 hydraulic mesh")
    cells = np.asarray(m["elements"])[:, :3]
    nodes = np.asarray(m["nodes"], float)
    # Reflect so the downstream face rises to the right.
    nodes[:, 0] = 905 - nodes[:, 0]
    tags = np.asarray(m["element_materials"]) - 1
    k = np.array([1.67e-4, 1.67e-8, 1.67e-7, 1.67e-5])[tags]

    def law(pressure):
        return np.clip(1 + 0.999 * pressure / 5, 0.001, 1.0), None, None

    mesh = RichardsMesh(nodes, cells[:, [0, 2, 1]], k, law)
    x, y = nodes.T
    G = [(0, 227), (160, 227), (430, 317), (475, 317), (745, 227), (905, 227)]
    top = np.isclose(y, np.interp(x, *np.asarray(G).T), rtol=0, atol=1e-5)
    heads = {
        int(i): 302.0 if x[i] >= 520 else 227.0
        for i in np.flatnonzero(top & ((x <= 160) | (x >= 520)))
    }
    face = np.flatnonzero(top & (x > 160) & (x <= 430))
    if len(face) < 5 or set(heads.values()) != {227.0, 302.0}:
        raise ValueError("Check reservoir and seepage face")
    out = mesh.solve(
        heads,
        seepage=face,
        initial=np.interp(x, [397.5, 507.5], [227.0, 302.0]),
        relaxation=0.35,
        max_iter=500,
        tol=1.0e-6,
    )
    return (
        G,
        mesh.pressures(out["head"], 62.4),
        {
            "elements": len(cells),
            "iterations": out["iterations"],
            "balance": out["balance"],
            "relative_balance": abs(out["balance"]) / np.abs(out["reactions"]).sum(),
            "exit_nodes": len(out["seepage_nodes"]),
        },
    )


def tangent(m):
    best = None

    def score(params):
        nonlocal best
        x, y = params
        if not (0 <= x <= 475 and 227 < y < 850):
            return 10.0
        r = m.analyze_circle(x, y, y - 197, entry_range=(0, 160), exit_range=(160, 475))
        if not m._valid(r) or abs(r["lowest"] - 197) > 1.0e-6:
            return 10.0
        if best is None or r["FS"] < best["FS"]:
            best = r
        return r["FS"]

    grid = [
        (score((x, y)), x, y)
        for x in np.linspace(120, 390, 16)
        for y in np.linspace(319, 740, 19)
    ]
    for _, x, y in sorted(grid)[:3]:
        minimize(score, (x, y), method="Nelder-Mead", options={"maxiter": 150})
    return best


def cases(path):
    ground, pressure, evidence = field(path)
    core = [(0, 227), (397.5, 227), (440, 312), (465, 312), (507.5, 227), (905, 227)]
    for cls, label in ((BishopSimplifiedMethod, "Bishop"), (SpencerMethod, "Spencer")):
        m = cls(
            90,
            18.435,
            ground=ground,
            layers=[
                layer(125, 0, 34, core),
                layer(122, 100, 26, 227),
                layer(123, 0, 24, 197),
                layer(127, 0, 32, 182),
            ],
            ponds=[(520, 905, 302)],
            num_slices=60,
            resolve_contacts=True,
        )
        m.pressure_field = pressure
        if label == "Bishop":
            for depth in (0, 5, 10):
                # Search the full downstream bench and face, including the toe.
                r = m.search_critical_circle(
                    xc_range=(0, 475),
                    yc_range=(228, 800),
                    entry_range=(0, 160),
                    exit_range=(160, 475),
                    n_centers=15,
                    n_radii=10,
                    max_depth_below_toe=0,
                    min_depth=depth,
                )["critical"]
                yield result(
                    "S72",
                    "Bishop steady" if depth == 0 else f"Minimum thickness {depth} ft",
                    r,
                    "VP72a mesh, Richards steady flow, downstream face and toe, minimum thickness "
                    + str(depth)
                    + " ft",
                    circle=[r[k] for k in ("xc", "yc", "R")],
                    thickness=max(s["height"] for s in r["slices"]),
                    **evidence,
                )
        r = tangent(m)
        yield result(
            "S72",
            label + " tangent at 197 ft",
            r,
            "VP72a mesh and independent Richards flow, Slide2 Table 72.4",
            circle=[r[k] for k in ("xc", "yc", "R")],
            **evidence,
        )


if __name__ == "__main__":
    w = None
    for row in cases(Path(sys.argv[1]) / "vp072a.xslz"):
        if w is None:
            w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()
