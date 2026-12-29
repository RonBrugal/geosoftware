"""Zoned rock pit reconstructions from RS3 tables 30.1/31.1 and figures 30.1/31.1.

Use the profile widths of the previous reconstruction. The band width,
out-of-plane plan and layer elevations are estimates, not project coordinates.
"""

import csv
import sys

import numpy as np

from examples.verify_fem3d_prisms import RS3
from examples.verify_fem3d_profiles import DATA
from fem3d import Solid
from fem3d_limit import strength_reduction
from fem3d_slope import stratigraphy


def zones(i, reverse):
    width = DATA[i][1]
    if i == 30:
        # Weak band running along section. Width ~1/3 of the plan.
        x = np.linspace(0, width, 11)
        top = (
            np.array([147, 147, 143, 108, 76, 52, 48, 68, 100, 132, 147]) * width / 421
        )
        y = width * np.array([0.0, 1 / 3, 2 / 3, 1.0])
        horizons = [top * 0, top]
        props = np.array([[50000.0, 1.67677, 0.0038659, 0.505938, 20.0]])
    elif i == 31:
        # Trace central section contacts from the bottom of Fig. 31.1 (PDF points).
        x = np.linspace(0, width, 11)
        scale = width / 307
        top = np.array([155, 142, 137, 141, 129, 99, 74, 56, 62, 70, 74]) * scale
        coal_top = np.minimum(
            top, np.array([89, 86, 83, 78, 76, 73, 74, 56, 62, 70, 74]) * scale
        )
        floor = np.minimum(
            coal_top, np.array([71, 63, 55, 45, 35, 34, 42, 49, 62, 70, 74]) * scale
        )
        horizons = [0 * top, floor, coal_top, top]
        y = np.array([0.0, width / 4])
        props = np.array(
            [
                [88000.0, 2.01213, 0.003866, 0.505734, 24.0],
                [5000.0, 1.40783, 0.001273, 0.511368, 14.0],
                [70000.0, 0.8832, 0.00073, 0.51595, 24.0],
            ]
        )
    else:
        raise ValueError("Use case 30 or 31")
    xy = np.array([(a, b) for b in y for a in x])
    tri = []
    n = len(x)
    for k in range(len(y) - 1):
        for j in range(k * n, k * n + n - 1):
            tri.extend([(j, j + 1, j + n), (j + 1, j + n + 1, j + n)])
    mesh, tag = stratigraphy(
        xy,
        tri,
        np.tile(horizons, (1, len(y))),
        [2] if i == 30 else [1, 1, 1],
        order=2,
        reverse=reverse,
    )
    X, Y, Z = mesh.xyz.T
    fixed = np.c_[
        np.isclose(X, 0) | np.isclose(X, width),
        np.isclose(Y, 0) | np.isclose(Y, y[-1]),
        Z == 0,
    ]
    fixed[Z == 0] = True
    if i == 30:
        mid = mesh.vertices[mesh.corners].mean(1)[:, 1]
        mask = (mid < y[1]) | (mid > y[2])
    else:
        mask = np.ones_like(tag, bool)
    ucs, mb, s, a, gamma = props[tag].T
    forces = Solid(mesh, 5e4, 0.3, gamma=gamma).gravity()
    return mesh, {
        "c": 300 if i == 30 else 0,
        "phi": 25 if i == 30 else 0,
        "load": forces,
        "fixed": fixed,
        "rock": (ucs, mb, s, a),
        "rock_mask": mask,
        "margin": True,
        "tol": 0.02,
    }


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "reversed",
            "cells",
            "lower",
            "upper",
            "geo",
            "reference",
            "difference_pct",
            "residual",
            "error",
        ]
    )
    for i in (31, 30):
        for reverse in [False, True]:
            m, opts = zones(i, reverse)
            try:
                r = strength_reduction(m, **opts)
                fs = (r["lower"] + r["upper"]) / 2
                w.writerow(
                    [
                        i,
                        reverse,
                        len(m.cells),
                        r["lower"],
                        r["upper"],
                        fs,
                        RS3[i],
                        100 * (fs / RS3[i] - 1),
                        r["stable"]["residual"],
                        "",
                    ]
                )
            except ArithmeticError as e:
                w.writerow(
                    [i, reverse, len(m.cells), "", "", "", RS3[i], "", "", str(e)]
                )
            sys.stdout.flush()
