"""Coarse 3D sensitivity studies. Radial continuation of the section is a geometric hypothesis."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_profiles import DATA, SCALE
from examples.verify_fem3d_terrain import catchment
from fem3d import Solid
from fem3d_limit import strength_reduction
from fem3d_slope import terrain


def run(i):
    if i == 13:
        m, f, p = catchment(7, 2)
        return (
            m,
            {
                "fixed": f,
                "c": 22,
                "phi": 40,
                "load": Solid(m, 1, 0.2, gamma=13.73).gravity(),
                "pressure": p.reshape(-1, 4).mean(1),
            },
            0.97,
        )
    _, width, z, _ = DATA[i]
    axis = np.linspace(-width / 2, width / 2, 5)

    def surface(x, y):
        # Match the south and north halves on the central section.
        rho = np.hypot(x, y)
        stations = np.linspace(0, width / 2, 7)
        north = np.interp(rho, stations, z[6:])
        south = np.interp(rho, stations, z[6::-1])
        return (
            ((north + south) + (north - south) * y / np.maximum(1.0, rho))
            * 0.5
            * width
            / SCALE[i]
        )

    top = surface(*np.meshgrid(axis, axis))
    m, _ = terrain(axis, axis, [0 * top, top], [2], 2)
    x, y, h = m.xyz.T
    fixed = np.c_[abs(x) == axis[-1], abs(y) == axis[-1], h == 0]
    fixed[h == 0] = True
    f = Solid(m, 1, 0.2, gamma=24).gravity()
    if i in (16, 17):
        f[:, 1] = -0.2 * f[:, 2]
    x, y, h = m.points.T
    p = (
        0.3 * 24 * np.maximum(0, surface(x, y) - h)
        if i in (15, 17)
        else np.zeros_like(x)
    )
    return (
        m,
        {
            "fixed": fixed,
            "c": 1000,
            "phi": 40,
            "pressure": p.reshape(-1, 4).mean(1),
            "load": f,
        },
        [2.23, 1.56, 1.54, 1.05][i - 14],
    )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["case", "cells", "lower", "upper", "fs", "rs3", "difference_pct"])
    for i in range(13, 18):
        m, opts, ref = run(i)
        try:
            r = strength_reduction(m, **opts, tol=0.028, margin=True)
            fs = (r["lower"] + r["upper"]) / 2
            w.writerow(
                [i, len(m.cells), r["lower"], r["upper"], fs, ref, 100 * (fs / ref - 1)]
            )
            sys.stdout.flush()
        except ArithmeticError as e:
            print(i, e, file=sys.stderr)
