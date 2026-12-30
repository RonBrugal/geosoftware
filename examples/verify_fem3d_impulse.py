"""Fully 3D Lamb impulse. Quarter-domain T4 meshes and consistent boundary impedance."""

import csv
import sys

import numpy as np
from scipy.optimize import brentq

from fem3d import Mesh, Solid


def disk(m, h):
    # Polar quadrature, linear shape functions on the surface grid's two triangles.
    from numpy.polynomial.legendre import leggauss

    u, w = leggauss(80)
    r = (u + 1) * 1.25
    theta = (u + 1) * np.pi / 4
    a = r[:, None] * np.cos(theta) / h
    b = r[:, None] * np.sin(theta) / h
    xy = np.stack([np.floor(a), np.floor(b)], axis=-1)
    a, b = a % 1, b % 1
    weights = np.outer(w * r, w)
    index = {tuple(pt[:2]): j for j, pt in enumerate(m.xyz) if pt[2] == 0}
    f = np.zeros_like(m.xyz)
    for corner, N in [
        ([0, 0], 1 - np.maximum(a, b)),
        ([1, 1], np.minimum(a, b)),
        ([1, 0], np.maximum(a - b, 0)),
        ([0, 1], np.maximum(b - a, 0)),
    ]:
        ids = [index[tuple(pt)] for pt in (h * (xy + corner)).reshape(-1, 2)]
        np.add.at(f[:, 2], ids, (weights * N).ravel())
    return f * (-12.5 / f.sum())


def impulse(h, dt, rs, consistent):
    # Maintain fine spacing along the source-receiver path. Coarsen toward the sides.
    xg = np.r_[np.arange(0, 60.01, h), 65, 72.5, 85, 100]
    yg = np.r_[np.arange(0, 15.01, h), 17.5, 20, 25, 30, 37.5, 45, 55, 65, 80, 100]
    zg = -np.r_[np.arange(0, 7.51, h), 10, 12.5, 15, 20, 25, 30][::-1]
    m = Mesh.box(xg, yg, zg, 1)
    x, y, z = m.xyz.T
    fixed = np.c_[x == 0, y == 0, z > 0]
    outer = (
        (x[m.faces] == 100).all(1)
        | (y[m.faces] == 100).all(1)
        | (z[m.faces] == -30).all(1)
    )
    if rs:
        f = disk(m, h)
    else:
        f = np.zeros_like(m.xyz)
        f[(x == 0) & (y == 0) & (z == 0), 2] = -50 * np.pi / 2
    loads = (
        f * max(0, 1 - abs(j * dt - 0.0625) / 0.0125) for j in range(round(1 / dt) + 1)
    )
    s = Solid(m, 50000, 0.25, gamma=20)
    ids = [np.flatnonzero((x == d) & (y == 0) & (z == 0)).item() for d in (25, 50)]
    for t, sol in s.history(
        fixed,
        9.81,
        dt,
        loads,
        rayleigh=(0, 0) if rs else (0.001, 0.002),
        absorbing=outer,
        consistent_boundary=consistent,
        iterative_tol=1e-8,
    ):
        yield t, *sol[0, ids, 2]


def reference(rs):
    c = np.sqrt(20000 * 9.81 / 20) * brentq(
        lambda r: r**6 - 8 * r**4 + (24 - 16 / 3) * r * r - 16 * (1 - 1 / 3), 0.5, 1
    )
    return 0.62 if rs else 0.0625 + 50 / c


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["case", "h", "dt", "consistent", "time", "uz25", "uz50", "reference"])
    settings = [
        (2.5, 0.0025, False),
        (2.5, 0.0025, True),
        (1.25, 0.0025, True),
        (1.25, 0.00125, True),
    ]
    if "--fine" in sys.argv:
        settings = [(0.625, 0.00125, True)]
    for h, dt, consistent in settings:
        for rs in (False, True):
            ref = reference(rs)
            for row in impulse(h, dt, rs, consistent):
                w.writerow(
                    [
                        "RS3 Dynamics 7" if rs else "PLAXIS Lamb",
                        h,
                        dt,
                        consistent,
                        *row,
                        ref,
                    ]
                )
