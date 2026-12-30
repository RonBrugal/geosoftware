"""RS3 Stress 13. Elastic host in a rotationally tied sector of T4 elements."""

import csv
import sys

import numpy as np
from scipy import sparse as sp

from fem3d import Mesh, Solid
from fem3d_transfer import elastic_shafts


def bolt(n, radius):
    # Stations measured from the free loaded face. Outer cylinder and far end fixed.
    a, R = 0.008603, 0.010753
    length = 0.6
    r = np.geomspace(R, radius, 1 + n // 6)
    x = np.linspace(0, length, n + 1)
    theta = 2 * np.pi / 96
    grid = Mesh.box(r, [0, theta], x, 1)
    rad, t, z = grid.xyz.T
    m = Mesh(np.c_[rad * np.cos(t), rad * np.sin(t), z], grid.corners, 1)
    K = Solid(m, 75000, 0.25).stiffness()
    index = np.searchsorted(x, z) * len(r) + np.searchsorted(r, rad)
    row = np.arange(m.ndof)
    col = (2 * index[:, None] + [0, 0, 1]).ravel()
    values = np.c_[np.cos(t), np.sin(t), np.ones_like(t)].ravel()
    free = np.repeat(((rad < radius) & (z < length)), 3)
    P = sp.csr_matrix(
        (values[free], (row[free], col[free])), shape=(m.ndof, 2 * len(x) * len(r))
    )
    keep = np.unique(col[free])
    P = P[:, keep]
    wall = sp.eye(2 * len(x) * len(r), format="csr")[1 :: 2 * len(r)][:, keep]
    load = np.zeros_like(x)
    load[0] = -0.1
    _, [bar], err = elastic_shafts(
        96 * (P.T @ K @ P), [(x, 98600 * 0.0002325, 13882, wall, load)]
    )
    if abs(bar["transfer"].sum() + 0.1) > 1e-9:
        raise ArithmeticError("Bolt force balance")
    for d in [0.0025, 0.0225, 0.0525, 0.1025]:
        line = abs(np.interp(d, x, bar["shear_per_length"]))
        ref = 0.01 / 0.0002325 * np.exp(-0.2 * d / a)
        yield (
            n,
            radius,
            d,
            line / (2 * np.pi * a),
            line / (2 * np.pi * R),
            ref,
            100 * (line / (2 * np.pi * a * ref) - 1),
            err,
        )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "stations_minus_one",
            "radius",
            "depth",
            "geo",
            "wall",
            "reference",
            "difference_pct",
            "residual",
        ]
    )
    for n, radius in [(120, 0.6), (240, 0.6), (240, 1.2)]:
        w.writerows(bolt(n, radius))
