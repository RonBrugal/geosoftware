"""Independent tetrahedron diagonals on toe-graded reconstructions of Swept 16 and 17."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_adaptive import setup
from fem3d_limit import strength_reduction
from fem3d_mesh import Mesh
from fem3d_paths import miter_sweep


def graded(i, reverse, order=2):
    x = np.array([0, 14, 20, 25, 40])
    z = [0, 7, 10, 15, 20]
    if i == 16:
        m = Mesh.box(x, 40 - x[::-1], z, 1)
        v = m.vertices.copy()
        if reverse:
            v[:, 0] = np.interp(v[:, 0], x, x[::-1])
        X, Y, Z = v[m.corners].mean(1).T
        ids, t = np.unique(
            m.corners[(Z < 10) | ((X > 20) & (Y < 20))], return_inverse=True
        )
        return Mesh(v[ids], t.reshape(-1, 4), order), np.array(
            [[20.0, 0], [20, 20], [40, 20]]
        )
    if i != 17:
        raise ValueError("Expected Swept 16 or 17")
    v = np.array([(a, b) for a in x for b in z])
    t = []
    for j in range(len(x) - 1):
        for k in range(len(z) - 1):
            if j < 2 and k >= 2:
                continue
            a = j * len(z) + k
            b = a + len(z)
            t.extend(
                [(a, b, a + 1), (b, b + 1, a + 1)]
                if reverse
                else [(a, b, b + 1), (a, b + 1, a + 1)]
            )
    ids, t = np.unique(t, return_inverse=True)
    s = 20 / np.sqrt(2)
    path = np.array([[0, 0], [0, 20], [s, 20 + s]])
    return miter_sweep(v[ids], t.reshape(-1, 3), path, 20, order, spans=2), path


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
        ]
    )
    for i, ref in [(16, 0.64), (17, 0.56)]:
        for reverse in [False, True]:
            m, path = graded(i, reverse)
            result = strength_reduction(m, **setup(m, path))
            fs = (result["lower"] + result["upper"]) / 2
            w.writerow(
                [
                    i,
                    reverse,
                    len(m.cells),
                    result["lower"],
                    result["upper"],
                    fs,
                    ref,
                    100 * (fs / ref - 1),
                    result["stable"]["residual"],
                ]
            )
            sys.stdout.flush()
