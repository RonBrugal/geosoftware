"""Compare reduced dry slopes on the same tetrahedra using independent stress and motion fields."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_adaptive import setup
from examples.verify_fem3d_meshpair import graded
from fem3d_bounds import kinematic_bound, static_bound


def supports(path):
    def free(p):
        if np.allclose(p[:, 2], 0):
            return np.zeros((0, 3))
        for j, k in [(0, 1), (-1, -2)]:
            axis = path[k] - path[j]
            if np.allclose((p[:, :2] - path[j]) @ axis, 0):
                dx, dy = axis / np.linalg.norm(axis)
                return np.array([[dy, -dx, 0], [0, 0, 1]])
        return np.eye(3)

    return free


def solve(i, reverse, method):
    m, path = graded(i, reverse)
    opt = setup(m, path)
    if method == "stress":
        return static_bound(m, supports(path), [0, 0, -20], 40, 20, tension=0)
    return kinematic_bound(
        m, opt["fixed"], opt["load"], 40, 20, frames=opt["frames"], tension=0
    )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "reversed",
            "method",
            "reference",
            "lower",
            "upper",
            "residual",
            "equilibrium",
            "yield_excess",
            "error",
        ]
    )
    for i, ref in [(16, 0.64), (17, 0.56)]:
        for reverse in (False, True):
            for method in ("stress", "motion"):
                try:
                    r = solve(i, reverse, method)
                    w.writerow(
                        [
                            i,
                            reverse,
                            method,
                            ref,
                            r["lower"],
                            r["upper"],
                            r["stable"]["residual"],
                            r["stable"].get("equilibrium_error", ""),
                            r["stable"].get("yield_excess", ""),
                            "",
                        ]
                    )
                except ArithmeticError as e:
                    w.writerow([i, reverse, method, ref, "", "", "", "", "", str(e)])
                sys.stdout.flush()
