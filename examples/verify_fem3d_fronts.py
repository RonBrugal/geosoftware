"""Independent mesh sequences for dry stress and motion estimates."""

import csv
import sys

from examples.verify_fem3d_bounds import (
    graded,
    kinematic_bound,
    setup,
    static_bound,
    supports,
)
from fem3d_bounds import refine_bound


def run(i, side):
    reverse = i == 17 and side == "lower"
    m, path = graded(i, reverse)

    def solve(m, ids):
        if side == "lower":
            return static_bound(
                m, supports(path), [0, 0, -20], 40, 20, tension=0, retry_scaling=True
            )
        opt = setup(m, path)
        return kinematic_bound(
            m, opt["fixed"], opt["load"], 40, 20, frames=opt["frames"], tension=0
        )

    for r in refine_bound(
        m,
        solve,
        endpoint=side,
        levels=3,
        fraction=0.035 if reverse else 0.09,
        budget=540,
    ):
        yield [i, side, reverse, *r.values()]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "endpoint",
            "reversed",
            "level",
            "cells",
            "estimate",
            "best",
            "residual",
            "equilibrium",
            "yield_excess",
        ]
    )
    for i in [17, 16]:
        for side in ["upper", "lower"]:
            try:
                for row in run(i, side):
                    w.writerow(row)
                    sys.stdout.flush()
            except ArithmeticError as e:
                print(i, side, e, file=sys.stderr)
