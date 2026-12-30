"""Davis zero-dilation sensitivity and adaptive shear localization on both prism diagonals."""

import csv
import sys

from examples.verify_fem3d_prisms import DATA, GLE, RS3, prism
from fem3d_limit import localized_reduction

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "reversed",
            "level",
            "cells",
            "lower",
            "upper",
            "geo",
            "reference",
            "difference_pct",
            "participation",
            "x",
            "y",
            "z",
            "residual",
            "error",
        ]
    )
    for i in sorted(DATA):
        if i == 2:
            continue
        for reverse in (False, True):
            target = RS3.get(i, GLE.get(i))
            try:
                for level, r in enumerate(
                    localized_reduction(*prism(i, reverse, adaptive=True))
                ):
                    fs = (r["lower"] + r["upper"]) / 2
                    w.writerow(
                        [
                            i,
                            reverse,
                            level,
                            r["cells"],
                            r["lower"],
                            r["upper"],
                            fs,
                            target,
                            100 * (fs / target - 1),
                            r["participation"],
                            *r["centroid"],
                            r["stable"]["residual"],
                            "",
                        ]
                    )
                    sys.stdout.flush()
            except (ValueError, ArithmeticError) as exc:
                w.writerow([i, reverse] + [""] * 12 + [str(exc)])
