"""Local error controlled Duncan-Chang integration at original gauge."""

import csv
import sys

from examples.verify_fem3d_native import sand

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "rtol",
            "pressure",
            "settlement",
            "graph",
            "residual",
            "steps",
            "difference_pct",
        ]
    )
    for tol in (0.04, 0.02):
        for q, y, target, error, n in sand(
            sys.argv[1],
            10,
            control=tol,
            full_path=True,
            state_exponent=0.25,
            corrections=3,
        ):
            w.writerow(
                [tol, q, y, target, error, n, 100 * (y / target - 1) if target else ""]
            )
            sys.stdout.flush()
            if q >= 30:
                break
