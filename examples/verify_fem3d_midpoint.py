"""Native Stress 10. Hold geometry, reference curve and stage endpoints fixed."""

import csv
import sys

from examples.verify_fem3d_native import sand

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        ["steps", "pressure", "settlement", "graph", "residual", "difference_pct"]
    )
    for n in [2, 8]:
        try:
            for q, y, target, error in sand(
                sys.argv[1], 10, midpoint=True, increments=n
            ):
                w.writerow(
                    [n, q, y, target, error, 100 * (y / target - 1) if target else ""]
                )
                sys.stdout.flush()
        except ArithmeticError as e:
            print(n, e, file=sys.stderr)
