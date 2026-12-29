"""Native sand footing, local integration error sensitivity on one mesh."""

import csv
import sys

from examples.verify_fem3d_native import sand

if __name__ == "__main__":
    writer = None
    for tol in (0.01, 0.0025):
        for r in sand(
            sys.argv[1], 10, integration={"rtol": tol, "atol": 1e-4, "max_cuts": 8}
        ):
            r.update(
                rtol=tol,
                difference_pct=100 * (r["settlement"] / r["graph"] - 1)
                if r["graph"]
                else "",
            )
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(r), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(r)
            sys.stdout.flush()
