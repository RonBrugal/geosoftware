"""Direct undrained branch of RS3 Consolidation 5, referenced to the open squares."""

import csv
import sys

from examples.verify_fem3d_native import ramp

if __name__ == "__main__":
    writer = None
    for native in (True, False):
        for r in ramp(sys.argv[1], native, direct=True, diagnostics=True):
            r.update(
                model="native" if native else "box",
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
