"""Repeat brackets containing undecided probes at twice the iteration budget.

The listed factors reproduce Geo Freeware trial coordinates. No vendor
factor or comparison error is used to accept an endpoint.
"""

import csv
import sys
from pathlib import Path

from examples.verify_reversal_flow import section
from fem_reduction import triangular_search

TRIALS = {
    "vp020": (0.9609375, 0.96875, 0.97265625, 0.984375),
    "rs2_28c": (1.375, 1.390625, 1.4140625, 1.4375),
}


def repeat(path):
    case, v, t, kw = section(path)
    for f in TRIALS[path.stem]:
        r = triangular_search(v, t, **kw, iterations=6000, trial_factors=[f])
        yield dict(case=case, **r["trials"][0])


if __name__ == "__main__":
    out = None
    for row in repeat(Path(sys.argv[1]) / (sys.argv[2] + ".xslz")):
        if out is None:
            out = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            out.writeheader()
        out.writerow(row)
        sys.stdout.flush()
