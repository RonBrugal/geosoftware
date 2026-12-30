"""Check ambiguous trial points at the longer 16,000-iteration limit."""

import csv
import sys
from pathlib import Path

TASKS = (
    ("vp020", 0.96875),
    ("vp020", 0.984375),
    ("vp020", 0.9921875),
    ("rs2_28c", 1.5),
    ("rs2_28c", 1.4375),
    # Quarter the 3000-iteration intervals for ACADS 4 and Cannon Dam.
    # Retest the upper endpoint as well. An equilibrated lower endpoint
    # stops at the same residual under either iteration limit.
    *(("vp009", 0.7724609375 + i * 0.03515625 / 4) for i in range(1, 5)),
    *(("vp034", 2.25390625 + i * 0.0546875 / 4) for i in range(1, 5)),
)


if __name__ == "__main__":
    from examples.verify_reversal_flow import section
    from fem_reduction import triangular_search

    stem, f = TASKS[int(sys.argv[2])]
    case, v, t, kw = section(Path(sys.argv[1]) / (stem + ".xslz"))
    trial = triangular_search(v, t, **kw, iterations=16000, trial_factors=[f])[
        "trials"
    ][0]
    row = dict(case=case, **trial)
    w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
    w.writeheader()
    w.writerow(row)
