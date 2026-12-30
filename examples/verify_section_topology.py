"""Repeat selected Mohr-Coulomb sections on original triangle connectivity.

The diagnostic set covers the plain MC projects with a unity crossing or
a large (>14%) difference on the first sweep, omitting already native meshes.
Includes the two artesian #37 projects. Each native result is retained
regardless of the size or direction of its difference from the target.
"""

import csv
import sys
from pathlib import Path

from examples.verify_section_inputs import COLUMNS, evaluate

ORIGINAL = (
    "vp006",
    "vp064",
    "vp067c",
    "vp009",
    "vp018",
    "vp044c",
    "vp020",
    "xslope_acads_simple",
    "vp005",
    "vp072a",
    "vp072a_zone",
)


def study(folder, keys=ORIGINAL):
    for key in keys:
        yield evaluate(
            folder / (key + ".xslz"),
            None,
            reduce_tension=key not in ("vp018", "vp044c", "vp020"),
        )


if __name__ == "__main__":
    w = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    w.writeheader()
    for row in study(Path(sys.argv[1]), sys.argv[2:] or ORIGINAL):
        w.writerow(row)
        sys.stdout.flush()
