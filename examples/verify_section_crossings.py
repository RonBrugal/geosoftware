"""Refine the five unsplit, unreinforced crossings other than #29 and #62.

These five were identified in FEM_FIVE.md before rerunning. Retain the
source assignments. Use the same 30 divisions throughout, without tuning
the density to a target. Keep the full mesh for split joints and nails.
"""

import csv
import sys
from pathlib import Path

from examples.verify_section_inputs import COLUMNS, evaluate

CROSSINGS = ("vp018", "vp020", "vp044c", "vp044a", "rs2_30_split")

if __name__ == "__main__":
    w = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    w.writeheader()
    for key in CROSSINGS:
        w.writerow(
            evaluate(
                Path(sys.argv[1]) / (key + ".xslz"),
                30,
                reduce_tension=key == "rs2_30_split",
            )
        )
        sys.stdout.flush()
