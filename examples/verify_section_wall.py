"""RS2 54, strength in the shipped model as reported in XSLOPE's RS2 notes.

Compare the two strengths using constant soil tensile limits and the same
jointed block facing. The reduced tensile limit study remains in split.csv.
"""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_split import solve

if __name__ == "__main__":
    path = Path(sys.argv[1]) / "vp093_fem.xslz"
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "triangles",
            "strength_kn_m",
            "lower",
            "upper",
            "geo",
            "rs2",
            "residual",
        ]
    )
    for strength in [11.6, 10.0]:
        case, n, _, _, _, lo, hi, value, _, _, residual, _ = solve(
            path, sheet_strength=strength, reduce_tension=False
        )
        writer.writerow([case, n, strength, lo, hi, value, 0.92, residual])
