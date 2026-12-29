"""Check the sensitivity of the RS2-64b failed-profile search zone to remeshing."""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_xslope import run

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "archive",
            "density",
            "tets",
            "residual",
            "lower",
            "upper",
            "geo",
            "saved",
            "difference_pct",
        ]
    )
    w.writerow(run(Path(sys.argv[1]) / "rs2_64b.xslz", None, extended=True))
