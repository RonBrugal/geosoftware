"""Two local refinement targets around the exposed soft band in RS2 62.
Keep the same window, edge targets and pass budget for all three domains.
"""

import csv
import sys
from pathlib import Path

from examples.verify_section_inputs import COLUMNS, evaluate


def band_study(folder):
    for size in (0.4, 0.2):
        for key in ("62c", "62b", "62a"):
            window = {"bounds": (3.5, 4.0, 9.0, 7.0), "size": size, "passes": 4}
            yield dict(
                evaluate(folder / ("rs2_" + key + ".xslz"), 12, refinement=window),
                target_m=size,
            )


if __name__ == "__main__":
    w = csv.DictWriter(sys.stdout, COLUMNS + ("target_m",), lineterminator="\n")
    w.writeheader()
    for row in band_study(Path(sys.argv[1])):
        w.writerow(row)
        sys.stdout.flush()
