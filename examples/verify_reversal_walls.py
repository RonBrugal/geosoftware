"""T6 wall comparisons at fixed soil tensile cutoff and Davis sensitivity.

Only soil shear changes in the sensitivity. Retain workbook joint flags
and tensile limits. Keep the 10 kN/m sheet branch distinct from 11.6.
"""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_split import solve
from examples.verify_section_partitions import FACE


def runs(folder):
    for davis in (False, True):
        for key in [
            "vp032c",
            "vp089",
            "vp093",
            "vp032a",
            "vp087",
            "vp088",
            "vp090",
            "vp091",
            "vp092",
            "vp094",
        ]:
            for strength in [11.6, 10.0] if key == "vp093" else [None]:
                path = folder / (key + "_fem.xslz")
                case, n, _, _, _, lo, hi, f, _, _, res, _ = solve(
                    path,
                    elastic_names=FACE if key.startswith("vp032") else (),
                    sheet_strength=strength,
                    reduce_tension=False,
                    davis=davis,
                    tolerance=0.002,
                )
                yield {
                    "case": case,
                    "archive": path.name,
                    "sheet": strength,
                    "davis": davis,
                    "elements": n,
                    "lower": lo,
                    "upper": hi,
                    "geo": f,
                    "residual": res,
                }


if __name__ == "__main__":
    w = None
    for row in runs(Path(sys.argv[1])):
        if w is None:
            w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()
