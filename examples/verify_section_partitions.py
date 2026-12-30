"""Replay elastic face/outer assignments recorded outside the XSLOPE workbooks.

See XSLOPE docs/verification/rs2.md, cases 9, 23, 24 and 64l. No FS target
is used in assigning partitions, applying loading or determining resolution.
"""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_split import solve
from examples.verify_section_inputs import COLUMNS, evaluate

ROCK = ("rock2a", "rock2b")
FACE = ("Upper embankment (elastic face)", "Lower embankment (elastic face)")
OPTIONS = {
    "rs2_64l_split": ROCK,
    "rs2_64l_split_noseis": ROCK,
    "rs2_9": ("Embankment (elastic face skin)",),
    "vp029_split": ("Bay Mud (elastic outer 1)", "Bay Mud (elastic outer 2)"),
    "vp032a_fem": FACE,
    "vp032c_fem": FACE,
}


def partitions(folder):
    for stem, names in OPTIONS.items():
        path = folder / (stem + ".xslz")
        reduce = names == ROCK
        if names == FACE:
            case, n, _, _, _, lo, hi, x, ref, pct, _, err = solve(
                path, elastic_names=names, reduce_tension=reduce
            )
            row = {
                "archive": path.name,
                "case": case,
                "density": "original",
                "triangles": n,
                "geo": x,
                "reference": ref,
                "difference_pct": pct,
                "lower": lo,
                "upper": hi,
                "status": err or "split joints",
            }
        else:
            row = evaluate(path, 12, elastic_names=names, reduce_tension=reduce)
        yield dict(row, elastic_materials=";".join(names), reduce_tension=reduce)


if __name__ == "__main__":
    w = csv.DictWriter(
        sys.stdout,
        COLUMNS + ("elastic_materials", "reduce_tension"),
        lineterminator="\n",
    )
    w.writeheader()
    for row in partitions(Path(sys.argv[1])):
        w.writerow(row)
        sys.stdout.flush()
