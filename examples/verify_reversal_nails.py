"""Part IV 60 transfer study. The horizontal crest band is sensitivity only."""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_xslope import run


def cases(path):
    for foundation in (False, True):
        for depth in (None, 7.0):
            audit = {}
            case, _, _, _, res, lo, hi, fs, _, _ = run(
                path,
                None,
                source=True,
                audit=audit,
                transfer=True,
                tolerance=0.001,
                elastic_names=("Firm soil",) if foundation else (),
                crest_depth=depth,
            )
            yield {
                "case": case,
                "elastic_foundation": foundation,
                "crest_depth": depth,
                "lower": lo,
                "upper": hi,
                "geo": fs,
                "elastic_points": audit["elastic_points"],
                "elastic_residual": res,
            }


if __name__ == "__main__":
    out = None
    for row in cases(Path(sys.argv[1]) / "vp060.xslz"):
        if out is None:
            out = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            out.writeheader()
        out.writerow(row)
        sys.stdout.flush()
