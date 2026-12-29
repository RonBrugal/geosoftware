"""Sensitivity checks for sections without a prior global result."""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_xslope import run

# XSLOPE rocscience.md VP102 Spencer and rs2.md single-circle Spencer for 51.
LEM = {"rs2_51": 1.3, "vp102t_100": 1.861, "vp102t_600": 2.266}

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "archive",
            "case",
            "metric",
            "geo",
            "reference",
            "difference_pct",
            "gravity_residual",
            "error",
        ]
    )
    for row in csv.DictReader((Path(__file__).parent / "fem3d_check/extra.csv").open()):
        file = Path(sys.argv[1]) / row["archive"]
        if row["geo"] or "Split" in row["reason"] or file.stem.startswith("rs2_68"):
            continue
        label = "Spencer context only" if file.stem in LEM else "XSLOPE SSRM"
        try:
            case, _, _, _, err, _, _, fs, ref, pct = run(
                file,
                12,
                extended=True,
                ponding=file.stem
                in ("rs2_65", "vp020", "vp027_fem", "vp033", "rs2_51"),
                external=LEM.get(file.stem),
            )
            w.writerow([file.name, case, label, fs, ref, pct, err, ""])
        except (
            ArithmeticError,
            ValueError,
            KeyError,
            StopIteration,
            IndexError,
        ) as exc:
            w.writerow([file.name, "", label, "", "", "", "", str(exc)])
        sys.stdout.flush()
