"""Recompute unjointed XSLOPE sections with the workbook controls enabled.

Run with the XSLOPE archive directory. Keep all attempts and unresolved rows.
The split-node and seismic problems have separate drivers.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from examples.verify_fem3d_retries import LEM
from examples.verify_fem3d_xslope import CASES, run

COLUMNS = (
    "archive",
    "density",
    "case",
    "geo",
    "reference",
    "difference_pct",
    "lower",
    "upper",
    "triangles",
    "mode",
    "side",
    "segments",
    "elastic_points",
    "held_points",
    "qx",
    "qz",
    "wx",
    "wz",
    "status",
)


def evaluate(file, density, **options):
    row = {"archive": file.name, "density": density or "original"}
    try:
        case, _, _, _, _, lo, hi, f, ref, pct = run(
            file,
            density,
            source=True,
            audit=row,
            external=LEM.get(file.stem),
            **options,
        )
        row.update(
            case=case,
            lower=lo,
            upper=hi,
            geo=f,
            reference=ref,
            difference_pct=pct,
            status="Spencer context" if file.stem in LEM else "section diagnostic",
        )
    except (
        ValueError,
        ArithmeticError,
        KeyError,
        TypeError,
        IndexError,
        StopIteration,
    ) as err:
        row["status"] = f"{type(err).__name__} {err}"
    return row


def tasks(folder, study):
    if study:
        # Same surcharge and tensile strength for every mesh.
        for density in (24, 36, None):
            yield folder / "rs2_29clay.xslz", density
        for name in ("vp069", "vp069_fine"):
            yield folder / (name + ".xslz"), 18
        return
    from zipfile import ZipFile

    for file in sorted(folder.glob("*.xslz")):
        if file.stem in CASES or file.stem.startswith("rs2_68"):
            continue
        with ZipFile(file) as z:
            if any(k.endswith("_fem_joints.csv") for k in z.namelist()):
                continue
        yield file, 12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--study", action="store_true")
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(evaluate(args.folder, args.worker or None), allow_nan=False))
        return
    writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for file, density in tasks(args.folder, args.study):
        # Triangle is native code. Preserve the rest of the audit if it aborts.
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "examples.verify_section_inputs",
                    str(file),
                    "--worker",
                    str(density or 0),
                ],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                timeout=1200,
            )
            row = json.loads(proc.stdout)
        except (ValueError, subprocess.SubprocessError) as err:
            row = {"archive": file.name, "density": density, "status": str(err)}
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
