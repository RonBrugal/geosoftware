"""Repeat the primary meshes of the section study, without reusing FS results."""

import argparse
import csv
import sys
from pathlib import Path

from examples.audit_fem_five import finest, read
from examples.audit_section_update import ROOT
from examples.verify_fem3d_xslope import run
from examples.verify_section_crossings import CROSSINGS
from examples.verify_section_inputs import COLUMNS, evaluate
from examples.verify_section_partitions import OPTIONS, ROCK
from examples.verify_section_topology import ORIGINAL


def schedule():
    dedicated = finest(read(ROOT / "xslope.csv"), 21, "density")
    meshes = {r["archive"]: int(r["density"]) for r in dedicated.values()}
    other = {r["archive"]: 12 for r in read(ROOT / "source.csv")}
    for i in ("28", "62"):
        for j in "abc":
            del other[f"rs2_{i}{j}.xslz"]
    plan = {**meshes, **other}
    plan.update({"rs2_29clay.xslz": None, "vp069.xslz": 18, "vp069_fine.xslz": 18})
    plan.update({k + ".xslz": 30 for k in CROSSINGS})
    plan.update({r["archive"]: int(r["density"]) for r in read(ROOT / "density.csv")})
    plan.update({k + ".xslz": None for k in ORIGINAL})
    if len(plan) != 113:
        raise ValueError("Incomplete mesh inventory")
    for name, d in plan.items():
        yield name, d, name in meshes and d is not None


def calculate(path, d, dedicated):
    k = path.stem
    if dedicated:
        case, _, _, _, _, lo, hi, f, ref, pct = run(path, d)
        return {
            "case": case,
            "archive": path.name,
            "density": d,
            "lower": lo,
            "upper": hi,
            "geo": f,
            "reference": ref,
            "difference_pct": pct,
            "status": "dedicated",
        }
    mat = OPTIONS.get(k, ())
    reduce = (not mat or mat == ROCK) and (k not in CROSSINGS or k == "rs2_30_split")
    return evaluate(path, d, elastic_names=mat, reduce_tension=reduce)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    out = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    out.writeheader()
    for name, density, dedicated in list(schedule())[a.index :: a.workers]:
        out.writerow(calculate(a.folder / name, density, dedicated))
        sys.stdout.flush()
