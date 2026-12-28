"""Combine fresh baseline and extended CSV streams using the audited topic inventory.

python -m examples.compare_fem3d_runs baseline.csv extended.csv output_directory
"""

import csv
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def combine(baseline, extended, out):
    topics = read(Path(__file__).with_name("FEM3D_COVERAGE.csv"))
    by_case = defaultdict(list)
    for row in read(baseline):
        (case,) = (t["case"] for t in topics if row["case"].startswith(t["case"] + " "))
        row["measurement"] = row["case"].removeprefix(case + " ")
        row["case"] = case
        by_case[case].append(row)
    for row in read(extended):
        by_case[row["case"]].append(row)
    rows = []
    for topic in topics:
        case = topic["case"]
        samples = by_case.pop(case, [])
        if len(samples) != int(topic["measurements"]):
            raise ValueError(
                f"Changed measurement count for {case}. Review coverage before publishing."
            )
        if not samples:
            continue
        for row in samples:
            value, ref = float(row["geo_freeware"]), float(row["reference"])
            delta = float(row["difference_pct"])
            if not math.isfinite(delta) or not math.isclose(
                delta, 100 * (value - ref) / abs(ref), abs_tol=1e-10
            ):
                raise ValueError(f"Invalid measurement for {case}")
            rows.append(
                {
                    "case": case,
                    "measurement": row["measurement"],
                    "unit": row["unit"],
                    "geo_freeware": row["geo_freeware"],
                    "reference": row["reference"],
                    "difference_pct": row["difference_pct"],
                    "status": topic["status"],
                    "scope": topic["scope_or_gap"],
                }
            )
        topic["max_abs_difference_pct"] = max(
            abs(float(r["difference_pct"])) for r in samples
        )
    if by_case:
        raise ValueError(f"Review unclassified cases {list(by_case)}")
    out.mkdir(exist_ok=True, parents=True)
    write(out / "FEM3D_COMPARISON.csv", rows)
    write(out / "FEM3D_COVERAGE.csv", topics)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "extended", "out"):
        parser.add_argument(name, type=Path)
    combine(**vars(parser.parse_args()))
