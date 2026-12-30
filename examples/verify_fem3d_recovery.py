"""Rerun the previously unfinished paths, preserving unresolved records."""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_core import sand, strip
from examples.verify_fem3d_interaction import network
from examples.verify_fem3d_limits import profiles
from fem3d_limit import section_ssr


def rerun(folder):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["case", "measurement", "value", "unit", "residual", "status"])
    for i in (13, 14, 15, 16):
        try:
            _, steps, err, gap, sliding, n = network(folder, i, backtrack=True)
            w.writerow(
                [
                    f"Joint {i}",
                    f"{steps} iterations, {sliding}/{n} sliding, maximum gap",
                    gap,
                    "m",
                    err,
                    "equilibrated",
                ]
            )
        except ArithmeticError as exc:
            w.writerow([f"Joint {i}", "", "", "", "", str(exc)])
    data = next(kw for group, ids, *_, kw in profiles() if group == "3D" and ids == [6])
    try:
        for r, _, t, _ in section_ssr(**data, retry_scaling=True):
            lo, hi = r["lower"], r["upper"]
            w.writerow(
                [
                    "3D 6",
                    f"{len(t)} triangles, {lo} to {hi}",
                    (lo + hi) / 2,
                    "FS",
                    r["unstable"]["residual"],
                    "approximate section",
                ]
            )
    except ArithmeticError as exc:
        w.writerow(["3D 6", "", "", "", "", str(exc)])
    for case, task in [
        ("Consolidation 5", lambda add: strip(add, 5)),
        ("Stress 10 flexible", sand),
        ("Stress 10 rigid", lambda add: sand(add, rigid=True)),
    ]:

        def add(measure, unit, value, ref, case=case):
            w.writerow([case, measure, value, unit, "", "completed step"])
            sys.stdout.flush()

        try:
            task(add)
        except ArithmeticError as exc:
            w.writerow([case, "", "", "", "", str(exc)])


if __name__ == "__main__":
    rerun(Path(sys.argv[1]))
