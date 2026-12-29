"""End-section diagnostics only. Reference FS and material values from RS3 Joint tables and projects."""

import csv
import sys
from pathlib import Path

from examples.verify_fem3d_networks import read
from fem3d_traces import trace_reduction

TARGETS = dict(enumerate([0.78, 1.14, 1.3, 1.9, 1.31, 1.59, 0.74, 1.17, 1.0, 1.44], 7))


def run(folder, i):
    mesh, faces, (_, _, _, _, cj, pj) = read(folder, i)
    gamma = {7: 25, 13: 25.506, 14: 19.62, 15: 19.62, 16: 27}.get(i, 26.1) / 1000
    mat = {
        7: None,
        8: None,
        10: None,
        13: (0.06, 39, 0.075),
        14: (0.025, 25, 0),
        15: (0.025, 25, 0),
        16: (10.5, 35, 0.2),
    }.get(i, (0.675, 43, 0))
    r = trace_reduction(mesh, faces, gamma, (cj, pj), mat)
    fs = (r["lower"] + r["upper"]) / 2
    ref = TARGETS[i]
    return [
        i,
        r["triangles"],
        r["links"],
        r["lower"],
        r["upper"],
        fs,
        ref,
        100 * (fs / ref - 1),
        r["stable"]["residual"],
        "",
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "triangles",
            "links",
            "lower",
            "upper",
            "geo",
            "reference",
            "difference_pct",
            "residual",
            "error",
        ]
    )
    for i in list(map(int, sys.argv[2:])) or [16, 15, 13, 14, 9, 11, 12, 7, 10, 8]:
        try:
            w.writerow(run(Path(sys.argv[1]), i))
        except (ValueError, ArithmeticError) as e:
            w.writerow([i, "", "", "", "", "", TARGETS[i], "", "", str(e)])
        sys.stdout.flush()
