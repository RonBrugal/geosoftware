"""Point queries on first groundwater variants. References read from RS3 manual figures."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from examples.verify_fem3d_water import solve

CASES = (4, 5, 6, 7, 8, 9, 11, 12, 13, 19, 20, 21, 22)


def sample(m, h, x, z):
    """Linear T4 interpolation at mid-thickness. Reject extrapolation."""
    v = m.vertices
    point = [x, 0.5 * (v[:, 1].min() + v[:, 1].max()), z]
    weights = np.einsum("nij,nj->ni", m.grad, point - v[m.corners[:, 0]])
    weights[:, 0] += 1
    j = np.argmax(weights.min(1))
    if weights[j].min() < -1.0e-5:
        raise ValueError(f"Off-mesh point {point}")
    return h[m.corners[j]] @ weights[j]


def query(i, m, r):
    _x, _y, z = m.vertices.T
    t = r["time"]
    h = r["head"]

    def at(a, b):
        return sample(m, h, a, b)

    if i == 4:
        yield (
            "drain release height",
            z[r["draining"]].max(initial=0.0),
            0.440,
            "Table 4-1 y1",
        )
    if i == 5:
        yield "minimum pressure head", np.min(h - z), -0.20922, "Fig 5-4b legend"
    if i == 6:
        for d, ref in [(0, -4.50), (6, 1.30), (12, 7.06)]:
            yield (
                f"pressure head at depth {d}",
                at(26, 12 - d) - (12 - d),
                ref,
                "Fig 6-7",
            )
    if i == 7:
        for a, ref in [(0.7, 0.47), (1.2, 0.56), (2.2, 0.655)]:
            yield f"total head x={a} z=0.3", at(a, 0.3), ref, "Fig 7-8"
    if i == 8:
        yield "maximum total head", h.max(), 0.3472, "Fig 8-5b legend"
    if i == 9:
        yield (
            "homogeneous dam inflow",
            np.maximum(r["reaction"], 0).sum(),
            2.2997e-5,
            "Fig 9-7a RS2 annotation",
        )
    if i == 11:
        yield (
            "release height",
            z[r["draining"]].max(initial=0.0),
            19.464,
            "Section 11.3.1",
        )
    if i == 12:
        for d, ref in [(10, 36.3), (20, 23.3), (30, 11.5)]:
            yield f"center head at depth {d}", at(10, 40 - d), ref, "Fig 12-6"
    if i == 13:
        for b, ref in [(10, 10.0), (20, 20.5), (30, 31.5)]:
            yield f"center head at z={b}", at(0, b), ref, "Fig 13-6"
    if i == 19 and t == 16383 * 3600:
        yield (
            "phreatic elevation x=26",
            brentq(lambda b: at(26, b) - b, 0, 12),
            6.6,
            "Fig 19-5b estimated",
        )
    if i == 20 and t / 3600 in (0.6, 19656):
        for a, ref in zip(
            [30, 35, 40, 45],
            [2.8, 2.5, 2.2, 1.8] if t < 3600 else [8.0, 7.0, 5.7, 3.55],
        ):
            yield f"slope total head x={a}", at(a, (52 - a) / 2), ref, "Fig 20-8"
    if i == 21 and t / 60 in (73, 416, 792, 11340):
        for a, ref in zip(
            [3, 5, 10],
            {
                73: [-2.8, -5.05, -5.0],
                416: [-1.7, -4.15, -5.0],
                792: [-1.55, -3.38, -4.95],
                11340: [-0.42, -1.48, -2.8],
            }[t / 60],
        ):
            yield f"surface pressure head x={a}", at(a, 10) - 10, ref, "Fig 21-10"
    if i == 22 and t in (4.6, 31, 208):
        for d, ref in zip(
            [0, 0.2, 0.6],
            {
                4.6: [0.39, 0.37, 0.305],
                31: [0.60, 0.585, 0.405],
                208: [0.86, 0.84, 0.615],
            }[t],
        ):
            yield f"total head x=1.6 depth={d}", at(1.6, 1 - d), ref, "Fig 22-7"


def run(folder, case):
    for m, r in solve(case, folder, fields=True):
        for label, value, ref, source in query(case, m, r):
            yield [
                case,
                r["time"] if case >= 19 else "",
                label,
                "m3/s" if case == 9 else "m",
                value,
                ref,
                100 * (value - ref) / abs(ref),
                source,
            ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "seconds",
            "measurement",
            "unit",
            "geo",
            "reference",
            "difference_pct",
            "source",
        ]
    )
    for i in CASES:
        try:
            w.writerows(run(Path(sys.argv[1]), i))
        except (ValueError, ArithmeticError) as e:
            print(i, e, file=sys.stderr)
        sys.stdout.flush()
