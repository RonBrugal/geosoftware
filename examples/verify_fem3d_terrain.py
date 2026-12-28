"""Digitized dam sections and the tabulated Oregon catchment. See FEM3D_REVIEW.md."""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from fem3d import Solid
from fem3d_extensions import loft
from fem3d_limit import section_ssr, strength_reduction


def dams():
    for i in (40, 41, 42):
        # Figures 40-42. Treat the dimensions, weights and strengths as SI per text and plotted scale.
        mats = (
            [(40, 25, 18), (125, 0, 19), (50, 0, 17), (80, 15, 20), (200, 35, 24)]
            if i == 40
            else [(20, 24, 18), (15, 4, 19), (35, 10, 17), (60, 30, 20), (200, 35, 24)]
        )
        water = (
            None
            if i == 40
            else [
                (-20, 34),
                (109, 34),
                (113, 30),
                (116, 9),
                (118, 8),
                (175, 7),
                (200, 7),
            ]
        )
        if i == 42:
            water = [
                (-20, 7),
                (5, 7),
                (85, 33.5),
                (109, 34),
                (113, 30),
                (116, 9),
                (118, 8),
                (175, 7),
                (200, 7),
            ]
        yield (
            i,
            [1.01, 0.92, 0.65][i - 40],
            400,
            {
                "surface": [(-20, 7), (5, 7), (95, 37), (115, 37), (175, 7), (200, 7)],
                "base": -30,
                "layers": [
                    [
                        (-20, 7),
                        (38, 7),
                        (98, 19),
                        (102, 35),
                        (108, 35),
                        (113, 7),
                        (200, 7),
                    ],
                    [(-20, 7), (200, 7)],
                    [(-20, 1), (200, 1)],
                    [(-20, -7), (200, -7)],
                ],
                "materials": mats,
                "water": water,
            },
        )
    yield (
        43,
        0.79,
        105,
        {
            "surface": [
                (0, 4),
                (27, 6.5),
                (35.5, 9),
                (38, 9),
                (70, 1.5),
                (70.5, 0),
                (105, -1.5),
            ],
            "materials": [
                (28.7, 0, 18.1),
                (19.2, 0, 17.3),
                (7.2, 0, 12.6),
                (12.6, 0, 14.9),
                (15, 0, 15.5),
                (9.6, 15, 18.1),
                (37.1, 0, 16.5),
                (41.9, 0, 16.5),
                (46.7, 0, 16.5),
                (47.9, 0, 16.5),
            ],
            "layers": [
                [(0, 1.5), (18, 2.5), (35.5, 6), (38, 6), (46, 3), (70, 1.5)],
                [(0, 0), (70.5, 0), (105, -1.5)],
            ]
            + [[(0, z), (105, z)] for z in [-1.5, -4.5, -6.5, -12, -16, -19.5, -24.2]],
            "base": -27,
            "water": [(0, 8), (30, 8), (70, 1.5), (70.5, 0), (105, -1.5)],
        },
    )


def catchment(segments, order=1):
    data = np.loadtxt(
        Path(__file__).parent / "fem3d_review/catchment.csv", delimiter=",", skiprows=1
    )
    sections = []
    for y in np.unique(data[:, 2]):
        a = data[(data[:, 0] == 0) & (data[:, 2] == y) & (data[:, 3] > 245)]
        a = a[np.argsort(a[:, 1])]
        x = np.linspace(a[0, 1], a[-1, 1], segments + 1)
        z = np.interp(x, a[:, 1], a[:, 3])
        sections.append(
            (y, np.array([(u, h) for u, v in zip(x, z) for h in (245, v - 5, v)]))
        )
    tri = []
    for j in range(segments):
        for k in (3 * j, 3 * j + 1):
            tri.extend([[k, k + 1, k + 3], [k + 3, k + 1, k + 4]])
    m = loft(sections[0][1], tri, sections, order)
    wt = data[data[:, 0] == 1, 1:]
    p = LinearNDInterpolator(wt[:, :2], wt[:, 2])(m.points[:, :2])
    p = np.where(
        np.isnan(p), NearestNDInterpolator(wt[:, :2], wt[:, 2])(m.points[:, :2]), p
    )
    _, y, z = m.xyz.T
    fixed = np.c_[z == 245, (y == 0) | (y == 28) | (z == 245), z == 245]
    edge = np.zeros(len(m.vertices), bool)
    edge.reshape(7, -1)[:, [0, 1, 2, -3, -2, -1]] = True
    fixed[: len(edge), 0] |= edge
    for (a, b), j in m.mid.items():
        if edge[a] and edge[b] and abs(m.xyz[a, 0] - m.xyz[b, 0]) < 10:
            fixed[j, 0] = True
    return m, fixed, 9.81 * np.maximum(p - m.points[:, 2], 0)


def sections():
    quadratic = "quadratic" in sys.argv
    for i, ref, span, kw in [] if quadratic else dams():
        try:
            for level, (r, _, t, norm) in enumerate(section_ssr(**kw, density=18)):
                print(
                    i,
                    level,
                    len(t),
                    r["lower"],
                    r["upper"],
                    ref,
                    r["unstable"]["residual"],
                    sep=",",
                    flush=True,
                )
        except ArithmeticError as e:
            print(i, e, file=sys.stderr)
    for n in [3, 5]:
        m, f, p = catchment(n, 2 if quadratic else 1)
        if quadratic:
            p = p.reshape(-1, 4).mean(1)
        try:
            r = strength_reduction(
                m,
                f,
                22,
                40,
                Solid(m, 1, 0.2, gamma=13.73).gravity(),
                p,
                tol=0.03 if quadratic else 0.015,
                margin=quadratic,
            )
            print(
                "catchment",
                n,
                len(m.cells),
                r["lower"],
                r["upper"],
                0.97,
                r["unstable"]["residual"],
                sep=",",
                flush=True,
            )
        except ArithmeticError as e:
            print(n, e, file=sys.stderr)


if __name__ == "__main__":
    print("case,level,elements,lower,upper,reference,residual")
    sections()
