"""Screening reconstructions of the remaining RS3 manual sections. No plan geometry inferred."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_inputs import CASES, ROCK
from fem3d import Solid
from fem3d_limit import section_ssr
from fem3d_slope import terrain

# Approximate section width and relative heights at equal horizontal intervals.
# Manual pages are indexed from 1. Axis origins translated to the model base.
# 2 is normalized from the side view only. Other rows use Slide2 plots.
# Last number is a section reference (RS2 unless noted), never a 3D target.
DATA = {
    2: (19, 1, [1, 5, 9, 11, 12, 13, 14, 15, 15, 15, 1], None),
    3: (23, 312, [216, 191, 131, 111, 74, 69, 96, 145, 172, 211, 216], 1.55),
    4: (28, 312, [170, 227, 179, 181, 229, 228, 228, 227, 227, 227, 227], 2.31),
    5: (33, 3520, [3, 7, 27, 36, 37, 37, 36, 36, 29, 4, 3], 1.23),
    7: (48, 4600, [92, 92, 94, 96, 101, 102, 101, 106, 107, 110, 111], 0.71),
    9: (62, 960, [228, 215, 201, 177, 166, 155, 142, 125, 111, 111, 114], 1.3),
    10: (68, 457, [152, 152, 152, 152, 152, 147, 141, 136, 120, 94, 75], 0.98),
    12: (79, 3900, [188, 196, 206, 201, 166, 140, 124, 139, 186, 212, 212], 1.41),
    18: (118, 575, [157, 153, 144, 132, 128, 131, 144, 171, 194, 208, 220], 1.4),
    19: (124, 462, [119, 155, 186, 149, 127, 91, 72, 88, 126, 146, 150], 0.36),
    20: (131, 198, [101, 100, 121, 230, 240, 251, 257, 258, 260, 262, 290], 1.107),
    21: (135, 50, [81, 81, 81, 95, 135, 136, 143, 98, 81, 81, 81], 1.26),
    22: (142, 792, [96, 118, 144, 143, 126, 99, 77, 62, 61, 76, 84], 1.095),
    23: (147, 384, [177, 154, 137, 122, 106, 88, 77, 59, 40, 28, 18], 1.1),
    24: (154, 384, [190, 166, 146, 132, 114, 94, 84, 66, 45, 30, 30], 0.92),
    25: (160, 1115, [52, 33, 39, 88, 122, 154, 176, 201, 232, 247, 268], 1.26),
    26: (166, 262, [177, 170, 162, 144, 134, 120, 109, 100, 84, 69, 58], 0.78),
    27: (172, 302, [149, 163, 144, 130, 110, 89, 97, 123, 151, 175, 172], 1.74),
    28: (178, 353, [58, 62, 72, 92, 118, 142, 137, 131, 120, 117, 130], 1.84),
    29: (184, 25, [285, 285, 262, 206, 148, 93, 125, 180, 233, 286, 285], 0.73),
    30: (190, 3915, [186, 200, 178, 133, 96, 68, 65, 99, 141, 172, 194], 0.88),
    31: (197, 833, [194, 181, 174, 179, 167, 131, 102, 74, 78, 86, 94], 1.55),
    39: (194, 910, [17, 23, 29, 36, 42, 39, 58, 62, 70, 69, 69], 1.12),
    44: (231, 56, [28, 32, 46, 60, 74, 88, 105, 111, 111, 111, 111], 1.05),
    45: (236, 264, [119, 119, 119, 119, 119, 119, 95, 83, 83, 83, 83], 0.734),
    46: (241, 254, [129, 129, 129, 129, 129, 116, 80, 61, 60, 55, 54], 1.689),
}
PIXELS = [
    110,
    522,
    546,
    490,
    285,
    409,
    478,
    542,
    254,
    537,
    475,
    357,
    543,
    343,
    363,
    472,
    252,
    511,
    512,
    524,
    535,
    389,
    515,
    339,
    522,
    504,
]
SCALE = dict(zip(DATA, PIXELS, strict=True))
for i, ref in enumerate([2.1, 1.45, 1.41, 0.92], 14):
    DATA[i] = (
        94,
        8400,
        [75, 80, 96, 113, 130, 150, 172, 155, 160, 137, 110, 90, 75],
        ref,
    )
    SCALE[i] = 487

# Bottom to top, fractional depth breaks. Interfaces are sensitivity assumptions.
ZONES = {
    5: (
        [0.12, 0.25, 0.65],
        [(397, 34, 115), (0, 34, 115), (606, 26, 108), (209, 38, 115)],
    ),
    7: ([0.68, 0.72], [(1000, 15, 120), (0, 5.7, 115), (500, 19.3, 130)]),
    9: ([0.6], [(25, 24.23, 22.1), (30, 30, 21.7)]),
    10: (
        [0.53, 0.59, 0.77, 0.9],
        [
            (115, 26.5, 19),
            (10, 36, 18.2),
            (63, 22, 17.5),
            (38, 22.5, 17.3),
            (24, 23.7, 16.1),
        ],
    ),
    18: ([0.62, 0.72], [(400, 30, 19), (50, 25, 19), (400, 30, 19)]),
    19: (
        [0.35, 0.52, 0.55, 0.67, 0.8],
        [
            (150, 35, 24),
            (35, 30, 15),
            (2, 15, 15),
            (20, 25, 18),
            (30, 28, 18),
            (2, 15, 15),
        ],
    ),
    21: (
        [0.18, 0.36, 0.56, 0.78],
        [(15, 25, 18), (0, 35, 18), (0, 33, 18), (0, 28, 18), (10.5, 35, 18)],
    ),
    23: (
        [0.58, 0.65, 0.69],
        [(10000, 65, 23.544), (0, 25, 20.601), (0, 25, 20.601), (36, 22, 17.658)],
    ),
    24: (
        [0.58, 0.65, 0.69, 0.85],
        [
            (10000, 65, 24.525),
            (0, 25, 22.563),
            (0, 25, 23.544),
            (29, 18, 21.582),
            (36, 22, 17.658),
        ],
    ),
    25: ([0.92], [(540, 31.3, 25.506), (45, 26, 19.8162)]),
    26: ([0.7], [(500, 42, 23), (100, 19, 18)]),
    28: ([0.5], [(100, 45, 20), (38, 10, 20)]),
    39: (
        [0.25, 0.31, 0.36, 0.39, 0.6],
        [
            (568, 36.1, 24),
            (0, 10, 24),
            (35, 30, 15),
            (0, 30, 15),
            (35, 17, 20),
            (20, 25, 18),
        ],
    ),
    44: (
        [0.35, 0.49, 0.55, 0.68, 0.82],
        [
            (51, 24, 23.5),
            (19, 35, 21),
            (36, 25, 21.3),
            (6, 34, 17.5),
            (13, 10, 18.9),
            (7, 13, 20),
        ],
    ),
    45: (
        [0.55, 0.7, 0.83],
        [(0, 38, 21.2), (0, 36, 21.2), (0, 31, 21.2), (0, 34, 21.2)],
    ),
    46: ([0.1, 0.4, 0.8], [(0, 33, 21), (0, 28, 20), (0, 30, 18), (0, 35, 20.5)]),
}


def model(i):
    page, width, profile, _ref = DATA[i]
    key = ("E" if i >= 39 else "3D") + str(i)
    x = np.linspace(0, width, len(profile))
    z = np.asarray(profile) * width / SCALE[i]
    if i == 2:
        z = z / 6
    span = {39: 300, 44: 100, 45: 264, 46: 200}.get(i, width * 0.25)
    breaks, mats = ZONES.get(i, ([], [CASES.get(key, (0, 0, ROCK.get(key, [0])[-1]))]))
    grids = np.array([np.tile(z * b, (3, 1)) for b in [0, *breaks, 1]])
    mesh, ids = terrain(
        x, [0, span / 2, span], grids, [2 if len(mats) < 4 else 1] * len(mats), 1
    )
    gamma = np.array(mats)[ids, 2]
    solid = Solid(mesh, 5e4, 0.3, gamma=gamma)
    a, b, h = mesh.xyz.T
    fixed = np.c_[np.isin(a, [0, width]), np.isin(b, [0, span]), h == 0]
    fixed[h == 0] = True
    kh = 0.2 if i in (16, 17) else 0.1015 if i == 45 else 0
    ru = 0.3 if i in (15, 17) else 0
    load = solid.gravity()
    load[:, 0] = -kh * load[:, 2]
    gx, _, gz = mesh.points.T
    head = np.interp(gx, x, z)
    p = ru * gamma * (head - gz)
    water = None
    if i in (7, 9, 24, 26, 39):
        wt = {7: 0.95, 9: 0.6, 24: 0.85, 26: 0.95, 39: 0.45}[i] * z
        water = list(zip(x, wt))
        p = (62.4 if i == 7 else 9.81) * np.maximum(0, np.interp(gx, x, wt) - gz)
    r = solid.solve(load, fixed, _gauss_pressure=np.repeat(p, solid.q))
    scope = "assumed layer geometry" if i in ZONES else "single material"
    if i in (30, 31):
        scope = "one rock unit"
    if i == 2:
        scope = "normalized side view only, no lining"
    if i in (20, 22):
        scope = "one isotropic unit"
    if i in (45, 46):
        scope = "MC subset only"
    opts = {
        "surface": list(zip(x, z)),
        "layers": [list(zip(x, z * t)) for t in breaks[::-1]],
        "materials": mats[::-1],
        "kh": kh,
        "water": water,
        "gw": 62.4 if i in (5, 7) else 9.81,
        "rock": ROCK[key][:4] if key in ROCK else None,
        "ru": ru,
    }
    return [key, page, width, span, len(mesh.cells), r.residual, scope], opts


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "page",
            "width",
            "span",
            "tets",
            "gravity_residual",
            "scope",
            "level",
            "section_fs",
            "target_type",
            "section_reference",
            "difference_pct",
            "error",
        ]
    )
    for i in sorted(DATA):
        row = []
        try:
            row, opts = model(i)
            ref = DATA[i][-1]
            if not ref:
                w.writerow(row + [""] * 6)
                continue
            for j, (r, *_) in enumerate(section_ssr(**opts, density=10)):
                fs = (r["lower"] + r["upper"]) / 2
                w.writerow(
                    row
                    + [
                        j,
                        fs,
                        "Slide2 GLE" if i in (20, 22, 45, 46) else "RS2",
                        ref,
                        100 * (fs / ref - 1),
                        "",
                    ]
                )
                sys.stdout.flush()
        except (ArithmeticError, ValueError) as exc:
            w.writerow((row or [i] + [""] * 6) + [""] * 5 + [str(exc)])
            sys.stdout.flush()
