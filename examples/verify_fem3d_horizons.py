"""Reconstruct sections from RS3 figures 7.2, 26.2 and 30.2. Estimated transverse shape."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_prisms import RS3
from examples.verify_fem3d_profiles import DATA, ROCK, ZONES
from fem3d import Solid
from fem3d_limit import localized_reduction
from fem3d_slope import stratigraphy


def horizon_inputs(i):
    width = DATA[i][1]
    if i == 7:
        # Fig 7.2 on a 3200px page. Origin of plotted section is 600 ft west of X=0.
        x = (
            (
                np.array(
                    [
                        410,
                        540,
                        585,
                        655,
                        680,
                        785,
                        870,
                        980,
                        1085,
                        1140,
                        1180,
                        1217,
                        1315,
                    ]
                )
                - 410
            )
            * width
            / 905
        )
        top = np.array(
            [208, 195, 183, 183, 176, 175, 166, 156, 143, 134, 128, 119, 119]
        )
        base = np.array(
            [216, 203, 201, 194, 193, 186, 181, 183, 186, 168, 155, 152, 144]
        )
        clay = np.array(
            [208, 195, 193, 188, 187, 179, 174, 177, 160, 157, 150, 145, 135]
        )
        h = (492 - np.array([base, clay, top])) * width / 905
        head = np.interp(
            x, [0, 1400, 1700, 2600, 3850, 4600], [1620, 1620, 1630, 1650, 1700, 1750]
        )
        divisions = [1, 1, 1]
    elif i == 26:
        x = np.linspace(0, width, 11)
        h = (
            (
                702
                - np.array(
                    [
                        [599, 603, 605, 613, 624, 637, 649, 660, 664, 667, 668],
                        [557, 564, 571, 585, 592, 604, 611, 617, 630, 642, 654],
                    ]
                )
            )
            * width
            / 198
        )
        head = h[-1] - width / 198
        divisions = [1, 2]
    else:
        x = (
            (
                np.array(
                    [
                        111,
                        128,
                        160,
                        175,
                        210,
                        245,
                        280,
                        310,
                        340,
                        364,
                        400,
                        442,
                        490,
                        530,
                        547,
                    ]
                )
                - 111
            )
            * width
            / 436
        )
        h = (
            (
                684
                - np.array(
                    [
                        [
                            531,
                            534,
                            519,
                            519,
                            550,
                            578,
                            603,
                            618,
                            631,
                            635,
                            613,
                            581,
                            546,
                            524,
                            531,
                        ]
                    ]
                )
            )
            * width
            / 436
        )
        head = x * 0
        divisions = [3]
    return width, x, h, head, divisions


def horizons(i, reverse=False, section=False, *, tight=False):
    width, x, h, head, divisions = horizon_inputs(i)
    span = width * (0.10 if section else {7: 0.8, 26: 1.0, 30: 1.0}[i])
    ys = span * np.array(
        [0, 1] if section else ([0, 0.33, 0.67, 1] if i == 30 else [0, 0.5, 1])
    )
    xy = np.array([(a, b) for b in ys for a in x])
    n = len(x)
    cells = [
        tri
        for k in range(len(ys) - 1)
        for j in range(n * k, n * k + n - 1)
        for tri in ((j, j + 1, j + n), (j + 1, j + n, j + n + 1))
    ]
    levels = np.tile(np.vstack([x * 0, h]), (1, len(ys)))
    if i == 26 and not section:
        # Front view, Fig 26.1. Approximate lower flanks at crest, diminishing downhill.
        for start in (0, 2 * n):
            levels[-1, start : start + n] -= np.linspace(23, 3, n)
    m, ids = stratigraphy(xy, cells, levels, divisions, reverse=reverse)
    if i == 30:
        rock = ROCK["3D30"][:4]
        offset = abs(m.vertices[m.corners, 1].mean(1) / span - 0.5)
        mask = (offset > 0.17) & (not section)
        c, phi, gamma = np.tile([300, 25, 20], (len(ids), 1)).T
    else:
        rock = mask = None
        c, phi, gamma = np.array(ZONES[i][1])[ids].T

    def build(mesh, parent):
        a, b, z = mesh.xyz.T
        fixed = np.c_[
            np.isclose(a, 0) | np.isclose(a, width),
            np.isclose(b, 0) | np.isclose(b, span),
            z == 0,
        ]
        fixed[z == 0] = True
        load = Solid(mesh, 5e4, 0.3, gamma=gamma[parent]).gravity()
        gx, gy, gz = mesh.points.T
        wt = np.interp(gx, x, head)
        if i == 26 and not section:
            wt -= abs(2 * gy / span - 1) * (23 - 20 * gx / width)
        if i == 7:
            surface = np.isclose(z, np.interp(a, x, h[-1]))[mesh.faces].all(1)
            load += mesh.water_load(
                surface, np.interp(mesh.vertices[:, 0], x, head), 62.4
            )
        return {
            "fixed": fixed,
            "c": c[parent],
            "phi": phi[parent],
            "load": load,
            "point_pressure": (62.4 if i == 7 else 9.81) * np.maximum(0, wt - gz),
            "rock": rock,
            "rock_mask": None if rock is None else mask[parent],
            "dilation": 0 if rock is None else None,
            "margin": True,
            "tol": 0.002 if tight else 0.022,
            "retry_scaling": True,
        }

    return m, build


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "section",
            "reverse",
            "level",
            "cells",
            "geo",
            "reference",
            "difference_pct",
            "lower",
            "upper",
            "residual",
        ]
    )
    tight = "--tight" in sys.argv
    extended = "--extended" in sys.argv
    tight = tight or extended
    for i in [7, 30] if extended else [26] if tight else (7, 26, 30):
        for section, rev in [(True, False), (False, False), (False, True)]:
            if tight and not extended and section:
                continue
            if extended and not section and i == 30:
                continue
            ref = DATA[i][-1] if section else RS3[i]
            try:
                for l, r in enumerate(
                    localized_reduction(
                        *horizons(i, rev, section, tight=tight),
                        levels=3 if tight else 2,
                    )
                ):
                    fs = (r["lower"] + r["upper"]) / 2
                    w.writerow(
                        [
                            i,
                            section,
                            rev,
                            l,
                            r["cells"],
                            fs,
                            ref,
                            100 * (fs / ref - 1),
                            r["lower"],
                            r["upper"],
                            r["stable"]["residual"],
                        ]
                    )
                    sys.stdout.flush()
            except (ArithmeticError, ValueError) as e:
                print(i, section, rev, e, file=sys.stderr, flush=True)
