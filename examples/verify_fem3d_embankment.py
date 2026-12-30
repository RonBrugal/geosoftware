"""RS3 slope 3D 1, half valley with conforming banks and core. Figures 1.1–1.3."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_valley import run
from fem3d import Mesh


def embankment(level=0):
    # Horizontal stations follow the two shell faces, core and side bank.
    # Map a logical grid onto the moving sections, retaining the foundation
    # and abutment but omitting cells above the water-side and air-side slopes.
    if level not in (0, 1, 2):
        raise ValueError("Use mesh level 0, 1 or 2")
    z = np.r_[70, np.linspace(75, 97, 4 + level), 100]
    x = np.r_[0, np.linspace(1, 2, 3 + level)]
    y = np.r_[0, np.linspace(1, 2, 2 + level), 2.5, 3, 4, 5]
    grid = Mesh.box(x, y, z, 1)
    a, b, h = grid.points.T
    keep = (h < 75) | (a < 1) | ((b > 1) & (b < 4))
    # Bed and bank = 2, core = 3, downstream = 1, upstream = 4.
    tag = np.where((h < 75) | (a < 1), 1, np.where(b < 2, 0, np.where(b < 3, 2, 3)))
    A, B, Z = grid.vertices.T
    t = np.clip((Z - 75) / 25, 0, 1)
    bank = 145 - 50 * t
    X = np.where(A < 1, 0, bank + (A - 1) * (180 - bank))
    Y = (1 - t) * np.interp(
        B, range(6), [0, 47.5, 73.5, 132, 177.5, 225]
    ) + t * np.interp(B, range(6), [0, 97.5, 97.5, 102.5, 102.5, 225])
    xyz, ids = np.unique(np.c_[X, Y, Z], axis=0, return_inverse=True)
    cells = ids.reshape(-1)[grid.corners]
    # Prisms taper to the crest. Only remove tets with a repeated vertex.
    keep &= (np.diff(np.sort(cells, axis=1), axis=1) > 0).all(1)
    used, mapped = np.unique(cells[keep], return_inverse=True)
    m = Mesh(xyz[used], mapped.reshape(-1, 4), 1)
    X, Y, Z = m.vertices.T
    p = 9.81 * np.maximum(0, np.interp(Y, [47.5, 111.5], [75, 97]) - Z)
    wall = np.zeros(len(m.faces), bool)
    for coord, value in [(X, 0), (X, 180), (Y, 0), (Y, 225), (Z, 70)]:
        wall |= np.isclose(coord[m.faces], value).all(1)
    return m, p, ~wall, tag[keep]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "level",
            "mode",
            "cells",
            "lower",
            "upper",
            "geo",
            "reference",
            "difference_pct",
            "residual",
        ]
    )
    for level in range(3):
        for mode in ["linear", "linear drained"] if level == 0 else ["linear"]:
            try:
                row, _ = run(mode, domain=embankment(level))
                w.writerow([level, *row])
                sys.stdout.flush()
            except ArithmeticError as e:
                print(level, mode, e, file=sys.stderr)
