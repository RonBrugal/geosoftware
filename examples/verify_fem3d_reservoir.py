"""RS3 3D 1. Resolve the phreatic break inside elements and clip ponding."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_embankment import embankment
from fem3d import Mesh, Solid
from fem3d_limit import strength_reduction


def case(level):
    linear, _, top, tag = embankment(level)
    mesh = Mesh(linear.vertices, linear.corners, 2)
    x, y, z = mesh.xyz.T
    fixed = np.c_[
        (x == 0) | (x == 180) | (z == 70), (y == 0) | (y == 225) | (z == 70), z == 70
    ]
    solid = Solid(mesh, 50000, 0.3, gamma=np.array([18.15, 21.58, 18.15, 18.15])[tag])
    # Only the upstream slope and bank experience reservoir pressure.
    submerged = top & (mesh.vertices[mesh.faces, 1].min(1) >= 102.5 - 1.0e-7)
    water = mesh.water_load(submerged, 97.0)
    _, Y, Z = mesh.points.T
    p = 9.81 * np.maximum(0, np.interp(Y, [47.5, 111.5], [75, 97]) - Z)
    result = strength_reduction(
        mesh,
        fixed,
        np.array([70, 150, 35, 10])[tag],
        np.array([0, 45, 15, 35])[tag],
        solid.gravity() + water,
        point_pressure=p,
        margin=True,
        retry_scaling=True,
        tol=0.009,
    )
    lo, hi = result["lower"], result["upper"]
    return [
        level,
        len(tag),
        *water.sum(0),
        lo,
        hi,
        (lo + hi) / 2,
        1.34,
        result["stable"]["residual"],
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "level",
            "cells",
            "fx",
            "fy",
            "fz",
            "lower",
            "upper",
            "geo",
            "reference",
            "residual",
        ]
    )
    for i in range(3):
        w.writerow(case(i))
        sys.stdout.flush()
