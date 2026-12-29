"""Adaptive zero-tension bend checks, rebuilt loads and local end supports."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_bends import bend
from fem3d import Mesh, Solid
from fem3d_slope import adaptive


def setup(m, path):
    z = m.xyz[:, 2]
    ends = np.zeros(len(z), bool)
    frames = np.tile(np.eye(3), (len(z), 1, 1))
    for j, k in [(0, 1), (-1, -2)]:
        axis = path[k] - path[j]
        end = np.isclose((m.xyz[:, :2] - path[j]) @ axis, 0)
        dx, dy = axis / np.linalg.norm(axis)
        frames[end, :2, :2] = [[dy, dx], [-dx, dy]]
        ends |= end
    return {
        "fixed": np.c_[z == 0, ends | (z == 0), z == 0],
        "frames": frames,
        "c": 40,
        "phi": 20,
        "load": Solid(m, 1, 0.2, gamma=20).gravity(),
        "tension": 0,
        "margin": True,
        "tol": 0.015,
    }


def run(i, order):
    mesh, path = bend(i)
    mesh = Mesh(mesh.vertices, mesh.corners, order)
    return adaptive(
        mesh,
        lambda m, ids: setup(m, path),
        levels=4 if order == 1 else 3,
        fraction=0.065 if order == 2 else 0.18,
        budget=460 if order == 2 else 1100,
    )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "order",
            "level",
            "cells",
            "lower",
            "upper",
            "change",
            "peak",
            "status",
        ]
    )
    for order in (1, 2):
        for i in (16, 17):
            try:
                result = run(i, order)
                for row in result["history"]:
                    w.writerow([i, order, *row.values(), result["status"]])
            except ArithmeticError as exc:
                print(i, order, exc, file=sys.stderr)
            sys.stdout.flush()
