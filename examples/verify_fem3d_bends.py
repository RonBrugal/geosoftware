"""Reconstructed vertical cuts, coarse T4 mesh, normal end rollers."""

import sys

import numpy as np

from fem3d import Mesh, Solid
from fem3d_limit import refine_tetrahedra, strength_reduction
from fem3d_paths import miter_sweep


def bend(i):
    a, h, b = (8, 5, 10) if i == 18 else (20, 10, 20)
    x = [0, a / 2, a, a + b / 2, a + b]
    points = [[u, z] for z in (0, h) for u in x] + [[u, 2 * h] for u in x[2:]]
    tri = []
    for j in [0, 1, 2, 3, 7, 8]:
        k = j + (5 if j < 5 else 3)
        tri.extend([[j, j + 1, k], [j + 1, k, k + 1]])
    # Figure 16(b) shows a full square. The miter sweep degenerates at the inner corner.
    if i == 16:
        xyz = [0, 10, 20, 30, 40]
        m = Mesh.box(xyz, xyz, [0, 10, 15, 20], 1)
        X, Y, Z = m.xyz[m.corners].mean(1).T
        ids, idx = np.unique(
            m.corners[(Z < 10) | ((X > 20) & (Y < 20))], return_inverse=True
        )
        return Mesh(m.xyz[ids], idx.reshape(-1, 4), 1), np.array(
            [[20.0, 0], [20, 20], [40, 20]]
        )
    if i in (15, 18):
        path = np.c_[np.zeros(5), np.linspace(0, 60 if i == 15 else 20, 5)]
        origin = 0
    else:
        # Figure 17(b) puts the cut directly on the alignment.
        angle = np.radians(90 if i == 16 else 45)
        path = np.array(
            [[0, 0], [0, 20], [20 * np.sin(angle), 20 + 20 * np.cos(angle)]]
        )
        origin = a
    return miter_sweep(
        points,
        tri,
        path,
        origin,
        spans=3 if i in (16, 17) and "coarse" not in sys.argv else 1,
    ), path


if __name__ == "__main__":
    print("case,level,tets,lower,upper,reference,residual")
    for i in [15, 16, 17, 18]:
        if "quadratic" in sys.argv and i in (15, 18):
            continue
        m, path = bend(i)
        quadratic = "quadratic" in sys.argv
        if quadratic:
            m = Mesh(m.vertices, m.corners, 2)
        for level in range(1 if quadratic else 2):
            z = m.xyz[:, 2]
            ends = np.zeros(len(z), bool)
            frames = np.tile(np.eye(3), (len(z), 1, 1))
            for j, k in [(0, 1), (-1, -2)]:
                end = np.isclose((m.xyz[:, :2] - path[j]) @ (path[k] - path[j]), 0)
                axis = path[k] - path[j]
                dx, dy = axis / np.linalg.norm(axis)
                frames[end, :2, :2] = [[dy, dx], [-dx, dy]]
                ends |= end
            fixed = np.c_[z == 0, ends | (z == 0), z == 0]
            if "fixed" in sys.argv:
                fixed[:, 0] |= ends
            s = Solid(m, 1, 0.2, gamma=17.64 if i == 18 else 20)
            try:
                r = strength_reduction(
                    m,
                    fixed,
                    24.5 if i == 18 else 40,
                    20,
                    s.gravity(),
                    frames=frames,
                    margin=quadratic,
                    tol=0.035 if quadratic else 0.006,
                    tension=0 if "cutoff" in sys.argv else None,
                )
            except ArithmeticError as e:
                print(i, e, file=sys.stderr)
                break
            sol = r["unstable"]
            print(
                i,
                level,
                len(m.cells),
                r["lower"],
                r["upper"],
                [0.74, 0.64, 0.56, 1.71][i - 15],
                sol["residual"],
                sep=",",
                flush=True,
            )
            if quadratic:
                break
            m, _ = refine_tetrahedra(m, np.linalg.norm(sol["strain"], axis=1), 0.2)
