"""RS3 3D 11. Coarse associated collapse diagnostic of a vertical end cut."""

import numpy as np

from fem3d import Mesh, Solid
from fem3d_limit import refine_tetrahedra, strength_reduction


def cut():
    section = [[x, z] for z in [0, 5] for x in [0, 10, 20, 30]] + [[10, 15], [20, 15]]
    triangles = [
        [0, 1, 5],
        [5, 4, 0],
        [1, 2, 6],
        [6, 5, 1],
        [2, 3, 7],
        [7, 6, 2],
        [4, 5, 8],
        [5, 6, 9],
        [9, 8, 5],
        [6, 7, 9],
    ]
    m = Mesh.sweep(section, triangles, [0, 5, 10, 15, 20], 1)
    _, y, z = m.xyz[m.corners].mean(1).T
    ids, ix = np.unique(m.corners[(y > 5) | (z < 5)], return_inverse=True)
    return Mesh(m.xyz[ids], ix.reshape(-1, 4), 1)


if __name__ == "__main__":
    import sys

    m = cut()
    if "quadratic" in sys.argv:
        m = Mesh(m.vertices, m.corners, 2)
    print("level,tets,lower,upper,reference,residual")
    for level in range(2 if m.order == 2 else 4):
        x, y, z = m.xyz.T
        fixed = np.c_[
            (x == 0) | (x == 30) | (z == 0), (y == 0) | (y == 20) | (z == 0), z == 0
        ]
        r = strength_reduction(
            m,
            fixed,
            10,
            18,
            Solid(m, 10000, 0.3, gamma=15).gravity(),
            margin=m.order == 2,
        )
        b = r["unstable"]
        print(
            level,
            len(m.cells),
            r["lower"],
            r["upper"],
            0.47,
            b["residual"],
            sep=",",
            flush=True,
        )
        m, _ = refine_tetrahedra(
            m,
            np.linalg.norm(b["strain"], axis=1).reshape(len(m.cells), -1).max(1),
            0.22,
        )
