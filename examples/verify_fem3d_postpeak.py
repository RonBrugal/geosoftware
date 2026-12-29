"""Two rigidly translating tetrahedral halves, exact linear interface degradation."""

import numpy as np

from fem3d import Mesh, Solid
from fem3d_interaction import JointNetwork
from fem3d_paths import arc_path, split_network


def path():
    m = Mesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]],
        [[0, 1, 2, 3], [0, 2, 1, 4]],
        1,
    )
    m, left, right = split_network(m, [[0, 1, 2]])
    joint = JointNetwork(
        m, left, right, 1000, 500, 3, 0, tension=1, residual=1, distance=0.02
    )
    solid = Solid(m, 1000, 0.3, piles=[joint])
    fixed = np.ones_like(m.xyz, bool)
    moving = np.unique(m.cells[np.any(np.isin(m.cells, right), axis=1)])
    fixed[moving, 0] = False
    load = np.zeros_like(m.xyz)
    load[right, 0] = 1 / 6
    for force, r in arc_path(solid, fixed, load, 0.002, 34, scale=0.0005):
        d = r.displacement[right, 0].mean()
        exact = min(500 * d, max(1, 3 - 125 * (d - 0.006)))
        yield d, force, exact, r.residual


if __name__ == "__main__":
    print("movement,shear,exact,residual")
    for row in path():
        print(*row, sep=",")
