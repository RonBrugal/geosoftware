"""RS3 Consolidation 5 geometry with prescribed average settlement in place of the pressure ramp."""

import numpy as np

from fem3d import Mesh, Solid


def continuation():
    x = np.r_[np.linspace(0, 1, 5), np.geomspace(1, 16, 8)[1:]]
    z = -np.r_[0, np.geomspace(0.1, 8, 11)][::-1]
    m = Mesh.box(x, [0, 1], z, 2)
    a, _, h = m.xyz.T
    fixed = np.c_[(a == 0) | (a == 16), np.ones(len(a), bool), h == -8]
    load = m.traction(((h[m.faces] == 0) & (a[m.faces] <= 1)).all(1), [0, 0, -1])
    s = Solid(m, 200, 0.3, strength={"c": 1, "phi": 20, "dilation": 0, "tension": 1e6})
    for r in s.consolidate(
        fixed,
        m.vertices[:, 2] == 0,
        0.01,
        9.81,
        np.linspace(0.02, 0.32, 16),
        load,
        control=(load, lambda t: 0.5 * t),
        storage=1e-7,
        max_cuts=3,
        max_iter=45,
    ):
        yield [
            r["time"],
            r["load_factor"],
            np.sum(load * r["displacement"]),
            r["iterations"],
            r["cut_depth"],
        ]


if __name__ == "__main__":
    print("time,pressure,settlement,iterations,cuts")
    for row in continuation():
        print(*row, sep=",", flush=True)
