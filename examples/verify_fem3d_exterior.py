"""RS3 Stress 1. Same 2 m core, radial elastic exterior instead of a fixed base."""

import csv
import sys

import numpy as np

from fem3d import Mesh, Solid, factor


def exterior():
    stations = np.r_[0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 1.5, 2]
    m = Mesh.box(stations, stations, -stations[::-1])
    s = Solid(m, 20000, 0.3)
    x, y, z = m.xyz.T
    outside = np.any((np.abs(m.vertices[m.faces]) == 2).all(axis=1), axis=1)
    K = s.stiffness() + s.far_field(outside, [0, 0, 0])
    free = ~np.c_[x == 0, y == 0, np.zeros(len(x), bool)].ravel()
    f = np.zeros_like(m.xyz)
    f[(x == 0) & (y == 0) & (z == 0), 2] = -0.25
    u = np.zeros(m.ndof)
    u[free] = factor(K[free][:, free])(f.ravel()[free])
    residual = np.linalg.norm((K @ u - f.ravel())[free])
    for d in [0.1, 0.2, 0.3]:
        disp = -u[2::3][(x == d) & (y == 0) & (z == 0)].item()
        ref = (1 - 0.3**2) / (np.pi * 20000 * d)
        yield d, disp, ref, 100 * (disp / ref - 1), residual


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["radius", "geo", "reference", "difference_pct", "residual"])
    w.writerows(exterior())
