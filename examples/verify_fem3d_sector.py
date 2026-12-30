"""Lamb wave convergence check using an axisymmetric projection."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_impulse import reference
from fem3d import Solid
from fem3d_sector import sector


def run(h, dt, angle, rs):
    x = np.r_[np.arange(0, 60.01, h), 65, 72.5, 85, 100]
    depth = np.r_[np.arange(0, 7.51, h), 8, 8.75, 10, 12.5, 15, 20, 25, 30]
    m, P = sector(x, -depth[::-1], angle)
    r = np.linalg.norm(m.xyz[:, :2], axis=1)
    z = m.xyz[:, 2]
    outer = (np.isclose(r, 100)[m.faces]).all(1) | (z[m.faces] == -30).all(1)
    if rs:
        f = m.traction(((z == 0) & (r <= 2.50001))[m.faces].all(1), [0, 0, -1])
        f *= 50 / abs(f.sum())
    else:
        f = np.zeros_like(m.xyz)
        f[(r == 0) & (z == 0), 2] = -100 * np.pi
    f *= np.sin(angle) / (2 * np.pi)
    loads = (
        f * max(0, 1 - abs(j * dt - 0.0625) / 0.0125) for j in range(round(1 / dt) + 1)
    )
    ids = [np.flatnonzero(np.isclose(r, d) & (z == 0))[0] for d in [25, 50]]
    solid = Solid(m, 50000, 0.25, gamma=20)
    for t, sol in solid.history(
        np.zeros_like(m.xyz, bool),
        9.81,
        dt,
        loads,
        rayleigh=(0, 0) if rs else (0.001, 0.002),
        absorbing=outer,
        consistent_boundary=True,
        projection=P,
    ):
        yield t, *sol[0, ids, 2]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["case", "h", "dt", "degrees", "time", "uz25", "uz50", "reference"])
    for h, dt, ang in [
        (0.625, 0.00125, 2),
        (0.3125, 0.00125, 2),
        (0.3125, 0.000625, 1),
        (0.15625, 0.000625, 1),
    ]:
        for rs in [False, True]:
            ref = reference(rs)
            for row in run(h, dt, np.radians(ang), rs):
                w.writerow(
                    ["RS3 Dynamics 7" if rs else "PLAXIS Lamb", h, dt, ang, *row, ref]
                )
            sys.stdout.flush()
