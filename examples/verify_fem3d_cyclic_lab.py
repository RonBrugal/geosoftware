"""Wildlife remolded silty sand. NCHRP 2024 supplement Table C-17 repeated tests."""

import csv
import sys

import numpy as np

from fem3d import Mesh, Solid
from fem3d_interaction import CyclicPressureCurve

# Approximate terminal ru from the plotted traces, NOT the rejected first series.
# Nominal amplitude (%), cycles, observed ru, used in fit
TESTS = [
    (0.01, 10, 0.070, True),
    (0.0316, 10, 0.132, False),
    (0.1, 10, 0.39, True),
    (0.316, 10, 0.81, False),
    (0.5, 10, 0.86, False),
    (0.5, 50, 0.89, True),
]


def simulate(law, amplitude, cycles):
    mesh = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    solid = Solid(mesh, 30000, 0.3, gamma=18.4)
    zero = np.zeros_like(mesh.xyz)

    def motion(t):
        u = zero.copy()
        u[:, 0] = mesh.xyz[:, 2] * amplitude * np.sin(2 * np.pi * t)
        return u

    peak = 0
    for step in solid.consolidate(
        np.ones_like(zero, bool),
        np.zeros(len(mesh.vertices), bool),
        1.0e-6,
        9.81,
        np.arange(1, 4 * cycles + 1) / 4,
        zero,
        storage=law.storage,
        cyclic=law,
        acceleration=lambda t: np.zeros(3),
        prescribed=motion,
        tol=1.0e-12,
    ):
        peak = max(peak, np.max(abs(step["balance"])))
    return step["pressure"].mean() / law.sigma, peak


if __name__ == "__main__":
    g, n, r, _ = np.array([row for row in TESTS if row[-1]]).T
    law = CyclicPressureCurve.fit(g / 100, n, r, sigma0=43.0, storage=1.0e-4)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "amplitude_pct",
            "cycles",
            "scope",
            "ru_test",
            "ru_geo",
            "difference_pct",
            "max_balance",
            "A",
            "b",
            "m",
        ]
    )
    for g, n, r, fit in TESTS:
        obs, peak = simulate(law, g / 100, n)
        writer.writerow(
            [
                g,
                n,
                "fit" if fit else "held out",
                r,
                obs,
                100 * (obs / r - 1),
                peak,
                law.A,
                law.b,
                law.m,
            ]
        )
