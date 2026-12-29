"""Transfer a remolded WLA fit to the intact staged specimen (NCHRP Fig. D-4)."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_cyclic_lab import TESTS
from fem3d import Mesh, Solid
from fem3d_interaction import CyclicMobility, CyclicPressureCurve

# Approximate stage-end ru from NCHRP 2024 supplement p.194. No intermediate drainage.
INTACT = [
    (10, 0.01, 0.03),
    (20, 0.0316, 0.16),
    (30, 0.1, 0.54),
    (40, 0.316, 0.89),
    (80, 1.0, 0.96),
]


def history(samples, mode):
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 30000, 0.3, gamma=18.4)
    amp, n, ru, _ = np.array([r for r in TESTS if r[3]]).T
    fit = CyclicPressureCurve.fit(amp / 100, n, ru, sigma0=43.0, storage=1.0e-4)
    law = fit if mode == "backbone" else CyclicMobility(fit, 34, 27, 4)
    zero = m.xyz * 0.0

    def disp(t):
        v = zero.copy()
        a = next(a for cycle, a, _ in INTACT if t <= cycle)
        v[:, 0] = m.xyz[:, 2] * (a / 100) * np.sin(2 * np.pi * t)
        return v

    stages = {end: (a, ref) for end, a, ref in INTACT}
    balance = peak = drop = high = 0.0
    for step in s.consolidate(
        np.ones_like(zero, bool),
        np.zeros(len(m.vertices), bool),
        None,
        9.81,
        np.arange(1, 80 * samples + 1) / samples,
        zero,
        storage=fit.storage,
        cyclic=law,
        acceleration=lambda t: np.zeros(3),
        prescribed=disp,
        tol=1.0e-12,
    ):
        time = step["time"]
        stress = np.abs(step["effective"][:, 5]).mean()
        peak = max(peak, stress)
        ratio = step["pressure"].mean() / fit.sigma
        balance = max(balance, step["fluid_residual"])
        high = max(high, ratio)
        drop = max(drop, high - ratio)
        if time in stages:
            a, ref = stages[time]
            yield [
                mode,
                samples,
                int(time),
                a,
                ref,
                ratio,
                100 * (ratio / ref - 1),
                peak,
                drop,
                balance,
            ]
            peak = drop = 0.0
            high = ratio


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "model",
            "steps_per_cycle",
            "cycles",
            "strain_pct",
            "reference",
            "geo",
            "difference_pct",
            "peak_shear_kpa",
            "largest_ru_drop",
            "max_fluid_error",
        ]
    )
    for sampling, mode in [(8, "backbone"), (8, "mobility"), (16, "mobility")]:
        w.writerows(history(sampling, mode))
