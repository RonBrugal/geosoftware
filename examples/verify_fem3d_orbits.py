"""WLA mixed cube and independent stress-controlled intact element check."""

import csv
import sys

import numpy as np
from scipy.optimize import brentq

from examples.verify_fem3d_mobility import INTACT, TESTS
from fem3d import Mesh, Solid
from fem3d_interaction import BiaxialMobility, CyclicPressureCurve


def material():
    amp, n, ru, _ = np.array([r for r in TESTS if r[3]]).T
    curve = CyclicPressureCurve.fit(amp / 100, n, ru, sigma0=43.0, storage=1.0e-4)
    return BiaxialMobility(curve, 34, 27, 4)


def cube(mode, *, law=None, implicit=False):
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 30000, 0.3, gamma=18.4)
    law = law or material()

    def disp(t):
        a = next(a for cycle, a, _ in INTACT if t <= cycle)
        phase = 2 * np.pi * t
        g = np.sin(phase)
        direction = {
            "line": [g, 0],
            "diagonal": [g / np.sqrt(2)] * 2,
            "ellipse": [g, 0.5 * np.cos(phase)],
        }[mode]
        return m.xyz[:, 2, None] * np.r_[direction, 0][None, :] * (a / 100)

    stages = {end: target for end, a, target in INTACT}
    for r in s.consolidate(
        np.ones_like(m.xyz, bool),
        np.zeros(len(m.vertices), bool),
        None,
        9.81,
        np.arange(1, 80 * 16 + 1) / 16,
        m.xyz * 0,
        storage=law.storage,
        cyclic=law,
        implicit_pressure=implicit,
        max_cuts=7 if implicit else 0,
        acceleration=lambda t: np.zeros(3),
        prescribed=disp,
        tol=1.0e-12,
    ):
        t = r["time"]
        if t in stages:
            yield [
                mode,
                t,
                r["pressure"].mean() / law.sigma,
                stages[t] if mode != "ellipse" else "",
                r["fluid_residual"],
                "",
                "strain controlled",
            ]


def stress(samples):
    # Fig D-5. No strain feedback from the test. Solve the model's own
    # uniaxial response up to slider exhaustion or the laboratory cutoff.
    law = material()
    p = peak = 0.0
    history = None
    for j in range(1, 2 * samples + 1):
        goal = 0.2 * law.sigma * np.sin(2 * np.pi * j / samples)

        def evaluate(g, p=p, history=history):
            return law.response([[g, 0]], p, 30000 / 2.6, history)

        def residual(g, goal=goal, evaluate=evaluate):
            return evaluate(g)[0][0, 0] - goal

        t = j / samples
        if abs(goal) > law.friction * max(law.sigma - p, law.sigma * law.floor):
            yield [
                f"CSR0.2/{samples}",
                t,
                p / law.sigma,
                "",
                "",
                peak,
                "insufficient shear capacity",
            ]
            return
        g = brentq(residual, -0.2, 0.2)
        _, _, source, _, history = evaluate(g)
        p += source[0] / law.storage
        peak = max(peak, 100 * abs(g))
        if j % samples == 0 or peak >= 3.75:
            yield [
                f"CSR0.2/{samples}",
                t,
                p / law.sigma,
                "",
                "",
                peak,
                "strain limit" if peak >= 3.75 else "cycle end",
            ]
        if peak >= 3.75:
            return


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        ["mode", "cycle", "ru", "reference", "balance", "peak_strain_pct", "status"]
    )
    for n in [32, 128]:
        w.writerows(stress(n))
    for mode in ["line", "diagonal", "ellipse"]:
        w.writerows(cube(mode))
