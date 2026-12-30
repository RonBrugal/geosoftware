"""Wildlife intact cyclic tests. Only the first four D-4 stages enter the refit."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_orbits import INTACT, cube, material
from fem3d_interaction import BiaxialMobility


def intact(*, dilation_memory=False):
    n, g, r = np.array(INTACT[:-1]).T
    curve = material().curve.fit_stages(g / 100, n, r)
    return BiaxialMobility(curve, 34, 27, 4, dilation_memory=dilation_memory)


def stress(samples, amplitude):
    """Undrained simple shear. Equilibrate the stress and fluid equations
    at the same point in time. The D-5 pore-pressure curve is held out.
    """
    law = intact()
    state = None
    slides = 0
    peak = 0.0
    for j in range(1, 2 * samples + 1):
        goal = amplitude * np.sin(2 * np.pi * j / samples)
        label = f"D5 {amplitude:g} kPa / {samples}"
        try:
            strain, p, state, err, sliding = law.undrained_stress(
                goal, 30000 / 2.6, state
            )
        except ArithmeticError as e:
            yield [label, j / samples, "", "", "", peak, str(e)]
            return
        slides += sliding
        peak = max(peak, abs(strain) * 100)
        if j % samples == 0 or peak >= 3.75:
            yield [
                label,
                j / samples,
                p / law.sigma,
                "",
                err,
                peak,
                "strain limit" if peak >= 3.75 else f"held out, {slides} sliding steps",
            ]
        if peak >= 3.75:
            return


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        ["mode", "cycle", "ru", "reference", "residual", "peak_strain_pct", "status"]
    )
    for amplitude in (8.6, 12.4):
        for samples in (32, 128):
            w.writerows(stress(samples, amplitude))
    for mode in ("line", "diagonal"):
        for row in cube(mode, law=intact(), implicit=True):
            row[-1] = "fit" if row[1] < 80 else "held out"
            w.writerow(row)
