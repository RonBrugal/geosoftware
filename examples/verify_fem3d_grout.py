"""Stress 14. Fit dilation to experimental midpoint loads only, vary confinement."""

import csv
import sys

import numpy as np
from scipy.optimize import least_squares

from examples.verify_fem3d_bond import pull
from fem3d_interaction import GroutRock


def calibrated(lengths, movement, force, initial=0):
    diameter = 0.048
    k = force[1] / (movement[1] * np.pi * diameter)
    c = k * movement[1]

    def law(radial, scale, p):
        return GroutRock(
            lengths, diameter, k, c, c * 0.5, 0.025, 35, p, radial, 5, scale
        )

    def residual(params):
        interface = law(*np.exp(params), 0)
        return (
            np.array(
                [
                    interface.evaluate(np.full_like(lengths, d), 0, 0)[0].sum()
                    / lengths.sum()
                    for d in movement
                ]
            )
            - force
        )

    fit = least_squares(
        residual, np.log([2000, 0.01]), bounds=(np.log([10, 0.001]), np.log([1e5, 0.1]))
    )
    if not fit.success:
        raise ArithmeticError("Grout calibration failed")
    return law(*np.exp(fit.x), initial)


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "segments",
            "head_mm",
            "geo",
            "reference",
            "difference_pct",
            "max_slip_mm",
            "balance_kN",
            "residual",
            "initial_MPa",
            "radial_MPa_m",
            "saturation_mm",
        ]
    )
    for p in [0, 0.25]:

        def interface(*args, p=p):
            global fit
            fit = calibrated(*args, initial=p)
            return fit

        for row in pull(20, interface=interface):
            w.writerow([*row, p, fit.growth / np.tan(np.radians(5)), fit.scale * 1000])
