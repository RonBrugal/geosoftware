"""NCHRP supplement printed p.195, Fig D-5. Digitized 100 samples per cycle."""

import csv
import sys
from pathlib import Path

import numpy as np

from examples.verify_fem3d_trigger import intact
from fem3d_interaction import BiaxialMobility, CyclicPressureCurve


def replay():
    t, q, ru = np.loadtxt(
        Path(__file__).with_name("wla_d5.csv"), delimiter=",", skiprows=1
    ).T
    curve = intact().curve
    # Infer effective stress from peak amplitude and reported CSR. Preserve D4 fit.
    sigma = np.max(abs(q)) / 0.2
    for vs in (74, 147, 219):
        for degradation in (0.0, 0.5):
            law = BiaxialMobility(
                CyclicPressureCurve(curve.A, curve.b, curve.m, sigma, curve.storage),
                34,
                27,
                4,
                dilation_memory=True,
                degradation=degradation,
            )
            for sub in (1, 2):
                path = law.stress_record(t, q, 18.4 * vs**2 / 9.81, substeps=sub)
                for j, (time, g, p, r) in enumerate(path):
                    yield (
                        vs,
                        degradation,
                        sub,
                        sigma,
                        time,
                        q[j],
                        g * 100,
                        p / sigma,
                        ru[j],
                        r,
                    )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "vs",
            "exponent",
            "substeps",
            "sigma",
            "cycle",
            "kPa",
            "strain_pct",
            "ru",
            "graph_ru",
            "residual",
        ]
    )
    w.writerows(replay())
