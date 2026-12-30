"""Check why a moment factor alone is insufficient for Slide2 Fig. 78.2.

For constant interslice angle k = tan(theta), zero friction and no water,
the end force is the sum of (T - W sin(alpha)) / (cos(alpha) + k sin(alpha)).
On a circular base the moment equation independently prescribes T = c l / FS.
Scan the nonsingular range for force closure without relaxing tolerances.
"""

import csv
import math
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from slope_stability import SpencerMethod


def check(n):
    model = SpencerMethod(
        slope_height=50,
        slope_angle_deg=math.degrees(math.atan(50 / 40)),
        gamma=100,
        phi=0,
        cohesion=1000,
        gamma_w=62.4,
        num_slices=n,
    )
    r = model.analyze_circle(21.232, 105.519, 107.634)
    sn, cs, v, c = np.array(
        [
            [s["sin"], s["cos"], s["vertical"], s["c_base"] * s["base_length"]]
            for s in r["slices"]
        ]
    ).T
    kmin = max(-5.0, (-cs[sn > 0] / sn[sn > 0]).max())
    kmax = min(5.0, (-cs[sn < 0] / sn[sn < 0]).min())
    numerator = c / r["FS_oms"] - v * sn

    def residual(k):
        return (numerator / (cs + k * sn)).sum() / v.sum()

    grid = np.linspace(kmin + 1e-6, kmax - 1e-6, 4097)
    sample = np.array([residual(k) for k in grid])
    i = int(sample.argmin())
    sol = minimize_scalar(
        residual,
        bounds=(grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]),
        method="bounded",
    )
    return [
        n,
        1.2,
        r["FS"],
        r["FS_oms"],
        sol.x,
        sol.fun,
        int(np.count_nonzero(sample[:-1] * sample[1:] <= 0)),
        r.get("note", ""),
    ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "slices",
            "published",
            "spencer",
            "moment_only",
            "tan_theta",
            "minimum_relative_end_force",
            "sign_changes",
            "reason",
        ]
    )
    for n in (30, 50, 100, 200):
        writer.writerow(check(n))
