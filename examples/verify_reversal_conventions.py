"""Separate sensitivity to water-force and nail conventions in Slide2 52 and 48."""

import csv
import math
import sys

import numpy as np

from examples.verify_reversal_slopes import layer, result
from slope_stability import JanbuSimplifiedMethod, OrdinaryMethodOfSlices


def walls():
    eps = 1e-5
    for source in ("Slide2", "XSLOPE"):
        pitch = 1.5 if source == "Slide2" else 1.15
        nails = [
            dict(
                x=eps,
                y=0.5 + i,
                length=L,
                angle=10,
                capacity=15,
                spacing=pitch,
                mode="passive",
                facing=59,
                **({"bond": 7.5} if source == "Slide2" else {}),
            )
            for i, L in enumerate([6, 8, 8, 8, 7.5, 8, 6])
        ]
        m = JanbuSimplifiedMethod(
            7,
            89,
            gamma=20,
            cohesion=3,
            phi=38,
            ground=[(-6, 0), (0, 0), (eps, 7), (14, 7)],
            supports=nails,
            reinforcement=[(eps, 7, 13.2, 90)],
            janbu_corrected=False,
            num_slices=80,
        )
        for angle in range(45, 71, 5):
            r = m.analyze_surface([(0, 0), (7 / math.tan(math.radians(angle)), 7)])
            yield dict(
                result(
                    "S48",
                    f"Janbu {angle} degrees",
                    r,
                    f"VP48 nail lengths, spacing {pitch} m, "
                    + (
                        "Table 48.2, bond 7.5"
                        if source == "Slide2"
                        else "fully developed"
                    ),
                    forces=[b["force"] for b in r["support_results"]],
                ),
                variant=source,
            )


def wet_cases():
    # The three surveyed arc points define the center without a level fit.
    p = np.array([[10.568, 5.284], [25.314, 9.002], [39.149, 10.269]])
    xc, yc = np.linalg.solve(2 * (p[1:] - p[0]), ((p[1:] ** 2 - p[0] ** 2).sum(axis=1)))
    R = math.hypot(xc - p[0, 0], yc - p[0, 1])
    line = [
        (0, 0),
        (6, 3),
        *(
            (x, yc + math.sqrt(R**2 - (x - xc) ** 2))
            for x in np.linspace(p[0, 0], p[-1, 0], 41)
        ),
        (50, 10.269),
    ]
    for convention in ("base", "vertical"):
        m = OrdinaryMethodOfSlices(
            15,
            math.degrees(math.atan(0.5)),
            num_slices=80,
            ground=[(-20, 0), (0, 0), (30, 15), (50, 15)],
            gamma_w=9.81,
            layers=[
                layer(18.8, 20, 18, 9),
                layer(18.5, 40, 22, 3),
                layer(18.4, 25, 26, -6),
                layer(18, 10, 12, -9),
            ],
            water_line=line,
            crack_depth=1.015,
            ordinary_pressure=convention,
            resolve_contacts=True,
        )
        for shallow in (True, False):
            r = m.search_critical_circle(
                entry_range=(0, 0) if shallow else (-20, 0),
                exit_range=(30, 50),
                max_depth_below_toe=6 if shallow else 9,
            )["critical"]
            yield dict(
                result(
                    "S52",
                    "Ordinary · constrained grid",
                    r,
                    f"VP52 arc, 1.015 m dry crack, {convention} water force",
                    circle=[r[k] for k in ("xc", "yc", "R")],
                ),
                variant=convention + ("/shallow" if shallow else "/deep"),
            )


if __name__ == "__main__":
    w = None
    for func in (walls, wet_cases):
        for row in func():
            if w is None:
                w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            sys.stdout.flush()
