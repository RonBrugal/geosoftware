"""RS3 3D 32, Tables 32.3 and 32.4. Prescribed motion, not a coupled group SSR."""

import csv
import sys
from pathlib import Path

import numpy as np

from fem3d_transfer import ShaftSoil, slip_force


def run(r, n, *, nonlinear=False, coupled=False, fraction=1.0):
    trend, plunge = np.radians([r["trend"], r["plunge"]])
    ax = [
        np.sin(trend) * np.cos(plunge),
        np.cos(trend) * np.cos(plunge),
        -np.sin(plunge),
    ]
    direction = [np.cos(trend), -np.sin(trend), 0.0]
    disp = np.array([r[k] for k in ["dx_mm", "dy_mm", "dz_mm"]]) / 1000
    E = 2.2e7
    out = slip_force(
        10,
        r["depth"],
        ax,
        direction,
        disp,
        E * 0.5,
        E * np.array([0.5**3, 0.5]) / 12,
        [5000, 5000, 10000],
        divisions=n,
        soil=ShaftSoil(
            20,
            18,
            20,
            (1.0, 0.5),
            3,
            dip=r["dip"],
            direction=r["direction"],
            lateral_interaction=coupled,
            motion_at_slip=fraction,
        )
        if nonlinear
        else None,
    )
    geo = np.linalg.norm(out["force"])
    return [
        int(r["pile"]),
        n,
        geo,
        r["RSPile_kN"],
        100 * (geo / r["RSPile_kN"] - 1),
        r["Slide3_kN"],
        np.linalg.norm(out["balance"]),
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "pile",
            "divisions",
            "geo",
            "reference",
            "difference_pct",
            "slide3",
            "equilibrium",
        ]
    )
    with (Path(__file__).parent / "fem3d_diagnostics/piles_input.csv").open() as f:
        for row in csv.DictReader(f):
            for n in [100, 200]:
                w.writerow(
                    run(
                        {k: float(v) for k, v in row.items()},
                        n,
                        nonlinear="--nonlinear" in sys.argv,
                        coupled="--coupled" in sys.argv,
                        fraction=0.5 if "--taper" in sys.argv else 1.0,
                    )
                )
