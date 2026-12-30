"""RS3 3D 32. Synthetic fan spacing and elastic host are sensitivities only."""

import csv
import sys
from pathlib import Path

import numpy as np

from fem3d import Mesh, Solid
from fem3d_group import GroupPile, pile_group
from fem3d_transfer import ShaftSoil


def member(r, spacing, n):
    t = np.radians(r["trend"])
    radial = np.array([np.sin(t), np.cos(t), 0])
    head = (15 + spacing * (int(r["pile"]) % 5)) * radial
    return GroupPile(
        head,
        0.5 * radial + [0, 0, -np.sqrt(0.75)],
        [np.cos(t), -np.sin(t), 0],
        10,
        r["depth"],
        np.array([r[k] for k in ("dx_mm", "dy_mm", "dz_mm")]) / 1000,
        1.1e7,
        2.2e7 * np.array([0.5**3, 0.5]) / 12,
        [5000, 5000, 10000],
        ShaftSoil(
            20,
            18,
            20,
            (1.0, 0.5),
            3,
            dip=r["dip"],
            direction=r["direction"],
            lateral_interaction=True,
        ),
        n,
    )


def study(*, nonlinear=False, cap=False):
    with (Path(__file__).parent / "fem3d_diagnostics/piles_input.csv").open() as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    for spacing, E, n in [
        (3, 30000, 20),
        (3, 30000, 40),
        (4, 30000, 40),
        (3, 60000, 40),
    ]:
        if nonlinear and (spacing, E, n) != (3, 30000, 40):
            continue
        grid = np.r_[-10, np.arange(0, 40, 3), 50]
        m = Mesh.box(grid, grid, [-16, -10, -8, -6, -4, -2, 0], 1)
        fixed = np.isin(m.xyz[:, :2], [-10, 50]).any(1) | (m.xyz[:, 2] == -16)
        result = pile_group(
            Solid(
                m,
                E,
                0.3,
                strength={"c": 20, "phi": 18, "dilation": 0, "tension": 1e6}
                if nonlinear
                else None,
            ),
            np.repeat(fixed[:, None], 3, axis=1),
            [member(r, spacing, n) for r in rows],
            increments=4 if nonlinear else 1,
            common_translation=cap,
        )
        if nonlinear:
            print(
                "Yielded points",
                np.count_nonzero(result["plastic_multiplier"]),
                "net",
                result["balance"].sum(0),
                file=sys.stderr,
            )
        for r, force, balance in zip(rows, result["forces"], result["balance"]):
            value = np.linalg.norm(force)
            ref = r["RSPile_kN"]
            yield (
                spacing,
                E,
                n,
                int(r["pile"]),
                value,
                ref,
                100 * (value / ref - 1),
                np.linalg.norm(balance),
                result["residual"],
            )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "spacing",
            "E",
            "divisions",
            "pile",
            "geo",
            "reference",
            "difference_pct",
            "imbalance",
            "residual",
        ]
    )
    w.writerows(study(nonlinear="--plastic" in sys.argv, cap="--cap" in sys.argv))
