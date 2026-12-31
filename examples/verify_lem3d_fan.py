"""D32 geometry sensitivity. Never substitute this diagonal center in the headline run."""

import csv
from pathlib import Path

import numpy as np

from examples.verify_lem3d import model
from fem3d_transfer import ShaftSoil
from lem3d import METHODS, Ellipsoid, InvalidSurface
from lem3d_materials import BeamPile, BeamRow

ROOT = Path(__file__).parent


def fan(spacing):
    for az in np.radians(np.arange(9, 90, 9)):
        d = np.array([np.cos(az), np.sin(az), 0.0])
        for j in range(5):
            r = 15 + spacing * j
            top = r * d + [0, 0, 10 + (r - 15) / 2]
            end = top + 5 * d - [0, 0, 5 * np.sqrt(3)]
            plunge = 26.6 if j else 16.0
            soil = ShaftSoil(
                20,
                18,
                20,
                (1.0, 0.5),
                3,
                dip=plunge,
                direction=270 - np.degrees(az) + (1.5 if not j else 0),
                lateral_interaction=True,
            )
            yield top, end, d, soil


def rows():
    with (ROOT / "fem3d_diagnostics/piles_input.csv").open() as f:
        ref = {int(r["pile"]): r for r in csv.DictReader(f)}
    g = model("D32", 120)[0]
    for y in [33, 13]:
        slip = Ellipsoid((13, y, 33), (20, 20, 24), -45)
        for spacing in [3.5, 4.0, 5.0]:
            members = []
            for i, (head, toe, d, soil) in enumerate(fan(spacing)):
                if i not in ref:
                    continue
                m = (
                    np.array([float(ref[i][a]) for a in ("dx_mm", "dy_mm", "dz_mm")])
                    * 0.001
                )
                members.append(
                    BeamPile(
                        head,
                        toe,
                        (-d[1], d[0], 0),
                        m,
                        2.2e7 * 0.5,
                        2.2e7 * np.array([0.5**3, 0.5]) / 12,
                        (5000, 5000, 10000),
                        soil,
                    )
                )
            mass = g.columns(slip, supports=BeamRow(members))
            crossings = mass.supports
            ids = [list(ref)[i] for i in crossings.members]
            diff = [
                abs(float(ref[i]["depth"]) - h)
                for i, h in zip(ids, crossings.depth, strict=True)
            ]
            for method in METHODS:
                bare = g.columns(slip).solve(method)
                try:
                    fs = mass.solve(method).fs
                except InvalidSurface:
                    fs = None
                yield [
                    y,
                    spacing,
                    len(ids),
                    round(np.mean(diff), 4),
                    method,
                    round(bare.fs, 6),
                    round(fs, 6) if fs else None,
                ]


if __name__ == "__main__":
    with (ROOT / "lem3d/fan.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "center_y",
                "radial_spacing",
                "intersected_of_31_loaded",
                "mae_depth_m",
                "method",
                "bare_fs",
                "beam_fs",
            ]
        )
        w.writerows(rows())
