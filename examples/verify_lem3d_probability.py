"""Reconstruction study using the variables in Slide3 Response Surface Examples.
The manual does not define complete terrain. Use these as sensitivity runs only.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from examples.verify_lem3d import model
from lem3d import InvalidSurface, search, section
from lem3d_reliability import Variable, design, reliability, sample_grid

OUT = Path(__file__).parent / "lem3d"


def inputs(i):
    if i == 1:
        g = section(
            [(0, 20), (25, 20), (65, 60), (105, 60)],
            [(46, 17.5, 20)],
            105,
            shape=(44, 28),
        )
        return (
            g,
            "Janbu",
            [
                Variable(0, "cohesion", "uniform", 46, 0, 1, 91),
                Variable(0, "phi", "uniform", 17.5, 0, 5, 30),
            ],
            100,
            20,
            "assumed simple slope",
            1.616,
            15.0,
            1.575,
            18.0,
        )
    if i == 2:
        g = model("D18", 44)[0]
        return (
            g,
            "Bishop",
            [
                Variable(0, "cohesion", "normal", 400, 100, 100, 700),
                Variable(1, "cohesion", "uniform", 50, 0, 10, 90),
                Variable(1, "phi", "gamma", 25, 5, 10, 40),
            ],
            1000,
            40,
            "D18 section, upper rock randomized",
            1.488,
            0.3,
            1.484,
            0.2,
        )
    g = section(
        [(0, 450), (100, 450), (480, 100), (690, 100), (1140, 480), (1350, 480)],
        [(460, 35, 24), (280, 20, 25)],
        950,
        shape=(44, 28),
        layers=[[(0, 260), (1350, 260)]],
    )
    return (
        g,
        "GLE",
        [
            Variable(0, "cohesion", "normal", 460, 100, 160, 760),
            Variable(0, "phi", "lognormal", 35, 5, 20, 50),
            Variable(1, "cohesion", "normal", 280, 75, 55, 505),
            Variable(1, "phi", "lognormal", 20, 5, 5, 35),
        ],
        1000,
        70,
        "assumed open pit and bedding, ore omitted",
        1.074,
        8.4,
        1.077,
        8.6,
    )


def run(i):
    g, method, variables, n, train, note, mean, pf, rmean, rpf = inputs(i)
    bank = []
    for j, row in enumerate(design(variables, 5, 411)):
        try:
            r = search(
                sample_grid(g, variables, row),
                method,
                samples=128,
                keep=3,
                seed=17 + j,
                family="sphere" if i == 1 else "ellipsoid",
                alter=i > 1,
                freeform=2,
                seams=(1,) if i == 2 else (),
            )[method]
            bank.append(r.slip)
        except InvalidSurface:
            continue
    analysis = reliability(g, variables, method, n, train=train, bank=bank)
    with (OUT / f"probability_{i}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [f"layer{v.layer}_{v.field}" for v in variables] + ["fs", "predicted_fs"]
        )
        for row, fs, pred in zip(
            analysis["values"], analysis["fs"], analysis["predicted"], strict=True
        ):
            w.writerow([*row, fs, pred])
    for_kind = []
    for kind, a, b in [("direct", mean, pf), ("response", rmean, rpf)]:
        s = analysis[kind]
        for_kind.append(
            [
                i,
                method,
                kind,
                len(bank),
                n,
                s["solved"],
                a,
                round(s["mean"], 6),
                b,
                100 * s["pf_lower"],
                100 * s["pf_upper"],
                note,
            ]
        )
    return for_kind


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool, (OUT / "probability.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "case",
                "method",
                "calculation",
                "candidates",
                "samples",
                "solved",
                "manual_mean",
                "geo_mean",
                "manual_pf_pct",
                "geo_pf_low_pct",
                "geo_pf_high_pct",
                "assumptions",
            ]
        )
        for rows in pool.map(run, [1, 2, 3]):
            w.writerows(rows)
