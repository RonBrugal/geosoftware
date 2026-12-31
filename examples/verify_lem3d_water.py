"""E42 water history. Explicit assumptions where the dam example omits hydraulic data."""

import csv
from pathlib import Path

import numpy as np

from examples.verify_lem3d import model
from lem3d import METHODS, search
from lem3d_stages import bbar_drawdown, richards_stages, search_drawdown
from slope_seepage import Gardner

OUT = Path(__file__).parent / "lem3d"
HISTORY = {1: 34, 2: 17, 3: 0, 5: 0, 10: 0, 20: 0}
RAPID = {"Bishop": 0.526, "GLE": 0.565, "Janbu": 0.51, "Spencer": 0.606}
EMPTY = {"Bishop": 0.537, "GLE": 0.559, "Janbu": 0.527, "Spencer": 0.608}
SRF = {1: 0.92, 3: 1.1, 20: 1.23}


def run():
    full = model("E41", 72)[0]
    low = model("E42", 72)[0]

    def levels(t, x, y):
        return np.where(x <= 105, HISTORY[t], 7.0)

    def boundary(t, xyz):
        x, _y, _z = xyz.T
        return {
            int(i): HISTORY[t] if x[i] < 0 else 7.0
            for i in np.flatnonzero((x == x.min()) | (x == x.max()))
        }

    options = {"samples": 384, "keep": 6, "alter": True, "freeform": 2}

    def rows(kind, day, level, results, ref=None):
        for method in METHODS:
            r = results.get(method)
            target = (ref or {}).get(method)
            yield [
                kind,
                day,
                level,
                method,
                target,
                round(r.fs, 6) if r else None,
                round(100 * (r.fs / target - 1), 3) if target and r else None,
                SRF.get(day) if kind == "Richards" else None,
            ]

    yield from rows("Static empty", 0, 0, search(low, **options), EMPTY)
    instant = bbar_drawdown(full, 7.0, 1.0)
    yield from rows("B-bar", 0, 0, search(instant, **options), RAPID)
    # R strengths are illustrative, as no consolidated-undrained test pairs
    # are provided. Steady stage uses the published wet envelope.
    dww = search_drawdown(
        full, low, {1: (15.0, 0.0), 2: (35.0, 0.0)}, METHODS, **options
    )
    yield from rows("DWW", 0, 0, dww, RAPID)
    # Conductivity in m/day. Coupling is one-way. Day zero uses the initial
    # piezometric profile. FE pressure and pool level evolve independently.
    stages = richards_stages(
        full,
        levels,
        HISTORY,
        0.1,
        Gardner(0.12, 0.06, 0.36),
        shape=(36, 4, 14),
        storage=0.0001,
        boundaries=boundary,
        conductivity_tangent=True,
        tol=1e-7,
        max_iter=150,
    )
    for g, state in stages:
        t = state["time"]
        yield from rows("Richards", t, HISTORY[t], search(g, **options))


if __name__ == "__main__":
    with (OUT / "stages.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "analysis",
                "day",
                "upstream_level_m",
                "method",
                "Slide3_FS",
                "geo_fs",
                "difference_pct",
                "RS3_SRF_context_only",
            ]
        )
        for row in run():
            w.writerow(row)
            f.flush()
