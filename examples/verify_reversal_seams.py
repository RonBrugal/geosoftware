"""Independent compression-only checks on Slide2 7 and 9. Keep rejected paths visible."""

import csv
import math
import sys

from examples.verify_reversal_slopes import layer, result
from slope_analysis import noncircular_multimodal
from slope_stability import JanbuSimplifiedMethod, MorgensternPriceMethod, SpencerMethod


def checks():
    for wet in [True, False]:
        for method, label in [
            (SpencerMethod, "Spencer"),
            (MorgensternPriceMethod, "Morgenstern-Price"),
            (JanbuSimplifiedMethod, "Janbu corrected"),
        ]:
            m = method(
                12.25,
                math.degrees(math.atan(0.5)),
                num_slices=40,
                layers=[
                    layer(18.84, 28.5, 20, [(20, 18.88), (84, 36.8)] if wet else 27.0),
                    layer(18.84, 0, 10, [(20, 18.28), (84, 36.2)] if wet else 26.5),
                    layer(18.84, 28.5, 20, 15),
                ],
                gamma_w=9.81,
                ground=[(20, 27.75), (43, 27.75), (67.5, 40), (84, 40)],
                water_line=[
                    (20, 27.75),
                    (43, 27.75),
                    (49, 29.8),
                    (60, 34),
                    (66, 35.8),
                    (74, 37.6),
                    (80, 38.4),
                    (84, 38.4),
                ]
                if wet
                else [(20, 26.5), (84, 26.5)],
                surcharges=[(23, 43, 20), (70, 80, 20, 40)] if wet else [],
            )
            params = {
                "entry_range": (20, 43),
                "exit_range": (67.5, 84),
                "samples": 0,
                "vertices": 4,
                "seam_samples": 1800,
                "seed": 42,
                "limit": 3,
                "iterations": 100,
                "resolve_layers": True,
                "allow_tension": False,
                "confirm_slices": 100,
                "audit_slices": 320,
                "mesh_tolerance": 0.01,
            }
            out = noncircular_multimodal(m, **params)
            key = "S9" if wet else "S7"
            name = label + " · block search"
            r = out["critical"]
            if not r:
                yield {
                    "id": key,
                    "test": name,
                    "geo": None,
                    "scope": "No compression-only path confirmed",
                    "warning": str(out["rejected"]),
                    "force_residual": None,
                    "moment_residual": None,
                    "details": None,
                }
                continue
            yield result(
                key,
                name,
                r,
                "Three slice counts, 1800 seam seeds, no base or side tension allowed",
                path=r["path"],
                discarded=out["rejected"],
                trials=out["n_trials"],
                change=r["mesh_change"],
            )


if __name__ == "__main__":
    w = None
    for row in checks():
        if w is None:
            w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()
