"""Noncircular repeat with VP9 and VP40 vertices and VP63 path enrichment."""

import csv
import math
import sys

from examples.verify_reversal_slopes import layer, result, seismic
from slope_stability import JanbuSimplifiedMethod, MorgensternPriceMethod, SpencerMethod


def weak_layer():
    for cls, label in [
        (SpencerMethod, "Spencer"),
        (MorgensternPriceMethod, "Morgenstern-Price"),
        (JanbuSimplifiedMethod, "Janbu corrected"),
    ]:
        model = cls(
            12.25,
            math.degrees(math.atan(0.5)),
            num_slices=80,
            layers=[
                layer(18.84, 28.5, 20, [(20, 18.88), (84, 36.8)]),
                layer(18.84, 0, 10, [(20, 18.28), (84, 36.2)]),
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
            ],
            surcharges=[(23, 43, 20), (70, 80, 20, 40)],
        )
        r = model.refine_surface(
            [(42.5, 27.75), (46, 25.86), (72, 33.14), (80.4, 40)],
            iterations=650,
            resolve_layers=True,
            horizontal_only=True,
            confirm_slices=320,
        )
        fine = r
        review = fine["contact_review"]
        yield result(
            "S9",
            label + " · local path",
            fine,
            "VP9 seed, free daylight points and horizontal interior motion, material contacts split, 320 slices",
            path=r["path"],
            coarse=r["coarse_FS"],
            optimizer=r.get("refinement_converged"),
            base_fraction=review["base_fraction"],
            side_min=review["min_side_ratio"],
        )


def perry():
    # Reflect the VP40 sheet about x=105. Subtract the toe elevation.
    # The manual labels its value 'corrected', so retain the correction.
    path = [
        (105 - x, y - 3)
        for x, y in [(105, 3), (80, 1), (60, 4), (40, 8), (20, 16), (4, 53)]
    ]
    m = JanbuSimplifiedMethod(
        50,
        math.degrees(math.atan(50 / 101)),
        ground=[(-10, 0), (0, 0), (101, 50), (105, 50)],
        layers=[layer(20, 0, 0, power=[2, 0.7, 0, 0])],
        num_slices=5,
    )
    r = m.analyze_surface(path)
    yield result(
        "S40",
        "Janbu corrected",
        r,
        "VP40 transcribed vertices, one slice per segment, retain manual correction",
        raw=r["FS_uncorrected"],
        f0=r["f0"],
        path=path,
    )


if __name__ == "__main__":
    writer = None
    for func in (perry, weak_layer, lambda: seismic(enrich=True)):
        for row in func():
            if writer is None:
                writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
