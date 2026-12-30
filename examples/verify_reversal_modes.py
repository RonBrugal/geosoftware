"""Compare both Slide2 103 mechanisms, allowing the irregular surface to move.

Use reflected VP103a and VP103d seed paths in the previous local coordinates.
Horizontal interior motion preserves the original depth family.
"""

import csv
import math
import sys

from examples.verify_reversal_slopes import layer, result
from slope_stability import SpencerMethod


def checks():
    deep = [
        (5.44, 36),
        (14.72, 17.84),
        (24.01, 9.11),
        (33.29, 3.88),
        (42.58, 0.98),
        (51.86, 0),
        (61.15, 0.81),
        (70.43, 3.52),
        (79.72, 8.49),
        (89, 18),
    ]
    shallow = [
        (22.54, 36),
        (27.59, 29.66),
        (32.64, 25.33),
        (37.69, 22.25),
        (42.74, 20.11),
        (47.79, 18.75),
        (52.85, 18.08),
        (57.9, 18.08),
        (62.95, 18.74),
        (68, 20),
    ]
    for strength in (84, 90, 96):
        m = SpencerMethod(
            18,
            math.degrees(math.atan(0.5)),
            ground=[(-18, 0), (0, 0), (36, 18), (72, 18)],
            layers=[layer(20, 60, 0, 0), layer(20, strength, 0, -18)],
            num_slices=60,
        )
        modes = {}
        for name, seed in (("shallow", shallow), ("deep", deep)):
            path = [(72 - x, y - 18) for x, y in reversed(seed)]
            r = m.refine_surface(
                path,
                resolve_layers=True,
                horizontal_only=True,
                iterations=3000,
                confirm_slices=240,
            )
            fine = r
            if not m._valid(fine):
                raise ArithmeticError(
                    "Unconfirmed mechanism " + name + str(r.get("note"))
                )
            modes[name] = {
                "fs": fine["FS"],
                "optimizer": r["refinement_converged"],
                "coarse": r["coarse_FS"],
                "path": fine["path"],
                "r": fine,
            }
        which = min(modes, key=lambda k: modes[k]["fs"])
        chosen = modes[which]["r"]
        for entry in modes.values():
            del entry["r"]
        yield result(
            "S103",
            "Spencer ratio %g" % (strength / 60),
            chosen,
            "VP103 deep and shallow irregular seeds, 240 slices, governing " + which,
            optimizer=modes[which]["optimizer"],
            **modes,
        )


if __name__ == "__main__":
    w = None
    for row in checks():
        if w is None:
            w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()
