"""Independent profile sensitivities. Reconstructed geometry with free 3D kinematics."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_profiles import DATA, model
from fem3d import Solid
from fem3d_limit import strength_reduction
from fem3d_slope import stratigraphy

# Safety factor tables in the RS3 3D and extruded manuals, second column used where RS3 absent.
RS3 = {
    5: 1.30,
    7: 0.78,
    9: 1.39,
    10: 1.09,
    12: 1.75,
    14: 2.23,
    15: 1.56,
    16: 1.54,
    17: 1.05,
    18: 1.76,
    19: 0.98,
    21: 1.58,
    23: 1.12,
    24: 0.9,
    25: 1.28,
    26: 0.95,
    27: 1.84,
    28: 1.9,
    29: 0.87,
    30: 1.03,
    31: 2.43,
    39: 1.32,
    44: 1.1,
}
GLE = {2: 1.137, 3: 1.773, 4: 2.493, 20: 1.165, 22: 1.301, 45: 0.795, 46: 1.718}


def prism(i, reverse=False, order=2, *, adaptive=False):
    row, o = model(i)
    span = row[3]
    x, z = np.array(o["surface"]).T
    n = len(x)
    xy = np.array([(a, b) for b in (0, span) for a in x])
    t = [
        tri
        for j in range(n - 1)
        for tri in ((j, j + 1, j + n), (j + 1, j + n, j + n + 1))
    ]
    h = [0 * z] + [np.array(line)[:, 1] for line in o["layers"][::-1]] + [z]
    mesh, ids = stratigraphy(
        xy,
        t,
        np.tile(h, (1, 2)),
        [2 if len(h) == 2 else 1] * (len(h) - 1),
        order=order,
        reverse=reverse,
    )
    c, phi, gamma = np.array(o["materials"][::-1])[ids].T

    def build(mesh, parent):
        a, b, g = mesh.xyz.T
        fixed = np.c_[
            np.isclose(a, 0) | np.isclose(a, x[-1]),
            np.isclose(b, 0) | np.isclose(b, span),
            g == 0,
        ]
        fixed[g == 0] = True
        load = Solid(mesh, 5e4, 0.3, gamma=gamma[parent]).gravity()
        load[:, 0] = -o["kh"] * load[:, 2]
        gx, _, gz = mesh.points.T
        depth = np.interp(gx, x, z) - gz
        p = o["ru"] * np.repeat(gamma[parent], len(mesh.L)) * depth
        if o["water"]:
            p = o["gw"] * np.maximum(0, np.interp(gx, *np.array(o["water"]).T) - gz)
        opts = {
            "fixed": fixed,
            "c": c[parent],
            "phi": phi[parent],
            "load": load,
            "rock": o["rock"],
            "margin": True,
            "tol": 0.022,
        }
        if adaptive:
            opts.update(
                point_pressure=p,
                dilation=0 if o["rock"] is None else None,
                retry_scaling=True,
            )
        else:
            opts["pressure"] = p.reshape(len(parent), -1).mean(1)
        return opts

    return mesh, build if adaptive else build(mesh, np.arange(len(ids)))


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "order",
            "reversed",
            "cells",
            "lower",
            "upper",
            "geo",
            "source",
            "reference",
            "difference_pct",
            "residual",
            "error",
        ]
    )
    for i in sorted(map(int, sys.argv[1:])) if len(sys.argv) > 1 else sorted(DATA):
        if i == 2:
            continue  # only a normalized drawing, no physical scale
        for reverse in (False, True):
            source = "RS3" if i in RS3 else "Slide3 GLE"
            ref = RS3.get(i, GLE.get(i))
            try:
                mesh, opts = prism(i, reverse)
                result = strength_reduction(mesh, **opts)
                fs = (result["lower"] + result["upper"]) / 2
                w.writerow(
                    [
                        i,
                        mesh.order,
                        reverse,
                        len(mesh.cells),
                        result["lower"],
                        result["upper"],
                        fs,
                        source,
                        ref,
                        100 * (fs / ref - 1),
                        result["stable"]["residual"],
                        "",
                    ]
                )
            except (ArithmeticError, ValueError) as exc:
                w.writerow(
                    [i, 2, reverse, "", "", "", "", source, ref, "", "", str(exc)]
                )
            sys.stdout.flush()
