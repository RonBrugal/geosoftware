"""Slide2 38, Bishop on the Fig. 38.2 circle with an independent head field."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from examples.verify_reversal_slopes import layer, result
from slope_seepage import RichardsMesh
from slope_stability import BishopSimplifiedMethod


def gardner(psi):
    # Ng's measured conductivity curve. Power form with suction head in metres.
    return np.maximum(1e-8, 1 / (1 + 7.479 * np.maximum(-psi, 0) ** 2.908)), None, None


def solve(path, head, refine):
    m = json.loads(path.read_text())
    if set(m["element_types"]) != {6}:
        raise ValueError("Expected T6 mesh")
    cells = np.asarray(m["elements"])
    v = np.asarray(m["nodes"])
    if refine:
        cells = np.vstack(
            [cells[:, i] for i in [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]]
        )
    else:
        ids, k = np.unique(cells[:, :3], return_inverse=True)
        cells = k.reshape((-1, 3))
        v = v[ids]
    mesh = RichardsMesh(v, cells, 4.19, gardner)
    ground = [
        (0.13, 19.15),
        (40.74, 40.6),
        (50.95, 40.6),
        (57.06, 49.31),
        (97.89, 70.78),
    ]
    x, y = v.T
    left = np.isclose(x, 0.13 * (y + 11.51) / 30.66, atol=1.0e-6, rtol=0.0)
    right = np.isclose(x, 97.89)
    face = (x >= 0.13) & np.isclose(
        y, np.interp(x, *np.asarray(ground).T), rtol=0.0, atol=1.0e-6
    )
    heads = {int(i): 6 if left[i] else head for i in np.flatnonzero(left | right)}
    if min(left.sum(), right.sum(), face.sum()) < 10:
        raise ValueError("Check side heads and exit face")
    initial = np.interp(x, [0, 97.89], [6, head])
    out = mesh.solve(
        heads,
        initial=initial,
        seepage=np.flatnonzero(face & ~left & ~right),
        tol=1e-6,
        relaxation=0.32,
        max_iter=650,
    )
    b = BishopSimplifiedMethod(
        51.63,
        28,
        ground=ground,
        layers=[layer(16, 10, 38, phi_b=15)],
        num_slices=60,
        gamma_w=9.81,
    )
    b.pressure_field = mesh.pressures(out["head"], 9.81, signed=True)
    circle = (47.490, 56.311, 16.087)
    r = b.analyze_circle(*circle)
    if not any(s.get("suction", 0) > 0 for s in r["slices"]):
        raise ArithmeticError("Check transfer of negative pressure to the slice bases")
    return result(
        "S38",
        f"Bishop H={head}",
        r,
        "VP38 independent Richards flow on linear triangles, Ng Gardner power law, suction angle 15 degrees, fixed Fig. 38.2 circle",
        elements=len(cells),
        head=head,
        refine=refine,
        iterations=out["iterations"],
        balance=out["balance"],
        residual=out["residual_l1"],
        circle=circle,
    )


if __name__ == "__main__":
    base = Path(sys.argv[1]) / "docs/verification/files/rocscience"
    w = None
    for refine in [False, True]:
        for f, h in zip("abc", [61, 62, 63]):
            row = solve(base / f"vp038{f}_mesh.json", h, refine)
            if w is None:
                w = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            sys.stdout.flush()
