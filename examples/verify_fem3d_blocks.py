"""Spatial end-restraint sensitivity for RS3 elastic joint projects."""

import csv
import sys
from pathlib import Path

import numpy as np

from examples.verify_fem3d_networks import read
from fem3d_blocks import BlockSystem


def run(folder, i):
    m, faces, (_, _, _, _, c, phi) = read(folder, i)
    b = BlockSystem(m, faces)
    v = b.mesh.xyz
    fixed = np.zeros_like(v, dtype=bool)
    fixed[np.isclose(v[:, 2], v[:, 2].min(), atol=1.0e-6)] = True
    for k in [0, 1]:
        fixed[:, k] |= np.isclose(v[:, k], v[:, k].min(), atol=1.0e-6) | np.isclose(
            v[:, k], v[:, k].max(), atol=1.0e-6
        )
    forces = b.volume[:, None] * np.array([0, 0, -0.025 if i == 7 else -0.0261])
    result = b.capacity(fixed, forces, c, phi)
    stable = result["stable"]
    fs = (result["lower"] + result["upper"]) / 2
    target = {7: 0.78, 8: 1.14, 10: 1.9}[i]
    return [
        i,
        len(forces),
        len(stable["closed"]),
        result["lower"],
        result["upper"],
        fs,
        target,
        100 * (fs / target - 1),
        stable["residual"],
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "blocks",
            "active_contacts",
            "lower",
            "upper",
            "geo",
            "reference",
            "difference_pct",
            "equilibrium",
        ]
    )
    for i in [7, 10, 8]:
        try:
            w.writerow(run(Path(sys.argv[1]), i))
        except (ValueError, ArithmeticError) as e:
            print(i, e, file=sys.stderr)
        sys.stdout.flush()
