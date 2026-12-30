"""RS3 Groundwater 3. Interpolate along the mid-thickness manual traverse."""

import csv
import sys
from pathlib import Path

import numpy as np

from examples.verify_fem3d_queries import sample
from examples.verify_fem3d_water import deck
from fem3d import Mesh, Solid


def traverse(folder):
    nodes, cells, mat = deck(folder, 3)
    m = Mesh(nodes, cells, 1)
    x, _, z = nodes.T
    wet = (np.isclose(z, 0)) & ((x <= 8.000001) | (x >= 19.999999))
    head, _, balance = Solid(m, 1, 0).flow(
        float(mat[0].findtext("Permeability")),
        {j: 5.0 if x[j] < 10 else 0.0 for j in np.flatnonzero(wet)},
    )
    for d, ref in zip(range(0, 41, 8), [4.49, 3.86, 1.87, 0.45, 0.14, 0.08]):
        value = sample(m, head, d, -4)
        yield d, value, ref, 100 * (value / ref - 1), abs(balance.sum()), len(cells)


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["x", "geo", "reference", "difference_pct", "imbalance", "cells"])
    w.writerows(traverse(Path(sys.argv[1])))
