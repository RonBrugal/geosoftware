"""Surface strip sensitivity only. The archived RS3 model has an inclusion."""

import csv
import sys

from examples.verify_fem3d_core import sand

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["rigid", "increments", "psi", "unit", "settlement", "residual"])
    for rigid in (False, True):
        for n in (5, 10):
            sand(
                lambda *row, rigid=rigid, n=n: w.writerow([rigid, n, *row]),
                rigid=rigid,
                elastic_steps=n,
            )
