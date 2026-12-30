"""Stress 10 simplified models. Compare reaction paths with the load-control stops."""

import csv
import sys

from examples.verify_fem3d_core import sand

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["rigid", "pressure_psi", "movement_in", "residual", "status"])
    for rigid in (False, True):

        def write(q, unit, movement, residual, rigid=rigid):
            w.writerow([rigid, q, movement, residual, "converged"])
            sys.stdout.flush()

        try:
            sand(write, rigid=rigid, arc=True)
        except ArithmeticError as e:
            w.writerow([rigid, "", "", "", str(e)])
