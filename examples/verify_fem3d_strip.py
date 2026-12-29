"""RS3 Stress 10. Rigid footing with bonded base, approximate targets from Fig. 10.2."""

import csv
import sys

from examples.verify_fem3d_core import sand

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["pressure_psi", "movement_in", "approx_RS3_in", "difference_pct"])

    def add(label, unit, obs, unused):
        q = float(label.split()[-2])
        target = {15: 0.10, 20: 0.19, 25: 0.31, 30: 0.46}.get(q)
        w.writerow([q, obs, target, 100 * (obs / target - 1) if target else None])
        sys.stdout.flush()

    try:
        sand(add, rigid=True)
    except ArithmeticError as exc:
        print(exc, file=sys.stderr)
