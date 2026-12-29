"""Strip response at graph coordinates in RS3 Stress 9 and Consolidation 3."""

import csv
import sys

from examples.verify_fem3d_core import strip

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["case", "measurement", "unit", "geo", "reference", "difference_pct"])
    for i, name in [(3, "RS3 Consolidation 3"), (9, "RS3 Stress 9")]:

        def add(measure, unit, value, ref, name=name):
            w.writerow([name, measure, unit, value, ref, 100 * (value / ref - 1)])

        strip(add, i, normalized=True)
