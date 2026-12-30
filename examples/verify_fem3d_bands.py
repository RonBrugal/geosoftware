"""Consolidation 5. Edge settlement controls scoring, centre for sensitivity only."""

import csv
import sys

from examples.verify_fem3d_native import ramp

if __name__ == "__main__":
    w = None
    for direct in (
        [False]
        if "--rapid" in sys.argv
        else [True]
        if "--tresca" in sys.argv or "--isochoric" in sys.argv
        else [True, False]
    ):
        try:
            for r in ramp(
                sys.argv[1],
                False,
                direct=direct,
                diagnostics=True,
                graded=True,
                half_steps="--half" in sys.argv,
                cubic="--cubic" in sys.argv,
                alternating="--alternate" in sys.argv,
                return_steps=2 if "--substep" in sys.argv else 1,
                reflected="--reflected" in sys.argv,
                crossed=2 if "--fine" in sys.argv else int("--crossed" in sys.argv),
                mean_dilatation="--bbar" in sys.argv,
                tresca="--tresca" in sys.argv,
                isochoric="--isochoric" in sys.argv,
            ):
                r.update(
                    direct=direct,
                    difference_pct=100 * (r["settlement"] / r["graph"] - 1)
                    if r["graph"]
                    else "",
                )
                if w is None:
                    w = csv.DictWriter(
                        sys.stdout, fieldnames=list(r), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(r)
                sys.stdout.flush()
        except ArithmeticError as e:
            print(direct, e, file=sys.stderr)
