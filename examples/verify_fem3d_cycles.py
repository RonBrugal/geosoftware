"""NCHRP D-5 holdout. Track time of first 3.75 percent strain."""

import csv
import sys

from examples.verify_fem3d_trigger import intact

if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        ["amplitude", "samples", "cycle", "strain_pct", "ru", "max_residual", "status"]
    )
    for amplitude in (8.6, 12.4):
        for n in (32, 128):
            law = intact()
            peak = error = t = 0.0
            try:
                for t, g, p, e, _ in law.stress_cycles(
                    amplitude, 30000 / 2.6, samples=n
                ):
                    peak = max(peak, abs(g))
                    error = max(error, e)
                    if t.is_integer() or peak >= 0.0375:
                        w.writerow(
                            [
                                amplitude,
                                n,
                                t,
                                100 * peak,
                                p / law.sigma,
                                error,
                                "trigger" if peak >= 0.0375 else "below",
                            ]
                        )
            except ArithmeticError as exc:
                w.writerow([amplitude, n, t, 100 * peak, "", error, str(exc)])
