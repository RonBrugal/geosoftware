"""D-4 staged fit and D-5 stress holdout. Distinguish pressure and strain events."""

import csv
import sys

from examples.verify_fem3d_orbits import cube
from examples.verify_fem3d_trigger import intact


def run(samples, amp, threshold):
    law = intact(dilation_memory=True)
    peak = error = t = p = 0.0
    try:
        for t, g, p, e, _ in law.stress_cycles(
            amp, 30000 / 2.6, samples=samples, ru_limit=threshold
        ):
            peak = max(peak, abs(g))
            error = max(error, e)
            status = (
                "strain"
                if peak >= 0.0375
                else "pressure"
                if threshold and p >= threshold * law.sigma
                else "cycle"
            )
            if t.is_integer() or status != "cycle":
                yield (
                    amp,
                    samples,
                    threshold,
                    t,
                    peak * 100,
                    p / law.sigma,
                    error,
                    status,
                )
    except ArithmeticError as exc:
        yield amp, samples, threshold, t, peak * 100, p / law.sigma, error, str(exc)


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    if "--cube" in sys.argv:
        w.writerow(
            [
                "mode",
                "cycle",
                "ru",
                "reference",
                "residual",
                "peak_strain_pct",
                "status",
            ]
        )
        for mode in ("line", "diagonal"):
            for row in cube(mode, law=intact(dilation_memory=True), implicit=True):
                row[-1] = "fit" if row[1] < 80 else "held out"
                w.writerow(row)
    else:
        w.writerow(
            [
                "amplitude",
                "samples",
                "ru_limit",
                "cycle",
                "peak_pct",
                "ru",
                "residual",
                "status",
            ]
        )
        for amp in (12.4, 8.6):
            for samples in (32, 128):
                for threshold in (None, 0.95):
                    w.writerows(run(samples, amp, threshold))
