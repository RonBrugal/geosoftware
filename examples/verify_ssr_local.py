"""Independent extra probes inside unresolved local RS2-62 intervals."""

import argparse
import itertools
import json
from pathlib import Path

from examples.audit_ssr import read
from examples.verify_section_flow import model
from fem_reduction import triangular_search


def probe(root, row):
    key = row["case"]
    v, t, kw = model(root / (key + ".xslz"), 12, local=True)
    lo, hi = float(row["lower"]), float(row["upper"])
    trials = []
    for _ in range(3):
        if hi - lo <= 0.05:
            break
        points = sorted(
            [lo, hi] + [x["factor"] for x in trials if lo < x["factor"] < hi]
        )
        gap, start = max((b - a, a) for a, b in itertools.pairwise(points))
        factor = start + gap / 2
        result = triangular_search(
            v, t, **kw, iterations=6000, trial_factors=[factor], confirm_flow=True
        )
        q = result["trials"][0]
        trials.append(q)
        print(key, factor, q["status"], q["iterations"], flush=True)
        if q["status"] == "flow":
            hi = factor
        elif q["status"] == "equilibrium":
            lo = factor
    # A persistent uncertain band may remain even at the higher cap.
    # Repeat only those undecided factors, always preserving both records.
    if hi - lo > 0.05:
        for old in trials.copy():
            factor = old["factor"]
            if old["status"] != "uncertain" or not lo < factor < hi:
                continue
            q = triangular_search(
                v, t, **kw, iterations=16000, trial_factors=[factor], confirm_flow=True
            )["trials"][0]
            trials.append(q)
            print(key, factor, q["status"], q["iterations"], flush=True)
            if q["status"] == "flow":
                hi = factor
            elif q["status"] == "equilibrium":
                lo = factor
            if hi - lo <= 0.05:
                break
    return {
        "case": key,
        "trials": trials,
        "lower": lo,
        "upper": hi,
        "factor": (lo + hi) / 2 if 0 < hi - lo <= 0.05 else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("archives", type=Path)
    p.add_argument("--case")
    a = p.parse_args()
    for r in read(a.run / "raw/local.csv"):
        if a.case and a.case != r["case"]:
            continue
        if r["status"] == "unresolved" and r["lower"] and r["upper"]:
            result = probe(a.archives, r)
            (a.run / "new" / ("local-" + r["case"] + ".json")).write_text(
                json.dumps(result, allow_nan=False)
            )
