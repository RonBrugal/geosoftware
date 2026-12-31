"""Displacement brackets for two VP60 assumptions. Uses no saved source factor."""

import json
import sys
from pathlib import Path

from examples.audit_ssr import combine
from examples.verify_reversal_flow import section
from fem_reduction import triangular_search


def search(folder, initial):
    slip = initial["slip_ft"]
    name, v, t, kw = section(folder / "vp060.xslz", nail_slip=slip)
    if (
        name != initial["case"]
        or initial["trial"]["factor"] != 1
        or initial["elements"] != len(t)
    ):
        raise ValueError("Mismatched design-strength trial")
    trials = [initial["trial"]]
    for _ in range(7):
        result = combine(trials, 0.02)
        lo, hi = result["lower"], result["upper"]
        if result["factor"] is not None:
            break
        if lo is None:
            f = min(r["factor"] for r in trials) * 0.95
        elif hi is None:
            f = 1 + max(0.03125, 2 * (max(r["factor"] for r in trials) - 1))
        else:
            from itertools import pairwise

            points = sorted(r["factor"] for r in trials if lo <= r["factor"] <= hi)
            gap, start = max((b - a, a) for a, b in pairwise(points))
            if gap <= 0.005:
                break
            f = start + gap / 2
        trial = triangular_search(
            v, t, **kw, iterations=8000, trial_factors=[f], confirm_flow=True
        )["trials"][0]
        trials.append(trial)
        print(name, slip, f, trial["status"], trial["iterations"], flush=True)
    return dict(combine(trials, 0.02), case=name, slip_ft=slip)


if __name__ == "__main__":
    raw = Path(sys.argv[1]) / "raw"
    for line in (raw / "bond_extended.jsonl").read_text().splitlines():
        r = search(Path(sys.argv[2]), json.loads(line))
        (raw / f"bond-{r['slip_ft']}.json").write_text(json.dumps(r, allow_nan=False))
