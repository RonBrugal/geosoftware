"""Long confirmation of mobile endpoint trials in signed-pressure and difficult native cases."""

import argparse
import itertools
import json
from pathlib import Path

from examples.audit_ssr import combine
from examples.verify_reversal_flow import section
from fem_reduction import triangular_search


def confirm(parent, archive, folder=None):
    """Retain demonstrated equilibrium. Retest the flow limit and probe each side.

    Only longer trials can establish movement in the final bracket. Start at
    the short upper limit and move outward if that evidence is inconclusive.
    """
    base = json.loads((parent / "new" / f"native-{archive}.json").read_text())
    case, v, t, kw = section((folder or parent / "archives") / (archive + ".xslz"))
    if case != base["case"]:
        raise ValueError("Recheck archive mismatch")
    trials = [q for q in base["trials"] if q["status"] == "equilibrium"]
    additions = []
    start = base["upper"]
    if start is None or not trials:
        raise ValueError("Need a complete initial interval")
    for i in range(6):
        result = combine(trials + additions, 0.05)
        if result["factor"] is not None:
            break
        lo, hi = result["lower"], result["upper"]
        if hi is None:
            f = start + 0.05 * i
        else:
            points = sorted(
                {lo, hi, *(q["factor"] for q in additions if lo < q["factor"] < hi)}
            )
            gap, x = max((b - a, a) for a, b in itertools.pairwise(points))
            f = x + gap / 2
        q = triangular_search(
            v, t, **kw, trial_factors=[f], iterations=6000, confirm_flow=True
        )["trials"][0]
        additions.append(q)
        print(case, f, q["status"], q["iterations"], flush=True)
    return dict(combine(trials + additions, 0.05), case=case)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("run", type=Path)
    a.add_argument("archives", nargs="+")
    a.add_argument(
        "--folder", type=Path, help="Project archive folder, defaults to RUN/archives"
    )
    opts = a.parse_args()
    for stem in opts.archives:
        out = confirm(opts.run, stem, opts.folder)
        (opts.run / "new" / f"check-{stem}.json").write_text(
            json.dumps(out, allow_nan=False)
        )
