"""One last ceiling check in an unresolved interval after the standard confirmations."""

import argparse
import json
from pathlib import Path

from examples.verify_reversal_flow import section
from examples.verify_section_flow import model
from fem_reduction import triangular_search


def probe(file, archives):
    r = json.loads(file.read_text())
    lo, hi = r["lower"], r["upper"]
    if r["factor"] is not None or hi is None or lo is None:
        return
    source, stem = file.stem.split("-", 1)
    path = archives / (stem + ".xslz")
    if source == "local":
        v, t, kw = model(path, 12, local=True)
    else:
        case, v, t, kw = section(path)
        if case != r["case"]:
            raise ValueError("Unexpected native confirmation case")
    # When the middle has already exhausted the full budget, try the
    # lower half to locate the end of the static branch.
    mid = (lo + hi) / 2
    if any(q["factor"] == mid and q["iterations"] >= 16000 for q in r["trials"]):
        mid = (lo + mid) / 2
    q = triangular_search(
        v, t, **kw, trial_factors=[mid], iterations=16000, confirm_flow=True
    )["trials"][0]
    print(stem, mid, q["status"], q["iterations"], flush=True)
    (file.parent / ("ceiling-" + file.name)).write_text(json.dumps(q, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("archives", type=Path)
    p.add_argument("keys", nargs="*")
    a = p.parse_args()
    files = [a.run / "new" / (key + ".json") for key in a.keys] or [
        f
        for pattern in ["local-*.json", "check-*.json"]
        for f in (a.run / "new").glob(pattern)
    ]
    for file in files:
        probe(file, a.archives)
