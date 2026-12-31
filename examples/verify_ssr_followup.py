"""Recheck unresolved matched searches without using XSLOPE factors to pick trials."""

import argparse
import itertools
import json
from pathlib import Path

from examples.audit_ssr import combine, read
from examples.verify_ssr_library import REFERENCE, matched


def tightened(result, evaluate, width=0.02, max_probes=9):
    """Verify the high endpoint, then bisect the largest untested gap at a longer budget."""
    extra = []
    verdict = result
    if (
        result["factor"] is None
        and result["lower"] is not None
        and result["upper"] is not None
    ):
        for i in range(max_probes):
            lo, hi = verdict["lower"], verdict["upper"]
            if hi is None and extra and i <= 2:
                extra.append(evaluate(extra[-1]["factor"] + width))
                verdict = combine(result["trials"] + extra, width)
                continue
            if lo is None or hi is None or hi <= lo or verdict["factor"] is not None:
                break
            points = sorted(
                {lo, hi, *(t["factor"] for t in extra if lo < t["factor"] < hi)}
            )
            gap, start = max((b - a, a) for a, b in itertools.pairwise(points))
            factor = hi if i == 0 else start + gap / 2
            extra.append(evaluate(factor))
            verdict = combine(result["trials"] + extra, width)
    return dict(verdict, extra=extra)


def rerun(folder, root, row):
    key = row["case"]
    start = json.loads((folder / f"matched-{key}.json").read_text())

    def evaluate(f):
        return matched(
            row, root, trial_factors=[f], iterations=6000, confirm_flow=True
        )["trials"][0]

    final = tightened(start, evaluate)
    out = folder / f"long-{key}.json"
    out.write_text(json.dumps(dict(final, case=key), allow_nan=False))
    print(
        key,
        final["factor"],
        final["lower"],
        final["upper"],
        len(final["extra"]),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("root", type=Path, help="XSLOPE source directory at d07394b")
    p.add_argument("--cases", nargs="+")
    p.add_argument(
        "--mesh", action="store_true", help="Adaptive mesh study on 57-5 instead"
    )
    a = p.parse_args()
    folder = a.run / "new"
    for row in read(REFERENCE):
        if a.mesh:
            if row["case"] == "57-5":
                result = matched(
                    row, a.root, "mesh", passes=4, iterations=2000, tolerance=0.025
                )
                (folder / "mesh.json").write_text(
                    json.dumps(result["mesh_history"], allow_nan=False)
                )
        elif not a.cases or row["case"] in a.cases:
            rerun(folder, a.root, row)


if __name__ == "__main__":
    main()
