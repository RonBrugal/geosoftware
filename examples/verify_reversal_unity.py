"""Double the displacement trial budget at design strength on near-unity sections."""

import csv
import sys
from pathlib import Path

from examples.verify_reversal_flow import section
from fem_reduction import triangular_search


def probes(folder, extended=False, factor_index=None):
    if extended:
        # Only VP44c had an inconclusive design-strength probe. Recheck
        # unity and both endpoints of Geo's own 3000-iteration bracket at
        # the 16000-iteration limit in the published input protocol.
        case, v, t, kw = section(folder / "vp044c.xslz")
        factors = (1.0, 0.953125, 0.96875, 0.9765625, 0.984375, 0.9921875)
        # A longer trial at 0.96875 equilibrated. Subdivide the new interval
        # from there to unity into quarters independent of any reference.
        if factor_index is not None:
            factors = (factors[factor_index],)
        for factor in factors:
            r = triangular_search(v, t, **kw, iterations=16000, trial_factors=[factor])
            yield dict(case=case, **r["trials"][0])
        return
    for stem in ("vp044c", "vp020", "xslope_acads_simple", "vp044a"):
        case, v, t, kw = section(folder / (stem + ".xslz"))
        r = triangular_search(v, t, **kw, iterations=6000, trial_factors=[1.0])
        yield dict(case=case, **r["trials"][0])


if __name__ == "__main__":
    writer = None
    for row in probes(
        Path(sys.argv[1]),
        "--extended" in sys.argv[2:],
        int(sys.argv[3]) if len(sys.argv) > 3 else None,
    ):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
