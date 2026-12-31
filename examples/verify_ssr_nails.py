"""Additional displacement diagnostic for the five passive nail rows in VP60.

The published development length specifies maximum transfer but no slip at
mobilization. Use two declared slip assumptions. Neither is a scored check.
"""

import json
import sys
from pathlib import Path

from examples.verify_reversal_flow import section
from fem_reduction import triangular_search


def experiment(folder, slip, iterations=8000):
    case, v, t, kw = section(folder / "vp060.xslz", nail_slip=slip)
    result = triangular_search(
        v, t, **kw, iterations=iterations, trial_factors=[1.0], confirm_flow=True
    )
    return {
        "case": case,
        "slip_ft": slip,
        "elements": len(t),
        "elastic_residual": result["elastic_residual"],
        "trial": result["trials"][0],
    }


if __name__ == "__main__":
    for slip in (0.01, 0.05):
        print(
            json.dumps(experiment(Path(sys.argv[1]), slip), allow_nan=False), flush=True
        )
