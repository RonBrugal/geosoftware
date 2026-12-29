"""Screen all downloaded XSLOPE archives in separate processes for native triangulation."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from examples.verify_fem3d_xslope import CASES, run


def screen(file):
    try:
        scope = "section diagnostic"
        try:
            result = run(file, 12)
        except ArithmeticError as error:
            if "bracket" not in str(error):
                raise
            try:
                result = run(file, 12, ponding=True)
            except ValueError:
                raise error from None
            scope = "ponding sensitivity"
        case, _, d, n, err, _lo, _hi, fs, ref, pct = result
        return [
            file.name,
            scope,
            case,
            d,
            n,
            err,
            fs,
            ref,
            pct,
            "Gravity residual only. FS may omit supports, surcharges, stages and ponding. Seepage uses archived pressures.",
        ]
    except (
        ValueError,
        ArithmeticError,
        KeyError,
        IndexError,
        TypeError,
        StopIteration,
    ) as e:
        return [file.name, "unrun", *([""] * 7), type(e).__name__ + " " + str(e)]


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(screen(Path(sys.argv[2]))))
        sys.exit()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "archive",
            "scope",
            "case",
            "density",
            "tets",
            "residual",
            "geo",
            "saved",
            "difference_pct",
            "reason",
        ]
    )
    for file in sorted(Path(sys.argv[1]).glob("*.xslz")):
        if file.stem in CASES:
            continue
        try:
            child = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "examples.verify_fem3d_archive",
                    "case",
                    str(file),
                ],
                capture_output=True,
                text=True,
                timeout=1200,
                check=True,
            )
            w.writerow(json.loads(child.stdout))
        except (subprocess.SubprocessError, ValueError) as exc:
            w.writerow(
                [
                    file.name,
                    "failed",
                    *([""] * 7),
                    f"Worker failed ({getattr(exc, 'returncode', type(exc).__name__)})",
                ]
            )
        sys.stdout.flush()
