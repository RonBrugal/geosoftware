"""Weak band and displacement-threshold sensitivity. Use XSLOPE checkout as argument."""

import sys
from pathlib import Path

from examples.verify_fem3d_slopes import model
from examples.verify_fem3d_ssrm import cases
from fem3d_limit import section_ssr
from fem3d_slope import displacement_search

if __name__ == "__main__":
    seams_only = "--seams-only" in sys.argv
    if seams_only:
        print("case,triangles,lower,upper,reference,rate")
    for i in () if seams_only else (1, 3, 5):
        s, f, fixed, ties = model(i)
        print(
            "E",
            i,
            displacement_search(
                s,
                f,
                fixed,
                0.2,
                low=0.65,
                high=1.8,
                tolerance=0.018,
                ties=ties,
                backtrack=True,
                max_iter=45,
                tol=1e-6,
            ),
            flush=True,
        )
    for name, ref, data in cases(Path(sys.argv[1])):
        if "3_r0p2" not in name:
            continue
        for r, nodes, t, rate in section_ssr(**data, density=13, seam_divisions=2):
            print(
                name,
                len(t),
                r["lower"],
                r["upper"],
                ref,
                rate.max(),
                sep="," if seams_only else " ",
                flush=True,
            )
