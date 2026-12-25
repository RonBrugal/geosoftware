"""Re-run selected RS2 and shared plane-strain examples from STAGE_ANALYSIS.md.

From the repository root run python -m examples.verify_fem. Output is CSV.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from gui import stages
from gui.site_model import initial_site
from gui.site_project import read_project

# RS2 Slope Stability Verification Part II (Pruska). Each triple contains
# RS2 MC, PLAXIS MC and, where published, XSLOPE SSRM.
PUBLISHED = {
    56: [
        (1.22, 1.22, None),
        (0.67, 0.68, 0.664),
        (1.68, 1.65, None),
        (1.05, 0.99, None),
        (2.14, 2.09, 2.096),
    ],
    57: [
        (0.44, 0.44, 0.439),
        (0.79, 0.85, None),
        (0.69, 0.71, None),
        (1.11, 1.17, None),
        (0.96, 0.97, None),
        (1.42, 1.45, 1.401),
    ],
    58: [
        (0.33, 0.35, 0.339),
        (0.59, 0.59, None),
        (0.52, 0.53, None),
        (0.83, 0.82, None),
        (0.72, 0.74, 0.714),
        (1.06, 1.06, 1.066),
    ],
}
# Approximate triangular-element symbols from RS2 Stress Verification Fig 5.3.
FOOTING_MM = [
    0.24,
    1.29,
    2.59,
    3.94,
    5.24,
    6.54,
    8.89,
    13.14,
    18.90,
    21.80,
    25.15,
    29.05,
    33.90,
    40.50,
]


def slope(problem, i, mesh, tension):
    h = {56: 7, 57: 10.5, 58: 14}[problem]
    strong = (i % 2 == 1) if problem == 56 else (i % 2 == 0)
    phi = 10 * ((i + 1) // 2)
    c, g, v = (20, 24, 0.30) if strong else (5, 18, 0.35)
    ft, psf = 1 / 0.3048, 20.885434233
    s = initial_site(False)
    s.update(
        x=[0, 15 * ft, 25 * ft, 40 * ft],
        ground=[8 * ft] * 2 + [(8 + h) * ft] * 2,
        water=[-ft] * 4,
        borings={"B-1": 20 * ft},
    )
    s["layers"][0].update(
        bottom=[0.0] * 4,
        E=5000 * psf / 1000,
        nu=v,
        c=c * psf,
        gamma=g * psf / ft,
        sat=g * psf / ft,
        phi=phi,
        tension=c * psf if tension else 0.0,
    )
    s["analysis"].update(mesh=mesh, steps=1, coupled=False, plastic="mc", order=2)
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--problem", choices=["56", "57", "58", "strip", "all"], default="all"
    )
    parser.add_argument("--mesh", type=int, choices=[16, 30, 60, 120], default=16)
    parser.add_argument(
        "--zero-tension",
        action="store_true",
        help="Set slope tensile strengths to zero instead of c.",
    )
    args = parser.parse_args()
    out = csv.writer(sys.stdout)
    out.writerow(
        [
            "Case",
            "Quantity",
            "Mesh",
            "RS2",
            "PLAXIS",
            "XSLOPE",
            "geo freeware",
            "Lower",
            "Upper",
        ]
    )
    if args.problem in ("strip", "all"):
        s = read_project(Path(__file__).parent / "sites" / "MC-strip.geo.json")["site"]
        for d in stages.sections(s):
            d["analysis"]["mesh"] = args.mesh
        for t, r, target in zip(s["stages"], stages.run(s), FOOTING_MM):
            fields = r["fields"]
            value = 25.4 * np.hypot(fields["settlement"], fields["lateral"]).max()
            out.writerow(
                [t["name"], "mm", args.mesh, target, None, None, value, None, None]
            )
    for problem, rows in PUBLISHED.items():
        if args.problem not in ("all", str(problem)):
            continue
        for i, refs in enumerate(rows, 1):
            s = slope(problem, i, args.mesh, not args.zero_tension)
            r = stages.run(s, safety=True)[0]["ssr"]
            out.writerow(
                [
                    f"{problem}-{i}",
                    "FS",
                    args.mesh,
                    *refs,
                    r["factor"],
                    r["lower"],
                    r["upper"],
                ]
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
