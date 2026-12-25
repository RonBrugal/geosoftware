"""Rerun the Pruska slope comparison. Run python -m examples.compare_plaxis > results.csv."""

import argparse
import csv
import sys

from examples.verify_fem import PUBLISHED, slope
from gui import stages

COLUMNS = [
    "Case",
    "PLAXIS FS",
    "Displacement nodes per element",
    "Mesh divisions",
    "Iteration limit",
    "geo freeware FS",
    "Equilibrium lower",
    "Flow upper",
    "Difference (%)",
    "Review",
]


def calculate(problem, variant, order, mesh, iterations):
    s = slope(problem, variant, mesh, True)
    s["analysis"].update(order=order, iterations=iterations)
    r = stages.run(s, safety=True)[0]["ssr"]
    return r["factor"], r["lower"], r["upper"]


def comparison(solve=calculate, case=None, *, refined=False):
    for problem, values in PUBLISHED.items():
        for i, (_, reference, _) in enumerate(values, 1):
            key = f"{problem}-{i}"
            if case and case != key:
                continue
            settings = [(2, 16), (4, 16)]
            if key in ("56-4", "58-5"):
                settings.append((2, 30))
            if refined:
                settings = [(2, 30)]
            for order, mesh in settings:
                for limit in ((2000,) if refined else (800, 2000)):
                    factor, lower, upper = solve(problem, i, order, mesh, limit)
                    yield [
                        key,
                        reference,
                        6 if order == 2 else 15,
                        mesh,
                        limit,
                        factor,
                        lower,
                        upper,
                        (
                            round(100 * (factor / reference - 1), 4)
                            if factor is not None
                            else None
                        ),
                        (
                            "Accepted by user"
                            if key == "56-4" and factor is not None
                            else ""
                        ),
                    ]
                    if factor is not None and not (key == "58-5" and order == 4):
                        break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=[
            f"{n}-{i+1}" for n, rows in PUBLISHED.items() for i, _ in enumerate(rows)
        ],
    )
    parser.add_argument(
        "--refined",
        action="store_true",
        help="Rerun every case at 30 divisions, six nodes and 2,000 iterations.",
    )
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(COLUMNS)
    for row in comparison(case=args.case, refined=args.refined):
        out.writerow(row)
        sys.stdout.flush()
