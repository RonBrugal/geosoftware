"""Axisymmetric FEM reproduction of Material Models Manual Tables 17-7 to 17-9.

Run python -m examples.verify_oedometer, optionally with --consolidate.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from examples.verify_engine import column
from examples.verify_hardening import KPA
from gui import cad, result_store, stages
from gui.site_project import read_project


def specimen(consolidate=False, steps=8):
    height = 0.01 / 0.3048
    radius = height * 2
    s = column(
        1,
        initial="k0",
        k0=0.5,
        steps=steps,
        plastic="ssc",
        retries=2,
        weight=True,
        radial=True,
        coupled=consolidate,
    )
    s.update(
        name="Clay oedometer · " + ("consolidation" if consolidate else "drained"),
        x=[0.0, radius],
        ground=[height] * 2,
        borings={"B-1": radius / 2},
        water=[height if consolidate else 0.0] * 2,
    )
    s["layers"][0].update(
        kind="clay",
        name="Soft clay",
        nu=0.15,
        k=0.0001 / 0.3048,
        lambda_star=0.10,
        kappa_star=0.02,
        mu_star=0.005,
        phi=30.0,
        c=KPA,
        k_nc=0.5,
        pop=50 * KPA,
        ss=1e-6,
        gamma=19 * KPA * 0.3048,
        sat=19 * KPA * 0.3048,
    )

    def phase(q, days, n, name, drain="top"):
        if s["conditions"]:
            cad.advance(s)
        s["stages"][-1]["name"] = name
        s["analysis"].update(steps=n, days=days, drain=drain)
        s["conditions"] = [
            dict(kind="load", left=0.0, right=radius, value=q * KPA, end=q * KPA)
        ]

    for i in range(7):
        q = 10 * 2**i
        if consolidate:
            phase(q, 1e-8, 1, f"Sealed · {q} kPa", "sealed")
            phase(q, 1.0, steps, f"Consolidate · {q} kPa")
        else:
            phase(q, 1.0, steps, f"Drained · {q} kPa")
    phase(640, 100.0, steps, "Creep · 100 days")
    return s


def save(s, records, path):
    d = read_project(Path(__file__).parent / "sites" / "MC-strip.geo.json")
    d["site"] = s
    d["samples"] = {"B-1": []}
    d["results"] = result_store.synchronize(d, [])
    for entry, record in zip(d["results"], records):
        result_store.validate_record(record)
        entry["analysis"] = record
    path.write_text(
        json.dumps(
            d, indent=None if records else 2, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    )
    read_project(path)


def simulate(s):
    records = []
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "Phase",
            "Stage",
            "Settlement (mm)",
            "Mean radial effective stress (kPa)",
            "Peak excess pressure (kPa)",
            "Relative residual",
        ]
    )
    state = None
    for i, d in enumerate(stages.sections(s)):
        state, r = stages.solve_stage(d, state, stations=stages.common_stations(s))
        f = r["fields"]
        out.writerow(
            [
                i + 1,
                s["stages"][i]["name"],
                np.mean(np.asarray(f["settlement"])[state["mesh"].top]) * 25.4,
                np.average(f["horizontal"], weights=state["mesh"].volume) / KPA,
                max(f["excess"]) / KPA,
                r["residual"],
            ]
        )
        sys.stdout.flush()
        records.append(r)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consolidate", action="store_true")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    s = specimen(args.consolidate, args.steps)
    records = simulate(s)
    if args.save:
        save(s, records, args.save)
