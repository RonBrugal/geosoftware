"""Rebuild the RS3 and PLAXIS 3D comparisons, with optional model studies."""

import argparse
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.audit_fem3d_diagnostics import audit, key, score
from examples.compare_fem3d_runs import read, write
from examples.run_fem3d_repeat import execute

HERE = Path(__file__).resolve().parent
OLD = HERE / "fem3d_diagnostics"
ROOT = HERE / "fem3d_progress"
JOBS = (OLD / "runs.txt").read_text().splitlines()
EXCLUDED = [j for j in JOBS if {"XSLOPE", "ARCHIVES"}.intersection(j.split())]
BASE = [j for j in JOBS if j not in EXCLUDED]
EXTRA = """rockbolt.csv rockbolt
confined.csv confined MODELS
exterior.csv exterior
latest_valley.csv embankment
latest_piles.csv piles --nonlinear
latest_cyclic.csv trigger
latest_arc.csv sand_arc
latest_recovery.csv recovery MODELS
latest_sealed.csv bands MODELS --isochoric
reservoir.csv reservoir
crossed.csv bands MODELS --crossed
fine.csv bands MODELS --fine
coupled.csv piles --nonlinear --coupled
taper.csv piles --nonlinear --coupled --taper
iterate.csv midpoint MODELS --iterate
cycles.csv cycles
strip_elastic.csv elastic_strip""".splitlines()


def compare(root):
    # Legacy audit checks the separate XSLOPE suite alongside vendor runs.
    # Supply only its dependencies in scratch space. No XSLOPE scores exported.
    with TemporaryDirectory(dir=HERE) as folder:
        tmp = Path(folder)
        for job in BASE:
            name = job.split()[0]
            shutil.copyfile(root / name, tmp / name)
        for name in [
            "archive_links.txt",
            "piles_input.csv",
            *[j.split()[0] for j in EXCLUDED],
        ]:
            shutil.copyfile(OLD / name, tmp / name)
        audit(tmp)
        rows = read(tmp / "comparison.csv")
        if Counter(map(key, rows)) != Counter(map(key, read(OLD / "comparison.csv"))):
            raise ValueError("Vendor reference inventory changed")
        for name in [
            "comparison",
            "coverage",
            "diagnostics",
            "added",
            "refined",
            "studies",
        ]:
            shutil.copyfile(tmp / (name + ".csv"), root / (name + ".csv"))
    summarize(root, rows, "baseline_summary.csv")
    revised = revise(root, rows)
    write(root / "revised.csv", revised)
    summarize(root, revised, "summary.csv")


def revise(root, rows):
    """Replace entire matched series, regardless of whether errors improved."""
    import math

    changes = {}

    def add(case, label, data, note, field="geo", ref="reference"):
        changes[case, label] = (float(data[field]), float(data[ref]), note)

    for r in read(root / "exterior.csv"):
        add(
            "RS3 Stress 1",
            "Boussinesq 2m r=" + r["radius"],
            r,
            "2 m core plus radial infinite elements",
        )
    for r in read(root / "confined.csv"):
        add(
            "RS3 Groundwater 3",
            "plotted head x=" + r["x"] + "m",
            r,
            "Archived T4 mesh, mid-thickness interpolation",
        )
    for r in read(root / "rockbolt.csv"):
        if r["stations_minus_one"] == "240" and float(r["radius"]) == 1.2:
            add(
                "RS3 Stress 13",
                "shaft at " + r["depth"] + " m",
                r,
                "Rotationally tied elastic sector and bonded bar, assumed outer radius 1.2 m",
            )
    for r in read(root / "coupled.csv"):
        if r["divisions"] == "200":
            add(
                "RS3 3D 32",
                "pile " + r["pile"],
                r,
                "Prescribed motion, nonlinear lateral interaction, assumed pile length and stiffness",
            )
    for r in read(root / "iterate.csv"):
        if r["graph"]:
            add(
                "RS3 Stress 10",
                r["pressure"] + " psi, " + r["steps"] + " increments",
                r,
                "Native mesh, three relaxed midpoint corrections",
                "settlement",
                "graph",
            )
    if len(changes) != 68:
        raise ValueError("Incomplete series")
    out = []
    for old in rows:
        row = dict(
            old,
            original_geo=old["geo_freeware"],
            original_pct=old["difference_pct"],
            revision="",
        )
        pair = (old["case"], old["measurement"])
        if pair in changes:
            x, y, note = changes.pop(pair)
            if not math.isfinite(x) or not math.isclose(y, float(old["reference"])):
                raise ValueError(pair)
            row.update(
                revision=note,
                scope=note,
                geo_freeware=x,
                difference_pct=100 * (x - y) / abs(y),
                absolute_error=abs(x - y),
            )
        out.append(row)
    if changes:
        raise ValueError(list(changes))
    return out


def summarize(root, rows, file, crossings="crossings.csv"):
    summary = []
    for prefix in ["RS3", "PLAXIS"]:
        vendor = [r for r in rows if r["case"].startswith(prefix)]
        for group in ["selected and reduced", "other", "all"]:
            subset = [
                r
                for r in vendor
                if group == "all"
                or (r["status"] in ("selected outputs", "reduced"))
                == (group == "selected and reduced")
            ]
            numeric = {r["case"] for r in subset if r["difference_pct"]}
            failed = {
                r["case"]
                for r in subset
                if r["difference_pct"] and abs(float(r["difference_pct"])) > 5
            }
            summary.append(
                dict(
                    vendor=prefix,
                    scope=group,
                    topics=len({r["case"] for r in subset}),
                    relative_topics=len(numeric),
                    all_relative_within_5=len(numeric - failed),
                    **score(subset),
                )
            )
    write(root / file, summary)
    write(root / crossings, [r for r in rows if r["crosses_unity"] == "True"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    root = args.out
    if args.models:
        root.mkdir(parents=True, exist_ok=False)

        def run(job):
            name, warning = execute(root, job, {"MODELS": args.models.resolve()})
            if warning:
                (root / (name + ".log")).write_text(warning)

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, BASE + EXTRA))
    compare(root)


if __name__ == "__main__":
    main()
