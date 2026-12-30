"""Run the 2D field, material, strength reduction and benchmark comparisons.

Start at the repository root. See FEM_SECTIONS.md for pinned inputs and the
separate Slide2 and SLOPE/W limit-equilibrium scripts.
"""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.audit_fem_five import read
from examples.audit_section_update import report


def jobs(archives, xslope):
    yield "topology.csv", "verify_section_topology", archives
    yield "wall.csv", "verify_section_wall", archives
    yield "refined.csv", "compare_plaxis", "--refined"
    yield "ssrm.csv", "verify_fem3d_ssrm", xslope
    yield "flow.csv", "verify_section_flow", archives
    yield "source.csv", "verify_section_inputs", archives
    yield "local.csv", "verify_section_flow", archives, "--local"
    yield "fem30.csv", "verify_fem", "--mesh", "30"
    yield "partitions.csv", "verify_section_partitions", archives
    yield "band.csv", "verify_section_band", archives
    yield "crossings.csv", "verify_section_crossings", archives
    yield "study.csv", "verify_section_inputs", archives, "--study"
    yield "suction.csv", "verify_section_suction", archives
    yield "fem16.csv", "verify_fem", "--mesh", "16"
    yield "zero.csv", "verify_fem", "--zero-tension"
    for name in ("split", "interfaces", "xslope", "seismic"):
        yield name + ".csv", "verify_fem3d_" + name, archives
    yield "seams.csv", "verify_fem3d_localization", xslope, "--seams-only"
    yield "toe.csv", "verify_spencer_toe"
    yield "engine.txt", "verify_engine"
    yield "hardening.txt", "verify_hardening"
    for tag, option in (("drained", ()), ("consolidated", ("--consolidate",))):
        yield tag + ".csv", "verify_oedometer", *option
        yield tag + "16.csv", "verify_oedometer", "--steps", "16", *option


def orders(folder, extra=()):
    """Reuse only matching solves from this run. Compute missing configurations."""
    from examples.compare_plaxis import COLUMNS, calculate, comparison

    def values(r, keys):
        return tuple(float(r[k]) if r[k] else None for k in keys)

    cache = {}
    for mesh in (16, 30):
        for r in read(folder / f"fem{mesh}.csv"):
            if r["Quantity"] == "FS" and int(r["Mesh"]) == mesh:
                cache[r["Case"], 2, mesh, 800] = values(
                    r, ("geo freeware", "Lower", "Upper")
                )
    for r in extra:
        key = (
            r["Case"],
            {6: 2, 15: 4}[int(r["Displacement nodes per element"])],
            int(r["Mesh divisions"]),
            int(r["Iteration limit"]),
        )
        if key in cache:
            raise ValueError(f"Duplicate configuration {key}")
        cache[key] = values(r, ("geo freeware FS", "Equilibrium lower", "Flow upper"))

    def solve(problem, index, order, mesh, limit):
        key = (f"{problem}-{index}", order, mesh, limit)
        if key in cache:
            return cache[key]
        return calculate(problem, index, order, mesh, limit)

    with (folder / "orders.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in comparison(solve):
            writer.writerow(row)
            f.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archives", "xslope", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(list(args.archives.glob("*.xslz"))) != 132
        or not args.xslope.is_dir()
    ):
        parser.error("Check worker count, XSLOPE checkout and 132 archive files")
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        QT_QPA_PLATFORM="offscreen",
    )

    def run(job):
        name, module, *params = job
        print(name, flush=True)
        with (
            (args.out / name).open("xb") as out,
            (args.out / (name + ".log")).open("xb") as err,
        ):
            subprocess.run(
                [sys.executable, "-u", "-m", "examples." + module, *params],
                check=True,
                stdout=out,
                stderr=err,
            )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs(args.archives, args.xslope)))
    run(
        (
            "density.csv",
            "verify_section_density",
            args.archives,
            args.out / "source.csv",
        )
    )
    orders(args.out)
    report(args.out)


if __name__ == "__main__":
    main()
