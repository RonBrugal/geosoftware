"""Reproduce the FEM comparisons from the project root with external reference inputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from examples.audit_fem_five import report


def jobs(models, archives, xslope):
    yield "engine.txt", "verify_engine"
    yield "hardening.txt", "verify_hardening"
    yield "drained.csv", "verify_oedometer"
    yield "consolidated.csv", "verify_oedometer", "--consolidate"
    for mesh in ("16", "30"):
        yield f"fem{mesh}.csv", "verify_fem", "--mesh", mesh
    yield "zero.csv", "verify_fem", "--zero-tension"
    yield "orders.csv", "compare_plaxis"
    yield "refined.csv", "compare_plaxis", "--refined"
    for module in (
        "xslope",
        "archive",
        "seismic",
        "interfaces",
        "split",
        "retries",
        "corridor",
    ):
        yield module + ".csv", "verify_fem3d_" + module, archives
    yield "ssrm.csv", "verify_fem3d_ssrm", xslope
    yield "seams.csv", "verify_fem3d_localization", xslope, "--seams-only"
    yield "piles.csv", "verify_fem3d_piles", "--nonlinear"
    yield "recovery.csv", "verify_fem3d_recovery", models
    yield "arc.csv", "verify_fem3d_sand_arc"
    yield "valley.csv", "verify_fem3d_embankment"
    yield "mobility.csv", "verify_fem3d_trigger"
    yield "bands.csv", "verify_fem3d_bands", models, "--bbar"
    yield "isochoric.csv", "verify_fem3d_bands", models, "--isochoric"
    yield "tresca.csv", "verify_fem3d_bands", models, "--tresca"
    yield "iso_tresca.csv", "verify_fem3d_bands", models, "--isochoric", "--tresca"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "archives", "xslope", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        QT_QPA_PLATFORM="offscreen",
    )
    with (args.out / "solver.log").open("w", encoding="utf-8") as err:
        for name, example, *params in jobs(args.models, args.archives, args.xslope):
            print(name, flush=True)
            print(name, file=err, flush=True)
            with (args.out / name).open("wb") as f:
                subprocess.run(
                    [sys.executable, "-u", "-m", "examples." + example, *params],
                    env=env,
                    stdout=f,
                    stderr=err,
                    check=True,
                )
    report(args.out)


if __name__ == "__main__":
    main()
