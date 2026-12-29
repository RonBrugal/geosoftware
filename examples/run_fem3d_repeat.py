"""Rerun the recorded comparisons using externally downloaded verification inputs."""

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from examples.audit_fem3d_repeat import ROOT, audit


def execute(root, job, locations):
    name, suffix, *args = job.split()
    module = "examples.verify_fem3d" + ("" if suffix == "main" else "_" + suffix)
    with tempfile.TemporaryFile() as out:
        run = subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                module,
                *[str(locations.get(v, v)) for v in args],
            ],
            cwd=ROOT.parents[1],
            stdout=out,
            stderr=subprocess.PIPE,
            env={
                **os.environ,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "RAYON_NUM_THREADS": "1",
            },
            text=True,
            check=False,
        )
        if run.returncode or not out.tell():
            raise RuntimeError(f"{name} failed ({run.returncode}) {run.stderr}")
        out.seek(0)
        (root / name).write_bytes(out.read())
    return name, run.stderr


def main(destination=ROOT, report=audit):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archives", "models", "xslope"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    locations = {
        k.upper(): v.resolve() for k, v in vars(args).items() if isinstance(v, Path)
    }
    for path in locations.values():
        if not path.is_dir():
            parser.error(f"Expected directory {path}")
    jobs = (destination / "runs.txt").read_text().splitlines()
    with (
        tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp,
        ThreadPoolExecutor(max_workers=args.jobs) as pool,
    ):
        root = Path(tmp)
        (root / "archive_links.txt").write_bytes(
            (destination / "archive_links.txt").read_bytes()
        )
        warnings = {}
        for future in as_completed(
            [pool.submit(execute, root, job, locations) for job in jobs]
        ):
            name, stderr = future.result()
            print(name, flush=True)
            if stderr:
                warnings[name] = stderr
        (root / "failures.txt").write_text(
            "".join(f"{k}\n{warnings[k]}\n" for k in sorted(warnings))
        )
        report(root)
        for f in root.iterdir():
            f.replace(destination / f.name)


if __name__ == "__main__":
    main()
