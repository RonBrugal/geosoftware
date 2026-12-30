"""Run Geo Freeware against pinned inputs and the Slide2 companion scripts.

Use a new directory for --out. The companion drivers write results to
their own working directories, so run them in a private copy.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.audit_fem_five import read
from examples.audit_reversals import FLOW_JOBS, RESULTS, audit
from examples.audit_section_update import write
from examples.verify_reversal_confirmation import TASKS


def jobs(a, x):
    yield "refined", "compare_plaxis", "--refined"
    yield "ssrm", "verify_fem3d_ssrm", x
    yield "rigid", "verify_reversal_walls", a
    for i in (0, 1):
        yield (
            f"projects{i}",
            "verify_reversal_projects",
            a,
            "--workers",
            "2",
            "--index",
            str(i),
        )
    for name, keys in FLOW_JOBS.items():
        yield name, "verify_reversal_flow", a, *keys
    yield "seams", "verify_fem3d_localization", x, "--seams-only"
    yield "split", "verify_fem3d_split", a
    yield "interfaces", "verify_fem3d_interfaces", a
    yield "seismic", "verify_fem3d_seismic", a
    yield "local", "verify_section_flow", a, "--local"
    for name in ("suction", "wall", "band", "partitions"):
        yield name, "verify_section_" + name, a
    yield "strip", "verify_fem", "--problem", "strip", "--mesh", "30"
    yield "cut", "verify_reversal_cut", x
    yield "dam", "verify_reversal_dam", a
    for stem in ("vp020", "rs2_28c"):
        yield stem, "verify_reversal_bounds", a, stem
    for j in range(len(TASKS)):
        yield f"confirm{j}", "verify_reversal_confirmation", a, str(j)
    yield "extended", "verify_reversal_unity", a, "--extended"
    yield "unity", "verify_reversal_unity", a
    yield "nails", "verify_reversal_nails", a
    yield "toe", "verify_spencer_toe"
    yield "special", "verify_reversal_slopes"
    yield "strict", "verify_reversal_seams"
    for name in ("paths", "conventions", "modes"):
        yield name, "verify_reversal_" + name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archives", "xslope", "companion", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    archive_manifest(a.archives, a.out)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        QT_QPA_PLATFORM="offscreen",
    )
    repo = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(repo), env.get("PYTHONPATH", "")])
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env["PATH"]

    def run(job):
        name, module, *args = job
        with (a.out / (name + ".csv")).open("w") as stream:
            subprocess.run(
                [sys.executable, "-m", "examples." + module, *args],
                stdout=stream,
                env=env,
                check=True,
            )

    def companion():
        for name, cmd in [
            ("slope", ["sh", "run.sh", str(repo)]),
            ("weak", [sys.executable, "block.py"]),
        ]:
            dst = a.out / name
            shutil.copytree(a.companion / name, dst)
            subprocess.run(cmd, cwd=dst, env=env, check=True)
        save_slide(a.out / "slope", a.out)
        shutil.copyfile(a.out / "weak/block.csv", a.out / "weak.csv")

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending = pool.submit(companion)
        list(pool.map(run, jobs(a.archives, a.xslope)))
        pending.result()
    audit(a.out)


def archive_manifest(folder, dest):
    rows = []
    for path in sorted(folder.glob("*.xslz")):
        with path.open("rb") as stream:
            rows.append(
                {
                    "archive": path.name,
                    "sha256": hashlib.sha256(stream.read()).hexdigest(),
                }
            )
    if len(rows) != 132:
        raise ValueError("Supply the 132 XSLOPE verification projects")
    # Pairing against the archived references requires the corresponding
    # original files. A renamed or revised archive needs a new baseline.
    expected = {r["archive"]: r["sha256"] for r in read(RESULTS / "inputs.csv")}
    changed = [r["archive"] for r in rows if r["sha256"] != expected.get(r["archive"])]
    if changed:
        raise ValueError(
            "Archive differs from published study inputs: " + ", ".join(changed)
        )
    write(dest / "inputs.csv", rows)


def save_slide(src, dest):
    for original, name in (("Comparison", "slide"), ("Coverage", "inventory")):
        rows = [r for r in read(src / (original + ".csv")) if r["manual"] == "Slide2"]
        write(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
