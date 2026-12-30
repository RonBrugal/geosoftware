"""Fresh comparison of the 758 readings used in FEM3D_PROGRESS."""

import sys

from examples.run_3d_progress import (
    BASE,
    EXTRA,
    HERE,
    ThreadPoolExecutor,
    compare,
    execute,
)

ROOT = HERE / "fem3d_priorities"
JOBS = BASE + [
    job
    for job in EXTRA
    if job.split()[0]
    in {"rockbolt.csv", "confined.csv", "exterior.csv", "coupled.csv", "iterate.csv"}
]
NEW = """impulse_fine.csv impulse --fine
impulse.csv impulse
localized.csv localized
substep.csv bands MODELS --substep
reflected.csv bands MODELS --substep --reflected
state.csv midpoint MODELS --iterate --state
path.csv midpoint MODELS --iterate --state --full-path
group.csv group
excursion.csv excursion
stages.csv excursion --cube""".splitlines()


def run(folder, root=ROOT):
    root.mkdir(exist_ok=False)

    def job(command):
        name, warning = execute(root, command, {"MODELS": folder})
        if warning:
            (root / (name + ".log")).write_text(warning)
        print(name, flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                job,
                sorted(
                    JOBS + NEW,
                    key=lambda j: (
                        j.split()[0]
                        not in {"traces.csv", "bands.csv", "prisms.csv", "profiles.csv"}
                    ),
                ),
            )
        )
    compare(root)
    from examples.audit_3d_priorities import audit

    audit(root)


if __name__ == "__main__":
    from pathlib import Path

    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
