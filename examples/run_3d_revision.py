"""Repeat the entire vendor suite before comparing revised configurations."""

import itertools
import math
import sys
from pathlib import Path
from statistics import median

from examples.run_3d_priorities import ROOT, execute, run
from examples.run_3d_progress import key, read, summarize, write

JOBS = [
    "doubling.csv doubling MODELS",
    "horizons.csv horizons",
    "tight.csv horizons --tight",
    "horizon_detail.csv horizons --extended",
    "cubic.csv bands MODELS --substep --cubic",
    "half.csv bands MODELS --substep --cubic --rapid --half",
    "alternate.csv bands MODELS --substep --alternate",
    "free.csv group --plastic",
    "group_cap.csv group --plastic --cap",
    "record.csv record",
    "sector.csv sector",
]


def diagnostics(root):
    waves = []
    for k, g in itertools.groupby(
        read(root / "sector.csv"),
        lambda v: tuple(v[f] for f in ("case", "h", "dt", "degrees")),
    ):
        a = list(g)
        if len(a) != round(1 / float(k[2])) + 1 or any(
            not math.isclose(float(row["time"]), i * float(k[2]))
            for i, row in enumerate(a)
        ):
            raise ValueError("Incomplete sector record")
        peak = max(a, key=lambda v: abs(float(v["uz50"])))
        down = min(a, key=lambda v: float(v["uz50"]))
        waves.append(
            dict(
                zip(("case", "h", "dt", "degrees"), k),
                peak=peak["uz50"],
                time=peak["time"],
                down=down["uz50"],
                down_time=down["time"],
                reference=peak["reference"],
                difference_pct=100
                * (float(peak["time"]) / float(peak["reference"]) - 1),
            )
        )
    if len(waves) != 8:
        raise ValueError("Missing wave histories")
    write(root / "sector_summary.csv", waves)
    tests = []
    for k, g in itertools.groupby(
        read(root / "record.csv"),
        lambda v: tuple(v[f] for f in ("vs", "exponent", "substeps")),
    ):
        a = list(g)
        if len(a) != 201:
            raise ValueError("Incomplete D5")
        tests.append(
            dict(
                zip(("vs", "exponent", "substeps"), k),
                mean_abs_ru=sum(abs(float(r["ru"]) - float(r["graph_ru"])) for r in a)
                / len(a),
                peak_ru=max(float(r["ru"]) for r in a),
                peak_strain_pct=max(abs(float(r["strain_pct"])) for r in a),
                strain_limit_cycle=next(
                    (r["cycle"] for r in a if abs(float(r["strain_pct"])) >= 3.75), ""
                ),
                residual=max(float(r["residual"]) for r in a),
            )
        )
    if len(tests) != 12:
        raise ValueError("Missing D5 cases")
    write(root / "record_summary.csv", tests)
    piles = []
    for file in ["free", "group_cap"]:
        a = read(root / (file + ".csv"))
        if len(a) != 31:
            raise ValueError("Incomplete pile group")
        errors = [abs(float(r["difference_pct"])) for r in a]
        piles.append(
            {
                "model": file,
                "within_5": sum(e <= 5 for e in errors),
                "median_pct": median(errors),
                "residual": a[0]["residual"],
            }
        )
    write(root / "pile_summary.csv", piles)


def audit(root):
    diagnostics(root)
    previous = read(ROOT / "updated.csv")
    baseline = read(root / "updated.csv")
    if len(previous) != 758 or list(map(key, previous)) != list(map(key, baseline)):
        raise ValueError("Changed inventory or order")
    slopes = {
        (int(r["case"]), r["section"], r["reverse"]): r
        for r in read(root / "horizons.csv")
        if r["level"] == "1"
    }
    for record in read(root / "tight.csv") + read(root / "horizon_detail.csv"):
        if record["level"] == "2":
            slopes[(int(record["case"]), record["section"], record["reverse"])] = record
    sand = {
        (float(r["rtol"]), float(r["pressure"])): r for r in read(root / "doubling.csv")
    }
    strips = {
        (r["direct"], float(r["pressure"])): r
        for r in read(root / "alternate.csv")
        if r["graph"]
    }
    waves = {
        r["case"]: r
        for r in read(root / "sector_summary.csv")
        if float(r["h"]) == 0.15625
    }
    out = []
    for old, r in zip(previous, baseline):
        if not math.isclose(
            float(old["geo_freeware"]),
            float(r["geo_freeware"]),
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            raise ValueError(("Baseline drift", key(r)))
        label = r["measurement"]
        row = dict(
            r,
            original_geo=r["geo_freeware"],
            original_pct=r["difference_pct"],
            revision="repeat",
            configuration=label,
        )
        out.append(row)
        field, ref = "geo", "reference"
        if r["case"] in {"RS3 3D 7", "RS3 3D 26", "RS3 3D 30"} and (
            label == "RS2 section sensitivity" or r["series"] == "prisms"
        ):
            v = slopes.pop(
                (
                    int(r["case"].split()[-1]),
                    str(label == "RS2 section sensitivity"),
                    str(label.startswith("Reversed")),
                ),
                None,
            )
            row.update(
                revision="digitized horizons",
                scope="Approximate published section and assumed transverse geometry. Refined T10.",
            )
        elif r["series"] == "midpoint":
            q, _, n, _ = label.split()
            tol = {2: 0.04, 8: 0.02}[int(n)]
            v = sand.pop((tol, float(q)), None)
            field, ref = "settlement", "graph"
            row.update(
                revision="Duncan step doubling",
                configuration=f"{q} psi, local tolerance {tol}",
            )
        elif r["series"] == "graded strip":
            mode, q = label.split(", ")
            v = strips.pop((str(mode == "closed"), float(q.split()[0])), None)
            field, ref = "settlement", "graph"
            row["revision"] = "checkerboard mesh with two local substeps"
        elif r["status"] == "timing proxy":
            v = waves.pop(r["case"])
            field = "time"
            row.update(
                revision="axisymmetric T4 sector",
                scope="Timing proxy. 0.15625 m spacing and 0.000625 s time step, largest absolute vertical displacement at 50 m.",
            )
        else:
            continue
        if v is None:
            row["revision"] += " unresolved, retained baseline"
            row["scope"] = r["scope"]
            row["configuration"] = label
            row["resolved"] = "baseline only"
            continue
        x, y = float(v[field]), float(v[ref])
        if not math.isfinite(x) or not math.isclose(y, float(r["reference"])):
            raise ValueError(key(r))
        row.update(
            geo_freeware=x,
            difference_pct=100 * (x - y) / abs(y),
            absolute_error=abs(x - y),
        )
        if r["unit"] == "FS":
            row["crosses_unity"] = str((x >= 1) != (y >= 1))
    if (
        slopes
        or sand
        or strips
        or waves
        or sum(r["revision"] != "repeat" for r in out) != 73
    ):
        raise ValueError("Unexpected revised inventory")
    topics = []
    for t in read(root / "topics.csv"):
        a = [r for r in out if r["case"] == t["case"]]
        numeric = [r for r in a if r["difference_pct"] != ""]
        flags = [r for r in a if r["crosses_unity"] == "True"]
        topics.append(
            dict(
                t,
                relative=len(numeric),
                previous_within_5=sum(
                    abs(float(r["original_pct"])) <= 5 for r in numeric
                ),
                within_5=sum(abs(float(r["difference_pct"])) <= 5 for r in numeric),
                largest_pct=max(
                    (abs(float(r["difference_pct"])) for r in numeric), default=""
                ),
                unresolved=sum(r["resolved"] != "yes" for r in a),
                crossings=len(flags),
                predicted_stable_reference_failed=sum(
                    float(r["reference"]) < 1 for r in flags
                ),
            )
        )
    if len(topics) != 192 or sum(t["relative"] for t in topics) != 710:
        raise ValueError("Unexpected topic counts")
    write(root / "topics_new.csv", topics)
    write(root / "comparison_new.csv", out)
    summarize(root, out, "summary_new.csv", crossings="unity_new.csv")


if __name__ == "__main__":
    folder, root = map(Path, sys.argv[1:3])
    if "--audit" not in sys.argv:
        run(folder.resolve(), root)
        for job in JOBS:
            name, warning = execute(root, job, {"MODELS": folder.resolve()})
            if warning:
                (root / (name + ".log")).write_text(warning)
    audit(root)
