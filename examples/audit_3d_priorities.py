"""Compare the same published targets. Explicitly flag unresolved endpoints."""

import math
from collections import Counter

from examples.run_3d_progress import HERE, key, read, summarize, write

ROOT = HERE / "fem3d_priorities"


def audit(root=ROOT):
    baseline = read(root / "revised.csv")
    previous = read(HERE / "fem3d_progress/revised.csv")
    if (
        Counter(map(key, baseline)) != Counter(map(key, previous))
        or len(baseline) != 758
    ):
        raise ValueError("Reference inventory changed")
    prism = {
        (int(r["case"]), r["reversed"]): r
        for r in read(root / "localized.csv")
        if r["level"] == "1"
    }
    strip = {
        (r["direct"], float(r["pressure"])): r
        for r in read(root / "substep.csv")
        if r["graph"]
    }
    sand = {
        (int(r["steps"]), float(r["pressure"])): r
        for r in read(root / "path.csv")
        if r["graph"]
    }
    import itertools

    waves = []
    for params, source in itertools.groupby(
        read(root / "impulse.csv") + read(root / "impulse_fine.csv"),
        lambda a: (a["case"], float(a["h"]), float(a["dt"]), a["consistent"]),
    ):
        case, h, dt, consistent = params
        curve = list(source)
        if len(curve) != round(1 / dt) + 1 or any(
            not math.isclose(float(v["time"]), j * dt)
            or not math.isfinite(float(v["uz50"]))
            for j, v in enumerate(curve)
        ):
            raise ValueError("Incomplete impulse history")
        peak = max(curve, key=lambda v: abs(float(v["uz50"])))
        waves.append(
            {
                "case": case,
                "h": h,
                "dt": dt,
                "consistent": consistent,
                "peak": peak["uz50"],
                "time": peak["time"],
                "reference": peak["reference"],
                "difference_pct": 100
                * (float(peak["time"]) / float(peak["reference"]) - 1),
            }
        )
    if len(waves) != 10:
        raise ValueError("Expected ten impulse histories")
    write(root / "waves_summary.csv", waves)
    finest = {
        r["case"]: r
        for r in waves
        if r["dt"] == 0.00125 and r["h"] == 0.625 and r["consistent"] == "True"
    }
    rows = []
    for r in baseline:
        series = r["series"]
        row = dict(
            r,
            original_geo=r["geo_freeware"],
            original_pct=r["difference_pct"],
            revision="repeated",
            resolved="yes",
        )
        label = r["measurement"]
        if r["status"] == "timing proxy":
            v = finest.pop(r["case"])
            fields = ("time", "reference")
            row["revision"] = (
                "Consistent impedance, 0.625 m path spacing, 0.00125 s steps"
            )
        elif series == "prisms":
            v = prism.pop(
                (int(r["case"].split()[-1]), str(label.startswith("Reversed"))), None
            )
            row["revision"] = (
                "Adaptive T10, point pressures, Davis zero dilation for MC"
            )
            fields = ("geo", "reference")
        elif series == "graded strip":
            mode, load = label.split(", ")
            v = strip.pop((str(mode == "closed"), float(load.split()[0])), None)
            fields = ("settlement", "graph")
            row["revision"] = (
                "Two local stress updates per mixed step, original graded grid"
            )
        elif series == "midpoint":
            q, _, steps, _ = label.split()
            v = sand.pop((int(steps), float(q)), None)
            fields = ("settlement", "graph")
            row["revision"] = "Confinement-dependent unloading with uncapped path index"
        else:
            rows.append(row)
            continue
        if v is None:
            row.update(
                resolved="no",
                geo_freeware="",
                difference_pct="",
                absolute_error="",
                crosses_unity="",
            )
        else:
            x, y = [float(v[k]) for k in fields]
            if not math.isfinite(x) or not math.isclose(y, float(r["reference"])):
                raise ValueError(r)
            row.update(
                geo_freeware=x,
                difference_pct=100 * (x - y) / abs(y),
                absolute_error=abs(x - y),
            )
            if r["unit"] == "FS":
                row["crosses_unity"] = str((x >= 1) != (y >= 1))
        rows.append(row)
    if prism or strip or sand or sum(r["revision"] != "repeated" for r in rows) != 122:
        raise ValueError("Unexpected series membership")
    write(root / "updated.csv", rows)
    flags = [r for r in rows if r["crosses_unity"] == "True"]
    summarize(
        root,
        [r for r in rows if r["resolved"] == "yes"],
        "updated_summary.csv",
        crossings="unity.csv",
    )
    topics = []
    for topic in read(root / "coverage.csv"):
        case = topic["case"]
        a = [r for r in rows if r["case"] == case]
        errors = [
            abs(float(r["difference_pct"])) for r in a if r["difference_pct"] != ""
        ]
        topics.append(
            {
                "case": case,
                "title": topic["title"],
                "scope": topic["status"],
                "relative": len(errors),
                "within_5": sum(x <= 5 for x in errors),
                "largest_pct": max(errors, default=""),
                "unresolved": sum(r["resolved"] == "no" for r in a),
                "crossings": sum(r["crosses_unity"] == "True" for r in a),
                "source": topic["source"],
            }
        )
    write(root / "topics.csv", topics)
    print("Unresolved", sum(r["resolved"] == "no" for r in rows))
    print(
        "Crossings",
        len(flags),
        "potentially unsafe",
        sum(float(r["reference"]) < 1 for r in flags),
    )


if __name__ == "__main__":
    audit()
