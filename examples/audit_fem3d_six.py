"""Audit baseline parity separately from new analyses and bracket estimates."""

import math
from collections import Counter
from pathlib import Path

from examples.audit_fem3d_repeat import audit as repeat
from examples.compare_fem3d_runs import read, write

ROOT = Path(__file__).with_name("fem3d_six")


def validate(root, name, expected, fields):
    rows = read(root / (name + ".csv"))
    keys = [tuple(r[k] for k in fields) for r in rows]
    if len(keys) != expected or len(set(keys)) != expected:
        raise ValueError("Incomplete or duplicate records in " + name)
    return rows


def audit(root=ROOT):
    repeat(root)
    before = root.parent / "fem3d_repeat"
    cases = {r["case"]: r for r in read(root / "coverage.csv")}
    previous = {r["case"]: r for r in read(before / "coverage.csv")}
    rows = read(root / "comparison.csv")

    def inventory(records):
        return Counter(
            (r["case"], r["measurement"], r["series"], r["unit"], float(r["reference"]))
            for r in records
        )

    if cases.keys() != previous.keys() or inventory(rows) != inventory(
        read(before / "comparison.csv")
    ):
        raise ValueError("Review the topic inventory and references")
    for file in ("archive_updated", "xslope_updated"):
        key = "archive" if file == "archive_updated" else "case"
        if Counter(r[key] for r in read(root / (file + ".csv"))) != Counter(
            r[key] for r in read(before / (file + ".csv"))
        ):
            raise ValueError("Missing XSLOPE case")

    def add(case, name, unit, geo, ref, series, note):
        x, y = float(geo), float(ref)
        if not math.isfinite(x) or not math.isfinite(y) or not y:
            raise ValueError("Invalid measurement")
        rows.append(
            {
                "case": case,
                "measurement": name,
                "unit": unit,
                "geo_freeware": x,
                "reference": y,
                "difference_pct": 100 * (x - y) / abs(y),
                "absolute_error": abs(x - y),
                "status": cases[case]["status"],
                "series": series,
                "scope": note,
                "crosses_unity": (x >= 1) != (y >= 1) if unit == "FS" else "",
            }
        )

    case = "RS3 Stress 10"
    cases[case]["scope_or_gap"] = (
        "Stiff embedded footing, estimated initial stresses. Fixed steps and adaptive local step doubling."
    )
    for r in validate(root, "steps", 30, ("rtol", "t")):
        if not 0 <= float(r["max_ratio"]) <= 1:
            raise ValueError("Unresolved load subdivision")
        if r["graph"]:
            add(
                case,
                r["t"] + " psi, rtol " + r["rtol"],
                "in",
                r["settlement"],
                r["graph"],
                "adaptive footing",
                "T4 project mesh, settlement monitor. Graph estimate for 10-substep series.",
            )
    case = "RS3 Consolidation 5"
    cases[case]["scope_or_gap"] = (
        "Native corner connectivity, regenerated midpoints, estimated restraints. Direct undrained and rapid ramp."
    )
    for r in validate(root, "direct", 66, ("model", "pressure")):
        if abs(float(r["outflow"])) > 1.0e-10:
            raise ValueError("Unexpected drainage")
        if r["graph"]:
            add(
                case,
                r["model"] + " sealed edge, " + r["pressure"] + " kPa",
                "m",
                r["settlement"],
                r["graph"],
                "direct undrained",
                "Zero Darcy flow and storage. Fig. 5-3 open square estimates.",
            )
    for r in validate(root, "zones", 4, ("case", "reversed")):
        case = "RS3 3D " + r["case"]
        note = "Approximate layered pit profile with rock zones. Assumed plan and interfaces."
        if note not in cases[case]["scope_or_gap"]:
            cases[case]["scope_or_gap"] += " " + note
        if r["geo"]:
            add(
                case,
                "Zoned, reversed " + r["reversed"],
                "FS",
                r["geo"],
                r["reference"],
                "rock zones",
                note,
            )
    case = "RS3 Stress 14"
    note = "Bond inferred from average field curve. Held-out RS3 force at graph displacement. Assumed rock boundaries."
    cases[case]["scope_or_gap"] = note
    for r in validate(root, "bond", 14, ("segments", "head_mm")):
        add(
            case,
            r["head_mm"] + " mm, " + r["segments"] + " segments",
            "kN",
            r["geo"],
            r["reference"],
            "estimated bond",
            note,
        )
    for r in validate(root, "traces", 10, ("case",)):
        case = "RS3 Joint " + r["case"]
        note = "Plane strain on the project minimum-y end. Assumed restraints. Original 3D SRF unresolved."
        if r["geo"]:
            cases[case]["scope_or_gap"] = note
            add(
                case,
                "Quadratic end section with discrete joint traces",
                "FS",
                r["geo"],
                r["reference"],
                "joint trace",
                note,
            )
    validate(root, "mobility", 15, ("model", "steps_per_cycle", "cycles"))
    # Never score a bracket endpoint as if it were a predicted safety factor.
    bounds = validate(root, "bounds", 8, ("case", "reversed", "method"))
    envelopes = []
    for i in ("16", "17"):
        case = "RS3 2D-Swept " + i
        subset = [r for r in bounds if r["case"] == i]
        lo = [
            float(r["lower"]) for r in subset if r["method"] == "stress" and r["lower"]
        ]
        hi = [
            float(r["upper"]) for r in subset if r["method"] == "motion" and r["upper"]
        ]
        ref = float(subset[0]["reference"])
        if lo and hi and max(lo) > min(hi):
            raise ArithmeticError("Incompatible static and motion estimates")
        envelopes.append(
            {
                "case": case,
                "reference": ref,
                "static_lower": max(lo, default=""),
                "motion_upper": min(hi, default=""),
                "completed": len(lo) + len(hi),
                "straddles_unity": max(lo) <= 1 <= min(hi) if lo and hi else "",
                "reference_in_range": max(lo) <= ref <= min(hi) if lo and hi else "",
            }
        )
        cases[case]["scope_or_gap"] += (
            " See bounds.csv for independent dry associated stress and motion estimates."
        )
    write(root / "envelopes.csv", envelopes)
    for key, r in cases.items():
        rr = [v for v in rows if v["case"] == key]
        r.update(
            previous=previous[key]["status"],
            measurements=len(rr),
            max_abs_difference_pct=max(
                (
                    abs(float(v["difference_pct"]))
                    for v in rr
                    if v["difference_pct"] != ""
                ),
                default="",
            ),
        )
    write(root / "comparison.csv", rows)
    write(root / "coverage.csv", list(cases.values()))
    print(
        "Final observations",
        len(rows),
        "topics with comparisons",
        sum(int(r["measurements"]) > 0 for r in cases.values()),
    )
    print(envelopes)


if __name__ == "__main__":
    audit()
