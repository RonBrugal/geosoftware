"""Keep the earlier comparison set intact. Do not promote estimates to validation."""

import math
from collections import Counter, defaultdict
from pathlib import Path

from examples.audit_fem3d_six import audit as baseline
from examples.audit_fem3d_six import validate
from examples.compare_fem3d_runs import read, write

ROOT = Path(__file__).with_name("fem3d_diagnostics")


def key(r):
    return r["case"], r["series"], r["measurement"], r["unit"], float(r["reference"])


def score(records):
    values = [
        abs(float(r["difference_pct"])) for r in records if r["difference_pct"] != ""
    ]
    return {
        "paired": len(records),
        "relative": len(values),
        "within_5": sum(x <= 5 for x in values),
        "max_pct": max(values, default=""),
    }


def audit(root=ROOT):
    baseline(root)
    old = root.parent / "fem3d_six"
    original = read(old / "comparison.csv")
    rows = read(root / "comparison.csv")
    cases = {r["case"]: r for r in read(root / "coverage.csv")}
    prior = {r["case"]: r for r in read(old / "coverage.csv")}
    if cases.keys() != prior.keys() or Counter(map(key, original)) != Counter(
        map(key, rows)
    ):
        raise ValueError("Previous comparison inventory changed")
    missing = {k for k, r in prior.items() if int(r["measurements"]) == 0}
    if len(missing) != 21:
        raise ValueError("Unexpected diagnostic inventory")
    added = []

    def add(case, series, label, unit, value, target, note):
        x, y = float(value), float(target)
        if not math.isfinite(x) or not math.isfinite(y) or not y:
            raise ValueError(f"Invalid measurement for {case}")
        added.append(
            {
                "case": case,
                "measurement": label,
                "unit": unit,
                "geo_freeware": x,
                "reference": y,
                "difference_pct": 100 * (x - y) / abs(y),
                "status": cases[case]["status"],
                "scope": note,
                "absolute_error": abs(x - y),
                "crosses_unity": (x >= 1) != (y >= 1) if unit == "FS" else "",
                "series": series,
            }
        )

    # First published variants and explicitly selected graph coordinates.
    queries = validate(root, "queries", 47, ("case", "seconds", "measurement"))
    for r in queries:
        time = " at " + r["seconds"] + " s" if r["seconds"] else ""
        add(
            "RS3 Groundwater " + r["case"],
            "hydraulic query",
            r["measurement"] + time,
            r["unit"],
            r["geo"],
            r["reference"],
            r["source"]
            + ". First variant, reconstructed hydraulics. See report for mesh and graph uncertainty.",
        )
    for r in validate(root, "normalized", 12, ("case", "measurement")):
        add(
            r["case"],
            "normalized strip",
            r["measurement"],
            r["unit"],
            r["geo"],
            r["reference"],
            "Figs. 9.5–9.6 strip only, displacement relative to undrained state."
            if r["case"].endswith("9")
            else "Fig. 3-3 elastic edge settlement, time scale from archive stages.",
        )
    core = {
        (r["case"], r["measurement"]): r["geo_freeware"]
        for r in read(root / "core.csv")
    }
    case = "RS3 Stress 12"
    for mode, ref in [("end anchored", 25.3), ("bonded", 25.0)]:
        label = mode + " wall closure"
        add(
            case,
            "tunnel",
            label,
            "mm",
            core[case, label],
            ref,
            "Figs. 12.4 and 12.6, radial movement at r=1 m. Quarter annulus and equivalent axial bars.",
        )
    case = "RS3 Consolidation 6"
    for q, refs in [
        (5, [0.060, 0.070, 0.078]),
        (10, [0.185, 0.208, 0.220]),
        (15, [0.342, 0.381, 0.438]),
    ]:
        for tv, y in zip([0.01, 1, 10], refs):
            label = f"q={q} kPa Tv={tv} edge"
            add(
                case,
                "ramp and hold",
                label,
                "m",
                core[case, label],
                y,
                "Fig. 6-6 associated load ramp and hold only. Graph divided by 100 for B=1 m.",
            )
    peaks = defaultdict(float)
    for r in read(root / "waves.csv"):
        if r["case"] == "8" and float(r["time"]) <= 5 or r["case"] == "10":
            for field in ["displacement", "bottom_displacement"]:
                if r[field]:
                    k = (r["case"], float(r["parameter"]), field)
                    peaks[k] = max(peaks[k], abs(float(r[field])))
    for c, top, base in [
        (20, 0.00190, 0.220),
        (100, 0.0095, 0.215),
        (2500, 0.124, 0.124),
    ]:
        for label, target in [("displacement", top), ("bottom_displacement", base)]:
            add(
                "RS3 Dynamics 8",
                "harmonic peak",
                f"{c} kPa " + ("top" if label == "displacement" else "bottom"),
                "m",
                peaks["8", c, label],
                target,
                "Figs. 8-2 to 8-4. Peak magnitude in first 5 seconds. Reduced shear columns.",
            )
    for ratio, peak in [(1, 5.7), (1.5, 5.2), (2, 4.4), (2.5, 4.0)]:
        add(
            "RS3 Dynamics 10",
            "machine response",
            f"peak ratio a0={ratio} relative to 0.5",
            "ratio",
            peaks["10", ratio, "displacement"] / peaks["10", 0.5, "displacement"],
            peak / 8.6,
            "Fig. 10-3. Relative peak magnitudes. Mixed manual units and uncertain load amplitude preclude absolute validation.",
        )
    for r in validate(root, "valley", 3, ("mode",)):
        add(
            "RS3 3D 1",
            "valley",
            r["mode"],
            "FS",
            r["geo"],
            r["reference"],
            "Table 1.2. Estimated zoning and water surface. Coarse associated T10 reconstruction. Cell pressure is a sensitivity only.",
        )
    mesh_series = validate(root, "valley_refined", 3, ("level",))
    for r in mesh_series[1:]:
        add(
            "RS3 3D 1",
            "valley refinement",
            r["cells"] + " cells",
            "FS",
            r["geo"],
            r["reference"],
            "Continuous pressure, inherited zoning. Refined with strain indicator.",
        )
    for r in validate(root, "piles", 62, ("pile", "divisions")):
        if r["divisions"] == "200":
            add(
                "RS3 3D 32",
                "pile forces",
                "pile " + r["pile"],
                "kN",
                r["geo"],
                r["reference"],
                "Tables 32.3–32.4. RSPile resultant. Isolated beam, assumed spring constants and length, imposed ground motion.",
            )
    for r in validate(root, "blocks", 3, ("case",)):
        add(
            "RS3 Joint " + r["case"],
            "spatial blocks",
            "gravity reduction",
            "FS",
            r["geo"],
            r["reference"],
            "Rigid pieces separated at project facets. Unilateral frictional contacts with moment equilibrium. No block deformation.",
        )
    for r in validate(root, "grout", 14, ("initial_MPa", "head_mm")):
        add(
            "RS3 Stress 14",
            "grout confinement",
            r["head_mm"] + " mm at " + r["initial_MPa"] + " MPa",
            "kN",
            r["geo"],
            r["reference"],
            "Field midpoint calibration, assumed radial dilation and confinement. RS3 curve held out.",
        )
    for r in validate(root, "midpoint", 30, ("steps", "pressure")):
        if r["graph"]:
            add(
                "RS3 Stress 10",
                "midpoint",
                r["pressure"] + " psi, " + r["steps"] + " increments",
                "in",
                r["settlement"],
                r["graph"],
                "Equilibrated midpoint method, common gravity step. Fig. 10.2 graph readings.",
            )
    for r in validate(root, "bands", 66, ("direct", "pressure")):
        if float(r["peak_increment"]) > 0.0500001 or (
            r["direct"] == "True" and abs(float(r["outflow"])) > 1.0e-10
        ):
            raise ValueError("Undrained increment or mass check failed")
        if r["graph"]:
            add(
                "RS3 Consolidation 5",
                "graded strip",
                ("closed" if r["direct"] == "True" else "rapid")
                + ", "
                + r["pressure"]
                + " kPa",
                "m",
                r["settlement"],
                r["graph"],
                "Fig. 5-3 edge settlement. Graded plane-strain T10 model with plastic increment cap.",
            )
    validate(root, "orbits", 19, ("mode", "cycle"))
    if len(set(map(key, added))) != len(added):
        raise ValueError("Duplicate diagnostic record")
    rows.extend(added)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["case"]].append(r)
    overview = []
    for case, info in cases.items():
        group = grouped[case]
        info.update(
            previous=prior[case]["status"],
            measurements=len(group),
            max_abs_difference_pct=score(group)["max_pct"],
        )
        notes = list(dict.fromkeys(r["scope"] for r in added if r["case"] == case))
        if case in missing:
            if not group:
                raise ValueError(f"Missing diagnostic {case}")
            info["scope_or_gap"] = " ".join(notes)
            relative = [r for r in group if r["difference_pct"] != ""]
            worst = max(relative, key=lambda r: abs(float(r["difference_pct"])))
            overview.append(
                dict(
                    case=case,
                    **score(group),
                    largest_discrepancy=worst["measurement"],
                    geo=worst["geo_freeware"],
                    reference=worst["reference"],
                    unit=worst["unit"],
                    scope=info["scope_or_gap"],
                    source=info["source"],
                )
            )
        elif notes:
            info["scope_or_gap"] += " " + " ".join(notes)
    bounds = read(root / "fronts.csv")
    if len({(r["case"], r["endpoint"], r["level"]) for r in bounds}) != len(bounds):
        raise ValueError("Duplicate bound levels")
    refined = []
    for r in read(root / "envelopes.csv"):
        k = r["case"].split()[-1]
        a = [s for s in bounds if s["case"] == k and s["endpoint"] == "lower"]
        b = [s for s in bounds if s["case"] == k and s["endpoint"] == "upper"]
        lo = max(float(r["static_lower"]), max(float(s["best"]) for s in a))
        hi = min(float(r["motion_upper"]), min(float(s["best"]) for s in b))
        if not 0 < lo <= hi:
            raise ValueError("Bounds conflict")
        refined.append(
            {
                "case": r["case"],
                "reference": r["reference"],
                "prior_lower": r["static_lower"],
                "prior_upper": r["motion_upper"],
                "lower": lo,
                "upper": hi,
                "width_reduction_pct": 100
                * (
                    1
                    - (hi - lo) / (float(r["motion_upper"]) - float(r["static_lower"]))
                ),
                "static_levels": len(a),
                "motion_levels": len(b),
            }
        )
    write(root / "refined.csv", refined)
    write(root / "diagnostics.csv", overview)
    write(root / "comparison.csv", rows)
    write(root / "coverage.csv", list(cases.values()))
    write(root / "added.csv", added)
    groups = []
    for series in dict.fromkeys(r["series"] for r in added):
        groups.append(
            dict(series=series, **score([r for r in added if r["series"] == series]))
        )
    write(root / "studies.csv", groups)
    print(
        "Total pairs",
        len(rows),
        "new pairs",
        len(added),
        "formerly unpaired topics",
        len(overview),
    )
    print("Diagnostic subset", score([r for r in added if r["case"] in missing]))


if __name__ == "__main__":
    audit()
