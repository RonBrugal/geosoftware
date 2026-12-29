"""Audit source reruns without merging calibration, context or sensitivity studies into primary scores."""

from collections import Counter, defaultdict
from pathlib import Path

from examples.audit_fem3d_check import compare
from examples.compare_fem3d_runs import read, write
from fem3d_slope import mesh_envelope

ROOT = Path(__file__).with_name("fem3d_repeat")


def metric(r):
    return float(r["geo"]) >= 1 > float(r["reference"])


def stats(label, rows):
    err = [abs(float(r["difference_pct"])) for r in rows if r["difference_pct"] != ""]
    print(label, sum(v <= 5 for v in err), len(err), max(err, default=None))


def audit(root=ROOT):
    compare(root)
    before = root.parent / "fem3d_check"
    old = {r["case"]: r["status"] for r in read(before / "coverage.csv")}
    cases = {r["case"]: r for r in read(root / "coverage.csv")}
    rows = read(root / "comparison.csv")
    previous = read(before / "comparison.csv")
    if Counter((r["case"], r["measurement"]) for r in rows) != Counter(
        (r["case"], r["measurement"]) for r in previous
    ):
        raise ValueError("Review changes to baseline output inventory")
    if len(read(root / "ssrm.csv")) != 92 or len(read(root / "xslope.csv")) != 68:
        raise ValueError("Incomplete dedicated suite")
    for r in rows:
        r["series"] = "repeat"

    def add(key, label, unit, value, ref, series, scope):
        x = float(value)
        y = float(ref)
        rows.append(
            {
                "case": key,
                "measurement": label,
                "unit": unit,
                "geo_freeware": x,
                "reference": y,
                "difference_pct": 100 * (x - y) / abs(y),
                "absolute_error": abs(x - y),
                "status": cases[key]["status"],
                "scope": scope,
                "series": series,
                "crosses_unity": (x >= 1) != (y >= 1) if unit == "FS" else "",
            }
        )

    paths = read(root / "staged.csv") + read(root / "scaled.csv")
    for mode, stagecount in [("native", 33), ("box", 33), ("1", 15), ("10", 15)]:
        curve = [r for r in paths if r["model"] == mode]
        if len(curve) != stagecount:
            raise ValueError("Missing stages " + mode)
        stats("path " + mode, curve)
        sand = mode in ("1", "10")
        key = "RS3 Stress 10" if sand else "RS3 Consolidation 5"
        note = (
            "T4 mesh and stiff footing, estimated initial stresses and modulus floor. Fixed increments only."
            if sand
            else "T10 corners, regenerated midpoints, inferred restraints, rapid load branch only."
        )
        if mode != "box":
            cases[key].update(status="native mesh diagnostic", scope_or_gap=note)
        for r in curve:
            if r["graph"]:
                add(
                    key,
                    (mode + " substeps, " if sand else mode + " edge, ")
                    + r["pressure"]
                    + (" psi" if sand else " kPa"),
                    "in" if sand else "m",
                    r["settlement"],
                    r["graph"],
                    "reconstructed ramp" if mode == "box" else "native mesh curve",
                    (
                        "Structured mesh, prescribed stage schedule."
                        if mode == "box"
                        else note
                    )
                    + " Graph estimate.",
                )
    pairs = defaultdict(list)
    checks = []
    notes = {}
    for series in ("prisms", "fabric", "meshpair"):
        entries = read(root / (series + ".csv"))
        if len(entries) != {"prisms": 58, "fabric": 6, "meshpair": 4}[series]:
            raise ValueError("Missing mesh runs " + series)
        stats(series, entries)
        for r in entries:
            i = int(r["case"])
            key = (
                "RS3 "
                + (
                    "2D-Swept "
                    if series == "meshpair"
                    else "2D-Extruded "
                    if i >= 39
                    else "3D "
                )
                + str(i)
            )
            if not pairs[series, key]:
                if series == "meshpair":
                    note = "Toe-graded T10, zero tension, estimated alignment and end supports."
                elif series == "fabric":
                    note = {
                        2: "Normalized section. Assumed basal plane, omitted side and cohesive liners.",
                        20: "Assumed jointed CMR domain, two ubiquitous planes.",
                        22: "Assumed quartzite domain with foliation.",
                    }[i]
                else:
                    note = cases[key]["scope_or_gap"].replace(
                        "Prismatic gravity only. No original 3D FS.",
                        "Estimated prismatic T10 domain. Original 3D surface unavailable.",
                    )
                notes[series, key] = note
                if series == "prisms" or key == "RS3 3D 2":
                    cases[key]["scope_or_gap"] = note
                else:
                    cases[key]["scope_or_gap"] += " " + note
            pairs[series, key].append(r)
            if r["geo"]:
                add(
                    key,
                    ("Reversed" if r["reversed"] == "True" else "Forward")
                    + " diagonal vs "
                    + r.get("source", "RS3"),
                    "FS",
                    r["geo"],
                    r["reference"],
                    series,
                    notes[series, key],
                )
    for (series, key), pair in pairs.items():
        if len(pair) != 2 or {r["reversed"] for r in pair} != {"True", "False"}:
            raise ValueError("Duplicate mesh")
        valid = [r for r in pair if r["geo"]]
        info = (
            mesh_envelope(valid)
            if len(valid) == 2
            else {
                "lower": "",
                "upper": "",
                "spread": "",
                "straddles": "",
                "consistent": False,
            }
        )
        checks.append(
            dict(
                case=key,
                series=series,
                completed=len(valid),
                reference=pair[0]["reference"],
                **info,
                both_within_5=len(valid) == 2
                and all(abs(float(r["difference_pct"])) <= 5 for r in valid),
                unsafe_crossing=any(map(metric, valid)),
            )
        )
    write(root / "mesh_ranges.csv", checks)
    for key, r in cases.items():
        rr = [v for v in rows if v["case"] == key]
        r.update(
            previous=old[key],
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
    archive = {r["archive"]: r for r in read(root / "archive_screen.csv")}
    new = []
    for series in ["split", "retries", "corridor"]:
        data = read(root / (series + ".csv"))
        if len(data) != {"split": 10, "retries": 14, "corridor": 1}[series]:
            raise ValueError("Missing " + series)
        stats(series, data)
        for r in data:
            name = r["archive"]
            base = archive[name]
            if series != "corridor" and base["geo"]:
                raise ValueError("Duplicate archive " + name)
            if series == "corridor" and not r["geo"]:
                continue
            if not r["geo"]:
                base["reason"] = r["error"]
                continue
            fs, ref = float(r["geo"]), float(r.get("reference") or r["saved"])
            desc = {
                "split": "Full T6 section with split joints and axial segments. Ideal plasticity, approximate support and loading.",
                "retries": "Coarse section. Inclined base supports and water or zone sensitivity. See report for substitutions.",
                "corridor": "Source triangle topology with reduction polygon. See retries.csv for coarse mesh sensitivity.",
            }[series]
            base.update(
                case=r["case"],
                scope=r.get("metric", series + " diagnostic"),
                geo=fs,
                saved=ref,
                difference_pct=100 * (fs / ref - 1),
                reason=desc,
                crosses_unity=(fs >= 1) != (ref >= 1),
                residual=r.get("residual", r.get("gravity_residual", "")),
                density=r.get("density", 12 if series == "retries" else ""),
                tets=r.get("tets", ""),
            )
    if len(archive) != 111:
        raise ValueError("Archive inventory changed")
    for r in archive.values():
        if not r["geo"] and r["other_check"].startswith("critical acceleration"):
            r["scope"] = "seismic only"
            r["case"] = r["archive"].split(".")[0].replace("rs2_", "RS2-")
        if r["geo"] and r["other_check"]:
            r["other_check"] = "Additional local check in interfaces.csv"
        if r["geo"]:
            new.append(r)
    write(root / "archive_updated.csv", list(archive.values()))
    stats(
        "additional global FS excluding LEM",
        [r for r in new if "Spencer" not in r["scope"]],
    )
    print(Counter(r["status"] for r in cases.values()))
    print(Counter(r["scope"] for r in archive.values()))
    print("observations", len(rows))


if __name__ == "__main__":
    audit()
