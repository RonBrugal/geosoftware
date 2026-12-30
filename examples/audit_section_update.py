"""Audit updated solver outputs against the pinned manual tables and saved analyses.

Numerical comparison and engineering acceptance are separate. Keep unresolved
attempts in raw output. No comparison substitutes a prior run for a new result.
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from examples.audit_fem_five import ROOT as PREVIOUS
from examples.audit_fem_five import comparisons, finest, read, unique

ROOT = Path(__file__).parent / "fem_sections"


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def apply_topology(rows, dedicated, trials):
    """Audit every prespecified case and use the original mesh unconditionally."""
    from examples.verify_section_topology import ORIGINAL

    native = unique(trials, "archive", len(ORIGINAL))
    if set(native) != {stem + ".xslz" for stem in ORIGINAL}:
        raise ValueError("Unexpected original mesh inventory")
    evidence = []
    for archive, trial in native.items():
        key = trial["case"]
        if not trial["geo"] or trial["density"] != "original":
            raise ValueError(f"Unresolved source mesh {archive}: {trial['status']}")
        original = dedicated[key] if key in dedicated else rows[archive]
        reference = original.get("xslope") or original["reference"]
        if (
            key != original["case"]
            or archive != original["archive"]
            or abs(float(trial["reference"]) - float(reference)) > 1.0e-8
        ):
            raise ValueError(f"Mismatched source mesh or target for {archive}")
        evidence.append(
            {
                "case": key,
                "archive": archive,
                "remesh_density": original["density"],
                "remesh_geo": original["geo"],
                "native_triangles": trial["triangles"],
                "native_geo": trial["geo"],
                "xslope": reference,
            }
        )
        if key in dedicated:
            dedicated[key] = dict(trial, xslope=reference)
        else:
            rows[archive] = dict(trial, status="original connectivity")
    return evidence


def section_rows(folder, add, dedicated):
    def load(key):
        return read(folder / (key + ".csv"))

    sources = unique(load("source"), "archive", 98)
    split = unique(load("split"), "archive", 10)
    seismic = unique(load("seismic"), "case", 3)
    inventory = (
        set(sources)
        | set(split)
        | {r["archive"] for r in dedicated.values()}
        | {key.lower().replace("-", "_") + ".xslz" for key in seismic}
    )
    prior = unique(read(PREVIOUS / "archive.csv"), "archive", 111)
    if len(inventory) != 132 or not set(prior).issubset(inventory):
        raise ValueError("Incomplete or overlapping 132-project archive inventory")
    rows = {**sources, **split}
    # Mandatory replacements use geometry, material settings and mesh rules.
    # Do not compare errors when choosing between meshes.
    study = load("study")
    use = [r for r in study if r["density"] in {"original", "18"}]
    band = [r for r in load("band") if float(r["target_m"]) == 0.2]
    overrides = [
        (use, 3, "density study"),
        (load("partitions"), 6, "published elastic materials"),
        (load("crossings"), 5, "prior crossing study"),
        (band, 3, "associated, 0.2 m local target"),
    ]
    for tests, n, note in overrides:
        for name, r in unique(tests, "archive", n).items():
            if rows[name]["case"] and r["case"] != rows[name]["case"]:
                raise ValueError("Case mismatch " + name)
            rows[name] = dict(r, status=note)
    from examples.verify_section_density import targets

    mesh_targets = dict(targets(sources.values()))
    secondary = unique(load("density"), "archive", len(mesh_targets))
    for name, density in mesh_targets.items():
        r = secondary[name]
        if int(r["density"]) != density or r["case"] != rows[name]["case"]:
            raise ValueError(f"Incorrect secondary mesh {name}")
        rows[name] = dict(r, status="second mesh, first mesh under 175 triangles")
    suction = unique(load("suction"), "case", 3)
    for key, r in suction.items():
        name = key.lower().replace("-", "_") + ".xslz"
        if name not in sources:
            raise ValueError("Unknown suction model")
        rows[name] = dict(
            r,
            reference=r["xslope"],
            density="original",
            status="signed T6 pressure and suction",
        )
        add(
            "Slide2 suction context",
            key,
            r["geo"],
            r["slide2"],
            scope="Different methods, FS only",
        )
    # The saved 62a-c factors use zero dilation. Keep the associated
    # calculation separate for the Case 2 vendor tables.
    local = unique(load("local"), "case", 3)
    associated = unique(band, "case", 3)
    for key, trial in local.items():
        name = key + ".xslz"
        if trial["geo"]:
            rows[name] = dict(
                trial,
                case=rows[name]["case"],
                reference=trial["xslope"],
                status="zero dilation, 0.4 m local target",
            )
        else:
            rows[name]["status"] += ", zero-dilation unresolved, diagnostic only"
    evidence = apply_topology(rows, dedicated, load("topology"))
    write(folder / "mesh_comparison.csv", evidence)
    by_case = dict(dedicated)
    for archive, r in rows.items():
        if not r["geo"]:
            raise ValueError(
                f"Unresolved {archive} {r.get('status') or r.get('error')}"
            )
        context = r.get("status") == "Spencer context"
        label = "Spencer context" if context else "XSLOPE section screens"
        scope = f"{archive}, {r.get('status', 'split interfaces')}, mesh {r.get('density', 'original')}"
        add(
            label,
            r["case"],
            r["geo"],
            r.get("reference") or r["saved"],
            scope=scope,
            lower=r["lower"],
            upper=r["upper"],
        )
        if r["case"] in by_case:
            raise ValueError(f"Repeated case {r['case']}")
        by_case[r["case"]] = dict(r, archive=archive)
    for key, r in seismic.items():
        for ref in ("xslope", "rs2"):
            add(
                ref.upper() + " seismic",
                key,
                r["kc"],
                r[ref],
                "kc",
                "Critical horizontal coefficient",
            )

    # RS2 factors transcribed from the pinned XSLOPE RS2 verification tables.
    # These are separate comparisons of models already used above.
    wall = unique(load("wall"), "strength_kn_m", 2)
    refs = read(Path(__file__).with_name("section_references.csv"))
    for key, ref in unique(refs, "case", 95).items():
        name = "RS2-" + key
        r = by_case[name]
        # Compare the vendor model at its reported strength. The archived
        # model and the 11.6 kN/m sensitivity remain in their own groups.
        if name == "RS2-54":
            r = dict(wall["10.0"], archive=r["archive"])
        add(
            "RS2 archive references",
            name,
            r["geo"],
            ref["rs2"],
            scope=(r["archive"] + ", RS2 via XSLOPE, " + ref["condition"]).rstrip(", "),
            lower=r["lower"],
            upper=r["upper"],
        )
    for strength in ("11.6", "10.0"):
        w = wall[strength]
        if w["case"] != "RS2-54" or float(w["rs2"]) != 0.92:
            raise ValueError("Unexpected wall sensitivity model")
        add(
            "RS2 sheet strength",
            w["case"] + " · " + strength + " kN/m",
            w["geo"],
            w["rs2"],
            scope="Jointed facing, unchanged soil tensile limit, strength sensitivity only",
            lower=w["lower"],
            upper=w["upper"],
        )
    ssrm = finest(load("ssrm"), 23, "level")
    for suffix, ref in [
        ("3a_nopile", 1.111),
        ("3a_plate", 1.175),
        ("3b_nopile", 1.045),
        ("3b_plate", 1.725),
    ]:
        name = "torggler_" + suffix
        r = ssrm[name]
        add(
            "PLAXIS Torggler",
            name,
            r["geo"],
            ref,
            scope="Published factors via XSLOPE, plane strain",
            lower=r["lower"],
            upper=r["upper"],
        )
    for suffix, plaxis, rs2 in (
        ("62a", 0.97, 0.98),
        ("62b", 0.97, 0.98),
        ("62c", 0.94, 0.93),
    ):
        key = "RS2-" + suffix
        r = associated[key]
        d = local["rs2_" + suffix]
        for code, ref in [("PLAXIS", plaxis), ("RS2", rs2)]:
            add(
                code + " associated",
                key,
                r["geo"],
                ref,
                scope="Problem 62, associated flow, local target 0.2 m",
                lower=r["lower"],
                upper=r["upper"],
            )
        if d["geo"]:
            for code in ("PLAXIS", "RS2"):
                add(
                    code + " zero dilation",
                    key,
                    d["geo"],
                    d[code.lower()],
                    scope="Problem 62, displacement SSR, local target 0.4 m",
                    lower=d["lower"],
                    upper=d["upper"],
                )


def check_counts(folder):
    for name, n in {
        "fem16": 31,
        "fem30": 31,
        "zero": 31,
        "ssrm": 92,
        "xslope": 68,
        "seismic": 3,
        "interfaces": 10,
        "flow": 8,
        "local": 3,
        "band": 6,
        "study": 5,
    }.items():
        if len(read(folder / (name + ".csv"))) != n:
            raise ValueError(f"Expected {n} rows in {name}")
    grouped = defaultdict(list)
    for row in read(folder / "ssrm.csv"):
        grouped[row["case"]].append(int(row["level"]))
    if any(sorted(levels) != list(range(4)) for levels in grouped.values()):
        raise ValueError("Incomplete strength reduction mesh sweep")
    if (folder / "slope_inventory.csv").exists():
        inventory = unique(read(folder / "slope_inventory.csv"), "id", 158)
        methods = read(folder / "slope.csv")
        for key, r in inventory.items():
            if int(r["numeric"]) != sum(
                m["id"] == key and bool(m["geo"]) for m in methods
            ):
                raise ValueError(f"Missing slope method {key}")


def review_tables(folder, data):
    """List crossings independently of the numerical 5% tally."""
    crossings = []

    def inspect(group, case, x, y, detail):
        x, y = float(x), float(y)
        if (x - 1) * (y - 1) >= 0:
            return
        pct = 100 * (x - y) / abs(y)
        decision = "Review"
        if (group, case) == ("PLAXIS Pruska", "56-4"):
            decision = "User accepted 56-4"
        elif x > 1 and abs(pct) < 5:
            decision = "Below 5%, cause still requires review"
        crossings.append(
            {
                "series": group,
                "case": case,
                "geo": x,
                "reference": y,
                "difference_pct": pct,
                "geo_above_one": x > 1,
                "decision": decision,
                "detail": detail,
            }
        )

    for r in data:
        if r["unit"] == "FS":
            inspect(r["series"], r["case"], r["geo"], r["reference"], r["scope"])
    if (folder / "slope_inventory.csv").is_file():
        methods = read(folder / "slope.csv")
        inventory = read(folder / "slope_inventory.csv")
        summary = []
        for manual in ("Slide2", "SLOPE/W"):
            problems = [r for r in inventory if r["manual"] == manual]
            primary = [
                r
                for r in methods
                if r["manual"] == manual
                and r["metric"] == "FS"
                and r["geo"]
                and r["basis"] in ("earlier", "figure", "reconstruction")
            ]
            for r in primary:
                inspect(manual, r["id"], r["geo"], r["reference"], r["test"])
            errors = [abs(float(r["relative_pct"])) for r in primary]
            summary.append(
                {
                    "series": manual,
                    "listed_problems": len(problems),
                    "numerical_problems": sum(int(r["numeric"]) > 0 for r in problems),
                    "primary_fs_problems": len({r["id"] for r in primary}),
                    "primary_fs_pairs": len(errors),
                    "within_5": sum(e <= 5 for e in errors),
                    "median_abs_pct": statistics.median(errors),
                    "mean_abs_pct": statistics.mean(errors),
                    "max_abs_pct": max(errors),
                    "warnings": sum(bool(r["warning"]) for r in primary),
                }
            )
        write(folder / "slope_summary.csv", summary)
    write(folder / "crossing_review.csv", crossings)


def report(folder=ROOT):
    check_counts(folder)
    data = comparisons(folder, archive_reader=section_rows)
    old = read(PREVIOUS / "comparison.csv")
    previous = {(r["series"], r["case"]): r for r in old}
    if not previous.keys() <= {(r["series"], r["case"]) for r in data}:
        raise ValueError("Some previous benchmark pairs are missing")
    groups = defaultdict(list)
    for r in data:
        pair = (r["series"], r["case"])
        before = previous.get(pair)
        if before and abs(float(before["reference"]) - r["reference"]) > 1e-8:
            raise ValueError(f"Changed reference for {pair}")
        r.update(
            previous_geo=before["geo"] if before else "",
            previous_difference_pct=before["difference_pct"] if before else "",
        )
        r["review"] = ""
        if r["unit"] == "FS":
            if pair == ("PLAXIS Pruska", "56-4"):
                r["review"] = "User accepted 56-4"
            elif r["crossing"]:
                r["review"] = "Review crossing"
            elif (
                r["geo"] == 1
                or r["reference"] == 1
                or (
                    r["lower"] != ""
                    and r["upper"] != ""
                    and float(r["lower"]) <= 1 <= float(r["upper"])
                )
            ):
                r["review"] = "At unity or bracket includes unity"
        groups[r["series"]].append(r)
    review_tables(folder, data)
    write(folder / "comparison.csv", data)
    summary = []
    for series, rows in groups.items():
        errors = [abs(r["difference_pct"]) for r in rows]
        summary.append(
            {
                "series": series,
                "within_5": sum(e <= 5 for e in errors),
                "pairs": len(rows),
                "mean_abs_pct": statistics.mean(errors),
                "median_abs_pct": statistics.median(errors),
                "max_abs_pct": max(errors),
                "above_one_reference_below": sum(
                    r["crossing"].startswith("above") for r in rows
                ),
            }
        )
    write(folder / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    for row in report(parser.parse_args().folder):
        print(
            "{series}: {within_5}/{pairs}, mean {mean_abs_pct:.2f}%, max {max_abs_pct:.2f}%".format(
                **row
            )
        )
