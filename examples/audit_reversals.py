"""Pair new runs with the previous report by model and method, without error selection."""

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from examples.audit_fem_five import finest, read, unique
from examples.audit_section_update import ROOT as BASE
from examples.audit_section_update import write
from examples.verify_reversal_confirmation import TASKS

RESULTS = Path(__file__).with_name("fem_reversals")
FLOW_JOBS = {
    "flow1": ("xslope_acads_simple", "vp020"),
    "flow2": ("vp044c", "vp018"),
    "flow3": ("vp044a",),
    "flow4": ("rs2_30_split", "vp044d"),
    "flow5": ("rs2_28a", "rs2_28b", "rs2_28c"),
    "flow009": ("vp009",),
    "flow034": ("vp034",),
    "flow64l_split": ("rs2_64l_split",),
    "flow64l_split_noseis": ("rs2_64l_split_noseis",),
    "flow65": ("rs2_65",),
}
PRIMARY = {
    "RS2 archive references",
    "RS2 Pruska",
    "RS2 associated",
    "RS2 zero dilation",
    "XSLOPE section screens",
    "XSLOPE RS2 archives",
    "XSLOPE SSRM",
}
OTHER = {
    "RS2 seismic",
    "XSLOPE seismic",
    "RS2 strip",
    "XSLOPE Pruska",
    "Spencer context",
}


def pct(x, y):
    return 100 * (x - y) / abs(y)


def reversal(x, y):
    return x is not None and x > 1 > y


def pair(
    source,
    problem,
    case,
    method,
    ref,
    old,
    new,
    *,
    scope="",
    warning="",
    lo="",
    hi="",
    basis="",
    unit="FS",
    raw="",
    primary=True,
):
    y = float(ref)
    x = float(new) if new not in (None, "") else None
    prev = float(old) if old not in (None, "") else None
    if (
        not math.isfinite(y)
        or y <= 0
        or (x is not None and (not math.isfinite(x) or x <= 0))
    ):
        raise ValueError(f"Invalid comparison {case} {method}")
    if x is not None and lo != "" and hi != "" and not float(lo) <= x <= float(hi):
        raise ValueError("Factor outside bracket " + case)
    d = None if x is None else pct(x, y)
    before = None if prev is None else pct(prev, y)
    cross = unit == "FS" and reversal(x, y)
    opposite = unit == "FS" and x is not None and x < 1 < y
    seven = primary and unit == "FS" and reversal(prev, y) and abs(before) < 5
    return {
        "source": source,
        "problem": problem,
        "case": case,
        "method": method,
        "unit": unit,
        "reference": y,
        "prior_geo": prev,
        "geo": x,
        "prior_pct": before,
        "difference_pct": d,
        "within_5": d is not None and abs(d) <= 5,
        "old_seven": seven,
        "above_one_reference_below": cross,
        "below_one_reference_above": opposite,
        "lower": lo,
        "upper": hi,
        "scope": scope,
        "warning": warning.strip(),
        "basis": basis,
        "raw": raw,
    }


def extended_bracket(rows):
    """Use only trials at the higher budget. Never mix a superseded verdict
    with the new evidence, or classify an undecided trial as failure.
    """
    stable = [float(r["factor"]) for r in rows if r["status"] == "equilibrium"]
    flow = [float(r["factor"]) for r in rows if r["status"] == "flow"]
    if not stable or not flow or max(stable) >= min(flow):
        raise ValueError("Missing or inconsistent evidence for a reduction bracket")
    lo, hi = max(stable), min(flow)
    return {"lower": lo, "upper": hi, "geo": 0.5 * (lo + hi)}


def evidence_table(folder):
    """Preserve both short and long trials even when a verdict changes."""
    rows = []
    for key in FLOW_JOBS:
        name = key + ".csv"
        for entry in read(folder / name):
            for t in json.loads(entry["trials"]):
                rows.append(
                    dict(
                        case=entry["case"],
                        budget=int(entry["iterations"]),
                        raw=name,
                        **t,
                    )
                )
    for name in [
        "unity",
        "vp020",
        "rs2_28c",
        "extended",
        *(f"confirm{i}" for i in range(len(TASKS))),
    ]:
        budget = 6000 if name in ("unity", "vp020", "rs2_28c") else 16000
        for t in read(folder / (name + ".csv")):
            rows.append(dict(budget=budget, raw=name + ".csv", **t))
    previous = {}
    rows.sort(key=lambda r: (r["case"], float(r["factor"]), r["budget"]))
    for t in rows:
        key = (t["case"], float(t["factor"]))
        t["previous_status"] = previous.get(key, "")
        previous[key] = t["status"]
        t["changed"] = bool(
            t["previous_status"] and t["previous_status"] != t["status"]
        )
        if (
            t["status"] not in ("flow", "equilibrium", "uncertain")
            or int(t["iterations"]) > t["budget"]
        ):
            raise ValueError(f"Invalid trial for {key}")
    return rows


def sections(folder):
    def load(key):
        return read(folder / (key + ".csv"))

    # The independent mesh schedule reruns the final settings, including both
    # native dedicated projects. No earlier FS is used as a prediction.
    projects = unique(
        [dict(r, origin=f"projects{i}") for i in (0, 1) for r in load(f"projects{i}")],
        "case",
        113,
    )
    split = unique(load("split"), "case", 10)
    local = {r["case"].replace("rs2_", "RS2-"): r for r in load("local")}
    suction = unique(load("suction"), "case", 3)
    combined = {**projects, **split, **local, **suction}
    seismic = unique(load("seismic"), "case", 3)
    files = {
        r.get("archive") or k.lower().replace("-", "_") + ".xslz"
        for k, r in {**combined, **seismic}.items()
    }
    if (
        files != set(unique(load("inputs"), "archive", 132))
        or len(combined) != 129
        or not all(r["geo"] for r in combined.values())
    ):
        raise ValueError("Missing or unresolved archive")
    band = unique([r for r in load("band") if float(r["target_m"]) == 0.2], "case", 3)
    updates = []
    for name, inputs in FLOW_JOBS.items():
        solved = load(name)
        if [r["archive"] for r in solved] != [stem + ".xslz" for stem in inputs]:
            raise ValueError("Incomplete displacement study in " + name)
        for r in solved:
            expected = (
                combined[r["case"]].get("archive")
                or r["case"].lower().replace("-", "_") + ".xslz"
            )
            if expected != r["archive"]:
                raise ValueError("Mismatched displacement project " + r["archive"])
            updates.append(dict(r, origin=name))
    improved = unique(updates, "case", 15)
    probes = unique(load("unity"), "case", 4)
    if set(probes) != {"RS2-1", "RS2-16", "RS2-31b", "RS2-31c"} or any(
        float(t["factor"]) != 1 for t in probes.values()
    ):
        raise ValueError("Check independent design-strength trial inventory")
    check31 = unique(load("extended"), "factor", 6)
    if any(r["case"] != "RS2-31b" for r in check31.values()) or set(check31) != {
        "1.0",
        "0.953125",
        "0.96875",
        "0.9765625",
        "0.984375",
        "0.9921875",
    }:
        raise ValueError("Incorrect VP44c confirmation sequence")
    retests = {"RS2-16": "vp020", "RS2-28c": "rs2_28c"}
    subdivided = {"RS2-6": "vp009", "RS2-26": "vp034"}
    confirmations = defaultdict(dict)
    for i, (stem, f) in enumerate(TASKS):
        (trial,) = load(f"confirm{i}")
        if (
            (retests | subdivided).get(trial["case"]) != stem
            or float(trial["factor"]) != f
            or trial["status"] not in {"equilibrium", "flow", "uncertain"}
            or (trial["status"] != "equilibrium" and int(trial["iterations"]) != 16000)
        ):
            raise ValueError(f"Incorrect endpoint confirmation {i}")
        confirmations[stem][f] = trial
    walls = load("rigid")
    if len(walls) != 22:
        raise ValueError("Missing jointed wall trials")
    nails = load("nails")
    if len(nails) != 4:
        raise ValueError("Missing bond or crest checks")
    ssrm = finest(load("ssrm"), 23, "level")
    if len(load("ssrm")) != 92 or any(r["level"] != "3" for r in ssrm.values()):
        raise ValueError("Incomplete published exercises")
    seams = finest(load("seams"), 2, "triangles")
    strip = unique(load("strip"), "Case", 14)
    pruska = unique(load("refined"), "Case", 17)
    for old in read(BASE / "comparison.csv"):
        label = old["series"]
        if label not in PRIMARY | OTHER:
            continue
        source = "XSLOPE" if label == "Spencer context" else label.split()[0]
        key = old["case"]
        problem = key
        if source == "RS2" and label in PRIMARY:
            problem = "RS2-" + re.match(r"(?:RS2-)?(P4-VP\d+|\d+)", key)[1]
        scope = old["scope"]
        warning = ""
        if label == "RS2 strip":
            r = {"geo": strip[key]["geo freeware"]}
            file = "strip"
        elif label.endswith("Pruska"):
            entry = pruska[key]
            r = {
                "geo": entry["geo freeware FS"],
                "lower": entry["Equilibrium lower"],
                "upper": entry["Flow upper"],
            }
            file = "refined"
        elif label.endswith("seismic"):
            r = {"geo": seismic[key]["kc"]}
            file = "seismic"
        elif label == "XSLOPE SSRM":
            r = ssrm[key]
            file = "ssrm"
            if key in seams:
                row = seams[key]
                r = dict(row, geo=(float(row["lower"]) + float(row["upper"])) / 2)
                file = "seams"
        elif label == "RS2 associated":
            r = band[key]
            file = "band"
        else:
            r = combined[key]
            file = (
                "local"
                if key in local
                else "suction"
                if key in suction
                else r.get("origin", "split")
            )
            if key in split:
                # Match the individual vendor and archive sheet strengths.
                sheet = (
                    "10.0"
                    if key == "RS2-54" and source == "RS2"
                    else "11.6"
                    if key == "RS2-54"
                    else ""
                )
                (r,) = [
                    w
                    for w in walls
                    if w["case"] == key
                    and w["sheet"] == sheet
                    and w["davis"] == "False"
                ]
                file = "rigid"
                if key in {"RS2-24b-m2.0", "RS2-50", "RS2-54"}:
                    warning = "Changing the soil flow approximation moves this section across unity. Check reinforcement strain and interface slip."
                scope = "Split T6, fixed tensile cap, associated soil" + (
                    ", " + sheet + " kN/m" if sheet else ""
                )
            if key == "RS2-P4-VP60":
                (r,) = [
                    v
                    for v in nails
                    if v["elastic_foundation"] == str(source == "RS2")
                    and not v["crest_depth"]
                ]
                file = "nails"
                scope = "Distributed bond, " + (
                    "elastic foundation" if source == "RS2" else "yielding foundation"
                )
                warning = "Inclined crack zone unavailable. Test band changes the result across unity."
            if key in improved:
                trial = improved[key]
                if key in subdivided:
                    log = json.loads(trial["trials"])
                    lo, hi = float(trial["lower"]), float(trial["upper"])
                    initial = [
                        t
                        for t in log
                        if t["factor"] == lo and t["status"] == "equilibrium"
                    ]
                    extra = confirmations[subdivided[key]]
                    if len(initial) != 1 or sorted(extra) != [
                        lo + (hi - lo) * i / 4 for i in range(1, 5)
                    ]:
                        raise ValueError("Changed bracket for " + key)
                    attempts = initial + list(extra.values())
                    if any(t["status"] == "flow" for t in attempts):
                        r = extended_bracket(attempts)
                        file = "trials"
                        scope = (
                            trial["archive"]
                            + ", displacement SSR, zero dilation, native T6, 16000-iteration confirmations"
                        )
                        if r["upper"] - r["lower"] > 0.016:
                            warning = "Width exceeds initial 0.016 target. Treat the midpoint as a diagnostic estimate."
                        if any(t["status"] == "uncertain" for t in attempts):
                            warning += " Some longer trials remain inconclusive."
                        if key == "RS2-26":
                            warning += (
                                " The four-zone reconstruction omits two vendor zones."
                            )
                    else:
                        warning = "No confirmed upper endpoint in the longer trials. Associated estimate retained."
                elif trial["geo"]:
                    log = json.loads(trial["trials"])
                    for col, status in (("lower", "equilibrium"), ("upper", "flow")):
                        if not any(
                            v["status"] == status and v["factor"] == float(trial[col])
                            for v in log
                        ):
                            raise ValueError(f"Missing {status} at {key}")
                    r = trial
                    file = trial["origin"]
                    scope = (
                        trial["archive"]
                        + ", displacement SSR, zero dilation, native T6"
                    )
                    if any(
                        v["factor"] == 1.0 and v["status"] == "uncertain" for v in log
                    ):
                        warning = "Initial unity trial undecided."
                    elif any(
                        float(trial["lower"]) < v["factor"] < float(trial["upper"])
                        and v["status"] == "uncertain"
                        for v in log
                    ):
                        warning = "Unresolved interior trial. Inspect the interval."
                    if key.startswith("RS2-64l-split"):
                        scope += (
                            ", rock2a and rock2b held elastic, tensile strength reduced"
                        )
                        scope += (
                            ", no horizontal load"
                            if key.endswith("-noseis")
                            else ", horizontal load 0.03 g"
                        )
                    if key == "RS2-65":
                        scope += ", tensile strength reduced, signed nodal pressures"
                        warning += " Folded water line uses the highest intersection at each node."
                    if key in retests:
                        file = retests[key]
                        evidence = unique(load(file), "factor", 4)
                        if not all(t["case"] == key for t in evidence.values()):
                            raise ValueError("Unexpected endpoint confirmation")
                        # A longer repeat supersedes the shorter verdict at the
                        # same factor. Keep every distinct trial coordinate.
                        attempts = {float(k): t for k, t in evidence.items()}
                        if key in probes:
                            attempts[1.0] = probes[key]
                        attempts.update(confirmations[file])
                        r = extended_bracket(attempts.values())
                        file = "trials"
                        scope += ", 6000 iterations with 16000-iteration confirmations"
                        if any(v["status"] == "uncertain" for v in attempts.values()):
                            warning = "Some trial factors remain inconclusive. Review the interval."
                        if key == "RS2-16":
                            warning += " Shorter trials gave conflicting verdicts near failure."
                    if key in probes:
                        repeat = probes[key]["status"]
                        scope += (
                            f", design-strength trial at 6000 iterations gave {repeat}"
                        )
                        if key == "RS2-31b":
                            repeat = check31["1.0"]["status"]
                            scope += f", 16000 iterations gave {repeat}"
                            r = extended_bracket(check31.values())
                            file = "extended"
                            warning = "A longer trial changed the earlier flow verdict. Use the extended bracket."
                            if r["upper"] - r["lower"] > 0.016:
                                warning += (
                                    " Wide interval, intermediate factors unresolved."
                                )
                        if repeat != "flow":
                            warning += " Check independent unity trial."
                else:
                    warning = (
                        "Displacement trial unresolved. Associated estimate retained."
                    )
        yield (
            label in PRIMARY,
            pair(
                source,
                problem,
                key,
                label,
                old["reference"],
                old["geo"],
                r["geo"],
                unit=old["unit"],
                lo=r.get("lower", ""),
                hi=r.get("upper", ""),
                basis=label,
                scope=scope,
                warning=warning,
                raw=file + ".csv",
                primary=label in PRIMARY,
            ),
        )


def slide(folder):
    def selected(data):
        return [
            r
            for r in data
            if r["manual"] == "Slide2"
            and r["metric"] == "FS"
            and r["basis"] in {"earlier", "figure", "reconstruction"}
        ]

    previous = selected(read(BASE / "slope.csv"))
    full = read(folder / "slide.csv")
    new = selected(full)
    if (
        len(new) != 307
        or len({r["id"] for r in full if r["manual"] == "Slide2"}) != 111
    ):
        raise ValueError("Check Slide2 inventory")
    # The identical methods printed for multiple surfaces have different
    # source rows. Match them in source order with an explicit identity check.
    changes = {}
    additional = []
    dam = read(folder / "dam.csv")
    if len(dam) != 5 or dam[0]["test"] != "Bishop steady":
        raise ValueError("Incomplete Slide2 72 surface checks")
    changes["S72", "Bishop steady"] = (
        dict(
            dam[0],
            warning="Shallow toe, sensitive to minimum thickness and hydraulic mesh.",
        ),
        "dam",
    )
    for file, count in (
        ("special", 10),
        ("paths", 5),
        ("strict", 6),
        ("modes", 3),
        ("conventions", 16),
    ):
        rows = read(folder / (file + ".csv"))
        if len(rows) != count:
            raise ValueError("Missing path or stage trial in " + file)
        for r in rows:
            key = (r["id"], r["test"])
            if file == "conventions":
                if r["variant"] == "XSLOPE" or r["variant"].startswith("vertical"):
                    continue
                if key[0] == "S52":
                    number = {"base/shallow": 15, "base/deep": 27}[r["variant"]]
                    key = (*key, f"baseline/Profiles.csv row {number}")
            if key[0] == "S106":
                additional.append(r)
            else:
                changes[key] = r, file
    for prev, row in zip(previous, new, strict=True):
        for col in ("id", "test", "basis", "source", "reference"):
            if prev[col] != row[col]:
                raise ValueError(f"Changed reference or identity {col} {row['id']}")
        key = row["id"], row["test"]
        file = "slide"
        match = (*key, row["source"]) if (*key, row["source"]) in changes else key
        if match in changes:
            trial, name = changes.pop(match)
            if trial["geo"]:
                row = dict(
                    row,
                    geo=trial["geo"],
                    scope=trial["scope"],
                    warning=trial["warning"],
                )
                file = name
                if (
                    name in {"paths", "modes"}
                    and json.loads(trial["details"]).get("optimizer") is False
                ):
                    row["warning"] += " Search iteration limit reached."
            else:
                row["warning"] += (
                    " No confirmed compression-only mechanism. Original search retained."
                )
        if key == ("S40", "Janbu corrected"):
            row["warning"] = (
                "The manual calls the factor corrected. Omitting the correction puts it below one."
            )
        yield pair(
            "Slide2",
            key[0],
            key[0],
            key[1],
            prev["reference"],
            prev["geo"],
            row["geo"],
            basis=row["basis"],
            scope=row["scope"],
            warning=row["warning"],
            raw=file + ".csv",
        )
    if changes:
        raise ValueError(f"Unexpected Slide2 labels {list(changes)}")
    for r in dam[3:]:
        yield pair(
            "Slide2",
            "S72",
            "S72",
            r["test"],
            1.312,
            None,
            r["geo"],
            basis="reconstruction",
            scope=r["scope"],
            warning=r["warning"],
            raw="dam.csv",
        )
    refs = {
        "no pile": 1.14,
        "S/D = 2": 1.54,
        "S/D = 3": 1.43,
        "S/D = 4": 1.33,
        "S/D = 6": 1.25,
    }
    for row in additional:
        test = row["test"]
        yield pair(
            "Slide2",
            "S106",
            "S106",
            test,
            refs.pop(test.split(", ")[1]),
            None,
            row["geo"],
            basis="reconstruction",
            scope=row["scope"],
            warning=row["warning"],
            raw="special.csv",
        )
    if refs:
        raise ValueError("Incomplete Slide2 Table 106.1")


def suction_checks(folder):
    """The published VP38 pressure-law inputs replace a constant-k sensitivity.
    Keep these secondary to preserve the original comparison inventory.
    """
    old = unique([r for r in read(BASE / "slope.csv") if r["id"] == "S38"], "test", 3)
    cut = read(folder / "cut.csv")
    if len(cut) != 6:
        raise ValueError("Expected both hydraulic meshes for VP38")
    for refined in [False, True]:
        by_head = unique(
            [r for r in cut if json.loads(r["details"])["refine"] is refined], "test", 3
        )
        for h, xslope in zip((61, 62, 63), (1.613, 1.533, 1.414)):
            test = f"Bishop H={h}"
            row = by_head[test]
            if not refined:
                continue
            for source, ref, prev in [
                ("Slide2", old[test]["reference"], old[test]["geo"]),
                ("XSLOPE", xslope, None),
            ]:
                yield pair(
                    source,
                    "S38",
                    "S38",
                    test,
                    ref,
                    prev,
                    row["geo"],
                    scope=row["scope"],
                    warning=row["warning"],
                    basis="Fixed circle suction study",
                    raw="cut.csv",
                    primary=False,
                )


def summarize(data):
    groups = defaultdict(list)
    for r in data:
        groups[r["source"]].append(r)
    stats = []
    cases = []
    for source, all_rows in groups.items():
        by_case = defaultdict(list)
        for r in all_rows:
            by_case[r["problem"]].append(r)
        for k, rows in by_case.items():
            cases.append(
                {
                    "source": source,
                    "problem": k,
                    "checks": len(rows),
                    "numerical": sum(r["geo"] is not None for r in rows),
                    "within_5": sum(r["within_5"] for r in rows),
                    "all_within": all(r["within_5"] for r in rows),
                    "reversals": sum(r["above_one_reference_below"] for r in rows),
                    "warnings": sum(bool(r["warning"]) for r in rows),
                }
            )
        for version in ("previous", "repeat", "expanded"):
            subset = [
                r
                for r in all_rows
                if version == "expanded"
                or (r["prior_geo"] is not None or r["geo"] is None)
            ]
            x = "prior_geo" if version == "previous" else "geo"
            err = "prior_pct" if version == "previous" else "difference_pct"
            s = [r for r in subset if r[x] is not None]
            errors = [abs(r[err]) for r in s]
            back = sum(reversal(r[x], r["reference"]) for r in s)
            review = sum(reversal(r[x], r["reference"]) and abs(r[err]) <= 5 for r in s)
            g = defaultdict(list)
            for r in subset:
                g[r["problem"]].append(r[err] is not None and abs(r[err]) <= 5)
            stats.append(
                {
                    "source": source,
                    "version": version,
                    "numerical": len(s),
                    "within_5": sum(d <= 5 for d in errors),
                    "mean_abs_pct": statistics.mean(errors),
                    "maximum_abs_pct": max(errors),
                    "above_one_ref_below": back,
                    "within_5_above_one_ref_below": review,
                    "below_one_ref_above": sum(r[x] < 1 < r["reference"] for r in s),
                    "problems": len(g),
                    "all_within": sum(all(v) for v in g.values()),
                }
            )
    return stats, cases


def audit(folder):
    data, aux = [], []
    for primary, r in sections(folder):
        (data if primary else aux).append(r)
    data.extend(slide(folder))
    aux.extend(suction_checks(folder))
    stats, cases = summarize(data)
    seven = [r for r in data if r["old_seven"]]
    if len(seven) != 7 or len(data) != 581:
        raise ValueError("Mismatched comparison inventory")
    if sum(r["within_5"] for r in stats if r["version"] == "previous") != 443:
        raise ValueError("Baseline mismatch")
    inventory = unique(read(folder / "inventory.csv"), "id", 111)
    read_slide = read(folder / "slide.csv")
    coverage = []
    for key, info in inventory.items():
        rows = [r for r in data if r["source"] == "Slide2" and r["case"] == key]
        checks = [r for r in read_slide if r["id"] == key and r["geo"]]
        coverage.append(
            {
                "problem": key,
                "title": info["title"],
                "page": info["page"],
                "primary_FS": len(rows),
                "numerical_FS": sum(r["geo"] is not None for r in rows),
                "within_5": sum(r["within_5"] for r in rows),
                "context_only": "" if rows else info["basis"],
                "numerical_context": len(checks) if not rows else "",
            }
        )
        if not rows and not checks:
            raise ValueError("No numerical evidence for " + key)
    context = [
        r
        for r in read_slide
        if r["geo"]
        and (r["basis"] in {"sensitivity", "component"} or r["metric"] != "FS")
    ]
    if len(context) != 48:
        raise ValueError("Incomplete Slide2 secondary evidence")
    write(folder / "slide_context.csv", context)
    write(folder / "trials.csv", evidence_table(folder))
    write(folder / "slide_coverage.csv", coverage)
    write(folder / "comparison.csv", data)
    write(folder / "other.csv", aux)
    write(folder / "summary.csv", stats)
    write(folder / "problems.csv", cases)
    write(folder / "seven.csv", seven)
    write(
        folder / "review.csv",
        [
            r
            for r in data
            if not r["within_5"]
            or r["above_one_reference_below"]
            or r["below_one_reference_above"]
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=RESULTS)
    audit(p.parse_args().folder)
