"""Audit fresh strength-reduction data against versioned sources.

The reference register contributes labels, targets and prior values only.
A missing result file is an error. A completed, inconclusive search stays blank.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from examples.verify_ssr_library import HERE, REFERENCE


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    if value in ("", None):
        return None
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("Nonfinite result")
    return x


def error(value, target):
    if value is not None and target:
        return 100 * (value - target) / abs(target)


def compare(origin, result, ref, path, group):
    key, unit = origin["case"], origin["unit"]
    x = number(result.get("geo", result.get("factor")))
    lo, hi = (number(result.get(k)) for k in ("lower", "upper"))
    prev, old_target = map(number, [origin["geo"], origin["reference"]])
    if x is not None and lo is not None and hi is not None and not lo <= x <= hi:
        raise ValueError(f"{key} outside bracket")
    if unit == "FS" and x is not None and x <= 0:
        raise ValueError(f"{key} invalid FS")
    pct = error(x, ref)
    crossing = ""
    if unit == "FS" and x is not None and (x - 1) * (ref - 1) < 0:
        crossing = "above" if x > 1 else "below"
    review = ""
    if x is None:
        review = "inconclusive"
    elif crossing:
        review = (
            "accepted 56-4" if key == "56-4" and abs(pct) < 5 else "review crossing"
        )
    elif unit == "FS" and lo is not None and hi is not None and lo <= 1 <= hi:
        review = "bracket touches unity"
    return {
        "group": group,
        "source": origin["source"],
        "method": origin["method"],
        "case": key,
        "unit": unit,
        "reference": ref,
        "previous_reference": old_target,
        "previous_geo": prev,
        "geo": x,
        "lower": lo,
        "upper": hi,
        "previous_pct": error(prev, old_target),
        "difference_pct": pct,
        "within_5": abs(pct) <= 5 if pct is not None else None,
        "crossing": crossing,
        "review": review,
        "evidence": path,
        "previous_scope": origin.get("scope", ""),
        "prior_warning": origin.get("warning", ""),
    }


def register():
    for file, group in (("comparison", "primary"), ("other", "supplemental")):
        for row in read(HERE / "fem_reversals" / f"{file}.csv"):
            if row["source"] in ("RS2", "XSLOPE"):
                yield ("context" if row["method"] == "Spencer context" else group), row
    for row in read(HERE / "fem_sections/comparison.csv"):
        label = row["series"]
        if label.startswith("PLAXIS "):
            yield "primary", dict(row, source="PLAXIS", method=label)
        elif label == "RS2 sheet strength":
            yield "supplemental", dict(row, source="RS2", method=label)


def materials(folder):
    text = (folder / "hardening.csv").read_text().splitlines()
    result = {}
    for j, line in enumerate(text[1:5], 1):
        p, _, x = line.split()
        result[f"{j} to {p} kPa"] = x
    for sand in ("Loose", "Medium", "Dense"):
        rows = [s.split() for s in text if s.startswith(sand)]
        d, u = [r for r in rows if r[1] == "0.010"]
        (end,) = [r for r in rows if r[1] == "0.060"]
        for name, x in [
            ("drained q", d[3]),
            ("constant-volume q", u[3]),
            ("excess pressure", u[4]),
            ("q", end[3]),
        ]:
            result[f"{sand} {name}"] = x
    for name in ("drained", "consolidated"):
        for day, r in zip((7, 107), read(folder / f"{name}.csv")[-2:], strict=True):
            result[f"{name} day {day}"] = r["Settlement (mm)"]
    return result


def objects(root, pattern, length):
    paths = sorted(root.glob(pattern))
    if len(paths) != length:
        raise ValueError(f"{pattern}: {len(paths)} files, expected {length}")
    for p in paths:
        yield p.name, json.loads(p.read_text())


def checked(result, width):
    """Reject an unjustified point before scoring or regression checks."""
    trials = result["trials"]
    for t in trials:
        if t["status"] == "equilibrium":
            if t["residual"] > 1e-3 or t["yield_error"] > 1e-7:
                raise ValueError("Invalid equilibrium evidence")
        elif t["status"] == "flow":
            if t["active_area"] <= 0 or t["residual"] <= 1e-4:
                raise ValueError("Invalid mechanism evidence")
        elif t["status"] != "uncertain":
            raise ValueError("Unknown verdict")
    lo = max(
        (t["factor"] for t in trials if t["status"] == "equilibrium"), default=None
    )
    hi = min((t["factor"] for t in trials if t["status"] == "flow"), default=None)
    resolved = lo is not None and hi is not None and 0 < hi - lo <= width
    expected = (lo + hi) / 2 if resolved else None
    if (lo, hi, expected) != (result["lower"], result["upper"], result["factor"]):
        raise ValueError(f"Inconsistent search evidence for {result.get('case')}")
    return result


def combine(trials, width):
    """For each repeated factor use the final, higher budget decision."""
    trials = list({r["factor"]: r for r in trials}.values())
    lo = max(
        (r["factor"] for r in trials if r["status"] == "equilibrium"), default=None
    )
    hi = min((r["factor"] for r in trials if r["status"] == "flow"), default=None)
    factor = None
    if lo is not None and hi is not None and 0 < hi - lo <= width:
        factor = (lo + hi) / 2
    return checked(
        {"factor": factor, "lower": lo, "upper": hi, "trials": trials}, width
    )


def ceiling(path, result):
    """Tighten only from a new interior decision, retaining uncertainty."""
    extra = path.with_name("ceiling-" + path.name)
    if not extra.exists():
        return path.name, result
    trial = json.loads(extra.read_text())
    lo, hi = result["lower"], result["upper"]
    if result["factor"] is not None or not lo < trial["factor"] < hi:
        raise ValueError("Ceiling probe outside an unresolved interval")
    if trial["status"] == "equilibrium":
        if trial["residual"] > 1e-3 or trial["yield_error"] > 1e-7:
            raise ValueError("Unverified ceiling equilibrium")
        lo = trial["factor"]
    elif trial["iterations"] != 16000:
        raise ValueError("Incomplete ceiling check")
    elif trial["status"] == "flow":
        if trial["active_area"] <= 0 or trial["residual"] <= 1e-4:
            raise ValueError("Unverified ceiling movement")
        hi = trial["factor"]
    elif trial["status"] != "uncertain":
        raise ValueError("Invalid ceiling verdict")
    return path.name + " + " + extra.name, {
        "lower": lo,
        "upper": hi,
        "factor": (lo + hi) / 2 if hi - lo <= 0.05 else None,
    }


def predictions(folder):
    raw, new = folder / "raw", folder / "new"
    inputs = read(folder / "inputs.csv")
    targets = {
        r["case"]: number(r["saved_fs"]) for r in inputs if r["case"] and r["saved_fs"]
    }
    projects = {r["case"]: (p, r) for p, r in objects(raw, "*.xslz.json", 113)}
    walls = {
        (r["case"], r["sheet"]): (p, r) for p, r in objects(raw, "wall-*.json", 11)
    }
    refined = {
        r["case"]: (p, checked(r, 0.05)) for p, r in objects(new, "refined-*.json", 17)
    }
    native = {
        r["case"]: (p, checked(r, 0.05)) for p, r in objects(new, "native-*.json", 15)
    }
    name, base = native["RS2-31b"]
    extended = [r for _, r in objects(new, "confirm-*.json", 2)]
    if sorted(t["factor"] for t in extended) != [0.96875, 0.9765625]:
        raise ValueError("Missing VP44c confirmations")
    native["RS2-31b"] = name + " + confirm", combine(base["trials"] + extended, 0.05)

    for case, stem, factors in (
        ("RS2-16", "vp020", [0.96875, 0.984375, 0.9921875]),
        ("RS2-1", "xslope_acads_simple", [1.0]),
    ):
        name, base = native[case]
        attempts = [
            json.loads((new / f"high-{stem}-{f}.json").read_text()) for f in factors
        ]
        if [t["factor"] for t in attempts] != factors:
            raise ValueError("Missing extended native probes")
        native[case] = name + " + high", combine(base["trials"] + attempts, 0.05)

    for check in sorted(new.glob("check-*.json")):
        retest = checked(json.loads(check.read_text()), 0.05)
        key = retest["case"]
        original, initial = native[key]
        if check.name.replace("check-", "native-") != original:
            raise ValueError("Mismatched mobile endpoint confirmation")
        if any(
            t["status"] != "equilibrium" and t["iterations"] < 6000
            for t in retest["trials"]
        ):
            raise ValueError("Short trial used for confirmation")
        if not {
            t["factor"] for t in initial["trials"] if t["status"] == "equilibrium"
        } <= {t["factor"] for t in retest["trials"]}:
            raise ValueError("Missing equilibrium evidence")
        native[key] = ceiling(check, retest)

    def load(label):
        return read(raw / f"{label}.csv")

    nails = {r["elastic_foundation"]: r for r in load("nails") if not r["crest_depth"]}
    local = {r["case"].replace("rs2_", "RS2-"): r for r in load("local")}
    seismic = {r["case"]: r["kc"] for r in load("seismic")}
    strip = {r["Case"]: r["geo freeware"] for r in load("strip")}
    cut = {r["test"]: r for r in load("cut")}
    band = {r["case"]: r for r in load("band") if float(r["target_m"]) == 0.2}
    ssrm = {r["case"]: r for r in load("ssrm") if r["level"] == "3"}
    seams = {}
    for r in sorted(load("seams"), key=lambda r: int(r["triangles"])):
        seams[r["case"]] = dict(r, geo=(float(r["lower"]) + float(r["upper"])) / 2)
    material = materials(raw)
    if (
        len(inputs),
        len(projects),
        len(ssrm),
        len(seams),
        len(local),
        len(strip),
        len(nails),
        len(cut),
        len(band),
        len(seismic),
    ) != (132, 113, 23, 2, 3, 14, 2, 3, 3, 3):
        raise ValueError("Incomplete run inventory")

    def lookup(method, key, source):
        if method.endswith(" Pruska"):
            return refined[key]
        if method == "RS2 strip":
            return "strip.csv", {"geo": strip[key]}
        if method.endswith(" seismic"):
            return "seismic.csv", {"geo": seismic[key]}
        if method.startswith("Bishop"):
            return "cut.csv", cut[method]
        if method in ("XSLOPE SSRM", "PLAXIS Torggler"):
            return (
                ("seams.csv", seams[key]) if key in seams else ("ssrm.csv", ssrm[key])
            )
        if method.endswith(" associated"):
            return "band.csv", band[key]
        if key in material:
            return key.split()[0] + ".csv" if " day " in key else "hardening.csv", {
                "geo": material[key]
            }
        if method == "RS2 sheet strength":
            return walls["RS2-54", float(key.split()[2])]
        if key == "RS2-P4-VP60":
            return "nails.csv", nails[str(source == "RS2")]
        if key in native:
            return native[key]
        if key in local:
            raw_case = local[key]
            probe = new / ("local-" + raw_case["case"] + ".json")
            if not raw_case["geo"] and probe.exists():
                retest = json.loads(probe.read_text())
                lo, hi = map(float, (raw_case["lower"], raw_case["upper"]))
                for t in retest["trials"]:
                    if not lo < t["factor"] < hi:
                        raise ValueError("Local retest outside initial bracket")
                    if t["status"] == "equilibrium":
                        lo = t["factor"]
                    elif t["status"] == "flow":
                        hi = t["factor"]
                expected = (lo + hi) / 2 if 0 < hi - lo <= 0.05 else None
                if (lo, hi, expected) != (
                    retest["lower"],
                    retest["upper"],
                    retest["factor"],
                ):
                    raise ValueError("Local retest inconsistent with reported factor")
                source_file, latest = ceiling(probe, retest)
                return "local.csv + " + source_file, latest
            return "local.csv", raw_case
        if key == "RS2-54":
            return walls[key, 10.0 if source == "RS2" else 11.6]
        if (key, None) in walls:
            return walls[key, None]
        return projects[key]

    for group, origin in register():
        key, method, source = origin["case"], origin["method"], origin["source"]
        path, r = lookup(method, key, source)
        ref = float(origin["reference"])
        if method in ("XSLOPE RS2 archives", "XSLOPE section screens"):
            ref = targets[key]
        yield compare(origin, r, ref, path, group)


def paired(folder, extended=False):
    reference = read(REFERENCE)
    for row in reference:
        key = row["case"]
        prefix = "long" if extended else "matched"
        path = folder / "new" / f"{prefix}-{key}.json"
        pred = checked(json.loads(path.read_text()), 0.02)
        if extended:
            start = json.loads((folder / "new" / f"matched-{key}.json").read_text())
            if (
                combine(start["trials"] + pred["extra"], 0.02)["factor"]
                != pred["factor"]
            ):
                raise ValueError("Long-budget search differs from trial evidence")
        other = json.loads((folder / "new" / f"xslope-{key}.json").read_text())
        if other["case"] != key or pred["case"] != key:
            raise ValueError("Mismatched case")
        old = {
            "case": key,
            "unit": "FS",
            "geo": row["Geo"],
            "reference": row["XSLOPE"],
            "source": "XSLOPE",
            "method": "Matched T6",
        }
        r = compare(
            old, pred, other["factor"], path.name, "extended" if extended else "paired"
        )
        r.update(
            x_lower=other["lower"],
            x_upper=other["upper"],
            overlap=r["lower"] is not None
            and r["upper"] is not None
            and r["lower"] <= r["upper"]
            and r["lower"] <= other["upper"]
            and other["lower"] <= r["upper"],
        )
        yield r


def regressions(rows):
    for r in rows:
        if r["group"] in {"paired", "extended"} and not r["overlap"]:
            yield r["case"] + " intervals no longer overlap"
        if r["previous_geo"] is not None and r["geo"] is None:
            yield r["case"] + " lost resolution"
        if r["within_5"] is False and (
            r["group"] in {"paired", "extended"} or abs(r["previous_pct"]) <= 5
        ):
            yield r["case"] + " outside 5%"
        if r["crossing"] and (
            r["previous_geo"] is None
            or (r["previous_geo"] - 1) * (r["previous_reference"] - 1) >= 0
        ):
            yield r["case"] + " new crossing"


def summarize(rows):
    for group, source in sorted({(r["group"], r["source"]) for r in rows}):
        selected = [r for r in rows if r["group"] == group and r["source"] == source]
        values = [
            abs(r["difference_pct"])
            for r in selected
            if r["difference_pct"] is not None
        ]
        yield {
            "group": group,
            "source": source,
            "rows": len(selected),
            "resolved": len(values),
            "previous_within_5": sum(
                r["previous_pct"] is not None and abs(r["previous_pct"]) <= 5
                for r in selected
            ),
            "within_5": sum(x <= 5 for x in values),
            "outside_5": sum(x > 5 for x in values),
            "inconclusive": len(selected) - len(values),
            "mean_abs_pct": mean(values) if values else None,
            "maximum_abs_pct": max(values, default=None),
            "above_one_source_below": sum(r["crossing"] == "above" for r in selected),
            "below_one_source_above": sum(r["crossing"] == "below" for r in selected),
        }


def groundwater(folder):
    for name in ("flow", "core", "calibration"):
        for r in read(folder / (name + ".csv")):
            if name == "calibration":
                ref = float(r["plaxis"])
                source = "PLAXIS"
                key = f"{r['case']} day {r['day']} x={r['x']}"
                label = r["use"]
                unit = "m"
                note = "Fitted to day 4" if r["case"] == "fit" else "Default parameters"
            elif r["case"].startswith(("RS2 ", "alternate RS2 ")):
                ref = number(r["reference"])
                source = "RS2"
                key, label, unit = r["case"], r["metric"], r["unit"]
                note = (
                    "Disputed time basis. Retain printed reference."
                    if name == "core"
                    else ""
                )
            else:
                continue
            geo = float(r["geo"])
            pct = error(geo, ref)
            yield {
                "source": source,
                "case": key,
                "metric": label,
                "unit": unit,
                "reference": ref,
                "geo": geo,
                "difference_pct": pct,
                "within_5": abs(pct) <= 5 if pct is not None else None,
                "note": note,
                "evidence": name + ".csv",
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--paired-only", action="store_true")
    p.add_argument(
        "--extended",
        action="store_true",
        help="Include optional matched follow-up trials",
    )
    p.add_argument(
        "--groundwater",
        action="store_true",
        help="Include standalone hydraulic checks in the groundwater folder",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Return failure on lost resolution, interval, crossing or accuracy regressions",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = list(paired(a.run))
    write(a.out / "matched.csv", pairs)
    if a.extended:
        extra = list(paired(a.run, True))
        write(a.out / "extended.csv", extra)
        pairs.extend(extra)
    if a.groundwater:
        water = list(groundwater(a.run / "groundwater"))
        if len(water) != 84:
            raise ValueError("Incomplete groundwater inventory")
        write(a.out / "groundwater.csv", water)
    rows = []
    if not a.paired_only:
        rows = list(predictions(a.run))
        write(a.out / "comparison.csv", rows)
    summary = list(summarize(rows + pairs))
    write(a.out / "summary.csv", summary)
    for row in summary:
        print(row)
    issues = list(regressions(rows + pairs))
    if issues and a.check:
        raise SystemExit("\n".join(issues))


if __name__ == "__main__":
    main()
