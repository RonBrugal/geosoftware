"""Build comparison.csv from fresh raw calculations. Do not select by error."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent / "fem_five"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unique(rows, key, n):
    data = {r[key]: r for r in rows}
    if len(rows) != n or len(data) != n:
        raise ValueError(f"Expected {n} unique {key} values, found {len(data)}")
    return data


def finest(rows, n, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r["case"]].append(r)
    if len(groups) != n:
        raise ValueError("Incomplete XSLOPE set")
    return {k: max(v, key=lambda r: int(r[key])) for k, v in groups.items()}


def comparisons(folder, *, archive_reader=None):
    def load(name):
        return read(folder / (name + ".csv"))

    data = []

    def add(series, case, geo, ref, unit="FS", scope="", lower="", upper=""):
        x, y = float(geo), float(ref)
        if not (math.isfinite(x) and math.isfinite(y) and y):
            raise ValueError("Missing or invalid pair")
        pct = 100 * (x - y) / abs(y)
        flag = ""
        if unit == "FS":
            if x > 1 > y:
                flag = "above one, reference below"
            elif x < 1 < y:
                flag = "below one, reference above"
        data.append(
            {
                "series": series,
                "case": case,
                "unit": unit,
                "geo": x,
                "reference": y,
                "difference": x - y,
                "difference_pct": pct,
                "within_5": abs(pct) <= 5,
                "crossing": flag,
                "lower": lower,
                "upper": upper,
                "scope": scope,
            }
        )

    # Keep a uniform iteration limit, including cases where the default
    # budget yielded a narrower or more favorable bracket.
    refined = unique(load("refined"), "Case", 17)
    fem = load("fem30")
    if len(fem) != 31:
        raise ValueError("Check 14 strip loads and 17 shared slopes")
    for r in fem:
        case = r["Case"]
        x = r["geo freeware"]
        if r["Quantity"] == "mm":
            add("RS2 strip", case, x, r["RS2"], "mm", "Approximate Fig. 5.3 ordinate")
            continue
        row = refined.pop(case)
        if (
            row["Mesh divisions"] != "30"
            or row["Displacement nodes per element"] != "6"
            or row["Iteration limit"] != "2000"
            or float(row["PLAXIS FS"]) != float(r["PLAXIS"])
        ):
            raise ValueError("Mismatched mesh, settings or reference")
        x, lo, hi = row["geo freeware FS"], row["Equilibrium lower"], row["Flow upper"]
        notes = "30 divisions, T6, 2000 iterations"
        for name in ["PLAXIS", "RS2", "XSLOPE"]:
            if r[name]:
                scope = notes
                if name == "PLAXIS" and case == "56-4":
                    scope += ", user accepted"
                add(name + " Pruska", case, x, r[name], scope=scope, lower=lo, upper=hi)
    if refined:
        raise ValueError("Missing shared slope case")
    # PLAXIS Material Models Manual Ch. 17. Figures are approximate.
    text = (folder / "hardening.txt").read_text().splitlines()
    for j, line in enumerate(text[1:5]):
        p, ref, x = line.split()
        add("PLAXIS Soft Soil", f"{j + 1} to {p} kPa", x, ref, "strain", "Table 17-12")
    for i, sand in enumerate(["Loose", "Medium", "Dense"]):
        rows = [s.split() for s in text if s.startswith(sand)]
        d, u = [r for r in rows if r[1] == "0.010"]
        (end,) = [r for r in rows if r[1] == "0.060"]
        for label, val, ref in [
            ("drained q", d[3], [140, 195, 260][i]),
            ("constant-volume q", u[3], [88, 111, 153][i]),
            ("excess pressure", u[4], [43, 49, 47][i]),
        ]:
            add(
                "PLAXIS sand 1%",
                sand + " " + label,
                val,
                ref,
                "kPa",
                "Figs. 17-2, 17-4 and 17-5, approximate",
            )
        add(
            "PLAXIS sand envelope",
            sand + " q",
            end[3],
            end[2],
            "kPa",
            "6% strain, Eq. 6-6",
        )
    for name, day7 in (("drained", 3.15), ("consolidated", 3.2)):
        rows = load(name)
        for step, ref, r in [(7, day7, rows[-2]), (107, 3.4, rows[-1])]:
            add(
                "PLAXIS clay settlement",
                f"{name} day {step}",
                r["Settlement (mm)"],
                ref,
                "mm",
                "Figs. 17-24 and 17-25, approximate",
            )
    # Separate common plane-strain reference problems from saved projects.
    ssrm = finest(load("ssrm"), 23, "level")
    seams = finest(load("seams"), 2, "triangles")
    for key, r in ssrm.items():
        if key in seams:
            r = seams[key]
            x = (float(r["lower"]) + float(r["upper"])) / 2
            ref = r["reference"]
            scope = "Weak band guide, " + r["triangles"] + " triangles"
        else:
            x, ref = r["geo"], r["xslope"]
            scope = "Plane strain, level " + r["level"]
        add("XSLOPE SSRM", key, x, ref, scope=scope, lower=r["lower"], upper=r["upper"])
    dedicated = finest(load("xslope"), 21, "density")
    if archive_reader is not None:
        archive_reader(folder, add, dedicated)
    for key, r in dedicated.items():
        add(
            "XSLOPE RS2 archives",
            key,
            r["geo"],
            r["xslope"],
            scope=r["archive"] + ", density " + r["density"],
            lower=r["lower"],
            upper=r["upper"],
        )
    if archive_reader is not None:
        return data
    archive = unique(load("archive"), "archive", 111)
    if len(set(archive) | {r["archive"] for r in dedicated.values()}) != 132:
        raise ValueError("Overlapping archive inventory")
    for series, n in [("split", 10), ("retries", 14), ("corridor", 1)]:
        for name, r in unique(load(series), "archive", n).items():
            if name not in archive or (archive[name]["geo"] and series != "corridor"):
                raise ValueError("Unexpected archive substitution")
            if r["geo"]:
                archive[name] = dict(r, scope=r.get("metric", series + " diagnostic"))
    seismic = unique(load("seismic"), "case", 3)
    for name, r in archive.items():
        if not r["geo"]:
            key = name[:-5].replace("rs2_", "RS2-")
            a = seismic.pop(key)
            for model in ("xslope", "rs2"):
                add(
                    model.upper() + " seismic",
                    key,
                    a["kc"],
                    a[model],
                    "kc",
                    "Critical horizontal coefficient",
                )
            continue
        group = (
            "Spencer context" if "Spencer" in r["scope"] else "XSLOPE section screens"
        )
        add(
            group,
            r["case"],
            r["geo"],
            r.get("reference") or r["saved"],
            scope=name + ", " + r["scope"],
            lower=r.get("lower", ""),
            upper=r.get("upper", ""),
        )
    if seismic:
        raise ValueError("Missing seismic archives")
    return data


def report(folder=ROOT):
    rows = comparisons(folder)
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for series in dict.fromkeys(r["series"] for r in rows):
        subset = [r for r in rows if r["series"] == series]
        err = [abs(r["difference_pct"]) for r in subset]
        print(
            series,
            sum(x <= 5 for x in err),
            len(err),
            f"mean {statistics.mean(err):.3f} median {statistics.median(err):.3f} max {max(err):.3f}",
        )


if __name__ == "__main__":
    report()
