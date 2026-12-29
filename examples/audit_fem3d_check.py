"""Build the expanded comparison from raw runs, keeping section and 3D claims distinct."""

from collections import Counter
from pathlib import Path

from examples.audit_fem3d import audit
from examples.compare_fem3d_runs import read, write

ROOT = Path(__file__).parent / "fem3d_check"


def compare(root=ROOT):
    before = root.parent / "fem3d_review"
    audit(root, review=True)
    old = {r["case"]: r["status"] for r in read(before / "coverage.csv")}
    cases = {r["case"]: r for r in read(root / "coverage.csv")}
    if cases.keys() != old.keys():
        raise ValueError("Topic inventory changed")
    rows = read(root / "comparison.csv")
    for key, case in cases.items():
        case["previous"] = old[key]

    def add(key, label, value, ref):
        result = float(value)
        ref = float(ref)
        rows.append(
            {
                "case": key,
                "measurement": label,
                "unit": "FS",
                "geo_freeware": result,
                "reference": ref,
                "difference_pct": 100 * (result - ref) / abs(ref),
                "absolute_error": abs(result - ref),
                "status": cases[key]["status"],
                "scope": cases[key]["scope_or_gap"],
            }
        )

    def topic(code):
        if code.startswith("E"):
            return "RS3 2D-Extruded " + code[1:]
        if code.startswith("3D"):
            return "RS3 3D " + code[2:]
        raise ValueError("Unrecognized profile " + code)

    profiles = {}
    for r in read(root / "profiles.csv"):
        key = topic(r["case"])
        if key not in profiles or r["section_fs"]:
            profiles[key] = r
    if set(profiles) != {k for k, v in old.items() if v == "unrun"}:
        raise ValueError("Missing previously unrun models")
    for key, r in profiles.items():
        if not r["gravity_residual"]:
            continue
        note = f"Approximate figure p. {r['page']}, {r['scope']}. Prismatic gravity only. No original 3D FS."
        cases[key].update(status="diagnostic", scope_or_gap=note)
        if r["section_fs"]:
            add(
                key,
                r["target_type"] + " section sensitivity",
                r["section_fs"],
                r["section_reference"],
            )
    for r in read(root / "relief.csv"):
        key = "RS3 3D " + r["case"]
        note = (
            "Seven published sections with longitudinal resampling and interpolated pressure"
            if r["case"] == "13"
            else "Assumed radial relief from the central section, estimated terrain and lateral constraints"
        )
        cases[key].update(status="diagnostic", scope_or_gap=note)
        add(
            key,
            "T10 catchment, 7 intervals"
            if r["case"] == "13"
            else "T10 radial sensitivity",
            r["fs"],
            r["rs3"],
        )
    latest = {(r["case"], r["order"]): r for r in read(root / "adaptive.csv")}
    for (i, order), r in latest.items():
        key = "RS3 2D-Swept " + i
        add(
            key,
            f"Adaptive T{4 if order == '1' else 10} zero tension, " + r["status"],
            (float(r["lower"]) + float(r["upper"])) / 2,
            {"16": 0.64, "17": 0.56}[i],
        )
    for r in read(root / "strip.csv"):
        if r["approx_RS3_in"]:
            add(
                "RS3 Stress 10",
                f"Bonded strip, {r['pressure_psi']} psi, graph estimate",
                r["movement_in"],
                r["approx_RS3_in"],
            )
            rows[-1]["unit"] = "in"
    for r in rows:
        case = cases[r["case"]]
        r["status"] = case["status"]
        if "section sensitivity" not in r["measurement"]:
            r["scope"] = case["scope_or_gap"]
        r["crosses_unity"] = (
            (float(r["geo_freeware"]) >= 1) != (float(r["reference"]) >= 1)
            if r["unit"] == "FS"
            else ""
        )
    for key, case in cases.items():
        sample = [r for r in rows if r["case"] == key]
        case["measurements"] = len(sample)
        case["max_abs_difference_pct"] = max(
            [
                abs(float(r["difference_pct"]))
                for r in sample
                if r["difference_pct"] != ""
            ],
            default="",
        )
    write(root / "coverage.csv", list(cases.values()))
    write(root / "comparison.csv", rows)
    print(Counter(r["status"] for r in cases.values()))
    archive = read(root / "extra.csv")
    links = {
        url.split("/")[-1]
        for url in (root / "archive_links.txt").read_text().splitlines()
    }
    base = read(root / "xslope_finest.csv")
    if (
        len(base) + len(archive) != len(links)
        or {r["archive"] for r in base + archive} != links
    ):
        raise ValueError("Archive inventory mismatch")
    joints = {r["archive"] for r in read(root / "interfaces.csv")}
    seismic = {
        r["case"].lower().replace("-", "_") + ".xslz"
        for r in read(root / "seismic.csv")
    }
    unresolved = {r["archive"] for r in archive if not r["geo"]}
    if not (joints | seismic) <= unresolved:
        raise ValueError("Check secondary metrics against the FS inventory")
    for r in archive:
        name = r["archive"]
        r["crosses_unity"] = (
            ((float(r["geo"]) >= 1) != (float(r["saved"]) >= 1)) if r["geo"] else ""
        )
        r["other_check"] = (
            "shear limit only (interfaces.csv)"
            if name in joints
            else "critical acceleration only (seismic.csv)"
            if name in seismic
            else ""
        )
    write(root / "archive_screen.csv", archive)
    groups = {
        vendor: [
            r
            for r in rows
            if r["case"].startswith(vendor)
            and r["status"] in ("selected outputs", "reduced")
            and r["difference_pct"] != ""
        ]
        for vendor in ["RS3", "PLAXIS"]
    }
    xs = read(root / "xslope_comparison.csv")
    # Report the two matched-bank runs alongside the uniform remeshing series.
    seams = {}
    for line in (root / "localization.txt").read_text().splitlines():
        if line.startswith("griffiths"):
            key, n, lo, hi, ref, _ = line.split()
            fs = (float(lo) + float(hi)) / 2
            seams[key] = (n, fs, float(ref))
    if len(seams) != 2:
        raise ValueError("Expected two matched weak bands")
    latest_x = []
    for original in xs:
        r = original.copy()
        if r["case"] in seams:
            n, fs, ref = seams[r["case"]]
            r.update(
                geo=fs,
                resolution=f"seam guide, {n} triangles",
                difference_pct=100 * (fs / ref - 1),
                crosses_unity=(fs >= 1) != (ref >= 1),
            )
        latest_x.append(r)
    write(root / "xslope_updated.csv", latest_x)
    groups["SSRM with seam guides"] = [r for r in latest_x if r["series"] == "SSRM"]
    for series in ["RS2 archive", "SSRM"]:
        groups[series] = [r for r in xs if r["series"] == series]
    groups["Additional XSLOPE diagnostics"] = [r for r in archive if r["geo"]]
    groups["Digitized sections"] = [
        r for r in rows if "section sensitivity" in r["measurement"]
    ]
    for key, group in groups.items():
        errors = [abs(float(r["difference_pct"])) for r in group]
        print(key, sum(d <= 5 for d in errors), len(errors), max(errors, default=None))


if __name__ == "__main__":
    compare()
