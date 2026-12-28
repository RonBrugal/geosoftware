"""Consolidate the checked-in runs. Keep diagnostic comparisons separate."""

from collections import Counter, defaultdict
from pathlib import Path

from examples.compare_fem3d_runs import read, write

root = Path(__file__).parent / "fem3d_audit"


def audit(root=root, *, review=False):
    from tempfile import TemporaryDirectory

    from examples.compare_fem3d_runs import combine

    with TemporaryDirectory() as d:
        combine(root / "baseline.csv", root / "extended.csv", Path(d))
        base = read(Path(d) / "FEM3D_COVERAGE.csv")
        rows = read(Path(d) / "FEM3D_COMPARISON.csv")
    extra = dict(
        base[0],
        case="RS3 Consolidation 6",
        title="Elastoplastic strip footing ramp and hold",
        status="additional",
    )
    cases = {x["case"]: x for x in [*base, extra]}
    for x in cases.values():
        x["previous"] = x["status"]
        if x["status"] == "unrun":
            x["scope_or_gap"] = (
                "Missing complete terrain, layer or slip surface coordinates and boundary data"
            )
    cases["RS3 3D 6"]["title"] = "Lofted weak surface with rock base"
    cases["RS3 3D 23"]["title"] = "Qiaotou landslide, dry"

    def mark(case, status, note):
        cases[case].update(status=status, scope_or_gap=note)

    def add(case, name, unit, value, ref):
        x = cases[case]
        rows.append(
            {
                "case": case,
                "measurement": name,
                "unit": unit,
                "geo_freeware": value,
                "reference": ref,
                "difference_pct": 100 * (float(value) - float(ref)) / abs(float(ref)),
                "status": x["status"],
                "scope": x["scope_or_gap"],
            }
        )

    notes = {
        "Stress 6": "Elastic stress intersection only, no residual rock annulus",
        "Stress 7": "Cam Clay normally consolidated strains vs analytical table. OCR 2 and 5 partial",
        "Stress 8": "Analytical uniaxial strength with one plane set",
        "Stress 9": "Strip response only, two drain conditions",
        "Stress 10": "Stopped after 3.125 psi, ill-conditioned tangent",
        "Stress 11": "Hyperbolic first loading vs theory",
        "Stress 12": "Smeared radial reinforcement",
        "Stress 13": "Fixed ground bolt vs Farmer shear decay",
        "Stress 14": "Assumed cable bond stiffness",
        "Joint 4": "Analytical plane failure under confinement",
        "Joint 5": "Residual law recovery only",
        "Joint 6": "Residual law recovery only",
        "Consolidation 3": "Finite strip, reconstructed drain and dimensions",
        "Consolidation 4": "Associated and Tresca capacity proxies",
        "Consolidation 5": "Stopped during rapid ramp after 5 kPa sample",
        "Consolidation 6": "Associated ramps to 5, 10, 15 kPa, no slow nonassociated branch",
    }
    for r in read(root / "core.csv"):
        case = r["case"]
        key = case[4:]
        status = "diagnostic"
        if key in ("Stress 10", "Consolidation 5"):
            status = "incomplete"
        if key in ("Stress 7", "Stress 8", "Stress 11", "Joint 4"):
            status = "selected outputs"
        if key in ("Stress 6", "Stress 13", "Consolidation 4"):
            status = "reduced"
        mark(case, status, notes[key])
        if r["reference"]:
            add(case, r["measurement"], r["unit"], r["geo_freeware"], r["reference"])
    for r in read(root / "foot.csv"):
        if r["divisions"] == "26":
            case = r["case"]
            mark(case, "reduced", "Associated strip or axisymmetric limit analysis")
            add(case, "collapse pressure", "kPa", r["kPa"], r["reference"])
    for r in read(root / "joints.csv"):
        mark(
            "RS3 Joint " + r["case"],
            "diagnostic",
            "Gravity, elastic joint mobilization only. No SRF",
        )
    for r in read(root / "water.csv"):
        case = "RS3 Groundwater " + r["RS3_water"]
        mark(
            case,
            "diagnostic",
            "Reconstructed heads and fluxes, first variant. See water.csv",
        )
        if r["RS3_water"] == "10":
            mark(case, "selected outputs", "Seepage face on corner mesh")
            add(case, "inflow", "m3/s", r["upstream_supply"], 6.0708e-5)
            add(case, "exit elevation", "m", r["exit_z"], 5)
        if r["RS3_water"] in ("12", "13"):
            mark(
                case, "diagnostic", "Full bottom activated. Hydraulic extent unresolved"
            )
    case = "RS3 Groundwater 23"
    mark(
        case,
        "reduced",
        "Ferris head series, assumed English units. See absolute errors",
    )
    for r in read(root / "aquifer.csv"):
        add(
            case,
            f"initial {r['initial_ft']} ft at {r['hours']} h x={r['x_ft']} ft",
            "ft",
            r["head_ft"],
            r["Ferris_ft"],
        )
        rows[-1]["difference_pct"] = ""
    peaks = defaultdict(list)
    for r in read(root / "waves.csv"):
        if r["analytical"]:
            peaks[r["parameter"]].append(r)
        else:
            mark(
                "RS3 Dynamics " + r["case"],
                "diagnostic",
                "Reduced harmonic response, see waves.csv",
            )
    case = "RS3 Dynamics 9"
    mark(case, "reduced", "Radial blast vs Blake solution")
    for radius, series in peaks.items():
        add(
            case,
            "absolute peak at " + radius + " m",
            "m",
            *[
                max(abs(float(s[k])) for s in series)
                for k in ("displacement", "analytical")
            ],
        )
    last = {r["case"]: r for r in read(root / "slopes.csv")}
    bends = {"RS3 2D-Swept " + r["case"]: r for r in read(root / "bends.csv")}
    for case, r in bends.items():
        mark(
            case, "diagnostic", "Reconstructed T4 sweep, normal end rollers, free sides"
        )
        add(
            case,
            "3D FS",
            "FS",
            (float(r["lower"]) + float(r["upper"])) / 2,
            r["reference"],
        )
    for case, r in last.items():
        if case == "RS3 3D 11" or case in bends:
            continue
        mark(case, "section only", r["scope"])
        add(
            case,
            "section FS, shared or simplified geometry",
            "FS",
            (float(r["lower"]) + float(r["upper"])) / 2,
            r["reference"],
        )
    case = "RS3 3D 11"
    mark(case, "diagnostic", "3D cut reconstruction. Quadratic refinement failed")
    for file, name in [("cut", "T4"), ("quadratic", "T10")]:
        r = read(root / (file + ".csv"))[-1]
        add(
            case,
            name + " FS",
            "FS",
            (float(r["lower"]) + float(r["upper"])) / 2,
            r["reference"],
        )
    if review:
        from examples.verify_fem3d_inputs import wedge

        previous = {
            x["case"]: x["status"]
            for x in read(root.parent / "fem3d_audit" / "coverage.csv")
        }
        for x in cases.values():
            x["previous"] = previous[x["case"]]
        mark(
            "RS3 Stress 10",
            "incomplete",
            "Backtracking reached 5 psi then equilibrium failed",
        )
        mark(
            "RS3 3D 11",
            "diagnostic",
            "T4 and T10 end cut, reserve formulation on both quadratic levels",
        )
        for j in (14, 15, 16):
            mark(
                f"RS3 Joint {j}",
                "diagnostic",
                "Frictional contact under gravity, see nonlinear.csv. No global SRF",
            )
        mark(
            "RS3 Joint 13",
            "diagnostic",
            "Elastic gravity only. Nonlinear contact did not converge",
        )
        for r in read(root / "inputs.csv"):
            key = r["case"]
            case = (
                "RS3 2D-Extruded " + key[1:] if key[0] == "E" else "RS3 3D " + key[2:]
            )
            assert previous[case] == "unrun"
            mark(
                case, "unrun", "Constitutive check only. " + cases[case]["scope_or_gap"]
            )
        case = "RS3 2D-Extruded 38"
        mark(case, "diagnostic", "Figure 38 fixed weak plane, Slide3 Bishop only")
        add(case, "Wedge force balance", "FS", wedge(), 0.288)
        mark(
            "RS3 3D 1",
            "diagnostic",
            "Reconstructed valley gravity, assumed zoning, no SRF",
        )
        mark(
            "RS3 3D 32",
            "diagnostic",
            "Quarter sector gravity without pile group, no pile force comparison",
        )
        for file in ("cap", "nocap", "qfull", "terrain", "terrain_q"):
            for name, r in {r["case"]: r for r in read(root / (file + ".csv"))}.items():
                if file.startswith("terrain"):
                    if name == "catchment":
                        case = "RS3 3D 13"
                        mark(
                            case,
                            "diagnostic",
                            "Section loft and interpolated water, coarse spatial resolution",
                        )
                        label = "T4" if file == "terrain" else "T10"
                    else:
                        case = "RS3 2D-Extruded " + name
                        mark(
                            case,
                            "section only",
                            "Digitized section, assumed layer order. Additional elastic extrusion in volumes.csv",
                        )
                        label = "Section"
                else:
                    case = "RS3 2D-Swept " + name
                    mark(
                        case,
                        "diagnostic",
                        "Reconstructed sweep. See mesh and tensile sensitivity in comparison.csv",
                    )
                    label = {
                        "cap": "T4 zero tension",
                        "nocap": "T10 no cutoff, coarse",
                        "qfull": "T10 zero tension",
                    }[file]
                add(
                    case,
                    label + " FS",
                    "FS",
                    0.5 * (float(r["lower"]) + float(r["upper"])),
                    r["reference"],
                )
        for row in rows:
            row["scope"] = cases[row["case"]]["scope_or_gap"]
        best = {}
        for r in read(root / "xslope.csv"):
            key = r["case"]
            if key not in best or int(r["density"]) > int(best[key]["density"]):
                best[key] = r
        write(root / "xslope_finest.csv", list(best.values()))
        combined = []
        for series, data, resolution in (
            ("RS2 archive", best.values(), "density"),
            ("SSRM", read(root / "ssrm.csv"), "level"),
        ):
            finest = {}
            for r in data:
                key = r["case"]
                if key not in finest or int(r[resolution]) > int(
                    finest[key][resolution]
                ):
                    finest[key] = r
            for key, r in sorted(finest.items()):
                combined.append(
                    {
                        "series": series,
                        "case": key,
                        "resolution": resolution + " " + r[resolution],
                        "geo": r["geo"],
                        "xslope": r["xslope"],
                        "difference_pct": r["difference_pct"],
                        "crosses_unity": (float(r["geo"]) >= 1)
                        != (float(r["xslope"]) >= 1),
                        "scope": "plane strain, rigid plate"
                        if key.endswith("_plate")
                        else "plane strain",
                    }
                )
        write(root / "xslope_comparison.csv", combined)
    for x in cases.values():
        rr = [r for r in rows if r["case"] == x["case"]]
        x["measurements"] = len(rr)
        x["max_abs_difference_pct"] = max(
            (abs(float(r["difference_pct"])) for r in rr if r["difference_pct"] != ""),
            default="",
        )
    for r in rows:
        r["absolute_error"] = abs(float(r["geo_freeware"]) - float(r["reference"]))
    write(root / "comparison.csv", rows)
    write(root / "coverage.csv", list(cases.values()))
    for group in (None, "unrun"):
        print(
            group,
            Counter(
                x["status"]
                for x in cases.values()
                if not group or x["previous"] == group
            ),
        )


if __name__ == "__main__":
    import sys

    if "--review" in sys.argv:
        audit(root.parent / "fem3d_review", review=True)
    else:
        audit()
