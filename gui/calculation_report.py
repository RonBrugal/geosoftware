"""Engineering review of one frozen, signature-synchronized project snapshot."""

from datetime import datetime

import numpy as np

from gui import cad, result_store, stages
from gui.qt import QtGui as G
from gui.report_layout import INK, LEFT, WIDTH, Book
from gui.report_schema import DEFAULTS, IDENTITY, SECTIONS, TASKS, plot_image
from gui.section_canvas import SectionCanvas
from gui.site_model import OBJECTS, SOIL

LAW = {value: name for name, value in cad.LAWS} | {"mixed": "By material"}


def num(x):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "Yes" if x else "No"
    if isinstance(x, (int, float, np.number)):
        return f"{x:.6g}"
    return str(x)


def section_image(s, overlay=None):
    # Use an independent fitted canvas so pan, selection and handles never print.
    canvas = SectionCanvas(s)
    canvas.active = -1
    canvas.result = overlay
    canvas.resize(940, 425)
    image = G.QImage(1880, 850, G.QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(2)
    canvas.render(image)
    image.setDevicePixelRatio(1)
    return image


def pairs(book, entries):
    entries = [(k, num(v)) for k, v in entries]
    if len(entries) % 2:
        entries.append(("", ""))
    book.table(
        ["Parameter", "Value", "Parameter", "Value"],
        [(*entries[i], *entries[i + 1]) for i in range(0, len(entries), 2)],
        [0.29, 0.21, 0.29, 0.21],
    )


def summary(entry):
    for k, title in TASKS.items():
        if k not in entry:
            continue
        r = entry[k]
        fields = r["fields"]
        if "ssr" in r:
            t = r["ssr"]
            result = (
                "FS unresolved" if t["factor"] is None else "FS " + num(t["factor"])
            )
            result += f"   /   bracket {num(t['lower'])} to {num(t['upper'])}"
        elif "settlement" in fields:
            result = "Maximum settlement " + num(max(fields["settlement"])) + " in"
        else:
            result = f"Head {num(min(fields['head']))} to {num(max(fields['head']))} ft"
        yield k, title, result
    for key, panel in entry["panels"].items():
        yield key, panel["title"], panel["overlay"]["label"]


def cover(b, project, selected, sections, options):
    site = project["site"]
    details = project.get("report", {})
    b.page("Calculation review", "Project record")
    b.rect(LEFT, b.y, WIDTH, 117, INK)
    b.text(LEFT + 24, b.y + 49, site["name"], 32, "white", True, limit=WIDTH - 48)
    b.text(
        LEFT + 24,
        b.y + 89,
        f"{len(selected)} of {len(sections)} construction stages    /    ft, pcf, psf unless specified",
        20,
        "#a8e9dc",
    )
    b.y += 146
    pairs(
        b,
        [(label, details.get(k, "—")) for k, label in IDENTITY.items() if k != "notes"],
    )
    if details.get("notes"):
        b.sub("Scope and design assumptions")
        b.paragraph(details["notes"])
    b.image(
        section_image(sections[selected[0]]),
        "Section   /   " + site["stages"][selected[0]]["name"],
    )
    b.paragraph(
        "Read each result with its stated loads, geometry and solver warnings. "
        "Verify equilibrium, mesh or search sensitivity and project acceptance criteria independently."
    )
    b.paragraph(
        "Included in print   /   "
        + "  ·  ".join(label for k, label in SECTIONS.items() if k in options)
        if options
        else "Summary only. Detailed sections omitted."
    )


def register(b, project, selected, references):
    b.page("Results at a glance", "Review index")
    b.paragraph(
        "These are the last stored results for the matching model and upstream stages. "
        "This report runs no new calculations. Manual or unlinked work is outside this archive. "
        "An absent result gives no information about safety."
    )
    rows, alerts = [], []
    for i in selected:
        stage = project["site"]["stages"][i]["name"]
        entry = project["results"][i]
        values = list(summary(entry))
        if (i, "model") in references or not values:
            values.insert(
                0,
                (
                    "model",
                    "Model inputs" if values else "Model only",
                    f"Stage basis {entry['basis'][:12]}"
                    if values
                    else "No stored results for this stage.",
                ),
            )
        for key, title, value in values:
            rows.append(
                [f"{i + 1:02d}  {stage}", title, value, references.get((i, key), "—")]
            )
        for k in TASKS:
            if k in entry:
                r = entry[k]
                if "ssr" in r and r["ssr"]["factor"] is None:
                    alerts.append(
                        [
                            i + 1,
                            TASKS[k],
                            "Unresolved reduction bracket. No FS established.",
                        ]
                    )
                for w in r["warnings"]:
                    alerts.append([i + 1, TASKS[k], w])
    b.table(
        ["Stage", "Calculation", "Reported quantity", "Page"],
        rows,
        [0.21, 0.29, 0.41, 0.09],
    )
    if alerts:
        b.sub("Archived FEM warnings")
        b.table(["Stage", "Analysis", "Warning"], alerts, [0.10, 0.29, 0.61])
    b.sub("Interpretation")
    b.paragraph(
        "FS denotes factor of safety. A value above unity alone does not establish compliance. "
        "Strength reduction and limit equilibrium can identify different failure mechanisms. "
        "Use 3D slope results for exploratory screening and independently verify the critical surface."
    )
    b.paragraph(
        "Detailed panel output contains method-specific warnings, local input changes and exclusions. "
        "Staged 2D analysis follows construction history. Swept 3D and independent checks can use a "
        "single stage and a subset of its loads or objects."
    )


def geometry(b, s, on_cover):
    if not on_cover:
        b.image(section_image(s), "Shared section   /   station and elevation in ft")
    b.sub("Surface and groundwater elevations")
    b.table(
        ["Station (ft)", "Ground (ft)", "Water line (ft)"],
        [[num(x) for x in row] for row in zip(s["x"], s["ground"], s["water"])],
    )
    for start in range(0, len(s["layers"]), 5):
        group = s["layers"][start : start + 5]
        b.sub("Layer base elevations   /   ft")
        b.table(
            ["Station"] + [v["name"] for v in group],
            [
                [num(x), *(num(v["bottom"][i]) for v in group)]
                for i, x in enumerate(s["x"])
            ],
        )
    if s["regions"]:
        b.sub("Material polygons")
        b.table(
            ["Region", "Material", "Vertices  (station, elevation) ft"],
            [
                [i, cad.palette(s)[r["material"]]["name"], coords(r["points"])]
                for i, r in enumerate(s["regions"], 1)
            ],
            [0.12, 0.25, 0.63],
        )
    b.sub("Active objects and loads")
    rows = []
    for key, enabled in s["enabled"].items():
        if enabled:
            values = [
                f"{label} = {num(s[key][k])}" for k, label, *_ in OBJECTS[cad.kind(key)]
            ]
            rows.append([cad.title(key), "    /    ".join(values)])
    if rows:
        b.table(["Object", "Model inputs"], rows, [0.18, 0.82])
    else:
        b.paragraph("No enabled structural objects or strips.")
    if s["conditions"]:
        rows = []
        for c in s["conditions"]:
            name, a, d = cad.CONDITIONS[c["kind"]]
            value = f"{a} = {num(c['value'])}" + (
                f"   /   {d} = {num(c['end'])}" if d else ""
            )
            rows.append([name, num(c["left"]), num(c["right"]), value])
        b.table(
            ["Boundary", "From (ft)", "To (ft)", "Specified value"],
            rows,
            [0.20, 0.14, 0.14, 0.52],
        )
    a = s["analysis"]
    if a["drains"]:
        b.sub("Internal drains   /   ft")
        b.table(["Station", "Lower level", "Upper level", "Head"], a["drains"])
    for bar in a["reinforcement"]:
        b.sub("Reinforcement   /   " + bar["name"])
        b.paragraph(
            f"Units lb/ft   /   EA {num(bar['EA'])}   /   capacity {num(bar['capacity'])}   /   "
            f"prestress {num(bar['prestress'])}   /   path (ft) {coords(bar['points'])}"
        )


def coords(points):
    return "  ".join(f"({num(x)}, {num(y)})" for x, y in points)


def materials(b, s, project, options):
    palette = cad.palette(s)
    if "soil" in options:
        b.sub("Strength, weight and stiffness")
        b.table(
            [
                "Material",
                "Type",
                "Bulk pcf",
                "Sat. pcf",
                "c′ psf",
                "φ′ °",
                "Su psf",
                "E ksf",
            ],
            [
                [
                    m["name"],
                    m["kind"],
                    *(num(m[k]) for k in ("gamma", "sat", "c", "phi", "su", "E")),
                ]
                for m in palette
            ],
            [0.22, 0.12, 0.11, 0.11, 0.11, 0.10, 0.12, 0.11],
        )
        b.table(
            ["Material", "Assigned law", "Poisson ν", "k (ft/day)", "ky / kx"],
            [
                [
                    m["name"],
                    LAW[m["law"]],
                    num(m["nu"]),
                    num(m["k"]),
                    num(m["ky_ratio"]),
                ]
                for m in palette
            ],
            [0.24, 0.32, 0.15, 0.15, 0.14],
        )
        b.paragraph(
            "The assigned law applies in the by-material setting. A stage-wide law can override it. "
            "Parameters include defaults that may be inactive for the chosen method."
        )
        if project["samples"]:
            b.sub("Standard penetration tests   /   raw field data")
            pairs(b, project["corrections"].items())
            for key, rows in project["samples"].items():
                b.sub(f"{key}   /   Station {num(s['borings'][key])} ft")
                if rows:
                    b.table(
                        ["Depth (ft)", "N field", "Soil", "Fines (%)", "Rod CR"], rows
                    )
                else:
                    b.paragraph("No samples entered.")
    if "all_soil" in options:
        for i in range(0, len(palette), 4):
            group = palette[i : i + 4]
            b.sub(
                "Material library   /   stored parameters, including inactive defaults"
            )
            b.table(
                ["Property", *[m["name"] for m in group]],
                [[label, *(num(m[key]) for m in group)] for key, label, *_ in SOIL],
                [0.40] + [0.60 / len(group)] * len(group),
            )


def inputs(b, a):
    b.sub("2D phase settings")
    b.paragraph(
        "Initial stress applies to the first stage. Boundary letters indicate restrained displacement "
        "components. Values reflect configured settings, including options inactive for some tasks."
    )
    fields = [
        ("Geometry", "Axisymmetric" if a["radial"] else "Plane strain"),
        ("Material model", LAW[a["plastic"]]),
        ("Initial state", a["initial"]),
        ("K₀", a["k0"]),
        ("Self-weight", a["weight"]),
        (
            "Interaction",
            {True: "Bonded", False: "Off", "contact": "Contact"}[a["interaction"]],
        ),
        ("Days", a["days"]),
        ("Steps", a["steps"]),
        ("Ramp fraction", a["ramp"]),
        ("Displacement element", {1: "3-node", 2: "6-node", 4: "15-node"}[a["order"]]),
        ("Mesh divisions", a["mesh"]),
        ("Refinements", a["adapt"]),
        ("Step halvings", a["retries"]),
        ("Finite strain", a["finite"]),
        ("Flow", a["flow"]),
        ("Drainage", a["drain"]),
        ("Biot coupling", a["coupled"]),
        ("Suction", a["suction"]),
        ("Vary conductivity", a["change_k"]),
        ("Top movement (in)", a["top_shift"]),
        *((k.title() + " restraint", a[k]) for k in ("left", "right", "top", "base")),
        ("SSR half-width", a["tolerance"]),
        ("SSR iterations", a["iterations"]),
        ("Confirm flow to ceiling", a.get("confirm_flow", False)),
        ("Thermal model", a["thermal"]),
        ("Dynamic loading", a["dynamic"]),
    ]
    if a["dynamic"]:
        fields.extend(
            [
                ("Duration (s)", a["seconds"]),
                ("Axis", a["axis"]),
                ("Frequency (Hz)", a["frequency"]),
                ("Acceleration (g)", a["accel"]),
                ("Viscous boundary", a["viscous"]),
                ("Mass damping", a["alpha_mass"]),
                ("Stiffness damping", a["beta_stiff"]),
                ("Sample counts", f"{len(a['motion'])} / {len(a['motion_secondary'])}"),
            ]
        )
    if a["thermal"] != "off":
        fields.extend(
            [
                ("Initial °C", a["temp"]),
                ("Top °C", a["temp_top"]),
                ("Base °C", a["temp_base"]),
                ("Water expansion", a["water_expansion"]),
            ]
        )
    pairs(b, fields)


def fem(b, s, kind, r, options, label):
    b.page(TASKS[kind], label)
    unit = "ft³/day/rad" if r.get("radial") else "ft²/day"
    pairs(
        b,
        [
            ("Display nodes", len(r["nodes"])),
            ("Display triangles", len(r["cells"])),
            (
                "Equilibrium residual",
                num(r["residual"]) if kind in ("analysis", "safety") else "—",
            ),
            ("Flow imbalance", num(r["balance"]) + " " + unit),
        ],
    )
    if "ssr" in r:
        t = r["ssr"]
        b.sub("Mohr–Coulomb strength reduction")
        b.paragraph(
            "Trial strength uses c′ / F and tan φ′ / F. Review both endpoints and any uncertain trials."
        )
        b.table(
            ["FS", "Equilibrium bound", "Flow bound"],
            [
                [
                    num(t["factor"]) if t["factor"] is not None else "Unresolved",
                    num(t["lower"]),
                    num(t["upper"]),
                ]
            ],
        )
    for warning in r["warnings"]:
        b.paragraph(warning, alert=True)
    if "plots" in options or "all_maps" in options:
        keys = (
            r["fields"]
            if "all_maps" in options
            else (
                "settlement",
                "mechanism",
                "head" if kind in ("hydraulic", "quick") else "excess",
                "pga",
            )
        )
        for key in keys:
            if key in r["fields"]:
                overlay = result_store.display(r, key)
                b.image(section_image(s, overlay), overlay["label"], max_height=400)
    if "fields" in options:
        b.sub("Field extrema   /   zero-based node or cell indices")
        rows = []
        for key, field in r["fields"].items():
            name, unit = result_store.FIELDS[key]
            rows.append(
                [
                    name,
                    unit or "—",
                    "Cell" if key in result_store.ELEMENT else "Node",
                    num(min(field)),
                    int(np.argmin(field)),
                    num(max(field)),
                    int(np.argmax(field)),
                ]
            )
        b.table(
            ["Quantity", "Unit", "Basis", "Minimum", "Index", "Maximum", "Index"],
            rows,
            [0.30, 0.10, 0.10, 0.15, 0.10, 0.15, 0.10],
        )
        if r["actions"]:
            b.sub("Member response   /   peak magnitudes")
            for name, a in r["actions"].items():
                values = [
                    (
                        "Peak nodal force (lb/ft)",
                        np.linalg.norm(a["forces"], axis=1).max(),
                    )
                ]
                for key, text in [
                    ("moments", "Moment (lb ft/ft)"),
                    ("tension", "Tension (lb/ft)"),
                ]:
                    if a.get(key):
                        values.append((text, max(map(abs, a[key]))))
                for key, text in [
                    ("toe_lb", "Toe force (lb/pile)"),
                    ("pullout_in", "Pullout (in)"),
                ]:
                    if key in a:
                        values.append((text, a[key]))
                if "contact" in a:
                    c = a["contact"]
                    values.extend(
                        [
                            ("Opening (in)", max(c["gap_in"])),
                            ("Slip (in)", max(map(abs, c["slip_in"]))),
                        ]
                    )
                b.sub(cad.title(name))
                pairs(b, values)
    if "history" not in options:
        return
    if "ssr" in r:
        b.sub("Strength-reduction trials")
        keys = ("factor", "status", "iterations", "residual", "movement", "rate_ratio")
        b.table(
            [
                "Factor",
                "State",
                "Iterations",
                "Residual",
                "Peak u/H",
                "Late rate ratio",
            ],
            [[num(t[k]) for k in keys] for t in r["ssr"]["trials"]],
        )
        trials = r["ssr"]["trials"]
        if trials and all("yield_error" in t for t in trials):
            keys = (
                "factor",
                "yield_error",
                "acceleration",
                "plastic_area",
                "active_area",
                "newton_steps",
                "extensions",
            )
            b.sub("Strength-reduction evidence")
            b.table(
                [
                    "Factor",
                    "Yield error",
                    "Rate change",
                    "Plastic fraction",
                    "Active fraction",
                    "Newton steps",
                    "Extensions",
                ],
                [[num(t[k]) for k in keys] for t in trials],
            )
        if r["ssr"].get("mesh_history"):
            b.sub("Safety factor by mesh")
            b.table(
                ["Elements", "Lower", "Upper", "Factor", "Relative change", "Stable"],
                [
                    [
                        num(t[k])
                        for k in (
                            "elements",
                            "lower",
                            "upper",
                            "factor",
                            "relative_change",
                            "stable",
                        )
                    ]
                    for t in r["ssr"]["mesh_history"]
                ],
            )
    elif kind != "quick":
        b.sub("Calculation history")
        flow = kind == "hydraulic"
        header = ["Day", "Min head (ft)", "Max head (ft)"]
        if not flow:
            header += ["Max settlement (in)", "Max excess (psf)"]
        b.table(header, ([num(v) for v in row[: len(header)]] for row in r["history"]))
    if "motion" in r:
        t = r["motion"]
        b.sub(f"Motion at node {t['probe']}   /   {t['axis']} axis")
        b.table(
            [
                "Seconds",
                "Incident (g)" if t.get("incident") else "Base (g)",
                "Absolute (g)",
                "Absolute (in)" if t.get("incident") else "Relative (in)",
            ],
            ([num(v) for v in row] for row in t["trace"]),
        )


def panel_report(b, s, key, panel, options, label):
    b.page(panel["title"], label)
    capture = panel.get("review", {})
    b.paragraph(panel["overlay"]["label"])
    if capture:
        b.paragraph(
            "Recorded "
            + capture["time"].replace("T", " ")
            + "   /   "
            + capture["note"]
        )
    else:
        b.paragraph(
            "Earlier result. Original panel settings and full plots were not recorded. "
            "Recalculate to capture them.",
            alert=True,
        )
    if "plots" in options:
        if "plot" in capture:
            b.image(plot_image(capture), "Calculation plot", 465)
        if "plot" not in capture or key in ("LEM3DPanel", "SolidPanel"):
            b.image(
                section_image(s, panel["overlay"]),
                "Location on the shared section",
                max_height=420,
            )
    b.sub("Calculation output and limitations")
    b.paragraph(panel["text"], mono=True)
    if "inputs" in options and capture.get("settings"):
        settings = capture["settings"]
        b.sub(
            "Panel inputs at calculation time",
            keep=min(490, 36 * ((len(settings) + 1) // 2 + 1)),
        )
        pairs(b, [(name, f"{value} {unit}".strip()) for name, value, unit in settings])
        if "advanced" in capture:
            b.paragraph(
                "The ZIP includes the detailed input record for this calculation."
            )
    if "slices" in options and "slices" in capture.get("tables", {}):
        headings, rows = capture["tables"]["slices"]
        keys = [
            "local_x_ft",
            "local_base_ft",
            "width_ft",
            "angle_deg",
            "weight_lb_ft",
            "u_psf",
            "effective_normal_lb_ft",
        ]
        indices = [headings.index(k) for k in keys]
        b.sub("Critical slices   /   local slope coordinates")
        b.table(
            [
                "X (ft)",
                "Base (ft)",
                "Width (ft)",
                "Angle °",
                "W (lb/ft)",
                "u (psf)",
                "N′ (lb/ft)",
            ],
            ([num(row[i]) for i in indices] for row in rows),
        )


def build_report(project, selected, options=DEFAULTS, paper="Letter"):
    """Render from the same signature-filtered stage records used by the GUI."""
    if not selected:
        raise ValueError("Select at least one stage.")
    site = project["site"]
    sections = stages.sections(site)
    records = result_store.synchronize(project, project["results"])
    project = dict(project, results=records)
    b = Book(
        site["name"],
        project.get("report", {}).get("revision", ""),
        datetime.now().astimezone().strftime("%Y-%m-%d  %H:%M"),
        paper,
    )
    cover(b, project, selected, sections, options)
    index_at = len(b.pages)
    starts = {}
    for i in selected:
        name = site["stages"][i]["name"]
        s, entry = sections[i], records[i]
        label = f"Stage {i + 1:02d}   /   {name}"
        if options & {"geometry", "soil", "all_soil", "inputs"}:
            starts[i, "model"] = len(b.pages) + 1
            b.page(name, f"Stage {i + 1:02d}   /   Model inputs")
            b.paragraph(
                "Stage basis   /   "
                + entry["basis"][:20]
                + (
                    "     ·     See the cross-section on the cover."
                    if i == selected[0]
                    else ""
                )
            )
            if "geometry" in options:
                geometry(b, s, i == selected[0])
            materials(b, s, project, options)
            if "inputs" in options:
                inputs(b, s["analysis"])
        if options & {"fields", "history", "plots", "all_maps"}:
            for kind in TASKS:
                if kind in entry:
                    starts[i, kind] = len(b.pages) + 1
                    fem(b, s, kind, entry[kind], options, label)
        for key, panel in entry["panels"].items():
            if "checks" in options or (key == "SlopePanel" and "slices" in options):
                starts[i, key] = len(b.pages) + 1
                panel_report(b, s, key, panel, options, label)
    # Only the small index needs a second layout pass for its own page offset.
    offset = 0
    while True:
        index = Book(b.title, b.revision, b.date, paper)
        register(
            index,
            project,
            selected,
            {key: page + offset for key, page in starts.items()},
        )
        if offset == len(index.pages):
            break
        offset = len(index.pages)
    b.pages[index_at:index_at] = index.pages
    b.titles[index_at:index_at] = index.titles
    return b
