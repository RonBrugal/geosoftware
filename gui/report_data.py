"""Freeze panel evidence at calculation time and export reviewable project tables."""

import base64
import csv
import io
import json
from datetime import datetime
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from gui import result_store
from gui.report_schema import (
    IDENTITY,
    TABLES,
    TASKS,
    check_identity,
    plot_image,
    validate_capture,
)

__all__ = [
    "IDENTITY",
    "TABLES",
    "TASKS",
    "capture",
    "check_identity",
    "csv_file",
    "field_tables",
    "panel_tables",
    "plot_image",
    "validate_capture",
    "write_package",
]


def panel_tables(key, ctx):
    """Column headings and numeric rows. Keep identifiers local to each mesh."""
    if key == "SlopePanel":
        slices = ctx[1]["critical"]["slices"]
        keys = (
            "x_mid",
            "base_y",
            "width",
            "height",
            "alpha_deg",
            "W",
            "u",
            "c_base",
            "phi_base",
            "N_eff",
            "resisting",
            "driving",
        )
        yield (
            "slices",
            [
                "local_x_ft",
                "local_base_ft",
                "width_ft",
                "height_ft",
                "angle_deg",
                "weight_lb_ft",
                "u_psf",
                "c_psf",
                "phi_deg",
                "effective_normal_lb_ft",
                "resisting",
                "driving",
            ],
            [
                [float(s[k]) if s.get(k) is not None else None for k in keys]
                for s in slices
            ],
        )
    elif key == "LEM3DPanel":
        g, mask = ctx["grid"], ctx["mask"]
        yield (
            "columns",
            ["x_ft", "y_ft", "surface_ft", "slip_ft"],
            np.column_stack([a[mask] for a in (g.x, g.y, g.top, ctx["z"])]).tolist(),
        )
    elif key == "SolidPanel":
        mesh = ctx["mesh"]
        xyz = np.column_stack((mesh.xyz, ctx["disp"] * 12)).tolist()
        p = ctx["pressure"]
        yield (
            "solid_nodes",
            ["node", "x_ft", "y_ft", "z_ft", "ux_in", "uy_in", "uz_in", "pressure_psf"],
            [
                [i, *row, float(p[i]) if p is not None and i < len(p) else None]
                for i, row in enumerate(xyz)
            ],
        )
        yield (
            "tetrahedra",
            [
                "element",
                *[f"node_{i}" for i in range(mesh.cells.shape[1])],
                "vertical_effective_compression_psf",
            ],
            [
                [i, *cell, -float(ctx["stress"][i, 2])]
                for i, cell in enumerate(mesh.cells.tolist())
            ],
        )


def capture(panel, ctx, note):
    """Use actual run settings, never the values displayed after reopening a file."""
    settings = []
    for f, editor in panel.form._editors.values():
        if editor.isHidden():
            continue
        value = editor.currentText() if f.kind == "choice" else str(editor.value())
        settings.append([f.label, value, f.units])
    if hasattr(panel, "current_boring") and panel.current_boring():
        settings.append(["Boring selector", panel.current_boring(), ""])
    item = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": settings,
        "note": note,
        "tables": {},
    }
    key = type(panel).__name__
    try:
        extra = None
        if key == "SlopePanel":
            extra = panel.advanced
        elif key == "PileCapacityPanel":
            source = panel.form.values()["source"]
            if source == "layers":
                extra = panel.measured
            elif source == "model":
                extra = json.loads(panel.model.toPlainText())
        elif key == "LateralPilePanel":
            extra = {
                k: e.text() for k, e in panel.editor.entries.items() if e.text().strip()
            }
            if panel.form.values()["source"] == "manual":
                extra["layers"] = panel.editor.layers()
        if extra:
            item["advanced"] = json.dumps(
                extra, ensure_ascii=False, indent=2, allow_nan=False
            )
        for name, headings, rows in panel_tables(key, ctx):
            if rows:
                item["tables"][name] = [headings, rows]
        # 2D slip geometry is already drawn on the shared section.
        fig = panel.canvas.figure
        if key != "SlopePanel" and fig.axes:
            buf = io.BytesIO()
            fig.savefig(
                buf,
                format="png",
                facecolor="white",
                dpi=min(150, 1600 / max(fig.get_size_inches())),
            )
            item["plot"] = base64.b64encode(buf.getvalue()).decode("ascii")
        validate_capture(item)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RuntimeError,
        OSError,
    ):
        # An optional illustration must never invalidate an engineering calculation.
        item.pop("plot", None)
        item["tables"] = {}
        item["note"] += " Additional plot or numeric table unavailable."
    return item


def csv_file(z, path, header, rows):
    def safe(v):
        if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + v
        return v

    with (
        z.open(path, "w") as stream,
        io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.writer(f)
        writer.writerow([safe(v) for v in header])
        writer.writerows([safe(v) for v in row] for row in rows)


def field_tables(z, folder, record):
    for cells, key, labels in (
        (False, "nodes", ["x_ft", "elevation_ft"]),
        (True, "cells", ["node_0", "node_1", "node_2"]),
    ):
        names = [k for k in record["fields"] if (k in result_store.ELEMENT) == cells]
        cols = [
            k + ("_" + result_store.FIELDS[k][1] if result_store.FIELDS[k][1] else "")
            for k in names
        ]
        csv_file(
            z,
            folder + key + ".csv",
            ["index", *labels, *cols],
            (
                [i, *v, *(record["fields"][k][i] for k in names)]
                for i, v in enumerate(record[key])
            ),
        )
    if "ssr" in record:
        trials = record["ssr"]["trials"]
        keys = ("factor", "status", "iterations", "residual", "movement", "rate_ratio")
        extra = (
            "reason",
            "yield_error",
            "acceleration",
            "plastic_area",
            "active_area",
            "newton_attempts",
            "newton_steps",
            "extensions",
        )
        keys += tuple(k for k in extra if all(k in t for t in trials))
        csv_file(z, folder + "trials.csv", keys, ([t[k] for k in keys] for t in trials))
        meshes = record["ssr"].get("mesh_history")
        if meshes:
            fields = (
                "elements",
                "lower",
                "upper",
                "factor",
                "relative_change",
                "stable",
            )
            csv_file(
                z,
                folder + "mesh_history.csv",
                fields,
                ([m[k] for k in fields] for m in meshes),
            )
        if any(t.get("reinforcement") for t in trials):
            csv_file(
                z,
                folder + "reinforcement_trials.csv",
                ("factor", "bar", "quantity", "index", "value"),
                (
                    [t["factor"], bar, k, i, x]
                    for t in trials
                    for bar, a in t.get("reinforcement", {}).items()
                    for k, values in a.items()
                    for i, x in enumerate(values)
                ),
            )
    else:
        csv_file(
            z,
            folder + "history.csv",
            [
                "day",
                "head_min_ft",
                "head_max_ft",
                "max_settlement_in",
                "max_excess_psf",
            ],
            record["history"],
        )
    if "motion" in record:
        motion = record["motion"]
        csv_file(
            z,
            folder + "motion.csv",
            [
                "seconds",
                "incident_g" if motion.get("incident") else "base_g",
                "absolute_g",
                "absolute_in" if motion.get("incident") else "relative_in",
            ],
            motion["trace"],
        )
    if record["actions"]:
        z.writestr(
            folder + "member-actions.json", json.dumps(record["actions"], indent=2)
        )


def write_package(path, project, selected, pdf):
    """The complete project preserves upstream history, even for a single-stage PDF."""
    project = dict(
        project, results=result_store.synchronize(project, project["results"])
    )
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        z.writestr("Calculation review.pdf", pdf)
        z.writestr(
            "Model.geo.json", json.dumps(project, ensure_ascii=False, allow_nan=False)
        )
        z.writestr(
            "Read me.txt",
            (
                "Open Calculation review.pdf first. Model.geo.json is the complete project snapshot, "
                "including unselected stages, SPT samples and results. Open it in geo freeware.\n"
                "The stage folders contain archived results for the selected stages, including tables "
                "omitted from the print layout. The panel folders follow index.csv.\n"
                "Node and element indices start at zero. 2D axes are station and elevation. "
                "3D axes are station X, transverse Y and elevation Z. Displacements are signed along "
                "the axes. Pore pressure in the solid output follows the selected analysis and may "
                "only be available at corner nodes. Read the solver text for assumptions.\n"
                "2D slices use local slope coordinates. Resisting and driving terms depend on the method. "
                "3D columns list grid points below terrain, not integrated column forces. "
                "Blank entries are unavailable. Input settings and panel plots may be absent in older projects. "
                "Recalculate after input changes and review every warning.\n"
            ),
        )
        index = []
        for i in selected:
            entry = project["results"][i]
            stage = project["site"]["stages"][i]["name"]
            folder = f"stage-{i + 1:02d}/"
            z.writestr(folder + "Results.txt", result_store.report(entry))
            index.append([i + 1, stage, folder, "Stage summary", entry["basis"]])
            for key, label in TASKS.items():
                if key in entry:
                    field_tables(z, folder + key + "/", entry[key])
                    index.append([i + 1, stage, folder + key, label, ""])
            for j, (panel_key, panel) in enumerate(entry["panels"].items(), 1):
                sub = folder + f"panel-{j:02d}/"
                d = panel.get("review", {})
                index.append([i + 1, stage, sub, panel["title"], d.get("time", "")])
                z.writestr(sub + "Results.txt", panel["text"])
                if "settings" in d:
                    csv_file(
                        z,
                        sub + "Inputs.csv",
                        ["Input", "Value", "Units"],
                        d["settings"],
                    )
                if "advanced" in d:
                    z.writestr(sub + "Detailed inputs.json", d["advanced"])
                if "plot" in d:
                    z.writestr(sub + "Plot.png", base64.b64decode(d["plot"]))
                overlay = panel["overlay"]
                for label, columns in {
                    "slip": ["station_ft", "slip_elevation_ft"],
                    "samples": ["depth_ft", "FS"],
                    "profile": [
                        "depth_ft",
                        "movement_in"
                        if panel_key == "LateralPilePanel"
                        else "pressure_psf",
                    ],
                }.items():
                    if label in overlay:
                        csv_file(z, sub + label + ".csv", columns, overlay[label])
                for key, (header, rows) in d.get("tables", {}).items():
                    csv_file(z, sub + key + ".csv", header, rows)
        csv_file(
            z,
            "index.csv",
            ["Stage", "Name", "Folder", "Result", "Stage basis or run time"],
            index,
        )
