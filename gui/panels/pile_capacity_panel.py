"""Single-pile axial resistance with shared borings, measured layers or full models."""

import json
from pathlib import Path
from typing import ClassVar

from gui.hover_help import action_button, column_help, describe, input_cell
from gui.panels.boring_panel import BoringPanel
from gui.plots import draw_pile_capacity
from gui.qt import QtWidgets
from gui.widgets import Field
from pile_capacity import PileGeotechnicalCapacity


class PileCapacityPanel(BoringPanel):
    title = "Pile Geotechnical Capacity"
    columns: ClassVar[list[tuple[str, str]]] = [
        ("thickness", "Thickness ft"),
        ("kind", "Soil"),
        ("gamma", "Bulk pcf"),
        ("gamma_sat", "Sat. pcf"),
        ("phi", "φ °"),
        ("c", "Su or c psf"),
        ("loss", "Loss 0–1"),
        ("Nq", "Nq"),
        ("n60", "N60"),
        ("phi_tip", "Toe φ °"),
        ("alpha", "α"),
        ("beta", "β"),
        ("Nc", "Nc"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.results.setMaximumHeight(250)
        if not hasattr(self, "pages"):
            self.findChild(QtWidgets.QSplitter).setSizes([400, 650])
        self.measured = []
        for key in ("source", "water", "shape", "stage", "method"):
            self.form.on_choice_changed(key, self._refresh)
        self._refresh()

    def extra_left_widgets(self):
        self.boring_box = super().extra_left_widgets()[0]
        self.layers_button = action_button("Enter measured layers…")
        self.layers_button.clicked.connect(self._edit_layers)
        self.model_box = QtWidgets.QGroupBox("Full model in ft, psf, pcf and lb")
        layout = QtWidgets.QVBoxLayout(self.model_box)
        load = action_button("Open pile model or example…")
        load.clicked.connect(self._open)
        self.model = QtWidgets.QPlainTextEdit()
        describe(self.model, "Paste a complete JSON model with pile properties, soil layers and optional load transfer data.")
        self.model.setPlaceholderText(
            "Open or paste a JSON model. Includes all inputs, soil layers and optional load transfer."
        )
        self.model.setMaximumHeight(235)
        layout.addWidget(load)
        layout.addWidget(self.model)
        return [self.boring_box, self.layers_button, self.model_box]

    def _open(self):
        folder = Path(__file__).resolve().parents[2] / "examples" / "piles"
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select pile model", str(folder), "Models (*.json)"
        )
        if name:
            try:
                self.model.setPlainText(Path(name).read_text(encoding="utf-8"))
            except (OSError, UnicodeError) as exc:
                self.results.setPlainText(str(exc))

    def _edit_layers(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Measured layers from grade downward")
        dlg.resize(930, 420)
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.addWidget(
            QtWidgets.QLabel(
                "Choose sand, clay (Su), mixed (adhesion and friction) or effective (β, Nc and Nq). Use a full model for rock."
            )
        )
        table = QtWidgets.QTableWidget(0, len(self.columns))
        table.setHorizontalHeaderLabels([title for _, title in self.columns])
        table.setToolTip("Enter soil properties one layer at a time, starting at ground level.")
        column_help(table, [
            "Vertical extent of the layer before the next soil begins.",
            "Choose the strength model for this layer.",
            "Bulk soil weight per unit volume above water.",
            "Total soil weight per unit volume when saturated.",
            "Internal friction angle of this layer.",
            "Undrained shear strength or cohesion for the selected soil model.",
            "Fraction of resistance lost during driving, from zero to one.",
            "Bearing factor multiplying effective stress at the toe.",
            "SPT count corrected to 60% hammer energy.",
            "Friction angle used for toe resistance.",
            "Adhesion factor applied to undrained shear strength.",
            "Shaft resistance divided by effective vertical stress.",
            "Bearing factor multiplying cohesive strength at the toe.",
        ])
        layout.addWidget(table)

        def add(data=None):
            row = table.rowCount()
            table.insertRow(row)
            for i, (key, _) in enumerate(self.columns):
                if key == "kind":
                    choices = QtWidgets.QComboBox()
                    choices.addItems(["sand", "clay", "mixed", "effective"])
                    describe(choices, table.horizontalHeaderItem(i).toolTip())
                    choices.setCurrentText((data or {}).get(key, "sand"))
                    table.setCellWidget(row, i, choices)
                else:
                    table.setItem(
                        row, i, input_cell(table, i, str((data or {}).get(key, "")))
                    )

        for data in self.measured or [{}]:
            add(data)
        bar = QtWidgets.QHBoxLayout()
        layout.addLayout(bar)
        for label, action in [
            ("Add layer", lambda: add()),
            ("Remove selected", lambda: table.removeRow(table.currentRow())),
            ("Cancel", dlg.reject),
            ("Use layers", dlg.accept),
        ]:
            btn = action_button(label)
            btn.clicked.connect(action)
            bar.addWidget(btn)
        while dlg.exec():
            layers = []
            try:
                for row in range(table.rowCount()):
                    data = {"kind": table.cellWidget(row, 1).currentText()}
                    for col, (key, _) in enumerate(self.columns):
                        if key != "kind" and table.item(row, col).text().strip():
                            data[key] = float(table.item(row, col).text())
                    if (
                        "thickness" not in data
                        or "gamma" not in data
                        or (data["kind"] in ("sand", "mixed") and "phi" not in data)
                    ):
                        raise ValueError(
                            "Enter thickness and bulk weight for each layer and φ for frictional soils."
                        )
                    layers.append(data)
                self.measured = layers
                self.layers_button.setText(f"Edit measured layers ({len(layers)})…")
                return
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "Check layer inputs", str(exc))

    def _refresh(self):
        v = self.form.values()
        mode = v["source"]
        self.boring_box.setVisible(mode == "spt")
        self.layers_button.setVisible(mode == "layers")
        self.model_box.setVisible(mode == "model")
        visible = {
            "count_basis": mode == "spt",
            "gwt_depth": v["water"] == "depth",
            "wall": v["shape"] in ("closed_pipe", "open_pipe"),
            "plug": v["shape"] == "open_pipe",
            "flange": v["shape"] == "h",
            "area": v["shape"] == "h",
            "adhesion": v["method"] == "nordlund",
            "ks_ratio": v["method"] == "ks_delta",
            "K": v["method"] == "classic",
            "delta_ratio": v["method"] in ("classic", "ks_delta"),
            "pile_type": v["method"] == "classic",
            "loss": mode == "spt" and v["stage"] == "driving",
        }
        for key in ("long_scour", "local_scour", "soft_depth", "drag_depth"):
            visible[key] = v["stage"] == "ultimate"
        for key in v:
            self.form.set_row_visible(
                key, key == "source" or (mode != "model" and visible.get(key, True))
            )
        self.results.clear()

    def fields(self):
        def choice(k, label, options):
            return Field(k, label, kind="choice", choices=options)

        return [
            choice(
                "source",
                "Inputs",
                [
                    ("SPT boring", "spt"),
                    ("Measured layers", "layers"),
                    ("Full model / examples", "model"),
                ],
            ),
            choice(
                "method",
                "Method",
                [
                    ("Classic α / K", "classic"),
                    ("Driven • Nordlund", "nordlund"),
                    ("Bored • Ks / δ", "ks_delta"),
                    ("Bored • AASHTO SPT", "aashto"),
                ],
            ),
            choice("pile_type", "Installation", [("Driven", "driven"), ("Bored", "drilled")]),
            choice(
                "count_basis",
                "Counts",
                [("Corrected N60", "n60"), ("Treat supplied N as N60", "supplied")],
            ),
            choice(
                "stage",
                "Stage",
                [("Ultimate", "ultimate"), ("Restrike", "restrike"), ("Driving", "driving")],
            ),
            choice(
                "shape",
                "Section",
                [
                    ("Solid circular", "circular"),
                    ("Solid square", "square"),
                    ("Open pipe", "open_pipe"),
                    ("Closed pipe", "closed_pipe"),
                    ("Steel H", "h"),
                ],
            ),
            Field("pile_diameter", "Width or diameter", 1.5, "ft", minimum=0.01),
            Field("embedded_length", "Toe depth", 40, "ft", minimum=0.01),
            Field("head_depth", "Head depth", 0, "ft"),
            Field("wall", "Pipe thickness", 0.5, "in", decimals=4),
            Field("flange", "Flange width", 12.18, "in"),
            Field("area", "Steel area", 18.5, "in²"),
            choice(
                "plug",
                "Plugging",
                [("Stage and soil", "auto"), ("Plugged", "plugged"), ("Unplugged", "unplugged")],
            ),
            Field("pile_gamma", "Material γ (0 = auto)", 0, "pcf"),
            choice("water", "Groundwater", [("Dry", "dry"), ("At depth • 0 = surface", "depth")]),
            Field("gwt_depth", "Depth to water", 0, "ft"),
            Field("long_scour", "Long-term scour", 0, "ft"),
            Field("local_scour", "Local scour", 0, "ft"),
            Field("soft_depth", "Soft zone bottom", 0, "ft"),
            Field("drag_depth", "Drag zone bottom", 0, "ft"),
            Field("loss", "Driving loss", 0, "%", maximum=100),
            choice(
                "adhesion",
                "Tomlinson",
                [
                    ("General", "general"),
                    ("Sand over clay", "sand_over_clay"),
                    ("Soft over stiff clay", "soft_over_clay"),
                    ("Clay", "clay"),
                ],
            ),
            Field("delta_ratio", "Interface δ/φ", 0.8, maximum=1.4, step=0.05),
            Field("K", "K (0 = automatic)", 0, maximum=5),
            Field("ks_ratio", "Ks/K0", 1, step=0.05),
            Field("toe_limit", "Toe limit (0 = auto)", 0, "psf"),
            Field("shaft_limit", "Shaft limit (0 = auto)", 0, "psf"),
            Field("uplift_ratio", "Uplift shaft fraction", 1, maximum=1, step=0.05),
            choice(
                "tip_side",
                "At interface",
                [("Use lower layer", "below"), ("Use upper layer", "above")],
            ),
            Field("fs", "Safety factor", 3, minimum=1, maximum=10, step=0.5),
        ]

    def compute(self, v):
        mode = v.get("source", "spt")
        if mode == "model":
            r = PileGeotechnicalCapacity.analyze_model(json.loads(self.model.toPlainText()))
        else:
            args = {
                k: v[k]
                for k in (
                    "pile_diameter",
                    "embedded_length",
                    "shape",
                    "fs",
                    "stage",
                    "method",
                    "head_depth",
                    "uplift_ratio",
                    "tip_side",
                )
                if k in v
            }
            method = v.get("method", "classic")
            args["pile_type"] = (
                v["pile_type"]
                if method == "classic"
                else ("driven" if method == "nordlund" else "drilled")
            )
            args["gwt_depth"] = None if v.get("water") == "dry" else v["gwt_depth"]
            args["pile_gamma"] = v.get("pile_gamma") or None
            for key in ("shaft_limit", "toe_limit"):
                args[key] = v.get(key) or None
            if v.get("stage", "ultimate") == "ultimate":
                for key in ("long_scour", "local_scour", "soft_depth", "drag_depth"):
                    args[key] = v.get(key, 0)
            if method == "nordlund":
                args["adhesion"] = v["adhesion"]
            elif method != "aashto":
                args["delta_ratio"] = v["delta_ratio"]
                if method == "classic":
                    args["K"] = v["K"] or None
                else:
                    args["ks_ratio"] = v["ks_ratio"]
            if v["shape"] == "h":
                args.update(flange_width=v["flange"] / 12, steel_area=v["area"] / 144)
            if v["shape"].endswith("pipe"):
                args["wall_thickness"] = v["wall"] / 12
            if v["shape"] == "open_pipe":
                args["plug"] = v["plug"]
            if mode == "layers":
                if not self.measured:
                    raise ValueError("Enter measured layers first.")
                pile = PileGeotechnicalCapacity(layers=self.measured, **args)
            else:
                bid = self.current_boring()
                if bid is None:
                    raise ValueError("Select a boring or use measured layers.")
                pile = PileGeotechnicalCapacity.from_borings_data(
                    self.window_ref.borings_data,
                    bid,
                    count_basis=v.get("count_basis", "auto"),
                    **args,
                )
                if v.get("stage") == "driving":
                    for layer in pile.layers:
                        layer["loss"] = v["loss"] / 100
            r = pile.calculate_capacity()
        lines = [
            f"{'Helical' if 'plates' in r else r['method']} • {r['stage']} • forces in kip",
            f"Shaft {r['Q_s'] / 1000:,.2f}   Bearing and cylinders {r['Q_p'] / 1000:,.2f}",
            f"Gross {r['Q_gross'] / 1000:,.2f}   Effective weight {r['W'] / 1000:,.2f}   Net {r['Q_ult_comp'] / 1000:,.2f}",
            f"Allowable at FS {r['fs']:g}   Compression {r['Q_allow_comp'] / 1000:,.2f}   Uplift {r['Q_allow_tension'] / 1000:,.2f}",
        ]
        if r["skin_friction"]["drag"]:
            lines.append(f"Negative friction deducted {r['skin_friction']['drag'] / 1000:,.2f} kip")
        if "gross_uplift" in r:
            lines.append(f"Gross uplift {r['gross_uplift'] / 1000:,.2f} kip")
        if "transfer" in r:
            t = r["transfer"]
            lines.append(
                f"Peak axial force {t['peak_force'] / 1000:,.2f} kip   Head settlement {12 * t['head_displacement']:.4f} in"
            )
        lines.extend("Check • " + msg for msg in r["warnings"])
        return r, lines

    def draw(self, ax, v, ctx):
        draw_pile_capacity(ax, ctx)
