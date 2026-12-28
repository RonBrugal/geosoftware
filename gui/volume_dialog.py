"""Independent volume editor with stage-by-stage inspection."""

import json
from pathlib import Path

import numpy as np

from fem3d_project import BLOCKS, LOADS, OPTIONS, STAGES, example, prepare, run
from gui.plot_canvas import PlotCanvas
from gui.qt import QtWidgets as W


class VolumeDialog(W.QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.setWindowTitle("Geo Freeware  •  3D blocks and construction stages")
        self.resize(1200, 740)
        self.panel = panel
        self.tables = {}
        outer = W.QVBoxLayout(self)
        bar = W.QHBoxLayout()
        outer.addLayout(bar)

        def button(layout, label, tip, callback):
            b = W.QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(callback)
            layout.addWidget(b)
            b.setAutoDefault(False)

        button(bar, "Open…", "Open an independent 3D JSON model.", self.open_model)
        button(
            bar,
            "Save as…",
            "Save the editable volumes, mesh settings, stages and loads.",
            self.save_model,
        )
        self.size_box = W.QDoubleSpinBox()
        self.size_box.setRange(0.01, 100000)
        self.size_box.setSuffix(" ft")
        self.size_box.setToolTip(
            "Maximum cell spacing before splitting each box into tetrahedra."
        )
        bar.addWidget(W.QLabel("Mesh size"))
        bar.addWidget(self.size_box)
        self.checks = {}
        for key, label, tip in [
            (
                "refine",
                "Refine near loads",
                "Halve cell spacing in intervals adjoining load boundaries.",
            ),
            ("order", "Quadratic", "Use 10-node instead of 4-node tetrahedra."),
            (
                "plastic",
                "Mohr–Coulomb",
                "Use each block’s friction and cohesion with zero dilation. Uncheck for elasticity.",
            ),
        ]:
            w = W.QCheckBox(label)
            w.setToolTip(tip)
            bar.addWidget(w)
            self.checks[key] = w
            w.toggled.connect(self.invalidate)
        self.size_box.valueChanged.connect(self.invalidate)
        bar.addStretch()
        button(
            bar,
            "Preview",
            "Build the mesh and display the active blocks.",
            self.preview,
        )
        button(
            bar,
            "Run stages",
            "Solve all stages in order with stress and displacement carried forward.",
            self.solve,
        )
        body = W.QSplitter()
        outer.addWidget(body, 1)
        tabs = W.QTabWidget()
        body.addWidget(tabs)
        for key, fields, hint in [
            (
                "blocks",
                BLOCKS,
                "Enter non-overlapping rectangular solids in feet. Adjacent blocks share faces. Names must be unique.",
            ),
            (
                "stages",
                STAGES,
                "List all active blocks by name, separated by commas. Omit a block to excavate. Use weight factor 1 for gravity and a water elevation below the base for dry conditions.",
            ),
            (
                "loads",
                LOADS,
                "Specify absolute downward pressure on an exposed horizontal surface in each named stage. Repeat sustained loads in later stages.",
            ),
            (
                "bars",
                OPTIONS["bars"],
                "Enter bonded axial members for each stage. Endpoints use physical coordinates in feet. Bars reference original lengths. Repeat retained bars.",
            ),
            (
                "restraints",
                OPTIONS["restraints"],
                "Add supports on a coordinate plane. For example X, 10, YZ fixes Y and Z movement at X = 10 ft.",
            ),
            (
                "flow",
                OPTIONS["flow"],
                "Optional saturated left and right total heads in feet. Zero days gives steady flow. Positive days use stage steps and transfer final pressures to mechanics. Requires all cells active.",
            ),
            (
                "terrain",
                OPTIONS["terrain"],
                "Optional ground survey in feet. Include all four corners. Layer boundaries follow the surface proportionally. Pressure patches must stay horizontal.",
            ),
        ]:
            page = W.QWidget()
            layout = W.QVBoxLayout(page)
            label = W.QLabel(hint)
            label.setWordWrap(True)
            layout.addWidget(label)
            table = W.QTableWidget(0, len(fields))
            table.setHorizontalHeaderLabels(fields)
            table.setToolTip(hint)
            table.itemChanged.connect(self.invalidate)
            table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
            self.tables[key] = table
            layout.addWidget(table)
            row = W.QHBoxLayout()
            layout.addLayout(row)
            for name, op in [
                ("Add", "add"),
                ("Duplicate", "copy"),
                ("Remove", "remove"),
                ("↑", "up"),
                ("↓", "down"),
            ]:
                button(
                    row,
                    name,
                    op.title() + " a row in " + key,
                    lambda _, t=table, k=op: self.change(t, k),
                )
            tabs.addTab(page, key.title())
        right = W.QWidget()
        view = W.QVBoxLayout(right)
        controls = W.QHBoxLayout()
        view.addLayout(controls)
        self.stage = W.QComboBox()
        self.stage.setToolTip(
            "Inspect the mesh or saved result for a construction phase."
        )
        self.component = W.QComboBox()
        self.component.addItems(
            [
                "Blocks",
                "Total settlement",
                "Stage settlement",
                "Effective vertical compression",
                "Pore pressure",
            ]
        )
        self.component.setToolTip(
            "Stage settlement is measured from the preceding converged stage."
        )
        for w in [self.stage, self.component]:
            controls.addWidget(w)
            w.currentIndexChanged.connect(self.show_stage)
        self.canvas = PlotCanvas()
        view.addWidget(self.canvas)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        view.addWidget(self.status)
        body.addWidget(right)
        body.setSizes([540, 660])
        self.fill(getattr(panel, "volume_data", example()))
        self.preview()

    def invalidate(self, *_):
        if not hasattr(self, "status"):
            return
        self.prepared = None
        self.states = []
        self.stage.clear()
        self.canvas.figure.clear()
        self.canvas.refresh()
        self.status.setText("Edited model • preview or run to refresh.")

    def change(self, t, op):
        i = t.currentRow()
        if op == "add":
            t.insertRow(t.rowCount())
            t.setCurrentCell(t.rowCount() - 1, 0)
        elif i < 0:
            return
        elif op == "remove":
            t.removeRow(i)
        elif op == "copy":
            t.insertRow(i + 1)
            for j in range(t.columnCount()):
                if t.item(i, j):
                    t.setItem(i + 1, j, t.item(i, j).clone())
        else:
            k = i + (1 if op == "down" else -1)
            if not 0 <= k < t.rowCount():
                return
            for j in range(t.columnCount()):
                a, b = t.takeItem(i, j), t.takeItem(k, j)
                if a:
                    t.setItem(k, j, a)
                if b:
                    t.setItem(i, j, b)
            t.setCurrentCell(k, 0)
        self.invalidate()

    def fill(self, data):
        for key, t in self.tables.items():
            t.blockSignals(True)
            t.setRowCount(len(data.get(key, [])))
            for i, row in enumerate(data.get(key, [])):
                for j, x in enumerate(row):
                    item = W.QTableWidgetItem(str(x))
                    item.setToolTip(
                        t.horizontalHeaderItem(j).text() + " • " + t.toolTip()
                    )
                    t.setItem(i, j, item)
            t.resizeColumnsToContents()
            t.blockSignals(False)
        self.size_box.setValue(float(data["size"]))
        for key, w in self.checks.items():
            w.setChecked(data[key] == 2 if key == "order" else bool(data[key]))
        self.invalidate()

    def data(self):
        data = {
            k: [
                [
                    t.item(i, j).text().strip() if t.item(i, j) else ""
                    for j in range(t.columnCount())
                ]
                for i in range(t.rowCount())
            ]
            for k, t in self.tables.items()
        }
        data.update({k: w.isChecked() for k, w in self.checks.items()})
        data.update(size=self.size_box.value(), order=1 + int(data["order"]))
        return data

    def done(self, result):
        self.panel.volume_data = self.data()
        super().done(result)

    def open_model(self):
        path, _ = W.QFileDialog.getOpenFileName(
            self, "Open volume", "", "JSON (*.json)"
        )
        if path:
            try:
                data = json.loads(Path(path).read_text())
                prepare(data)
                self.fill(data)
                self.preview()
            except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as exc:
                self.status.setText(str(exc))

    def save_model(self):
        path, _ = W.QFileDialog.getSaveFileName(
            self, "Save volume", "", "JSON (*.json)"
        )
        if path:
            try:
                Path(path).write_text(json.dumps(self.data(), indent=2))
            except OSError as exc:
                self.status.setText(str(exc))

    def preview(self):
        self.invalidate()
        try:
            self.prepared = prepare(self.data())
        except (ValueError, ArithmeticError, TypeError) as exc:
            self.status.setText(str(exc))
            return
        self.stage.addItems([p["name"] for p in self.prepared[-1]])
        self.show_stage()

    def solve(self):
        self.preview()
        if self.prepared is None:
            return
        try:
            self.states = list(run(self.prepared))
            self.component.setCurrentIndex(2)
            self.stage.setCurrentIndex(len(self.states) - 1)
            self.show_stage()
        except (ValueError, ArithmeticError) as exc:
            self.status.setText(str(exc))

    def show_stage(self, *_):
        i = self.stage.currentIndex()
        if i < 0 or self.prepared is None:
            return
        from matplotlib import colormaps, colors
        from matplotlib.cm import ScalarMappable
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        solid, _, tags, phases = self.prepared
        p = phases[i]
        m = solid.mesh
        faces, owners = m.skin(p["active"])
        ids = m.face_nodes(faces)
        field = self.component.currentIndex() if self.states else 0
        values = tags[owners]
        label = "Block number"
        detail = f"{p['active'].sum():,} active tetrahedra"
        if self.states:
            r = self.states[i]
            origin = self.states[i - 1].displacement if i else np.zeros_like(m.xyz)
            delta = -12 * (r.displacement - origin)[:, 2]
            detail += f"   •   Peak downward increment {max(0, delta[ids].max()):.5g} in   •   Vertical reaction {r.reaction[:, 2].sum() / 1000:.5g} kip   •   Residual {r.residual:.2g}"
            if field in (1, 2):
                values = (-12 * r.displacement[:, 2] if field == 1 else delta)[
                    ids
                ].mean(1)
                label = "Downward (in)"
            elif field == 3:
                values = -r.effective[:, 2].reshape(solid.n, solid.q).mean(1)[owners]
                label = "Effective (psf)"
            elif field == 4:
                values = p["pressure"][faces].mean(1)
                label = "Water (psf)"
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111, projection="3d")
        if field:
            norm = colors.Normalize(values.min(), values.max())
            cmap = colormaps["viridis"]
            fig.colorbar(
                ScalarMappable(norm, cmap), ax=ax, shrink=0.6, pad=0.14, label=label
            )
        else:
            from matplotlib.patches import Patch

            cmap = colormaps["tab10"]
            norm = colors.NoNorm()
            ax.legend(
                handles=[
                    Patch(
                        color=cmap(int(k)),
                        label=self.tables["blocks"].item(int(k), 0).text(),
                    )
                    for k in np.unique(tags[p["active"]])
                ],
                loc="upper left",
            )
        ax.add_collection3d(
            Poly3DCollection(
                m.vertices[faces],
                facecolors=cmap(norm(values)),
                edgecolors="#15243255",
                linewidths=0.3,
            )
        )
        for a, b, _ea in p["bars"]:
            ax.plot(*m.xyz[[a, b]].T, color="crimson", lw=3)
        for row in self.data()["loads"]:
            if row[0] == p["name"]:
                a, b, c, d, z, q = map(float, row[1:])
                ax.plot([a, b, b, a, a], [c, c, d, d, c], [z] * 5, color="orange", lw=3)
                ax.text((a + b) / 2, (c + d) / 2, z, f"{q:g} psf")
        ax.auto_scale_xyz(*m.vertices.T)
        ax.set_box_aspect(np.ptp(m.vertices, axis=0))
        ax.set(xlabel="X (ft)", ylabel="Y (ft)", zlabel="Z (ft)", title=p["name"])
        self.status.setText(detail)
        self.canvas.refresh()
