"""Sequence setup, comparison and result review for the graphical editor."""

from copy import deepcopy

from gui import cad, result_store, stages
from gui.descriptions import STAGE
from gui.hover_help import describe
from gui.qt import Qt, QtCore, Signal
from gui.qt import QtWidgets as W
from gui.site_editor import button, caption, row

FLOWS = [
    ("Water line", "line"),
    ("Steady Darcy", "darcy"),
    ("Steady Richards", "steady"),
    ("Transient Richards", "transient"),
    ("Richards–Biot", "richards_biot"),
]


class Calculation(QtCore.QThread):
    progress = Signal(int)

    def __init__(self, site, only_flow, safety=False):
        super().__init__()
        self.site = site
        self.only_flow = only_flow
        self.safety = safety
        self.error = None
        self.records = None

    def run(self):
        def check(i):
            if self.isInterruptionRequested():
                raise InterruptedError("Run cancelled.")
            self.progress.emit(i)

        try:
            self.records = stages.run(
                self.site, self.only_flow, check, safety=self.safety
            )
        except Exception as e:  # noqa: BLE001 - report worker failures to the dialog
            self.error = str(e)


def combo(items, current):
    box = W.QComboBox()
    for label, value in items:
        box.addItem(label, value)
    box.setCurrentIndex(box.findData(current))
    return box


def spin(value, integer=False):
    box = W.QSpinBox() if integer else W.QDoubleSpinBox()
    if integer:
        box.setRange(1, 20000)
    else:
        box.setDecimals(9)
        box.setRange(1e-9, 1e6)
    box.setValue(value)
    box.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.NoButtons)
    return box


def table(labels, n):
    t = W.QTableWidget(n, len(labels))
    t.setHorizontalHeaderLabels(labels)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(38)
    t.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
    t.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
    t.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
    t.setAlternatingRowColors(True)
    return t


class Advanced(W.QDialog):
    """Edit a single stage without mutating the model until Apply."""

    def __init__(self, parent, a, first):
        super().__init__(parent)
        a = cad.options() | a  # A stage may predate the optional confirmation controls.
        self.setWindowTitle("Finite element settings")
        self.resize(740, 620)
        outer = W.QVBoxLayout(self)
        tabs = W.QTabWidget()
        outer.addWidget(tabs)
        self.controls = {}

        def page(name, description):
            p = W.QWidget()
            layout = W.QFormLayout(p)
            label = W.QLabel(description)
            label.setWordWrap(True)
            layout.addRow(label)
            tabs.setTabToolTip(tabs.addTab(p, name), description.split(". ")[0])
            return layout

        def add(k, name, values=None, low=0, high=1, decimals=4):
            if values:
                w = combo(values, a[k])
            else:
                w = W.QDoubleSpinBox() if decimals else W.QSpinBox()
                if decimals:
                    w.setDecimals(decimals)
                w.setRange(low, high)
                w.setValue(a[k])
                w.setSingleStep(10 ** -min(2, decimals))
            self.controls[k] = w
            form.addRow(name, w)
            describe(w, STAGE[k], form.labelForField(w))

        form = page(
            "Stage",
            "Initial stress applies only to the first stage. K₀ initializes effective stress from overburden before equilibrium. Zero starts stress-free. Turn off self-weight separately for a weightless benchmark.",
        )
        add(
            "initial",
            "Initial stress",
            [("Gravity", "gravity"), ("K₀", "k0"), ("Zero", "zero")],
        )
        add("k0", "Horizontal / vertical K₀", high=5)
        self.controls["initial"].setEnabled(first)
        self.controls["k0"].setEnabled(first)
        add(
            "radial",
            "Geometry",
            [("Plane strain", False), ("Axisymmetric · x = radius", True)],
        )
        add(
            "finite",
            "Kinematics",
            [("Small strain", False), ("Finite strain · dry", True)],
        )
        add("weight", "Soil self-weight", [("On", True), ("Off", False)])
        add("ramp", "Load ramp / stage duration", decimals=5)
        add(
            "order",
            "Displacement element",
            [("3-node linear", 1), ("6-node quadratic", 2), ("15-node quartic", 4)],
        )
        add(
            "adapt", "Adaptive passes", [("Off", 0), ("One pass", 1), ("Two passes", 2)]
        )
        add("retries", "Step halvings on static failure", low=0, high=5, decimals=0)
        form = page(
            "Boundaries",
            "Restraints act on displacement increments in global axes. Shared corners inherit both edges. Drainage sets zero excess pressure independently of the background groundwater model.",
        )
        for k in ("base", "left", "right", "top"):
            add(
                k,
                k.title(),
                [
                    ("Free", "free"),
                    ("Fix horizontal", "x"),
                    ("Fix vertical", "y"),
                    ("Fix both", "xy"),
                ],
            )
        add(
            "drain",
            "Drained edges",
            [
                (v, k)
                for k, v in [
                    ("top", "Top"),
                    ("base", "Base"),
                    ("both", "Top and base"),
                    ("sides", "Sides"),
                    ("all", "All"),
                    ("sealed", "None"),
                ]
            ],
        )
        add("top_shift", "Top movement · in down", low=-1000, high=1000, decimals=6)
        add(
            "suction",
            "Unsaturated effective stress",
            [("Ignore suction", False), ("Bishop χ = effective saturation", True)],
        )
        add(
            "change_k",
            "Richards–Biot permeability",
            [("Fixed skeleton", False), ("Kozeny–Carman", True)],
        )
        form = page(
            "Heat",
            "Temperature in °C. Sides are insulated. Initial temperature applies when heat transport first starts. Advection needs a flow solution. Freezing includes latent heat in saturated cells over −1 to 0 °C. With Richards–Biot, advection and freezing iterate heat, vapour, flow and deformation together. Freezing also reduces permeability and expands pore water.",
        )
        add(
            "thermal",
            "Heat transfer",
            [
                ("Off", "off"),
                ("Steady conduction", "steady"),
                ("Transient conduction", "transient"),
                ("Transient with advection", "advection"),
                ("Transient with freezing", "freezing"),
            ],
        )
        for k, label in [
            ("temp", "Initial"),
            ("temp_top", "Top"),
            ("temp_base", "Base"),
        ]:
            add(k, label + " temperature", low=-273, high=1000)
        add("water_expansion", "Fluid expansion · µ/K", high=10000)
        form = page(
            "Dynamics",
            "Duration in seconds replaces days for dynamic steps. Use base acceleration, or upward incident acceleration for a viscous base. Use at least 20 steps per cycle. Release edges before applying viscous damping. A sampled record in the project overrides the sinusoid.",
        )
        add("dynamic", "Time integration", [("Quasi-static", False), ("Newmark", True)])
        add("seconds", "Dynamic duration · s", low=1e-6, high=1e5, decimals=6)
        add("axis", "Excitation axis", [("Horizontal", "x"), ("Vertical", "y")])
        add("accel", "Sine amplitude · g", low=-100, high=100, decimals=6)
        add("frequency", "Sine frequency · Hz", high=1e5)
        add("alpha_mass", "Rayleigh mass term · 1/s", high=1e5, decimals=7)
        add("beta_stiff", "Rayleigh stiffness term · s", high=1e5, decimals=8)
        add(
            "viscous",
            "Viscous edges",
            [
                ("Off", "none"),
                ("Sides", "sides"),
                ("Base", "base"),
                ("Sides and base", "both"),
                ("Free-field sides", "free_field"),
            ],
        )
        form = page(
            "Strength reduction",
            "Run FEM strength reduction through the selected stage. The final stage uses an elastic predictor with frozen pressure. Select Hoek–Brown or Su for their own reduction. Other selections use Mohr–Coulomb. Unresolved limits give no safety factor. Inspect the shear mechanism and repeat with a finer mesh.",
        )
        add("tolerance", "Target bracket half-width", low=0.002, high=0.1, decimals=3)
        add("iterations", "Trial iteration ceiling", low=20, high=16000, decimals=0)
        add(
            "confirm_flow",
            "Flow confirmation",
            [("Adaptive", False), ("Use full iteration ceiling", True)],
        )
        from gui.stage_ties import TieEditor

        self.ties = TieEditor(a.get("reinforcement", []))
        tabs.setTabToolTip(
            tabs.addTab(self.ties, "Reinforcement"),
            "Embedded tension bars, prestress and bond slip",
        )
        note = W.QLabel(
            "Set dilation and tensile strength under Soils. Under Objects, set contact stiffness, friction, adhesion and anchor pullout capacity. Contact is available for deformation runs. Strength reduction supports bonded frame members and embedded bars with optional slip."
        )
        note.setWordWrap(True)
        outer.addWidget(note)
        outer.addLayout(
            row(
                None, button("Cancel", self.reject), button("Use settings", self.accept)
            )
        )

    def accept(self):
        try:
            self.ties.lines()
        except ValueError as exc:
            W.QMessageBox.warning(self, "Reinforcement", str(exc))
            return
        super().accept()

    def values(self):
        return {"reinforcement": self.ties.lines()} | {
            k: (w.currentData() if isinstance(w, W.QComboBox) else w.value())
            for k, w in self.controls.items()
        }


class StageDialog(W.QDialog):
    def __init__(self, ed):
        super().__init__(ed)
        self.setObjectName("stageDialog")
        self.ed = ed
        self.setWindowTitle("Construction stages   ·   Analysis and results")
        self.resize(1070, 718)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)
        self.title = W.QLabel("Construction sequence")
        self.title.setObjectName("sectionTitle")
        self.index = cad.stage_index(ed.site)
        self.stop = combo(
            [
                (f"{i + 1:02d}   {t['name']}", i)
                for i, t in enumerate(ed.site["stages"])
            ],
            self.index,
        )
        self.stop.setMaximumWidth(270)
        describe(self.stop, "Calculate all stages up to and including this one.")
        layout.addLayout(row(self.title, None, caption("RUN THROUGH"), self.stop))
        self.rows = []
        self.advanced = []
        n = len(ed.site["stages"])
        self.grid = table(
            [
                "Stage",
                "Groundwater",
                "Days",
                "Steps",
                "Mesh",
                "Soil",
                "Members",
                "Excess",
                "Settings",
            ],
            n,
        )
        self.grid.horizontalHeader().setSectionResizeMode(
            W.QHeaderView.ResizeMode.Interactive
        )
        for j, width in enumerate([140, 140, 109, 54, 68, 150, 102, 100, 115]):
            self.grid.setColumnWidth(j, width)
        self.grid.horizontalHeader().setStretchLastSection(True)
        self.grid.setMinimumHeight(145)
        for i, d in enumerate(stages.sections(ed.site)):
            a = d["analysis"]
            settings = {
                "flow": combo(FLOWS, a["flow"]),
                "days": spin(a["days"]),
                "steps": spin(a["steps"], True),
                "mesh": combo([(str(x), x) for x in [16, 30, 60, 120]], a["mesh"]),
                "plastic": combo(
                    cad.LAWS + [("Per material", "mixed")],
                    a["plastic"],
                ),
                "interaction": combo(
                    [("Bonded", True), ("Contact", "contact"), ("Off", False)],
                    a["interaction"],
                ),
                "coupled": combo([("Biot", True), ("Drained", False)], a["coupled"]),
            }
            self.rows.append(settings)
            self.advanced.append(deepcopy(a))
            self.grid.setCellWidget(
                i, 8, button("FEM…", lambda checked=False, i=i: self.options(i))
            )
            self.grid.setItem(
                i,
                0,
                W.QTableWidgetItem(f"{i + 1:02d}   {ed.site['stages'][i]['name']}"),
            )
            for col, (key, widget) in enumerate(settings.items(), 1):
                describe(widget, STAGE[key])
                self.grid.horizontalHeaderItem(col).setToolTip(STAGE[key])
                self.grid.setCellWidget(i, col, widget)
        layout.addWidget(self.grid, 2)
        hint = W.QLabel(
            "FEM  ·  ft, days, psf. Dynamic duration in seconds. Use Draw for flow boundaries, Soils for conductivity and retention, Objects for member stiffness. Open FEM… on each row for initial stress, boundaries, load ramp, element order and refinement."
        )
        hint.setWordWrap(True)
        hint.setObjectName("small")
        layout.addWidget(hint)
        coupled = button("Run deformation + flow", lambda: self.calculate(False))
        coupled.setObjectName("primary")
        layout.addLayout(
            row(
                button("Apply settings", self.apply),
                None,
                button("FEM strength reduction", lambda: self.calculate(False, True)),
                button("Run flow only", lambda: self.calculate(True)),
                coupled,
            )
        )
        layout.addWidget(caption("SAVED RESULTS   /   SELECT A STAGE TO REVIEW"))
        self.compare = table(
            [
                "Construction stage",
                "Max settlement · in",
                "Peak |lateral| · in",
                "Max excess · psf",
                "Yielded cells",
                "Head range · ft",
                "FEM FS",
            ],
            n,
        )
        self.compare.setMinimumHeight(108)
        self.compare.setToolTip(
            "Select a stage to inspect its saved results and available overlays."
        )
        self.compare.currentCellChanged.connect(self.review)
        layout.addWidget(self.compare, 2)
        self.text = W.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setStyleSheet("font-family:monospace;font-size:12px;padding:6px")
        layout.addWidget(self.text, 2)
        self.field = W.QComboBox()
        describe(
            self.field,
            "Choose the calculated field to display on the section for the selected stage.",
        )
        self.field.setMinimumWidth(320)
        self.show_btn = button("View on model", self.view)
        self.show_btn.setObjectName("primary")
        layout.addLayout(
            row(self.field, self.show_btn, None, button("Close", self.reject))
        )
        self.refresh(self.index)
        for widgets in self.rows:
            for w in widgets.values():
                event = (
                    w.currentIndexChanged
                    if isinstance(w, W.QComboBox)
                    else w.valueChanged
                )
                event.connect(self.pending)

    def options(self, i):
        dialog = Advanced(self, self.advanced[i], i == 0)
        if dialog.exec():
            self.advanced[i].update(dialog.values())
            self.pending()

    def pending(self):
        self.title.setText("Construction sequence   ·   Unapplied edits")
        self.show_btn.setEnabled(False)
        self.modified = True

    def apply(self):
        s = deepcopy(self.ed.site)
        for stage, widgets, advanced in zip(
            stages.sections(s), self.rows, self.advanced
        ):
            stage["analysis"].update(advanced)
            for k, w in widgets.items():
                stage["analysis"][k] = (
                    w.currentData() if isinstance(w, W.QComboBox) else w.value()
                )
        self.ed.commit(s)
        if self.ed.site != s:
            return False
        self.modified = False
        self.title.setText("Construction sequence")
        self.refresh(self.stop.currentData())
        return True

    def calculate(self, only_flow, safety=False, *, apply_inputs=True):
        if apply_inputs and not self.apply():
            return
        end = self.stop.currentData()
        if cad.stage_index(self.ed.site) != end:
            self.ed.change_stage(end)
        worker = Calculation(deepcopy(self.ed.site), only_flow, safety)
        wait = W.QProgressDialog("Building section…", "Cancel", 0, end + 1, self)
        wait.setWindowTitle("Stage analysis")
        wait.setWindowModality(Qt.WindowModality.WindowModal)
        wait.setAutoClose(False)
        wait.setMinimumDuration(0)
        wait.setValue(0)

        def update(i):
            wait.setLabelText(
                f"Stage {i + 1} of {end + 1}   ·   {self.ed.site['stages'][i]['name']}"
            )
            wait.setValue(i)

        worker.progress.connect(update)
        worker.finished.connect(wait.accept)
        wait.canceled.connect(worker.requestInterruption)
        worker.start()
        wait.exec()
        cancelled = wait.wasCanceled()
        worker.wait()
        if cancelled or worker.isInterruptionRequested():
            return
        if worker.error is not None:
            W.QMessageBox.warning(self, "Analysis stopped", worker.error)
            return
        self.ed.publish_sequence(worker.records, only_flow, safety)
        self.refresh(end)
        key = (
            "safety.mechanism"
            if safety
            else "hydraulic.head"
            if only_flow
            else "analysis.settlement"
        )
        self.field.setCurrentIndex(self.field.findData(key))

    def refresh(self, i):
        self.compare.blockSignals(True)
        for idx, entry in enumerate(self.ed.archive):
            record = entry.get("analysis")
            values = ["—"] * 5
            if record:
                f = record["fields"]
                values[:4] = [
                    f"{max(0.0, max(f['settlement'])):.4f}",
                    f"{max(map(abs, f['lateral'])):.4f}",
                    f"{max(f['excess']):.3f}",
                    str(sum(v > 1e-10 for v in f["plastic"])),
                ]
            r = (
                record
                or entry.get("safety")
                or entry.get("hydraulic")
                or entry.get("quick")
            )
            if r:
                h = r["fields"]["head"]
                values[4] = f"{min(h):.2f} – {max(h):.2f}"
            fs = entry.get("safety", {}).get("ssr", {}).get("factor")
            values.append(
                f"{fs:.3f}"
                if fs is not None
                else "Unresolved"
                if "safety" in entry
                else "—"
            )
            name = self.ed.site["stages"][idx]["name"]
            for j, text in enumerate([f"{idx + 1:02d}   {name}", *values]):
                self.compare.setItem(idx, j, W.QTableWidgetItem(text))
        self.compare.setCurrentCell(i, 0)
        self.compare.blockSignals(False)
        self.review(i)

    def review(self, i, *args):
        if i < 0:
            return
        entry = self.ed.archive[i]
        self.text.setPlainText(result_store.report(entry))
        self.field.clear()
        for key, prefix in (
            ("safety", "SSR"),
            ("analysis", "FEM"),
            ("hydraulic", "Flow"),
            ("quick", "Darcy"),
        ):
            if key in entry:
                for k, (name, _) in result_store.FIELDS.items():
                    if k in entry[key]["fields"]:
                        self.field.addItem(f"{prefix}   ·   {name}", key + "." + k)
        for key, panel in entry["panels"].items():
            self.field.addItem(panel["title"], key)
        self.show_btn.setEnabled(
            self.field.count() > 0 and not getattr(self, "modified", False)
        )

    def view(self):
        key = self.field.currentData()
        i = self.compare.currentRow()
        if cad.stage_index(self.ed.site) != i:
            self.ed.change_stage(i)
        self.ed.restore_results(key)
        self.accept()
