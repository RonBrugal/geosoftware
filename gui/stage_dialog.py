"""Sequence setup, comparison and result review for the graphical editor."""

from copy import deepcopy

from gui import cad, result_store, stages
from gui.qt import Qt, QtCore, Signal
from gui.qt import QtWidgets as W
from gui.site_editor import button, caption, row

FLOWS = [
    ("Water line", "line"),
    ("Steady Darcy", "darcy"),
    ("Steady Richards", "steady"),
    ("Transient Richards", "transient"),
]


class Calculation(QtCore.QThread):
    progress = Signal(int)

    def __init__(self, site, only_flow):
        super().__init__()
        self.site = site
        self.only_flow = only_flow
        self.error = None
        self.records = None

    def run(self):
        def check(i):
            if self.isInterruptionRequested():
                raise InterruptedError("Run cancelled.")
            self.progress.emit(i)

        try:
            self.records = stages.run(self.site, self.only_flow, check)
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
        box.setRange(1, 100)
    else:
        box.setDecimals(5)
        box.setRange(0.00001, 1e6)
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
        layout.addLayout(row(self.title, None, caption("RUN THROUGH"), self.stop))
        self.rows = []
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
            ],
            n,
        )
        self.grid.horizontalHeader().setSectionResizeMode(
            W.QHeaderView.ResizeMode.Interactive
        )
        for j, width in enumerate([180, 170, 89, 58, 80, 145, 100, 123]):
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
                    [("Elastic", False), ("Drucker–Prager", True)], a["plastic"]
                ),
                "interaction": combo(
                    [("Bonded", True), ("Off", False)], a["interaction"]
                ),
                "coupled": combo([("Biot", True), ("Drained", False)], a["coupled"]),
            }
            self.rows.append(settings)
            self.grid.setItem(
                i,
                0,
                W.QTableWidgetItem(f"{i + 1:02d}   {ed.site['stages'][i]['name']}"),
            )
            for col, widget in enumerate(settings.values(), 1):
                self.grid.setCellWidget(i, col, widget)
        layout.addWidget(self.grid, 2)
        hint = W.QLabel(
            "Plane strain  ·  ft, days, psf. Use Draw for flow boundaries, Soils for conductivity and retention, Objects for member stiffness. Gravity initializes the first stage. Loads ramp over equal steps."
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
            ],
            n,
        )
        self.compare.setMinimumHeight(108)
        self.compare.currentCellChanged.connect(self.review)
        layout.addWidget(self.compare, 2)
        self.text = W.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setStyleSheet("font-family:monospace;font-size:12px;padding:6px")
        layout.addWidget(self.text, 2)
        self.field = W.QComboBox()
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

    def pending(self):
        self.title.setText("Construction sequence   ·   Unapplied edits")
        self.show_btn.setEnabled(False)
        self.modified = True

    def apply(self):
        s = deepcopy(self.ed.site)
        for stage, widgets in zip(stages.sections(s), self.rows):
            for k, w in widgets.items():
                stage["analysis"][k] = (
                    w.currentData() if isinstance(w, W.QComboBox) else w.value()
                )
        self.ed.commit(s)
        self.modified = False
        self.title.setText("Construction sequence")
        self.refresh(self.stop.currentData())

    def calculate(self, only_flow):
        self.apply()
        end = self.stop.currentData()
        if cad.stage_index(self.ed.site) != end:
            self.ed.change_stage(end)
        worker = Calculation(deepcopy(self.ed.site), only_flow)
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
        self.ed.publish_sequence(worker.records, only_flow)
        self.refresh(end)
        key = "hydraulic.head" if only_flow else "analysis.settlement"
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
            r = record or entry.get("hydraulic") or entry.get("quick")
            if r:
                h = r["fields"]["head"]
                values[4] = f"{min(h):.2f} – {max(h):.2f}"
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
