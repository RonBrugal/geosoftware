"""Subsurface (SPT) data-entry panel.

Lets the user enter boring logs (depth / field-N / soil-type) in a table, then
'Build profile' computes N60, N160, and drained modulus E with the same
correlations the CLI uses (convert_spt_to_n60 / convert_spt_to_n160 /
DrainedModulus) and writes the result into window.borings_data — the shared
state the settlement and liquefaction panels consume.
"""
from gui.qt import QtWidgets, Qt
from gui.widgets import FormBuilder, Field

from soil_properties import store_n_values, DrainedModulus

# Soil-type codes shown as a hint next to the table.
_SOIL_TYPES = (
    "1 Sand(NC)  2 Sand(sat)  3 Sand(OC)  4 Gravelly sand  "
    "5 Clayey sand  6 Silt"
)

_SEED_ROWS = [  # a usable starting boring
    (5.0, 8, 1),
    (10.0, 12, 1),
    (15.0, 18, 1),
    (20.0, 25, 4),
    (25.0, 30, 4),
]


class SPTPanel(QtWidgets.QWidget):
    title = "Subsurface (SPT) Data Entry"

    def __init__(self, window=None, parent=None):
        super().__init__(parent)
        self.window_ref = window
        # Raw per-boring rows: {boring_id: [[depth, N, soil_type], ...]}
        self._raw = {"B-1": [list(r) for r in _SEED_ROWS]}
        # Suppress auto-rebuild while the table is being populated programmatically.
        self._loading = False

        # ----- left: boring management + correction params + build -----
        self.boring_combo = QtWidgets.QComboBox()
        self.boring_combo.addItems(list(self._raw.keys()))
        self.boring_combo.currentTextChanged.connect(self._on_boring_changed)

        add_boring = QtWidgets.QPushButton("Add boring")
        add_boring.clicked.connect(self._add_boring)
        del_boring = QtWidgets.QPushButton("Remove boring")
        del_boring.clicked.connect(self._remove_boring)

        boring_box = QtWidgets.QGroupBox("Boring")
        bb = QtWidgets.QVBoxLayout(boring_box)
        bb.addWidget(self.boring_combo)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(add_boring)
        row.addWidget(del_boring)
        bb.addLayout(row)

        self.params = FormBuilder([
            Field("hammer_eff", "Hammer efficiency", 0.80, "",
                  minimum=0.1, maximum=1.0, decimals=2, step=0.05),
            Field("CB", "Borehole corr. CB", 1.0, "", minimum=0.5, maximum=1.5,
                  decimals=2, step=0.05),
            Field("CS", "Sampler corr. CS", 1.0, "", minimum=0.5, maximum=1.5,
                  decimals=2, step=0.05),
            Field("CR", "Rod corr. CR", 1.0, "", minimum=0.5, maximum=1.5,
                  decimals=2, step=0.05),
            Field("gwt_depth", "GWT depth", 2.0, "ft", minimum=0.0,
                  maximum=500.0, step=1.0),
            Field("unit_weight", "Unit weight γ", 120.0, "pcf", minimum=1.0,
                  maximum=200.0, step=5.0),
            Field("atm_pressure", "Atmospheric Pa", 2116.0, "psf",
                  minimum=1.0, maximum=5000.0, step=100.0),
        ])

        # N60/N160/E recompute automatically on any edit; this button is just a
        # manual refresh.
        self.params.connect_changed(self._auto_build)
        build = QtWidgets.QPushButton("Rebuild now")
        build.clicked.connect(self._build)
        auto_hint = QtWidgets.QLabel(
            "N60 / N160 / E are calculated and stored automatically as you edit.")
        auto_hint.setStyleSheet("color: gray; font-size: 11px;")
        auto_hint.setWordWrap(True)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(QtWidgets.QLabel("<b>Subsurface (SPT) Data Entry</b>"))
        lv.addWidget(boring_box)
        lv.addWidget(QtWidgets.QLabel("Correction parameters:"))
        lv.addWidget(self.params)
        lv.addWidget(auto_hint)
        lv.addWidget(build)
        lv.addStretch(1)

        # ----- right: table + row controls + preview -----
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Depth (ft)", "N-field", "Soil type"])
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.cellChanged.connect(self._on_cell_changed)

        add_row = QtWidgets.QPushButton("Add row")
        add_row.clicked.connect(lambda: self._add_row())
        del_row = QtWidgets.QPushButton("Delete selected row")
        del_row.clicked.connect(self._delete_row)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(add_row)
        row2.addWidget(del_row)

        self.preview = QtWidgets.QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setStyleSheet("font-family: monospace;")

        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.addWidget(self.table, stretch=1)
        rv.addLayout(row2)
        rv.addWidget(QtWidgets.QLabel(f"Soil types:  {_SOIL_TYPES}"))
        rv.addWidget(QtWidgets.QLabel("Computed profile:"))
        rv.addWidget(self.preview, stretch=1)

        splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 880])

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter)

        self._load_table("B-1")
        self._build()  # auto-store the seed boring so analyses work immediately

    # ---- auto-rebuild ----
    def _on_cell_changed(self, *args):
        if not self._loading:
            self._build()

    def _auto_build(self, *args):
        if not self._loading:
            self._build()

    # ---- table <-> raw sync ----
    def _add_row(self, depth=0.0, n=10, soil=1):
        # Guard the multi-cell write so it triggers a single rebuild, not three.
        prev, self._loading = self._loading, True
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, val in enumerate((depth, n, soil)):
            self.table.setItem(r, c, QtWidgets.QTableWidgetItem(str(val)))
        self._loading = prev
        if not self._loading:
            self._build()

    def _delete_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self._build()

    def _load_table(self, bid):
        prev, self._loading = self._loading, True
        self.table.setRowCount(0)
        for depth, n, soil in self._raw.get(bid, []):
            self._add_row(depth, n, soil)
        self._loading = prev

    def _save_table(self, bid):
        rows = []
        for r in range(self.table.rowCount()):
            try:
                depth = float(self.table.item(r, 0).text())
                n = float(self.table.item(r, 1).text())
                soil = int(float(self.table.item(r, 2).text()))
            except (AttributeError, ValueError):
                continue  # skip incomplete/invalid rows
            rows.append([depth, n, soil])
        self._raw[bid] = rows

    # ---- boring management ----
    def _on_boring_changed(self, new_bid):
        # Save the table we are leaving, then load the new one.
        if self._prev_bid and self._prev_bid in self._raw:
            self._save_table(self._prev_bid)
        self._load_table(new_bid)
        self._prev_bid = new_bid

    _prev_bid = "B-1"

    def _add_boring(self):
        i = len(self._raw) + 1
        bid = f"B-{i}"
        while bid in self._raw:
            i += 1
            bid = f"B-{i}"
        self._save_table(self.boring_combo.currentText())
        self._raw[bid] = []
        self.boring_combo.addItem(bid)
        self.boring_combo.setCurrentText(bid)

    def _remove_boring(self):
        bid = self.boring_combo.currentText()
        if len(self._raw) <= 1:
            return  # keep at least one boring
        self._raw.pop(bid, None)
        self.window_ref.borings_data.pop(bid, None)
        self.boring_combo.removeItem(self.boring_combo.currentIndex())

    # ---- build the corrected profile into shared borings_data ----
    def _build(self):
        self._save_table(self.boring_combo.currentText())
        p = self.params.values()
        gwt = p["gwt_depth"]
        uw = p["unit_weight"]
        atm = p["atm_pressure"]
        dm = DrainedModulus()

        corrections = dict(
            hammer_efficiency=p["hammer_eff"], borehole_diameter=p["CB"],
            sampler_correction=p["CS"], rod_length_correction=p["CR"],
            gwt_depth=gwt, unit_weight=uw, atmospheric_pressure=atm,
        )

        out_lines = []
        for bid, rows in self._raw.items():
            if not rows:
                continue
            depths = [r[0] for r in rows]
            n_vals = [r[1] for r in rows]
            soils = [r[2] for r in rows]

            entry = {"depths": depths, "n_values": n_vals, "soil types": soils}
            # N60/N160 via the shared soil_properties helper (single source of
            # truth for the corrections); E from N60 per soil type.
            store_n_values(entry, **corrections)
            entry["E"] = [dm.calculate_e_from_formula(st, n60)
                          for st, n60 in zip(soils, entry["n60_values"])]
            self.window_ref.borings_data[bid] = entry

            out_lines.append(f"BORING {bid}")
            out_lines.append(f"{'Depth':>7} {'N':>5} {'Type':>5} "
                             f"{'N60':>7} {'N160':>7} {'E(ksf)':>8}")
            for d, n, st, n60, n160, E in zip(depths, n_vals, soils,
                                              entry["n60_values"],
                                              entry["n160_values"], entry["E"]):
                e_str = f"{E:8.1f}" if E is not None else f"{'N/A':>8}"
                out_lines.append(f"{d:7.1f} {n:5.0f} {st:5} {n60:7.2f} "
                                 f"{n160:7.2f} {e_str}")
            out_lines.append("")

        if not out_lines:
            out_lines = ["No valid rows to build. Enter depth / N / soil type."]
        out_lines.append("Profiles stored. Open Settlement or Liquefaction "
                         "to analyze.")
        self.preview.setPlainText("\n".join(out_lines))
