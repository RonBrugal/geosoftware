"""Subsurface (SPT) data-entry panel.

Stores sample overrides and independent unit-weight layers per boring.
Automatically computes N60, N160, and drained modulus E with the same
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
        # Keep unfinished edits separate from valid, published profiles.
        self._raw = {"B-1": [list(r) for r in _SEED_ROWS]}
        # Suppress auto-rebuild while the table is being populated programmatically.
        self._loading = False
        self._layers = {"B-1": []}

        # ----- left: boring management + correction params + build -----
        self.site = None
        self.on_profiles_changed = None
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
            Field("CR", "Default rod CR", 1.0, "", minimum=0.5, maximum=1.5,
                  decimals=2, step=0.05),
            Field("gwt_depth", "GWT depth", 2.0, "ft", minimum=0.0,
                  maximum=500.0, decimals=6, step=1.0),
            Field("unit_weight", "Uniform weight γ", 120.0, "pcf", minimum=1.0,
                  maximum=200.0, decimals=5, step=5.0),
            Field("atm_pressure", "Atmospheric Pa", 2116.0, "psf",
                  minimum=1.0, maximum=5000.0, step=100.0),
        ])

        # N60/N160/E recompute automatically on any edit; this button is just a
        # manual refresh.
        self.params.connect_changed(self._auto_build)
        build = QtWidgets.QPushButton("Rebuild now")
        build.clicked.connect(self._build)
        auto_hint = QtWidgets.QLabel(
            "Groundwater and weight settings are shared with Liquefaction. Layer weights replace the uniform weight.")
        auto_hint.setStyleSheet("color: gray; font-size: 11px;")
        auto_hint.setWordWrap(True)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(QtWidgets.QLabel("<b>Subsurface (SPT) Data Entry</b>"))
        lv.addWidget(boring_box)
        lv.addWidget(QtWidgets.QLabel("Correction parameters:"))
        lv.addWidget(self.params)
        self.auto_hint = auto_hint
        lv.addWidget(auto_hint)
        lv.addWidget(build)
        lv.addStretch(1)

        # ----- right: table + row controls + preview -----
        self.tabs = QtWidgets.QTabWidget()
        self.table = self._table_tab(
            "SPT samples", ["Depth (ft)", "N-field", "Soil type", "Fines (%)", "Rod CR"],
            "Blank fines use soil defaults. Blank CR uses the default rod factor.\n" + _SOIL_TYPES)
        self.layer_table = self._table_tab(
            "Unit weights", ["Layer top (ft)", "Bulk weight (pcf)"],
            "Start at 0 ft and increase depth. Use bulk weights, including saturated weights below water. "
            "The last layer continues downward. Leave the table empty for uniform weight.")

        self.preview = QtWidgets.QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setStyleSheet("font-family: monospace;")

        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.addWidget(self.tabs, stretch=2)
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

    def _table_tab(self, title, headers, hint):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        label = QtWidgets.QLabel(hint)
        label.setWordWrap(True)
        layout.addWidget(label)
        table = QtWidgets.QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        table.cellChanged.connect(self._on_cell_changed)
        layout.addWidget(table)
        buttons = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add row")
        add.clicked.connect(lambda: self._insert(table, ("", 10, 1) if table is self.table else
                                                 (0 if not table.rowCount() else "", 120)))
        delete = QtWidgets.QPushButton("Delete selected row")
        delete.clicked.connect(lambda: self._delete_row(table))
        buttons.addWidget(add)
        buttons.addWidget(delete)
        layout.addLayout(buttons)
        self.tabs.addTab(page, title)
        return table

    def _insert(self, table, values):
        prev, self._loading = self._loading, True
        r = table.rowCount()
        table.insertRow(r)
        for c in range(table.columnCount()):
            val = values[c] if c < len(values) else None
            table.setItem(r, c, QtWidgets.QTableWidgetItem("" if val is None else str(val)))
        self._loading = prev
        self._auto_build()

    def _delete_row(self, table):
        r = table.currentRow()
        if r >= 0:
            table.removeRow(r)
            self._build()

    def _load_table(self, bid):
        prev, self._loading = self._loading, True
        for table, source in ((self.table, self._raw), (self.layer_table, self._layers)):
            table.setRowCount(0)
            for row in source.get(bid, []):
                self._insert(table, row)
        self._loading = prev

    def _save_table(self, bid):
        for table, target in ((self.table, self._raw), (self.layer_table, self._layers)):
            target[bid] = [[table.item(r, c).text().strip() for c in range(table.columnCount())]
                           for r in range(table.rowCount())]

    @staticmethod
    def _entry(rows, layers):
        samples = []
        for index, row in enumerate(rows, 1):
            try:
                depth, n, soil = float(row[0]), float(row[1]), int(row[2])
                if soil not in range(1, 7):
                    raise ValueError
                fc, cr = [float(v) if v not in ("", None) else None for v in row[3:5]]
            except ValueError as exc:
                raise ValueError(f"Check SPT row {index}. Use a soil code from 1 to 6.") from exc
            samples.append((depth, n, soil, fc, cr))
        try:
            weights = [(float(z), float(gamma)) for z, gamma in layers]
        except ValueError as exc:
            raise ValueError("Each unit-weight row needs a top depth and weight.") from exc
        fields = ["depths", "n_values", "soil types", "fines_content", "rod_corrections"]
        return dict(zip(fields, map(list, zip(*samples))), unit_weight_layers=weights)

    # ---- boring management ----
    def _on_boring_changed(self, new_bid):
        # Save the table we are leaving, then load the new one.
        if self._prev_bid and self._prev_bid in self._raw:
            self._save_table(self._prev_bid)
        self._load_table(new_bid)
        self._prev_bid = new_bid
        self._show_station()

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
        self._build()

    def _remove_boring(self):
        bid = self.boring_combo.currentText()
        if len(self._raw) <= 1:
            return  # keep at least one boring
        self._raw.pop(bid, None)
        self._layers.pop(bid, None)
        self.window_ref.borings_data.pop(bid, None)
        self.boring_combo.removeItem(self.boring_combo.currentIndex())
        self._build()

    # ---- build the corrected profile into shared borings_data ----
    def _show_station(self):
        if self.site is None:
            return
        bid = self.boring_combo.currentText()
        if bid in self.site["borings"]:
            from gui.site_model import Column
            x = self.site["borings"][bid]
            col = Column(self.site, x)
            self.auto_hint.setText(
                f"Site model · Station {x:g} ft · Water {col.gwt:g} ft deep. "
                "Edit water, soil weights and boring locations in Site model. "
                "Sample codes are field data, independent of drawn materials."
            )

    def link_site(self, site):
        self.site = site
        self.params.set_row_visible("gwt_depth", False)
        self.params.set_row_visible("unit_weight", False)
        self.tabs.setTabVisible(1, False)
        self._build()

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

        if self.site is not None:
            from gui.site_model import Column
            locations = self.site["borings"]
            # New borings start at the footing and can be moved in the editor.
            x = self.site["footing"]["x"] if self.site["enabled"]["footing"] else sum(
                (self.site["x"][0], self.site["x"][-1])
            )/2
            self.site["borings"] = {b: locations.get(b, x) for b in self._raw}
            self._show_station()
        out_lines = []
        for bid, rows in self._raw.items():
            self.window_ref.borings_data.pop(bid, None)
            if not rows:
                continue
            try:
                entry = self._entry(rows, self._layers.get(bid, []))
                if self.site is not None:
                    column = Column(self.site, self.site["borings"][bid])
                    gwt = column.gwt
                    corrections.update(gwt_depth=gwt, unit_weight=column.weights[0][1])
                    entry["unit_weight_layers"] = column.weights
                store_n_values(entry, **corrections)
            except ValueError as exc:
                out_lines.append(f"{bid} unavailable until corrected. {exc}")
                continue
            depths, n_vals, soils = entry["depths"], entry["n_values"], entry["soil types"]
            entry["E"] = [dm.calculate_e_from_formula(st, n60)
                          for st, n60 in zip(soils, entry["n60_values"])]
            self.window_ref.borings_data[bid] = entry

            layers = entry["unit_weight_layers"]
            weight_label = f"{len(layers)} layers" if layers else f"{uw:g} pcf"
            out_lines.append(f"BORING {bid}  |  GWT {gwt:g} ft  |  {weight_label}")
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

        self.preview.setPlainText("\n".join(out_lines))
        if self.on_profiles_changed:
            self.on_profiles_changed()
