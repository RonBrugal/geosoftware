"""Section workspace with synchronized graphical and numeric editing."""

from copy import deepcopy

from gui import cad
from gui.descriptions import OBJECT
from gui.descriptions import SOIL as SOIL_HELP
from gui.drafting import Drafting
from gui.hover_help import action_button, column_help, describe, input_cell
from gui.qt import Qt, Signal
from gui.qt import QtGui as G
from gui.qt import QtWidgets as W
from gui.section_canvas import SectionCanvas
from gui.site_model import (
    COLORS,
    OBJECTS,
    POSITION,
    SOIL,
    Column,
    lines,
    split_layer,
    validate,
)


def button(title, callback, tip=""):
    b = action_button(title, tip)
    b.clicked.connect(callback)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def caption(text):
    t = W.QLabel(text)
    t.setObjectName("caption")
    return t


def row(*widgets):
    box = W.QHBoxLayout()
    box.setSpacing(6)
    for widget in widgets:
        if widget is None:
            box.addStretch()
        else:
            box.addWidget(widget)
    return box


class SiteEditor(Drafting, W.QWidget):
    changed = Signal()
    results_changed = Signal()

    def __init__(self, site):
        super().__init__()
        self.site = site
        self.archive = []
        self.undo_stack = []
        self.redo_stack = []
        self.layer = 0
        self.item = "footing"
        self.canvas = c = SectionCanvas(site)
        self.setObjectName("siteEditor")
        outer = W.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)
        self.view = view = W.QFrame()
        view.setObjectName("card")
        v = W.QVBoxLayout(view)
        v.setSpacing(9)
        v.setContentsMargins(14, 14, 14, 10)
        self.title = W.QLabel("Cross-section")
        self.title.setObjectName("sectionTitle")
        self.undo = button("Undo", lambda: self.history(False), "Undo section edit")
        self.redo = button("Redo", lambda: self.history(True), "Redo section edit")
        self.snap = W.QCheckBox("Snap 1 ft")
        describe(self.snap, "Round drawing and dragging coordinates to the nearest foot.")
        self.snap.setChecked(True)
        self.snap.toggled.connect(lambda checked: setattr(c, "snap", checked))
        self.show_objects = W.QCheckBox("Show objects")
        describe(self.show_objects, "Show or hide structures, loads and borings without changing the analysis.")
        self.show_objects.setChecked(True)
        self.show_objects.toggled.connect(self.toggle_objects)
        self.fit_button=button("Fit", c.fit, "Restore full section")
        self.export_button=button("Export…", self.export, "Save the current view as a PNG")
        self.back_button=button("Section",lambda:self.viewport.setCurrentWidget(c),"Return to the editable section in the same stage.")
        self.back_button.hide()
        v.addLayout(
            row(
                self.title,
                None,
                self.undo,
                self.redo,
                self.fit_button,
                self.export_button,
                self.back_button,
            )
        )
        self.build_sequence(v, button, row, caption)
        self.tools = W.QButtonGroup(self)
        tools = []
        for name, mode, tip in [
            ("Edit", "move", "Drag vertices vertically or move objects horizontally"),
            ("+ Station", "insert", "Click inside the section to insert a station"),
            ("Region", "region", "Draw a polygon and click its first vertex to close"),
            ("+ BC", "bc", "Click twice to set the limits of a surface condition"),
            ("Pan", "pan", "Drag to pan. Use the wheel to zoom."),
        ]:
            b = button(name, lambda checked, m=mode: self.tool(m), tip)
            b.setCheckable(True)
            self.tools.addButton(b)
            tools.append(b)
        self.bc_button = tools[3]
        self.move = tools[0]
        self.move.setChecked(True)
        self.drawing_tools=tools+[self.show_objects,self.snap]
        v.addLayout(row(*tools, None, self.show_objects, self.snap))
        from gui.plot_canvas import PlotCanvas
        self.viewport=W.QStackedWidget()
        self.viewport.addWidget(c)
        self.preview=PlotCanvas()
        self.viewport.addWidget(self.preview)
        v.addWidget(self.viewport,1)
        self.coords = W.QLabel("X  —    EL  — ft")
        self.coords.setObjectName("caption")
        self.legend = W.QLabel(
            '<b style="color:#1269BE">– – &nbsp; Water</b> &nbsp;&nbsp; <b style="color:#007D73">● &nbsp; Editing</b>'
        )
        self.water_key = self.legend.text()
        v.addLayout(row(self.legend, None, self.coords))
        self.hint = W.QLabel()
        self.hint.setObjectName("hint")
        self.hint.setWordWrap(True)
        v.addWidget(self.hint)
        self.viewport.currentChanged.connect(self.viewport_changed)
        outer.addWidget(view, 1)
        self.tabs = W.QTabWidget()
        self.tabs.setMinimumWidth(288)
        self.tabs.setMaximumWidth(318)
        outer.addWidget(self.tabs)
        c.edited.connect(self.commit)
        c.picked.connect(self.pick)
        c.objectPicked.connect(self.select_object)
        c.message.connect(self.warn)
        c.cursorAt.connect(self.coords.setText)
        self.make_materials()
        self.make_geometry()
        self.make_objects()
        self.make_draw(button, row, caption)
        self.tabs.setToolTip(
            "Select a drawing, then edit its coordinates or properties."
        )
        c.drafting.connect(self.show_draw)
        self.tabs.currentChanged.connect(self.change_tab)
        self.refresh()

    def viewport_changed(self,index):
        editing=index==0
        for widget in [*self.drawing_tools,self.undo,self.redo,self.fit_button,self.export_button,self.coords,self.legend]:
            widget.setVisible(editing)
        self.back_button.setVisible(not editing)
        if editing:
            self.title.setText("Cross-section")
            self.help()
        else:
            self.hint.setText("Use the plot toolbar to navigate or save the view. Select Section to return to the model.")

    def export(self):
        dialog = W.QFileDialog(self, "Save section view")
        dialog.setAcceptMode(W.QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter("Image (*.png)")
        dialog.setDefaultSuffix("png")
        dialog.selectFile("Section.png")
        if dialog.exec() and not self.canvas.grab().save(
            dialog.selectedFiles()[0], "PNG"
        ):
            self.warn("Could not save the section image.")

    def toggle_objects(self, v):
        self.canvas.objects = v
        self.canvas.update()

    def tool(self, mode):
        self.canvas.draft = []
        self.canvas.hover = None
        self.canvas.tool = mode
        if mode in ("region", "bc"):
            self.start_draw(mode)
        elif self.tabs.currentIndex() == 3:
            self.show_draw()
        self.canvas.update()
        self.canvas.setCursor(
            {
                "region": Qt.CursorShape.CrossCursor,
                "bc": Qt.CursorShape.CrossCursor,
                "pan": Qt.CursorShape.OpenHandCursor,
                "insert": Qt.CursorShape.CrossCursor,
                "move": Qt.CursorShape.ArrowCursor,
            }[mode]
        )
        self.help()

    def help(self):
        self.hint.setStyleSheet("")
        if self.canvas.result and self.canvas.tool == "move":
            if "slip" in self.canvas.result:
                self.hint.setText(
                    "Slope check includes the soil profile, water and assigned slope loads. Drawn structures do not add resistance automatically."
                )
                return
            if "flow" in self.canvas.result:
                warnings = self.canvas.result.get("warnings", [])
                if warnings:
                    self.warn(" ".join(warnings))
                else:
                    self.hint.setText(
                        "Hover for field values. Review stage settings and mesh convergence under FEM 2D → Phases. Displacements are in the original section coordinates."
                    )
                return
        self.hint.setText(
            {
                "region": "Click vertices inside the soil. Close at the first point or press Enter. Backspace removes the last point. Esc cancels.",
                "bc": "Choose a condition under Draw. Click the left and right limits. For water, the first click also sets head or pool elevation.",
                "move": "Drag points vertically or move objects along grade. Click a soil band to edit it. Scroll to zoom.",
                "pan": "Drag the section to pan. Use Fit to reset the view.",
                "insert": "Click at a new station. The ground, water and all soil boundaries will be interpolated.",
            }[self.canvas.tool]
        )

    def warn(self, text):
        self.hint.setStyleSheet("background:#fff0dc;color:#904509")
        self.hint.setText(text)

    def page(self, name):
        page = W.QWidget()
        index = self.tabs.addTab(page, name)
        self.tabs.setTabToolTip(index, {
            "Soils": "Set material properties for the soil layers.",
            "Geometry": "Edit station positions, layer elevations and groundwater levels.",
            "Objects": "Select and configure structures and loads.",
            "Draw": "Draw soil regions and assign boundary conditions.",
        }[name])
        v = W.QVBoxLayout(page)
        v.setContentsMargins(10, 12, 10, 10)
        v.setSpacing(9)
        return v

    def fields(self, v, keys, callback):
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(W.QFrame.Shape.NoFrame)
        inner = W.QWidget()
        form = W.QFormLayout(inner)
        form.setContentsMargins(0, 2, 2, 4)
        form.setVerticalSpacing(7)
        form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        editors = {}
        for k, label, lo, hi in keys:
            box = W.QSpinBox() if k == "code" else W.QDoubleSpinBox()
            if k != "code":
                box.setDecimals(
                    8
                    if k == "ss"
                    else (
                        6
                        if k
                        in (
                            "k",
                            "alpha",
                            "ky_ratio",
                            "kappa",
                            "gamma07",
                            "fc_strain",
                            "rate0",
                            "lambda_star",
                            "kappa_star",
                            "mu_star",
                            "peak_strain",
                            "extension_strain",
                            "dss_strain",
                            "retardation",
                            "heat_k",
                            "heat_c",
                        )
                        else 4 if k in ("e50", "Cv") else 3
                    )
                )
            box.setRange(lo, hi)
            box.setKeyboardTracking(False)
            box.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.NoButtons)
            box.setAlignment(Qt.AlignmentFlag.AlignRight)
            box.valueChanged.connect(lambda value, k=k: callback(k, value))
            form.addRow(label, box)
            if keys is SOIL:
                text = SOIL_HELP[k]
            else:
                text = OBJECT.get(f"{cad.kind(self.item)}.{k}") or OBJECT[k]
            describe(box, text, form.labelForField(box))
            editors[k] = box
        area.setWidget(inner)
        v.addWidget(area, 1)
        return form, editors

    def make_materials(self):
        v = self.page("Soils")
        v.addWidget(caption("BANDS   /   REGION MATERIALS"))
        self.list = W.QListWidget()
        describe(self.list, "Select a soil band or region material to edit its properties.")
        self.list.setObjectName("materials")
        self.list.setFixedHeight(124)
        self.list.currentRowChanged.connect(self.choose_layer)
        v.addWidget(self.list)
        self.remove = button(
            "Remove", self.remove_layer, "Merge this layer with its neighbor"
        )
        self.split_btn = button("Split band", self.split)
        v.addLayout(
            row(
                self.split_btn,
                button("+ Soil", self.add_material, "Add a material for polygons"),
                self.remove,
            )
        )
        v.addWidget(caption("SELECTED MATERIAL"))
        self.name = W.QLineEdit()
        describe(self.name, "Name this soil material in the section and material list.")
        self.name.setMaxLength(60)
        self.name.editingFinished.connect(self.rename)
        self.kind = W.QComboBox()
        describe(self.kind, "Choose sand or clay to set the soil classification for analysis.")
        self.kind.addItems(["Sand", "Clay"])
        self.kind.activated.connect(
            lambda i: self.edit_layer("kind", ("sand", "clay")[i])
        )
        v.addLayout(row(self.name, self.kind))
        self.swatches = []
        for i, color in enumerate(COLORS):
            b = button(
                "",
                lambda checked, i=i: self.edit_layer("color", i),
                "Set material color",
            )
            b.setFixedSize(29, 20)
            self.swatches.append(b)
        v.addLayout(row(*self.swatches, None))
        self.law = W.QComboBox()
        describe(self.law, "Choose the stress–strain law used when the stage soil setting is Per material.")
        for label, key in cad.LAWS:
            self.law.addItem(label, key)
        self.law.activated.connect(
            lambda i: self.edit_layer("law", self.law.itemData(i))
        )
        v.addLayout(row(W.QLabel("FEM · per material"), self.law))
        self.soil_form, self.soil_boxes = self.fields(v, SOIL, self.edit_layer)
        label = W.QLabel(
            "φ′ and c′ describe drained strength. Pile clay uses Su. Check all sample values."
        )
        label.setWordWrap(True)
        label.setObjectName("small")
        v.addWidget(label)

    def make_geometry(self):
        v = self.page("Geometry")
        v.addWidget(caption("BOUNDARY"))
        self.boundary = W.QComboBox()
        describe(self.boundary, "Choose ground, groundwater or a layer bottom to edit its elevations.")
        self.boundary.activated.connect(self.boundary_changed)
        v.addWidget(self.boundary)
        self.table = W.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Station (ft)", "Elev. (ft)"])
        column_help(self.table, [
            "Horizontal coordinate shared by all boundaries at this station.",
            "Vertical coordinate of the selected boundary relative to the section datum.",
        ])
        self.table.setToolTip("Double-click a station or elevation to edit the selected profile.")
        self.table.horizontalHeader().setSectionResizeMode(
            W.QHeaderView.ResizeMode.Stretch
        )
        self.table.setSelectionBehavior(
            W.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.cellChanged.connect(self.cell_edit)
        self.table.currentCellChanged.connect(self.current_point)
        v.addWidget(self.table, 1)
        v.addWidget(button("Remove station", self.remove_point))
        hint = W.QLabel(
            "Double-click a value to edit. A station is shared by all boundaries. To insert one, select + Station and click on the canvas. The lowest soil extends below its drawn base in slope and pile analyses."
        )
        hint.setWordWrap(True)
        hint.setObjectName("small")
        v.addWidget(hint)

    def make_objects(self):
        v = self.page("Objects")
        v.addWidget(caption("SECTION OBJECT"))
        self.object_box = W.QComboBox()
        describe(self.object_box, "Select an object to edit its geometry, properties and inclusion in this stage.")
        self.object_box.activated.connect(
            lambda i: self.select_object(self.object_box.itemData(i))
        )
        v.addWidget(self.object_box)
        self.enabled = W.QCheckBox("Include in site")
        describe(self.enabled, "Include this object in the current stage and applicable analyses.")
        self.enabled.clicked.connect(self.enable_object)
        v.addWidget(self.enabled)
        self.duplicate_btn = button(
            "Duplicate",
            self.duplicate,
            "Duplicate this structure. Walls include their anchor.",
        )
        self.remove_btn = button("Remove", self.delete_copy)
        self.target_btn = button("Use for analysis", self.choose_target)
        v.addLayout(row(self.duplicate_btn, self.remove_btn))
        v.addWidget(self.target_btn)
        self.object_form, self.object_boxes = self.fields(
            v, [POSITION], self.edit_object
        )
        self.description = W.QLabel()
        self.description.setWordWrap(True)
        self.description.setObjectName("small")
        v.addWidget(self.description)
        self.object_layout = v
        self.current_spec = None

    def duplicate(self):
        s = deepcopy(self.site)
        self.item = cad.duplicate(s, self.item)
        self.show_objects.setChecked(True)
        self.commit(s)

    def delete_copy(self):
        s = deepcopy(self.site)
        cad.remove_copy(s, self.item)
        self.item = cad.kind(self.item)
        self.commit(s)

    def choose_target(self):
        s = deepcopy(self.site)
        key = self.item.replace("anchor", "wall")
        s["targets"][cad.kind(key)] = key
        self.commit(s)

    def enable_object(self, on):
        s = deepcopy(self.site)

        def toggle(k, value):
            s["enabled"][k] = value
            if (
                cad.kind(k) != "anchor"
                and value
                and not s["x"][0] <= s[k]["x"] <= s["x"][-1]
            ):
                s[k]["x"] = (s["x"][0] + s["x"][-1]) / 2

        toggle(self.item, on)
        if cad.kind(self.item) == "wall" and not on:
            toggle(self.item.replace("wall", "anchor"), False)
        if cad.kind(self.item) == "anchor" and on:
            toggle(self.item.replace("anchor", "wall"), True)
        self.show_objects.setChecked(True)
        self.commit(s)

    def show_object(self):
        s = self.site
        k = self.item
        if k not in s["enabled"] and k not in s["borings"]:
            k = self.item = "footing"
        self.object_box.clear()
        category = cad.kind(k)
        self.duplicate_btn.setVisible(category in OBJECTS and category != "anchor")
        self.remove_btn.setVisible(":" in k and category != "anchor")
        self.target_btn.setVisible(category in ("footing", "pile", "wall", "anchor"))
        current = cad.target(s, category) == k
        self.target_btn.setEnabled(not current and s["enabled"].get(k, False))
        self.target_btn.setText(
            "✓   Analysis target" if current else "Use for analysis"
        )
        self.canvas.focus_key = k if self.tabs.currentIndex() == 2 else None
        for key in s["enabled"]:
            self.object_box.addItem(
                cad.title(key)
                + (
                    "   ·   Target"
                    if cad.kind(key) != "strip" and cad.target(s, cad.kind(key)) == key
                    else ""
                )
                + ("" if s["enabled"][key] else " · Off"),
                key,
            )
        for bid in s["borings"]:
            self.object_box.addItem("Boring · " + bid, bid)
        self.object_box.setCurrentIndex(self.object_box.findData(k))
        self.enabled.setVisible(category in OBJECTS)
        self.enabled.setChecked(s["enabled"].get(k, True))
        spec = OBJECTS.get(category, [POSITION])
        if spec != self.current_spec:
            v = self.object_layout
            old = v.takeAt(5).widget()
            old.hide()
            old.deleteLater()
            v.removeWidget(self.description)
            self.object_form, self.object_boxes = self.fields(v, spec, self.edit_object)
            v.addWidget(self.description)
            self.current_spec = spec
        obj = s[k] if category in OBJECTS else {"x": s["borings"][k]}
        for name, box in self.object_boxes.items():
            self.set_value(box, obj[name])
        desc = {
            "footing": "Bearing, mat, sand and clay settlement. Net q deducts total excavated soil weight. Model slope loads separately with strips or surface loads.",
            "pile": "Axial and lateral pile checks at this station. Both use the interpolated soil column from grade.",
            "wall": "Pressure and wall checks use local grade as crest, with separate front cover. The wall does not excavate the section.",
            "anchor": "Bond zone shown from wall. Choose code 1 NC sand, 2 saturated sand, 3 OC sand, 4 gravelly sand, 5 clayey sand or 6 silt. FEM 2D uses EA and spacing for an axial bar.",
            "strip": "Surface load for slope and deformation analyses. Set pressure to zero to remove it.",
        }
        note = desc.get(
            category,
            "Add or remove borings and enter actual field data under Subsurface (SPT). The site sets water and layer weights here.",
        )
        if "x" in obj and s["enabled"].get(k, True):
            col = Column(s, obj["x"])
            note = (
                f"Grade {col.ground:.2f} ft   ·   GWT {col.gwt:.2f} ft deep\n\n" + note
            )
        self.description.setText(note)

    @staticmethod
    def set_value(box, value):
        box.blockSignals(True)
        box.setValue(value)
        box.blockSignals(False)

    def change_tab(self, index):
        self.canvas.focus_key = self.item if index == 2 else None
        if index != 3:
            self.canvas.selection = None
            if self.canvas.tool in ("region", "bc"):
                self.move.click()
        if index == 0:
            self.canvas.active = (
                self.layer + 2 if self.layer < len(self.site["layers"]) else -1
            )
        if index == 1:
            self.canvas.active = self.boundary.currentIndex()
        if index >= 2:
            self.canvas.active = -1
        self.canvas.update()

    def select_object(self, item):
        self.item = item
        self.tabs.setCurrentIndex(2)
        self.show_object()
        self.move.click()

    def current_point(self, i, *args):
        if i >= 0:
            self.canvas.station = i
            self.canvas.update()

    def pick(self, k, i):
        self.canvas.station = i
        if k >= 2 and self.tabs.currentIndex() != 1:
            self.tabs.setCurrentIndex(0)
            self.choose_layer(k - 2)
        else:
            self.tabs.setCurrentIndex(1)
            self.boundary_changed(k)

    def boundary_changed(self, k):
        self.canvas.active = k
        self.refresh()

    def choose_layer(self, i):
        if i < 0:
            return
        self.layer = i
        self.canvas.active = i + 2 if i < len(self.site["layers"]) else -1
        self.refresh()

    def refresh(self):
        s = self.site
        c = self.canvas
        c.site = s
        c.drag = None
        self.undo.setEnabled(bool(self.undo_stack))
        self.redo.setEnabled(bool(self.redo_stack))
        self.layer = min(self.layer, len(cad.palette(s)) - 1)
        band = self.layer < len(s["layers"])
        self.remove.setEnabled(
            (not band or len(s["layers"]) > 1)
            and not any(r["material"] == self.layer for r in s["regions"])
        )
        self.split_btn.setEnabled(band)
        self.list.blockSignals(True)
        self.list.clear()
        names = ["Ground surface", "Water table"]
        for i, lay in enumerate(cad.palette(s)):
            icon = G.QPixmap(14, 14)
            icon.fill(G.QColor(COLORS[lay["color"]]))
            prefix = f"{i + 1:02d}" if i < len(s["layers"]) else "◆"
            item = W.QListWidgetItem(G.QIcon(icon), f"{prefix}   {lay['name']}")
            item.setToolTip(self.list.toolTip())
            self.list.addItem(item)
            if i < len(s["layers"]):
                names.append(f"{i + 1} · {lay['name']} base")
        self.list.setCurrentRow(self.layer)
        self.list.blockSignals(False)
        lay = cad.palette(s)[self.layer]
        self.name.setText(lay["name"])
        self.kind.setCurrentIndex(int(lay["kind"] == "clay"))
        self.law.setCurrentIndex(self.law.findData(lay["law"]))
        for i, b in enumerate(self.swatches):
            border = "2px solid #183B48" if i == lay["color"] else "none"
            b.setStyleSheet(
                f"background:{COLORS[i]};border:{border};border-radius:4px;padding:0"
            )
        for k, box in self.soil_boxes.items():
            self.set_value(box, lay[k])
            self.soil_form.setRowVisible(
                box,
                k not in ("e50", "Cv") or lay["kind"] == "clay",
            )
        c.active = min(c.active, len(names) - 1)
        c.station = min(c.station, len(s["x"]) - 1)
        self.boundary.clear()
        self.boundary.addItems(names)
        j = max(0, c.active)
        self.boundary.setCurrentIndex(j)
        self.table.blockSignals(True)
        self.table.setRowCount(len(s["x"]))
        for i, (x, z) in enumerate(zip(s["x"], lines(s)[j])):
            for col, value in enumerate([x, z]):
                self.table.setItem(i, col, input_cell(self.table, col, f"{value:.10g}"))
        self.table.setCurrentCell(c.station, 1)
        self.table.blockSignals(False)
        self.show_object()
        self.show_draw()
        c.update()
        self.help()

    def reset(self, s):
        self.clear_results()
        self.canvas.selection = None
        self.site = s
        self.layer = 0
        self.tabs.setCurrentIndex(0)
        self.move.click()
        self.show_objects.setChecked(True)
        self.canvas.active = 0
        self.item = "footing"
        self.canvas.station = 0
        self.canvas.fit()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.refresh()

    def history(self, redo):
        src, dest = (
            (self.redo_stack, self.undo_stack)
            if redo
            else (self.undo_stack, self.redo_stack)
        )
        if src:
            self.move.click()
            dest.append(self.site)
            self.site = src.pop()
            self.refresh()
            self.changed.emit()

    def commit(self, s):
        try:
            validate(s)
        except ValueError as err:
            self.refresh()
            self.warn(str(err))
            return
        if s != self.site:
            self.undo_stack.append(self.site)
            self.undo_stack = self.undo_stack[-80:]
            self.redo_stack.clear()
            self.site = s
            self.refresh()
            self.changed.emit()

    def rename(self):
        self.edit_layer("name", self.name.text().strip())

    def edit_layer(self, k, value):
        s = deepcopy(self.site)
        cad.palette(s)[self.layer][k] = value
        self.commit(s)

    def edit_object(self, k, value):
        s = deepcopy(self.site)
        if self.item in s["enabled"]:
            s[self.item][k] = value
        else:
            s["borings"][self.item] = value
        self.commit(s)

    def cell_edit(self, i, j):
        s = deepcopy(self.site)
        try:
            v = float(self.table.item(i, j).text())
        except ValueError:
            self.refresh()
            self.warn("Enter a numeric coordinate.")
            return
        (s["x"] if j == 0 else lines(s)[self.boundary.currentIndex()])[i] = v
        self.commit(s)

    def split(self):
        s = deepcopy(self.site)
        split_layer(s, self.layer)
        self.layer += 1
        self.canvas.active = self.layer + 2
        self.commit(s)

    def remove_layer(self):
        s = deepcopy(self.site)
        i = self.layer
        if i >= len(s["layers"]):
            s["materials"].pop(i - len(s["layers"]))
        else:
            if i > 0:
                s["layers"][i - 1]["bottom"] = s["layers"][i]["bottom"]
            s["layers"].pop(i)
        for r in s["regions"]:
            if r["material"] > i:
                r["material"] -= 1
        self.commit(s)

    def remove_point(self):
        s = deepcopy(self.site)
        for line in [s["x"], *lines(s)]:
            line.pop(self.canvas.station)
        self.commit(s)
