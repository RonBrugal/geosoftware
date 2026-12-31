"""Construction sequence and graphical condition inspector for SiteEditor."""

from copy import deepcopy

from gui import cad, result_store, site_results, stages
from gui.hover_help import column_help, describe, input_cell
from gui.qt import Qt
from gui.qt import QtWidgets as W
from gui.site_model import COLORS, at, slope_inputs, soil


class Drafting:
    def build_sequence(self, v, button, row, caption):
        self.stage = W.QComboBox()
        describe(self.stage, "Choose the construction stage whose geometry, loads and results you want to inspect or edit.")
        self.stage.setMinimumWidth(130)
        self.stage.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.stage.activated.connect(self.change_stage)
        self.stage_menu = button(
            "•••", lambda: None, "Rename or delete the current stage"
        )
        menu = W.QMenu(self.stage_menu)
        menu.setToolTipsVisible(True)
        rename = menu.addAction("Rename stage…", self.rename_stage)
        rename.setToolTip("Change the name of the current construction stage.")
        self.remove_stage = menu.addAction("Delete stage", self.delete_stage)
        self.remove_stage.setToolTip("Remove the current stage from the construction sequence.")
        self.stage_menu.setMenu(menu)
        self.results = W.QComboBox()
        self.results.setMinimumWidth(128)
        self.results.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.results.currentIndexChanged.connect(self.choose_result)
        self.clear_results()
        bar = row(
            caption("STAGE"),
            self.stage,
            button(
                "+ Stage", self.new_stage, "Copy this stage and edit it independently"
            ),
            self.stage_menu,
            None,
            caption("OVERLAY"),
            self.results,
        )
        bar.setStretch(1, 3)
        bar.setStretch(6, 4)
        v.addLayout(bar)

    def change_stage(self, i):
        s = deepcopy(self.site)
        cad.switch(s, i)
        self.switch_view(s)

    def switch_view(self, s):
        self.move.click()
        self.canvas.selection = None
        self.canvas.active = -1
        self.canvas.fit()
        self.layer = 0
        self.commit(s)

    def new_stage(self):
        s = deepcopy(self.site)
        cad.advance(s)
        self.switch_view(s)

    def rename_stage(self):
        s = deepcopy(self.site)
        d = s["stages"][cad.stage_index(s)]
        dialog = W.QInputDialog(self)
        dialog.setWindowTitle("Rename stage")
        dialog.setLabelText("Construction stage")
        dialog.setTextValue(d["name"])
        describe(dialog.findChild(W.QLineEdit), "Name this construction step using up to 48 characters.")
        if dialog.exec():
            d["name"] = dialog.textValue().strip()
            self.commit(s)
        dialog.deleteLater()

    def delete_stage(self):
        s = deepcopy(self.site)
        i = cad.stage_index(s)
        if len(s["stages"]) > 1:
            cad.switch(s, i - 1 if i else 1)
            s["stages"].pop(i)
            self.switch_view(s)

    def slope_ground(self):
        return [list(p) for p in slope_inputs(self.site)[1]["ground"]]

    def stage_dialog(self):
        from gui.stage_dialog import StageDialog

        StageDialog(self).exec()

    def restore_results(self, selected=None):
        self.clear_results()
        if not self.archive:
            return
        entry = self.archive[cad.stage_index(self.site)]
        for category, prefix in (
            ("analysis", "FEM"),
            ("safety", "SSR"),
            ("hydraulic", "Flow"),
            ("quick", "Darcy"),
        ):
            if category not in entry:
                continue
            record = entry[category]
            for field, (name, unit) in result_store.FIELDS.items():
                if field in record["fields"]:
                    key = category + "." + field
                    self.overlays[key] = (record, field)
                    self.results.addItem(f"{prefix}  ·  {name}", key)
        for key, panel in entry["panels"].items():
            self.overlays[key] = panel["overlay"]
            self.results.addItem(panel["title"], key)
        if selected in self.overlays:
            self.results.setCurrentIndex(self.results.findData(selected))

    def compute_sequence(self, only_flow=False, progress=None):
        records = stages.run(self.site, only_flow, progress)
        self.publish_sequence(records, only_flow)

    def publish_sequence(self, records, only_flow, safety=False):
        category = "hydraulic" if only_flow else "analysis"
        for i, r in enumerate(records):
            self.archive[i]["safety" if "ssr" in r else category] = r
        self.restore_results(
            "safety.mechanism"
            if safety
            else category + (".head" if only_flow else ".settlement")
        )
        self.results_changed.emit()

    def clear_results(self):
        self.overlays = {}
        self.results.clear()
        self.results.addItem("Model only")
        self.results.setToolTip("Calculate a stage or run a check to add an overlay.")

    def drop_result(self, key):
        # Remove superseded panel records from the project and print archive too.
        if self.archive and self.archive[cad.stage_index(self.site)]["panels"].pop(key, None):
            self.results_changed.emit()
        i = self.results.findData(key)
        if i > 0:
            del self.overlays[key]
            self.results.removeItem(i)

    def add_result(self, key, title, data, local=False):
        self.drop_result(key)
        self.overlays[key] = data
        if local:
            data["label"] += "  ·  local inputs"
        self.results.addItem(title, key)
        self.results.setCurrentIndex(self.results.count() - 1)

    def choose_result(self, *args):
        result = self.overlays.get(self.results.currentData())
        self.canvas.result = (
            result_store.display(*result) if isinstance(result, tuple) else result
        )
        if hasattr(self, "legend"):
            self.legend.setText(
                self.water_key
                if not (self.canvas.result and "flow" in self.canvas.result)
                else "Field   ·   Hover to inspect"
            )
        if hasattr(self, "hint"):
            self.help()
        self.results.setToolTip(
            self.canvas.result["label"]
            if self.canvas.result
            else "Run analyses to add result overlays."
        )
        self.canvas.update()

    def make_draw(self, button, row, caption):
        v = self.page("Draw")
        v.addWidget(caption("SOIL REGIONS   /   BOUNDARIES"))
        self.entities = W.QComboBox()
        describe(self.entities, "Select a drawn region or boundary condition to edit its coordinates.")
        self.entities.activated.connect(self.select_entity)
        v.addWidget(self.entities)
        self.region_material = W.QComboBox()
        describe(self.region_material, "Assign soil properties to the polygon. Later polygons take precedence where they overlap.")
        self.region_material.activated.connect(self.assign_material)
        v.addWidget(self.region_material)
        self.bc_type = W.QComboBox()
        describe(self.bc_type, "Choose a surface pressure, pond elevation, fixed hydraulic head or recharge rate.")
        for k, (name, _, _) in cad.CONDITIONS.items():
            self.bc_type.addItem(name, k)
        self.bc_type.activated.connect(self.change_bc)
        v.addWidget(self.bc_type)
        self.points = W.QTableWidget(0, 2)
        describe(self.points, "Edit polygon vertices or the location and magnitude of a surface condition.")
        self.points.horizontalHeader().setSectionResizeMode(
            W.QHeaderView.ResizeMode.Stretch
        )
        self.points.cellChanged.connect(self.change_coord)
        self.points.setMinimumHeight(100)
        v.addWidget(self.points, 1)
        self.insert_vertex = button(
            "+ Vertex",
            lambda: self.vertex(True),
            "Insert a midpoint after the selected row",
        )
        self.delete_vertex = button("− Vertex", lambda: self.vertex(False))
        self.delete_entity = button("Remove", self.erase)
        v.addLayout(
            row(self.insert_vertex, self.delete_vertex, None, self.delete_entity)
        )
        self.draw_info = W.QLabel()
        self.draw_info.setWordWrap(True)
        self.draw_info.setObjectName("small")
        v.addWidget(self.draw_info)
        v.addWidget(caption("QUICK FLOW   /   STEADY DARCY"))
        self.density = W.QComboBox()
        describe(self.density, "Choose the mesh density for the quick steady groundwater solution.")
        for n in (30, 60, 120):
            self.density.addItem(f"{n} × {n // 2} min.", n)
        self.density.setCurrentIndex(1)
        v.addLayout(row(self.density, button("Solve flow", self.solve_flow)))
        hint = W.QLabel(
            "Head and recharge apply to grade. Other edges are sealed. Set k under Soils. Use FEM 2D → Phases for transient and unsaturated flow."
        )
        hint.setWordWrap(True)
        hint.setObjectName("small")
        v.addWidget(hint)
        self.canvas.entityPicked.connect(self.pick_entity)
        self.canvas.completed.connect(self.finish_drawing)
        self.canvas.cancelled.connect(self.move.click)

    def solve_flow(self):
        self.drop_result("flow")
        try:
            data = site_results.darcy(self.site, self.density.currentData())
        except (ValueError, ArithmeticError) as err:
            self.warn(str(err))
            return
        if self.archive:
            self.archive[cad.stage_index(self.site)]["quick"] = (
                result_store.flow_record(data)
            )
            self.restore_results("quick.head")
            self.results_changed.emit()
        else:
            self.add_result("flow", "Darcy · total head", data)
        mesh, h = data["flow"]
        self.hint.setStyleSheet("")
        self.hint.setText(
            f"{len(mesh.cells)} triangles  ·  Net imbalance {data['imbalance']:.2g} ft²/day. Blue is low head, gold is high. Check saturation and mesh convergence."
        )
        if min(h - mesh.xy[:, 1]) < -1e-6:
            self.warn(
                "Negative pressure head present. Saturated flow assumes full saturation everywhere. Check with unsaturated seepage."
            )

    def start_draw(self, mode):
        self.tabs.setCurrentIndex(3)
        self.canvas.selection = None
        self.show_draw()
        self.canvas.setFocus()
        self.help()

    def finish_drawing(self, points):
        s = deepcopy(self.site)
        if self.canvas.tool == "region":
            group = "regions"
            obj = {"points": points, "material": self.region_material.currentIndex()}
        else:
            group = "conditions"
            a, b = sorted(p[0] for p in points)
            k = self.bc_type.currentData()
            v = {"load": 250, "head": points[0][1], "pond": points[0][1], "flux": 0.01}[
                k
            ]
            obj = {
                "kind": k,
                "left": a,
                "right": b,
                "value": v,
                "end": 250 if k == "load" else 0,
            }
        self.move.click()
        self.canvas.selection = (group, len(s[group]))
        s[group].append(obj)
        self.commit(s)

    def pick_entity(self, group, i):
        self.move.click()
        self.tabs.setCurrentIndex(3)
        self.canvas.selection = (group, i)
        self.show_draw()

    def select_entity(self, i):
        key = self.entities.itemData(i)
        if key:
            self.pick_entity(*key)
        else:
            self.canvas.selection = None
            self.show_draw()

    def show_draw(self):
        s = self.site
        c = self.canvas
        sel = c.selection
        if sel and sel[1] >= len(s[sel[0]]):
            sel = c.selection = None
        self.stage.clear()
        for i, t in enumerate(s["stages"]):
            self.stage.addItem(f"{i + 1:02d}   {t['name']}")
        self.stage.setCurrentIndex(cad.stage_index(s))
        self.remove_stage.setEnabled(len(s["stages"]) > 1)
        self.entities.clear()
        self.entities.addItem("New drawing")
        for i, r in enumerate(s["regions"]):
            self.entities.addItem(
                f"R{i + 1}   ·   {cad.palette(s)[r['material']]['name']}",
                ("regions", i),
            )
        for i, b in enumerate(s["conditions"]):
            self.entities.addItem(
                f"BC{i + 1}   ·   {cad.CONDITIONS[b['kind']][0]}", ("conditions", i)
            )
        self.entities.setCurrentIndex(
            0
            if not sel
            else 1 + sel[1] + (len(s["regions"]) if sel[0] == "conditions" else 0)
        )
        region = sel[0] == "regions" if sel else c.tool != "bc"
        active = bool(sel)
        item = s[sel[0]][sel[1]] if sel else None
        idx = self.region_material.currentIndex()
        self.region_material.clear()
        self.region_material.addItems(
            [f"Soil   ·   {m['name']}" for m in cad.palette(s)]
        )
        if region and active:
            idx = item["material"]
        self.region_material.setCurrentIndex(min(max(idx, 0), len(cad.palette(s)) - 1))
        self.region_material.setVisible(region)
        self.bc_type.setVisible(not region or (not sel and c.tool != "region"))
        for w in (self.insert_vertex, self.delete_vertex):
            w.setVisible(region and active)
        self.delete_entity.setEnabled(active)
        t = self.points
        t.blockSignals(True)
        t.setRowCount(0)
        t.setHorizontalHeaderLabels(
            ["X · ft", "EL · ft"] if region else ["Parameter", "Value"]
        )
        if active and region:
            rows = item["points"]
        elif active:
            self.bc_type.setCurrentIndex(self.bc_type.findData(item["kind"]))
            _, label, end = cad.CONDITIONS[item["kind"]]
            rows = [
                ("Left X · ft", item["left"]),
                ("Right X · ft", item["right"]),
                (label, item["value"]),
            ]
            if end:
                rows.append((end, item["end"]))
        else:
            rows = c.draft if region else []
        column_help(t, [
            "Horizontal station of this polygon vertex.",
            "Elevation of this polygon vertex relative to the section datum.",
        ] if region else [
            "Quantity defining this surface condition.",
            "Double-click to edit the quantity in the units shown on the left.",
        ])
        for i, pair in enumerate(rows):
            t.insertRow(i)
            for j, val in enumerate(pair):
                cell = input_cell(t, j, val if isinstance(val, str) else f"{val:.10g}")
                if not region:
                    cell.setToolTip(pair[0] + "\n" + (
                        "Horizontal station of this end of the boundary." if i < 2 else {
                            "load": "Downward pressure at this end. Pressure varies linearly across the span.",
                            "pond": "Elevation of the external water surface above the section datum.",
                            "head": "Prescribed total hydraulic head along this span.",
                            "flux": "Water entering the soil per day. Negative values extract water.",
                        }[item["kind"]]
                    ))
                if not active or (not region and j == 0):
                    cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                t.setItem(i, j, cell)
        t.blockSignals(False)
        if region:
            text = "Draw a closed polygon with Region. Assign a band soil or add an independent material under Soils. Later regions cover earlier ones."
        else:
            text = {
                "load": "Linearly varying vertical surcharge on grade. Adds to strips in slope and deformation checks.",
                "pond": "Pond pressure for slope and deformation checks. First click sets pool elevation. Edit the internal water table separately.",
                "head": "Total head along grade for Darcy and Richards flow. First click sets the elevation.",
                "flux": "Recharge per horizontal foot for flow. Positive enters the soil. Negative extracts water.",
            }[self.bc_type.currentData()]
        self.draw_info.setText(text)
        c.update()

    def change_bc(self, i):
        sel = self.canvas.selection
        if sel and sel[0] == "conditions":
            s = deepcopy(self.site)
            b = s["conditions"][sel[1]]
            k = self.bc_type.currentData()
            if k == b["kind"]:
                return
            z = at(s, s["ground"], b["left"])
            b.update(
                kind=k,
                value={"head": z, "pond": z + 2, "flux": 0.01, "load": 250}[k],
                end=250 if k == "load" else 0,
            )
            self.commit(s)
        else:
            self.bc_button.click()

    def assign_material(self, i):
        sel = self.canvas.selection
        if sel and sel[0] == "regions":
            s = deepcopy(self.site)
            s["regions"][sel[1]]["material"] = i
            self.commit(s)

    def change_coord(self, i, j):
        sel = self.canvas.selection
        if not sel:
            return
        s = deepcopy(self.site)
        item = s[sel[0]][sel[1]]
        try:
            v = float(self.points.item(i, j).text())
        except ValueError:
            self.show_draw()
            self.warn("Enter a number.")
            return
        if sel[0] == "regions":
            item["points"][i][j] = v
        else:
            item[["left", "right", "value", "end"][i]] = v
        self.commit(s)

    def erase(self):
        group, i = self.canvas.selection
        self.canvas.selection = None
        s = deepcopy(self.site)
        s[group].pop(i)
        self.commit(s)

    def vertex(self, insert):
        s = deepcopy(self.site)
        pts = s["regions"][self.canvas.selection[1]]["points"]
        j = self.points.currentRow()
        if j < 0:
            self.warn("Select a vertex row first.")
            return
        if insert:
            pts.insert(
                j + 1, [(a + b) / 2 for a, b in zip(pts[j], pts[(j + 1) % len(pts)])]
            )
        else:
            pts.pop(j)
        self.commit(s)

    def add_material(self):
        s = deepcopy(self.site)
        self.layer = len(cad.palette(s))
        s["materials"].append(
            soil(
                f"Region soil {len(s['materials']) + 1}",
                "sand",
                [],
                self.layer % len(COLORS),
            )
        )
        self.canvas.active = -1
        self.commit(s)
        self.region_material.setCurrentIndex(self.layer)
