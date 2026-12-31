"""Analysis controls for a single section, stage sequence and result archive."""

from gui import site_results, stages
from gui.qt import QtWidgets as W
from gui.qt import Signal
from gui.site_editor import button


class Inspector(W.QStackedWidget):
    """Only the active property sheet should constrain the model viewport."""

    requested = Signal(int)

    def setCurrentRow(self, index):
        if 0 <= index < self.count() and index != self.currentIndex():
            self.requested.emit(index)

    def minimumSizeHint(self):
        return (
            self.currentWidget().minimumSizeHint()
            if self.currentWidget()
            else super().minimumSizeHint()
        )

    def sizeHint(self):
        return (
            self.currentWidget().sizeHint()
            if self.currentWidget()
            else super().sizeHint()
        )


class Workspace:
    mode = "2D"

    def panel_index(self, name):
        return next(
            i for i, (_, cls) in enumerate(self.panel_specs, 1) if cls.__name__ == name
        )

    def build_workflow(self, content):
        bar = W.QFrame()
        bar.setObjectName("workflow")
        layout = W.QHBoxLayout(bar)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(5)
        self.modes = {}
        group = W.QButtonGroup(self)
        for key, label, tip in [
            (
                "2D",
                "FEM  2D",
                "Finite elements on the section. Set up deformation, groundwater and strength reduction by stage.",
            ),
            (
                "3D",
                "FEM  3D",
                "Sweep this stage along the transverse direction and inspect the solid mesh.",
            ),
            (
                "LEM",
                "LEM  2D",
                "Limit equilibrium slope stability on this cross-section. Choose the method and slip search in Inputs.",
            ),
            (
                "LEM3",
                "LEM  3D",
                "Search for a finite-width slip surface on this stage using vertical soil columns.",
            ),
        ]:
            b = button(label, lambda checked, k=key: self.switch_mode(k), tip)
            b.setCheckable(True)
            b.setObjectName("mode")
            group.addButton(b)
            self.modes[key] = b
            layout.addWidget(b)
        self.modes[self.mode].setChecked(True)

        def divider():
            line = W.QFrame()
            line.setFrameShape(W.QFrame.Shape.VLine)
            line.setStyleSheet("color:#cfdbdf;margin:3px 6px")
            layout.addWidget(line)

        divider()
        self.model_btn = button(
            "Model",
            self.edit_model,
            "Edit this section, soil properties, structures, water and boundary conditions.",
        )
        self.mesh_btn = button(
            "Mesh",
            self.mesh_view,
            "Preview the initial finite element mesh of this construction stage.",
        )
        self.settings_btn = button(
            "Phases…",
            self.setup,
            "Edit stage analysis settings and inspect the construction sequence.",
        )
        self.checks = button(
            "Checks",
            lambda: None,
            "Supplementary engineering checks using the current model. These calculations have their own methods.",
        )
        self.check_menu = W.QMenu(self.checks)
        self.check_menu.setToolTipsVisible(True)
        self.checks.setMenu(self.check_menu)
        for b in (self.model_btn, self.mesh_btn, self.settings_btn, self.checks):
            layout.addWidget(b)
        layout.addStretch()
        self.fem_task = W.QComboBox()
        self.fem_task.addItem("Deformation + flow", "analysis")
        self.fem_task.addItem("Groundwater flow", "hydraulic")
        self.fem_task.addItem("Strength reduction", "safety")
        self.fem_task.setToolTip(
            "Choose the FEM calculation to run through the active stage. Strength reduction uses the finite element solver. Select LEM for a slip surface search."
        )
        layout.addWidget(self.fem_task)
        self.results_btn = button(
            "Results",
            lambda: None,
            "Choose an available overlay for this stage. All analysis methods share the results archive.",
        )
        self.result_menu = W.QMenu(self.results_btn)
        self.results_btn.setMenu(self.result_menu)
        self.result_menu.aboutToShow.connect(self.result_actions)
        layout.addWidget(self.results_btn)
        self.report_btn = button(
            "Report…", self.open_report,
            "Preview, print or export a calculation review for this project (Ctrl+P).",
        )
        layout.addWidget(self.report_btn)
        self.solve_btn = button(
            "Calculate",
            self.calculate,
            "Run the active analysis on the current stage. Review solver warnings before interpreting results.",
        )
        self.solve_btn.setObjectName("primary")
        layout.addWidget(self.solve_btn)
        content.addWidget(bar)
        self.configure_mode()

    def configure_mode(self):
        self.modes[self.mode].setChecked(True)
        self.fem_task.setVisible(self.mode == "2D" and self.stack.currentIndex() == 0)
        self.mesh_btn.setVisible(self.mode not in ("LEM", "LEM3"))
        self.settings_btn.setText(
            {
                "2D": "Phases…",
                "3D": "Solid inputs",
                "LEM": "Slip search",
                "LEM3": "Column search",
            }[self.mode]
        )
        self.settings_btn.setToolTip(
            {
                "2D": "Set stage properties, mesh density, flow and deformation options.",
                "3D": "Edit the sweep width, surface load, element order and output field.",
                "LEM3": "Choose the slope width, column grid, method and trial surfaces.",
                "LEM": "Set the slices, search domain, material inputs and limit equilibrium method.",
            }[self.mode]
        )
        self.check_menu.clear()
        groups = [("Subsurface", ["SPTPanel"])]
        if self.mode not in ("LEM", "LEM3"):
            groups.extend(
                [
                    (
                        "Foundations",
                        [
                            "BearingPanel",
                            "SettlementPanel",
                            "FootingSettlementPanel",
                            "ConsolidationPanel",
                        ],
                    ),
                    ("Piles", ["PileCapacityPanel", "LateralPilePanel"]),
                    ("Seismic", ["LiquefactionPanel"]),
                ]
            )
        groups.append(
            (
                "Earth retention",
                ["LateralPanel", "LogSpiralPanel", "WallPanel", "TiebackPanel"],
            )
        )
        for title, panels in groups:
            menu = self.check_menu.addMenu(title)
            menu.setToolTipsVisible(True)
            for name in panels:
                i = self.panel_index(name)
                label, cls = self.panel_specs[i - 1]
                action = menu.addAction(label)
                action.setToolTip(cls.title)
                action.triggered.connect(
                    lambda checked, n=i: self.stack.setCurrentRow(n)
                )

    def result_actions(self):
        menu = self.result_menu
        menu.clear()
        results = self.editor.results
        for i in range(results.count()):
            action = menu.addAction(results.itemText(i))
            action.setCheckable(True)
            action.setChecked(results.currentIndex() == i)
            action.triggered.connect(lambda checked, n=i: self.show_field(n))
        if results.count() == 1:
            menu.addAction("No saved results for this stage").setEnabled(False)

    def show_field(self, i):
        self.edit_model()
        self.editor.results.setCurrentIndex(i)

    def section_view(self):
        ed = self.editor
        ed.viewport.setCurrentWidget(ed.canvas)
        ed.title.setText("Cross-section")
        ed.canvas.preview_mesh = None
        ed.canvas.update()
        ed.help()

    def edit_model(self):
        self.stack.setCurrentRow(0)
        self.section_view()

    def switch_mode(self, key):
        if key != self.mode:
            self.edit_model()
            self.mode = key
            self.configure_mode()
            self.editor.results.setCurrentIndex(0)
        if key == "3D":
            self.mesh_view()
        elif key in ("LEM", "LEM3"):
            self.setup()
            self.editor.results.setCurrentIndex(
                max(
                    0,
                    self.editor.results.findData(
                        "SlopePanel" if key == "LEM" else "LEM3DPanel"
                    ),
                )
            )
        else:
            self.edit_model()
            self.editor.results.setCurrentIndex(
                max(
                    0,
                    self.editor.results.findData(
                        {
                            "analysis": "analysis.settlement",
                            "hydraulic": "hydraulic.head",
                            "safety": "safety.mechanism",
                        }[self.fem_task.currentData()]
                    ),
                )
            )

    def setup(self):
        if self.mode == "2D":
            self.edit_model()
            self.editor.stage_dialog()
        else:
            self.stack.setCurrentRow(
                self.panel_index(
                    {"3D": "SolidPanel", "LEM": "SlopePanel", "LEM3": "LEM3DPanel"}[
                        self.mode
                    ]
                )
            )
            self.stack.currentWidget().pages.setCurrentIndex(0)

    def calculate(self):
        if self.stack.currentIndex() <= 1 and self.mode != "2D":
            self.setup()
        if self.stack.currentIndex() > 1:
            p = self.stack.currentWidget()
            if p.run_btn.isEnabled():
                p.run_btn.click()
            else:
                self.editor.warn(self.info.text())
            return
        if self.mode == "2D":
            from gui.stage_dialog import StageDialog

            self.edit_model()
            dialog = StageDialog(self.editor)
            try:
                task = self.fem_task.currentData()
                dialog.calculate(
                    task == "hydraulic", task == "safety", apply_inputs=False
                )
            finally:
                dialog.deleteLater()

    def mesh_view(self):
        ed = self.editor
        self.section_view()
        ed.results.setCurrentIndex(0)
        try:
            if self.mode == "3D":
                self.setup()
                p = self.stack.currentWidget()
                if not p.run_btn.isEnabled():
                    ed.warn(self.info.text())
                    return
                count = p.preview(ed.preview)
                ed.viewport.setCurrentWidget(ed.preview)
                ed.title.setText("Solid mesh")
                ed.hint.setText(
                    f"{count:,} tetrahedra   ·   Drag to orbit. Choose Model to edit the section. One surface patch, no embedded structures."
                )
            elif self.mode == "2D":
                self.edit_model()
                a = ed.site["analysis"]
                mesh, _, _ = site_results.section_mesh(
                    ed.site,
                    a["mesh"],
                    a["flow"] in ("steady", "transient", "richards_biot"),
                    stages.common_stations(ed.site),
                    graded=not a["dynamic"] and (a["coupled"] or a["order"] == 1),
                    order=a["order"],
                )
                ed.canvas.preview_mesh = mesh
                ed.canvas.update()
                ed.title.setText("Section mesh")
                ed.hint.setText(
                    f"{len(mesh.cells):,} triangles   ·   {len(mesh.xy):,} points   ·   Initial grid before adaptive refinement. Change density under Phases."
                )
        except (ValueError, ArithmeticError) as e:
            ed.warn(str(e))

    def show_plot(self, p):
        if self.stack.currentWidget() is p and p.canvas.figure.axes:
            self.editor.viewport.setCurrentWidget(p.canvas)
            self.editor.title.setText("Analysis plot")

    def panel_finished(self, p):
        if self.stack.currentWidget() is p:
            p.pages.setCurrentIndex(1)
            if (
                type(p).__name__ in ("SolidPanel", "LEM3DPanel")
                and type(p).__name__ in self.editor.overlays
            ):
                self.show_plot(p)
            else:
                self.section_view()
