"""Project shell for shared graphical site and analysis-specific inputs."""

from copy import deepcopy
from pathlib import Path

from gui import cad, site_results
from gui.panels.bearing_panel import BearingPanel
from gui.panels.consolidation_panel import ConsolidationPanel
from gui.panels.footing_settlement_panel import FootingSettlementPanel
from gui.panels.lateral_panel import LateralPanel
from gui.panels.lateral_pile_panel import LateralPilePanel
from gui.panels.liquefaction_panel import LiquefactionPanel
from gui.panels.logspiral_panel import LogSpiralPanel
from gui.panels.pile_capacity_panel import PileCapacityPanel
from gui.panels.settlement_panel import SettlementPanel
from gui.panels.slope_panel import SlopePanel
from gui.panels.solid_panel import SolidPanel
from gui.panels.spt_panel import SPTPanel
from gui.panels.tieback_panel import TiebackPanel
from gui.panels.wall_panel import WallPanel
from gui.qt import Qt, QtCore, QtGui, QtWidgets
from gui.site_editor import SiteEditor, button, row
from gui.site_model import initial_site
from gui.site_project import (
    install_spt,
    read_project,
    snapshot,
    transfer,
    write_project,
)
from gui.theme import STYLE


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("geo freeware")
        self.resize(1360, 846)

        # Shared subsurface state, same dict shape the CLI builds (SPT/N60/...).
        self.borings_data = {}

        # Registry of (nav label, panel factory). Add panels here as they land.
        self.panel_specs = [
            ("Subsurface (SPT)", SPTPanel),
            ("Bearing Capacity", BearingPanel),
            ("Lateral Earth Pressure", LateralPanel),
            ("Log-Spiral Passive Pressure", LogSpiralPanel),
            ("Retaining Wall Stability", WallPanel),
            ("Slope Stability", SlopePanel),
            ("Settlement (Mat)", SettlementPanel),
            ("Settlement (Footing/Sand)", FootingSettlementPanel),
            ("Consolidation (Clay)", ConsolidationPanel),
            ("Liquefaction", LiquefactionPanel),
            ("Tieback Anchor", TiebackPanel),
            ("Pile Capacity", PileCapacityPanel),
            ("Lateral Pile (p-y)", LateralPilePanel),
            ("3D FEM", SolidPanel),
        ]

        self.setStyleSheet(STYLE)
        self.path = None
        self.loading = True
        self.dirty = False
        self.revision = 0
        self.manual_panels = set()
        self.applied = {}
        self.notes = {}
        self.overrides = set()
        self.editor = SiteEditor(initial_site())
        self.editor.changed.connect(self.site_changed)
        self.editor.results_changed.connect(self.new_results)
        self.nav = QtWidgets.QListWidget()
        self.nav.setObjectName("navigation")
        self.nav.setToolTip("Choose a calculator or return to the shared site model.")
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.stack = QtWidgets.QStackedWidget()
        self.nav.addItem("Site model")
        self.nav.item(0).setToolTip("Draw the section and manage soils, structures and stages.")
        self.stack.addWidget(self.editor)
        for label, factory in self.panel_specs:
            self.nav.addItem(label)
            self.nav.item(self.nav.count() - 1).setToolTip(factory.title)
        self.create_panels()
        self.spt.link_site(self.editor.site)
        self.spt.on_profiles_changed = self.profiles_changed
        self.profiles_changed()
        self.sync_archive()
        central = QtWidgets.QWidget()
        central.setObjectName("workspace")
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QtWidgets.QFrame()
        bar.setObjectName("sidebar")
        bar.setFixedWidth(224)
        sidebar = QtWidgets.QVBoxLayout(bar)
        sidebar.setContentsMargins(10, 19, 10, 12)
        word = QtWidgets.QLabel("geo freeware")
        word.setObjectName("brand")
        logo = QtWidgets.QLabel()
        mark = QtGui.QPixmap(34, 34)
        mark.fill(Qt.GlobalColor.transparent)
        pen = QtGui.QPainter(mark)
        pen.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        for i, color in enumerate(["#F1C36D", "#7BD7C1", "#62A9C2"]):
            pen.setPen(QtGui.QPen(QtGui.QColor(color), 4))
            pen.drawPolyline(
                QtGui.QPolygon(
                    [
                        QtCore.QPoint(x, y + i * 9)
                        for x, y in [(2, 11), (11, 11), (22, 4), (32, 4)]
                    ]
                )
            )
        pen.end()
        logo.setPixmap(mark)
        sidebar.addLayout(row(logo, word, None))
        for text in ("MODEL   /   ANALYSES", "US   ·   ft    pcf    psf"):
            label = QtWidgets.QLabel(text)
            label.setObjectName("sideTitle")
            sidebar.addWidget(label)
            if text.startswith("MODEL"):
                sidebar.addWidget(self.nav, 1)
        layout.addWidget(bar)
        content = QtWidgets.QVBoxLayout()
        content.setContentsMargins(16, 14, 16, 14)
        content.setSpacing(12)
        layout.addLayout(content, 1)
        self.name = QtWidgets.QLineEdit()
        self.name.setMaxLength(60)
        self.name.setObjectName("siteName")
        self.name.setToolTip("Edit project name")
        self.name.editingFinished.connect(self.rename)
        self.state = QtWidgets.QLabel()
        self.state.setObjectName("caption")
        save = button(
            "Save",
            self.save,
            "Save the model, construction sequence, samples and results.",
        )
        save.setObjectName("primary")
        content.addLayout(
            row(
                self.name,
                self.state,
                None,
                button("New", self.new),
                button("Open…", self.open),
                button("Save as…", self.save_as),
                save,
            )
        )
        self.banner = QtWidgets.QFrame()
        self.banner.setObjectName("transfer")
        self.info = QtWidgets.QLabel()
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        self.info.setObjectName("small")
        self.apply_button = button(
            "Apply site",
            self.reapply,
            "Replace site-derived inputs, including the slope profile or pile layers",
        )
        self.manual_button = button("Use manual inputs", self.manual)
        banner = QtWidgets.QHBoxLayout(self.banner)
        banner.addWidget(self.info, 1)
        banner.addWidget(self.manual_button)
        banner.addWidget(self.apply_button)
        self.view_button = button(
            "View on model", self.view_overlay, "Show this result on the active section"
        )
        self.view_button.setObjectName("primary")
        banner.addWidget(self.view_button)
        model = self.editor.results.model()
        model.rowsInserted.connect(self.update_overlay_button)
        model.rowsRemoved.connect(self.update_overlay_button)
        model.modelReset.connect(self.update_overlay_button)
        content.addWidget(self.banner)
        content.addWidget(self.stack, 1)
        self.nav.currentRowChanged.connect(self.navigate)
        self.nav.setCurrentRow(0)
        self.loading = False
        self.update_title()
        for seq, fn in [
            ("Ctrl+S", self.save),
            ("Ctrl+Shift+S", self.save_as),
            ("Ctrl+O", self.open),
            ("Ctrl+N", self.new),
        ]:
            QtGui.QShortcut(QtGui.QKeySequence(seq), self).activated.connect(fn)
        self.editor.canvas.setFocus()
        self.name.setMinimumWidth(160)

    def create_panels(self):
        while self.stack.count() > 1:
            panel = self.stack.widget(1)
            self.stack.removeWidget(panel)
            panel.deleteLater()
        for label, factory in self.panel_specs:
            panel = factory(window=self)
            self.stack.addWidget(panel)
            if isinstance(panel, SPTPanel):
                self.spt = panel
            else:
                panel.run_btn.setObjectName("primary")
                panel.form.layout().setRowWrapPolicy(
                    QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows
                )
                panel.findChild(QtWidgets.QSplitter).setSizes([420, 690])
                panel.input_changed = lambda *args, p=panel: self.local_change(p)
                panel.form.connect_changed(panel.input_changed)
                if hasattr(panel, "boring_combo"):
                    panel.boring_combo.currentIndexChanged.connect(panel.input_changed)
                if isinstance(panel, LateralPilePanel):
                    panel.editor.finished.connect(panel.input_changed)
                if isinstance(panel, PileCapacityPanel):
                    panel.layers_button.clicked.connect(panel.input_changed)
                    panel.model.textChanged.connect(panel.input_changed)

    def update_title(self):
        name = self.editor.site["name"]
        self.name.setText(name)
        self.state.setText(
            "Unsaved changes"
            if self.dirty
            else (
                "Saved"
                if self.path
                else "Example site"
                if name == "Terrace study"
                else "Unsaved site"
            )
        )
        self.setWindowTitle(f"{name}{' *' if self.dirty else ''} — geo freeware")

    def rename(self):
        s = deepcopy(self.editor.site)
        s["name"] = self.name.text().strip()
        self.editor.commit(s)
        self.update_title()

    def sync_archive(self):
        self.editor.archive = snapshot(self.editor.site, self.spt, self.editor.archive)[
            "results"
        ]
        self.editor.restore_results()

    def new_results(self):
        self.dirty = True
        self.update_title()

    def site_changed(self):
        self.loading = True
        self.spt.link_site(self.editor.site)
        self.loading = False
        self.invalidate()

    def profiles_changed(self):
        cad.sync_borings(self.editor.site)
        self.editor.canvas.bore_depths = {
            k: v["depths"] for k, v in self.borings_data.items()
        }
        self.editor.canvas.update()
        # Undo is scoped to the section. Never resurrect a removed boring.
        ids = set(self.editor.site["borings"])
        if any(
            set(s["borings"]) != ids
            for s in self.editor.undo_stack + self.editor.redo_stack
        ):
            self.editor.undo_stack.clear()
            self.editor.redo_stack.clear()
        self.editor.refresh()
        if not self.loading:
            self.invalidate()

    @staticmethod
    def clear_result(p):
        if p.results.toPlainText() or p.canvas.figure.axes:
            p.results.clear()
            p.canvas.figure.clear()
            p.canvas.refresh()

    def update_overlay_button(self, *args):
        self.view_button.setVisible(
            type(self.stack.currentWidget()).__name__ in self.editor.overlays
        )

    def view_overlay(self):
        key = type(self.stack.currentWidget()).__name__
        self.editor.results.setCurrentIndex(self.editor.results.findData(key))
        self.nav.setCurrentRow(0)

    def model_result(self, p, ctx):
        if self.applied.get(p) != self.revision or p in self.manual_panels:
            return
        key = type(p).__name__
        if (
            key == "SlopePanel"
            and [list(v) for v in p.advanced.get("ground", [])]
            != self.editor.slope_ground()
        ):
            self.statusBar().showMessage(
                "Overlay skipped. The edited ground differs from the site section.",
                5000,
            )
            return
        data = site_results.overlay(self.editor.site, key, ctx)
        if data:
            self.editor.add_result(key, p.title, data, p in self.overrides)
            entry = self.editor.archive[cad.stage_index(self.editor.site)]
            entry["panels"][key] = {
                "title": p.title,
                "overlay": data,
                "text": p.results.toPlainText(),
            }
            self.new_results()
            self.statusBar().showMessage(
                "Overlay ready in Site model. Review calculator warnings before use.",
                5000,
            )

    def invalidate(self):
        self.sync_archive()
        self.revision += 1
        self.dirty = True
        self.update_title()
        for p in self.applied:
            self.clear_result(p)
            p.run_btn.setEnabled(False)

    def local_change(self, p):
        if not self.loading and p in self.applied:
            self.editor.drop_result(type(p).__name__)
            self.overrides.add(p)
            self.clear_result(p)
            if self.stack.currentWidget() is p:
                self.show_note(p)

    def show_note(self, p):
        stale = self.applied.get(p) != self.revision
        if stale:
            text = (
                "Site changed or unavailable. Apply the site again or review the current fields as manual inputs. "
                + self.notes.get(p, "")
            )
        else:
            prefix = "Local edits · " if p in self.overrides else "Site inputs · "
            text = prefix + self.notes[p]
        self.info.setText(text)
        self.info.setStyleSheet("color:#954313" if stale else "")
        self.manual_button.setVisible(stale)
        p.run_btn.setEnabled(not stale)

    def navigate(self, index):
        if index < 0:
            return
        self.stack.setCurrentIndex(index)
        self.update_overlay_button()
        self.banner.setVisible(index > 0)
        if index == 0:
            return
        for b in [self.apply_button, self.manual_button]:
            b.setVisible(index > 1)
        if index == 1:
            self.info.setText(
                "Boring measurements are saved with the site. Edit water, soil weights and boring positions in Site model."
            )
            self.info.setStyleSheet("")
            return
        p = self.stack.currentWidget()
        if p not in self.applied or (
            self.applied[p] != self.revision and p not in self.overrides
        ):
            self.apply_site()
        else:
            self.show_note(p)

    def reapply(self):
        p = self.stack.currentWidget()
        if (
            p in self.overrides
            and QtWidgets.QMessageBox.question(
                self,
                "Apply site inputs",
                "Replace the model fields, including any edited slope profile or pile layers? Other calculator settings will remain.",
            )
            != QtWidgets.QMessageBox.StandardButton.Yes
        ):
            return
        self.apply_site()

    def apply_site(self):
        p = self.stack.currentWidget()
        self.loading = True
        self.editor.drop_result(type(p).__name__)
        self.clear_result(p)
        try:
            self.notes[p] = transfer(p, self.editor.site)
            self.applied[p] = self.revision
            self.overrides.discard(p)
            self.manual_panels.discard(p)
        except ValueError as err:
            self.notes[p] = str(err)
            self.applied[p] = -1
        finally:
            self.loading = False
        self.show_note(p)

    def manual(self):
        p = self.stack.currentWidget()
        self.manual_panels.add(p)
        if hasattr(p, "footing_site"):
            del p.footing_site
        self.applied[p] = self.revision
        self.notes[p] = (
            "Manual snapshot. Review all fields and advanced data. Boring selectors still use the current site."
        )
        self.overrides.add(p)
        self.show_note(p)

    def save_to(self, path):
        # A save shortcut can leave a table cell or spinbox in edit mode.
        focused = self.focusWidget()
        if focused:
            focused.clearFocus()
        self.rename()
        write_project(path, snapshot(self.editor.site, self.spt, self.editor.archive))
        self.path = Path(path)
        self.dirty = False
        self.update_title()

    def save(self):
        if not self.path:
            return self.save_as()
        return self.try_save(self.path)

    def try_save(self, path):
        try:
            self.save_to(path)
        except (OSError, ValueError) as err:
            QtWidgets.QMessageBox.warning(self, "Could not save site", str(err))
            return False
        self.statusBar().showMessage(
            "Site, samples, stage settings and analysis results saved. Local form edits are temporary.",
            5000,
        )
        return True

    def save_as(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save site and SPT data",
            str(self.path or "Site.geo.json"),
            "Site project (*.geo.json)",
        )
        if not path:
            return False
        if not path.lower().endswith(".json"):
            path += ".geo.json"
            if (
                Path(path).exists()
                and QtWidgets.QMessageBox.question(self, "Overwrite site?", path)
                != QtWidgets.QMessageBox.StandardButton.Yes
            ):
                return False
        return self.try_save(path)

    def confirm(self):
        if self.focusWidget():
            self.focusWidget().clearFocus()
        box = QtWidgets.QMessageBox
        choices = box.StandardButton
        if self.dirty:
            answer = box.question(
                self,
                "Unsaved site",
                "Save changes to the site, samples and results? Local calculator forms are temporary.",
                choices.Save | choices.Discard | choices.Cancel,
                choices.Save,
            )
            return answer == choices.Discard or (answer == choices.Save and self.save())
        if self.overrides:
            return (
                box.question(
                    self,
                    "Leave site",
                    "Local calculator edits are temporary. Discard them?",
                )
                == choices.Yes
            )
        return True

    def replace(self, d, path=None):
        self.nav.setCurrentRow(0)
        self.loading = True
        self.manual_panels.clear()
        self.applied.clear()
        self.notes.clear()
        self.overrides.clear()
        self.editor.reset(deepcopy(d["site"]))
        self.create_panels()
        self.spt.on_profiles_changed = self.profiles_changed
        install_spt(self.spt, self.editor.site, d)
        self.editor.archive = deepcopy(d.get("results", []))
        self.sync_archive()
        self.path = path
        self.dirty = False
        self.loading = False
        self.update_title()

    def new(self):
        if self.confirm():
            self.replace(
                {
                    "site": initial_site(False),
                    "samples": {"B-1": []},
                    "corrections": {
                        "hammer_eff": 0.8,
                        "CB": 1.0,
                        "CS": 1.0,
                        "CR": 1.0,
                        "atm_pressure": 2116.0,
                    },
                }
            )

    def open(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open site", "", "Site project (*.json)"
        )
        if not path:
            return
        try:
            d = read_project(path)
        except (OSError, ValueError) as err:
            QtWidgets.QMessageBox.warning(self, "Could not open site", str(err))
            return
        if self.confirm():
            # If the current document was just saved, read its new contents.
            if self.path and Path(path) == self.path:
                try:
                    d = read_project(path)
                except (ValueError, OSError) as err:
                    QtWidgets.QMessageBox.warning(
                        self, "Could not reopen site", str(err)
                    )
                    return
            self.replace(d, Path(path))

    def closeEvent(self, event):
        if self.confirm():
            event.accept()
        else:
            event.ignore()
