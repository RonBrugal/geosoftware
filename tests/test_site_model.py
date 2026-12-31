"""Cross-section geometry, field data, calculator transfers and native Qt interaction."""

import json
import os
import runpy
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from gui.site_model import (
    Column,
    analysis_inputs,
    initial_site,
    insert_station,
    lines,
    split_layer,
    validate,
)


def test_columns_keep_total_and_effective_stress_separate():
    s = initial_site()
    col = Column(s, 45)
    assert col.depths == [0, 14, 29, 51]
    assert col.weights == [(0, 115), (10, 125), (14, 120), (29, 132)]
    assert col.column.stresses(15) == pytest.approx((1770, 1458))
    assert col.material(14)["kind"] == "clay"
    s["enabled"]["footing"] = True
    s["footing"]["x"] = 45
    s["footing"]["depth"] = 15
    a = analysis_inputs(s, "SettlementPanel")[0]
    assert a["uniform_load"] == 1230 and a["modulus"] == 180
    assert analysis_inputs(s, "BearingPanel")[0]["friction_angle"] == 24
    clay = analysis_inputs(s, "ConsolidationPanel")[0]
    assert clay["clay_top_depth"] == 15 and clay["clay_thickness"] == 14
    assert clay["gamma_above"] == 118 and clay["applied_pressure"] == 1230


def test_geometry_edit_interpolates_all_lines_and_rejects_crossing():
    s = initial_site()
    i = insert_station(s, 35)
    assert [v[i] for v in lines(s)] == [27, 20, 14.5, 0.5, -19]
    split_layer(s, 0)
    validate(s)
    assert s["layers"][0]["bottom"][i] == 20.75
    s["layers"][0]["bottom"][i] = 1
    with pytest.raises(ValueError, match="order"):
        validate(s)


def test_slope_reverses_direction_and_translates_all_coordinates():
    s = initial_site()
    for line in lines(s):
        line.reverse()
    v, d, note = analysis_inputs(s, "SlopePanel")
    assert "Mirrored" in note
    assert v["slope_height"] == 20
    assert d["ground"][0] == (-30, 0)
    assert d["water_line"][0] == (-30, -5)
    assert d["layers"][0]["boundary"][0] == (-30, -11)
    assert d["surcharges"] == [(13, 23, 350)]
    s["enabled"]["strip"] = False
    assert not analysis_inputs(s, "SlopePanel")[1]["surcharges"]
    with pytest.raises(ValueError, match="relief"):
        analysis_inputs(initial_site(False), "SlopePanel")


def test_piles_use_local_water_and_separate_strengths():
    s = initial_site()
    s["enabled"].update(pile=True, wall=True)
    a, axial, _ = analysis_inputs(s, "PileCapacityPanel")
    b, lateral, _ = analysis_inputs(s, "LateralPilePanel")
    assert a["gwt_depth"] == b["gwt_depth"] == pytest.approx(9.4)
    assert axial[1]["c"] == lateral[1]["c"] == 900
    assert axial[1]["phi"] == 0 and lateral[1]["model"] == "soft_clay"
    assert axial[0]["c"] == 0
    assert lateral[0]["thickness"] == pytest.approx(13.6)
    assert analysis_inputs(s, "WallPanel")[0]["toe_head"] == 2
    s["enabled"]["pile"] = False
    with pytest.raises(ValueError, match="Enable"):
        analysis_inputs(s, "PileCapacityPanel")


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    pytest.importorskip("matplotlib")
    from gui.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app):
    from gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    app.processEvents()
    yield w
    w.dirty = False
    w.overrides.clear()
    w.close()
    w.deleteLater()
    app.processEvents()


def test_main_defaults_to_desktop_with_optional_cli(app, monkeypatch, capsys):
    from gui import app as desktop

    script = str(Path(__file__).parents[1] / "main.py")
    launches = []
    monkeypatch.setattr(desktop, "main", lambda: launches.append("gui"))
    monkeypatch.setattr(sys, "argv", [script])
    monkeypatch.setattr("builtins.input", lambda _: "16")
    runpy.run_path(script, run_name="__main__")
    assert launches == ["gui"] and "Main Menu" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [script, "--cli"])
    runpy.run_path(script, run_name="__main__")
    assert launches == ["gui"] and "Main Menu" in capsys.readouterr().out


def test_parameter_contrast_with_dark_system_colors(app, window):
    from gui.qt import QtGui

    def luminance(color):
        rgb = color.getRgbF()[:3]
        linear = [
            c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb
        ]
        return sum(c * weight for c, weight in zip(linear, (0.2126, 0.7152, 0.0722)))

    def contrast(foreground, background):
        low, high = sorted(map(luminance, (foreground, background)))
        return (high + 0.05) / (low + 0.05)

    original = app.palette()
    try:
        app.setPalette(QtGui.QPalette(QtGui.QColor("#181818")))
        window.nav.setCurrentRow(6)  # Slope stability
        app.processEvents()
        form = window.stack.currentWidget().form
        # Sample the painted form behind the transparent labels.
        background = form.grab().toImage().pixelColor(3, 3)
        for key in ("method", "slope_height", "num_slices"):
            editor = form._editors[key][1]
            label = form.layout().labelForField(editor)
            assert contrast(label.palette().windowText().color(), background) >= 7
            p = editor.palette()
            assert contrast(p.text().color(), p.base().color()) >= 7
            assert contrast(p.highlightedText().color(), p.highlight().color()) >= 4.5
    finally:
        app.setPalette(original)


def test_startup_terrace_without_borings_or_structures(window, tmp_path):
    from gui.site_project import read_project

    w = window
    site = w.editor.site
    assert {k for k, on in site["enabled"].items() if on} == {"strip"}
    assert site["strip"]["q"] == 350
    assert not site["borings"] and not w.borings_data and not w.spt._raw
    assert not w.spt.tabs.isEnabled()
    for panel in ("BearingPanel", "WallPanel", "PileCapacityPanel", "TiebackPanel"):
        with pytest.raises(ValueError, match="Enable"):
            analysis_inputs(site, panel)

    path = tmp_path / "empty.geo.json"
    w.save_to(path)
    empty = read_project(path)
    assert empty["site"]["enabled"] == site["enabled"]
    assert empty["samples"] == empty["site"]["borings"] == {}
    w.spt._add_boring()
    w.spt._insert(w.spt.table, [5, 10, 1])
    assert w.spt.tabs.isEnabled() and "B-1" in w.borings_data
    w.replace(empty)
    assert not w.spt._raw and not w.borings_data and not w.spt.tabs.isEnabled()
    w.editor.new_stage()
    w.spt._add_boring()
    w.spt._insert(w.spt.table, [5, 10, 1])
    w.spt.del_boring.click()
    w.editor.change_stage(0)
    assert not w.editor.site["borings"] and not w.borings_data and not w.spt._raw
    assert not w.spt.tabs.isEnabled()


@pytest.fixture
def sampled_window(window):
    window.editor.select_object("footing")
    window.editor.enabled.click()
    spt = window.spt
    spt._add_boring()
    for row in [(5, 8, 1), (10, 12, 1), (15, 18, 1), (20, 25, 4), (25, 30, 4)]:
        spt._insert(spt.table, row)
    window.editor.select_object("B-1")
    window.editor.object_boxes["x"].setValue(96)
    return window


def test_site_round_trip_and_profile_locations(sampled_window, tmp_path):
    from gui.site_project import read_project

    w = sampled_window
    w.spt._add_boring()
    w.spt._insert(w.spt.table, [12, 10, 1, 15, 0.85])
    w.editor.select_object("B-2")
    w.editor.object_boxes["x"].setValue(45)
    assert w.borings_data["B-2"]["spt_settings"]["gwt_depth"] == 10
    assert w.borings_data["B-1"]["spt_settings"]["gwt_depth"] == pytest.approx(9.8)
    assert (
        w.borings_data["B-2"]["unit_weight_layers"] == Column(w.editor.site, 45).weights
    )
    saved = deepcopy(w.borings_data)
    path = tmp_path / "site.geo.json"
    w.save_to(path)
    data = read_project(path)
    w.replace(data, path)
    assert w.borings_data == saved and not w.dirty
    assert w.editor.site["borings"]["B-2"] == 45
    w.spt.boring_combo.setCurrentText("B-2")
    w.spt._remove_boring()
    assert list(w.editor.site["borings"]) == ["B-1"]
    data["site"]["ground"][0] = -70
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_project(path)


def test_canvas_drag_undo_table_and_invalid_edit(window, app):
    from PyQt6.QtTest import QTest

    from gui.qt import Qt, QtCore

    w = window
    ed = w.editor
    c = ed.canvas
    left = Qt.MouseButton.LeftButton
    pt = c.pt(45, 32).toPoint()
    QTest.mousePress(c, left, pos=pt)
    QTest.mouseMove(c, pt - QtCore.QPoint(0, round(2 * c.scale)))
    QTest.mouseRelease(c, left, pos=pt - QtCore.QPoint(0, round(2 * c.scale)))
    app.processEvents()
    assert ed.site["ground"][2] == 34 and w.dirty
    ed.undo.click()
    assert ed.site["ground"][2] == 32
    ed.redo.click()
    assert ed.site["ground"][2] == 34
    ed.boundary_changed(1)
    ed.table.item(2, 1).setText("45")
    assert ed.site["water"][2] == 22
    assert "water table" in ed.hint.text()
    ed.table.item(2, 1).setText("20")
    assert ed.site["water"][2] == 20
    ed.select_object("anchor")
    ed.enabled.click()
    assert ed.site["enabled"]["wall"]
    ed.select_object("wall")
    ed.enabled.click()
    assert not ed.site["enabled"]["anchor"]
    ed.select_object("footing")
    ed.enabled.click()
    ed.object_boxes["width"].setValue(10)
    assert ed.site["footing"]["width"] == 10


def test_site_changes_refresh_unedited_panels_and_protect_edits(sampled_window):
    w = sampled_window
    w.nav.setCurrentRow(8)
    p = w.stack.currentWidget()
    assert p.form.values()["gwt_depth"] == 10.64
    p.on_run()
    assert "Schmertmann" in p.results.toPlainText()
    w.nav.setCurrentRow(0)
    w.editor.select_object("footing")
    w.editor.object_boxes["x"].setValue(45)
    assert not p.results.toPlainText() and not p.run_btn.isEnabled()
    w.nav.setCurrentRow(8)
    assert p.form.values()["gwt_depth"] == 10
    p.form.apply_values({"gross_pressure": 5000})
    w.nav.setCurrentRow(0)
    w.editor.edit_object("q", 3500)
    w.nav.setCurrentRow(8)
    assert not p.run_btn.isEnabled() and p.form.values()["gross_pressure"] == 5000
    w.apply_site()
    assert p.run_btn.isEnabled() and p.form.values()["gross_pressure"] == 3500
    w.nav.setCurrentRow(0)
    w.editor.edit_object("width", 20)
    w.editor.edit_object("q", 1e6)
    w.nav.setCurrentRow(2)
    assert not w.stack.currentWidget().run_btn.isEnabled()
    assert "Vertical load" in w.info.text()


def test_new_project_no_fabricated_samples_or_applied_objects(window):
    window.new()
    assert not window.borings_data
    assert not any(window.editor.site["enabled"].values())
    window.nav.setCurrentRow(2)
    assert not window.stack.currentWidget().run_btn.isEnabled()
    window.nav.setCurrentRow(0)
    window.editor.select_object("footing")
    window.editor.enabled.click()
    window.nav.setCurrentRow(2)
    assert window.stack.currentWidget().run_btn.isEnabled()


def test_all_calculators_run_from_same_saved_site(sampled_window, tmp_path, app):
    from gui.site_project import read_project

    w = sampled_window
    for key in ("pile", "anchor"):
        w.editor.select_object(key)
        w.editor.enabled.click()
    path = tmp_path / "terrace.geo.json"
    w.save_to(path)
    w.replace(read_project(path), path)
    before = deepcopy(w.editor.site)
    names = []
    for i in range(2, w.stack.count()):
        w.nav.setCurrentRow(i)
        app.processEvents()
        p = w.stack.currentWidget()
        names.append(type(p).__name__)
        assert p.run_btn.isEnabled(), w.info.text()
        p.run_btn.click()
        app.processEvents()
        text = p.results.toPlainText()
        assert (
            text
            and "Error:" not in text
            and "Traceback" not in text
            and "Check the analysis inputs" not in text
        ), text
        assert p.canvas.figure.axes
        assert type(p).__name__ in w.editor.overlays, text
        assert w.view_button.isVisible()
    assert len(set(names)) == 14 and {"SolidPanel", "LEM3DPanel"} <= set(names)
    assert w.editor.site == before


def test_water_at_grade_and_moving_a_pile(sampled_window, app):
    from PyQt6.QtTest import QTest

    from gui.qt import Qt, QtCore

    w = sampled_window
    ed = w.editor
    trial = deepcopy(ed.site)
    trial["enabled"]["pile"] = True
    trial["water"] = trial["ground"].copy()
    ed.commit(trial)
    app.processEvents()
    c = ed.canvas
    pos = c.pt(108, 17).toPoint()
    end = pos - QtCore.QPoint(round(c.scale * 5), 0)
    QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=pos)
    QTest.mouseMove(c, end)
    QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=end)
    assert ed.site["pile"]["x"] == 103
    w.nav.setCurrentRow(8)
    p = w.stack.currentWidget()
    assert p.form.values()["gwt_depth"] == 0
    results, _ = p.compute(p.form.values())
    assert results[0]["sigma_v_at_D_psf"] == pytest.approx(3 * (125 - 62.4))


def test_input_hover_help(window):
    from gui.hover_help import HoverStyle
    from gui.qt import QtWidgets as W
    from gui.stage_dialog import Advanced, StageDialog
    from gui.widgets import FormBuilder

    stage = StageDialog(window.editor)
    advanced = Advanced(stage, stage.advanced[0], True)
    assert 1500 <= HoverStyle().styleHint(W.QStyle.StyleHint.SH_ToolTip_WakeUpDelay) <= 3000
    for kind in (W.QComboBox, W.QLineEdit, W.QCheckBox, W.QAbstractSpinBox, W.QPlainTextEdit):
        for field in window.findChildren(kind):
            if isinstance(field, W.QPlainTextEdit) and field.isReadOnly():
                continue
            assert field.toolTip().strip(), (kind, field.objectName())
    for form in window.findChildren(FormBuilder):
        for _, box in form._editors.values():
            assert form.layout().labelForField(box).toolTip() == box.toolTip()
    advanced.close()
    stage.close()


def test_hover_help_tracks_units_and_new_rows(window):
    wall = window.stack.widget(5)
    height = wall.form._editors["height"][1]
    assert "(m)" in height.toolTip()
    wall.form.apply_values({"units": "US"})
    assert "(ft)" in height.toolTip()
    spt = window.spt
    spt._add_boring()
    spt._insert(spt.table, [5, 8, 1])
    for col in range(spt.table.columnCount()):
        tip = spt.table.horizontalHeaderItem(col).toolTip()
        assert tip and spt.table.item(0, col).toolTip() == tip


def test_volume_stage_editor(window, app):
    from gui.volume_dialog import VolumeDialog
    dialog = VolumeDialog(window.stack.widget(window.stack.count()-1))
    dialog.solve()
    assert len(dialog.states) == 3
    assert dialog.stage.currentText() == 'Footing'
    for i in range(dialog.component.count()):
        dialog.component.setCurrentIndex(i)
        app.processEvents()
    dialog.tables['loads'].item(0, 6).setText('600')
    assert not dialog.states
    dialog.preview()
    assert dialog.prepared[-1][-1]['load'][:, 2].sum() == pytest.approx(-1084800)
    dialog.close()


def test_one_workspace_roundtrip(window, app, tmp_path, monkeypatch):
    from gui.qt import QtWidgets
    from gui.site_project import read_project

    def fail(*args):
        pytest.fail(str(args[2]))

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", fail)
    w = window
    ed = w.editor
    before = deepcopy(ed.site)
    canvas = ed.canvas
    w.mesh_btn.click()
    assert len(canvas.preview_mesh.cells) > 0
    w.solve_btn.click()
    assert ed.results.currentData() == "analysis.settlement"
    assert canvas.preview_mesh is None
    for key, result in [("3D", "SolidPanel"), ("LEM3", "LEM3DPanel"), ("LEM", "SlopePanel")]:
        w.modes[key].click()
        app.processEvents()
        assert w.stack.currentWidget().run_btn.isEnabled()
        assert ed.viewport.currentWidget() is (ed.preview if key == "3D" else canvas)
        w.solve_btn.click()
        app.processEvents()
        assert ed.results.currentData() == result
        assert w.stack.currentWidget().results.toPlainText()
        assert ed.site == before and ed.canvas is canvas
    assert "slip" in canvas.result
    path = tmp_path / "shared.geo.json"
    w.save_to(path)
    w.replace(read_project(path), path)
    panels = ed.archive[0]["panels"]
    for key, table in (("SolidPanel", "tetrahedra"), ("LEM3DPanel", "columns"), ("SlopePanel", "slices")):
        review = panels[key]["review"]
        assert review["settings"] and review["tables"][table][1]
        if key != "SlopePanel":
            assert review["plot"]
    for mode in ("3D", "LEM3", "LEM", "2D"):
        w.modes[mode].click()
        assert {"SlopePanel", "SolidPanel", "LEM3DPanel", "analysis.settlement"} <= ed.overlays.keys()
    assert ed.results.currentData() == "analysis.settlement"
    w.mesh_btn.click()
    ed.edit_layer("name", "Edited fill")
    assert canvas.preview_mesh is None and not ed.overlays


def test_contextual_checks_and_stage_switch(window, app):
    w = window
    ed = w.editor
    w.modes["LEM"].click()
    assert w.mesh_btn.isHidden() and w.fem_task.isHidden()
    assert "Piles" not in [a.text() for a in w.check_menu.actions()]
    w.modes["2D"].click()
    piles = next(a.menu() for a in w.check_menu.actions() if a.text() == "Piles")
    piles.actions()[0].trigger()
    assert w.solve_btn.text() == "Run check"
    assert not w.stack.currentWidget().run_btn.isEnabled()
    w.model_btn.click()
    ed.new_stage()
    w.modes["3D"].click()
    ed.change_stage(0)
    app.processEvents()
    assert ed.viewport.currentWidget() is ed.canvas
    assert w.stack.currentWidget().site["ground"] == ed.site["ground"]
    assert w.mode == "3D"


def test_lem3d_support_rows_use_site_limits(app):
    from gui.panels.lem3d_panel import LEM3DPanel, supports

    site = initial_site()
    site["enabled"].update(pile=True, anchor=True, wall=True)
    site["anchor"]["pullout"] = 12500
    site["pile"]["moment_limit"] = 30000
    panel = LEM3DPanel()
    v = panel.form.values()
    rows = supports(site, v)
    assert max(rows.tensile) == 12500
    assert max(rows.moment) == 30000
    assert sum(rows.tensile > 0) == int(v["span3"] / site["anchor"]["spacing"])
    assert sum(rows.moment > 0) == int(v["span3"] / site["pile"]["spacing"])
    panel.close()
