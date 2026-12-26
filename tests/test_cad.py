"""CAD geometry, solver transfer, project integrity and graphical interaction."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from gui import cad
from gui.site_model import Column, analysis_inputs, initial_site, lines, validate
from gui.site_results import darcy, slope_overlay
from slope_stability import BishopSimplifiedMethod
from soil_regions import intervals, validate_polygon


def test_concave_lens_column_overlap_and_stresses():
    s = initial_site()
    points = [
        [32, 4],
        [56, 4],
        [56, 8],
        [39, 8],
        [39, 12],
        [56, 12],
        [56, 16],
        [32, 16],
    ]
    validate_polygon(points)
    assert list(intervals(points, 45)) == [(4, 8), (12, 16)]
    s["regions"] = [{"material": 2, "points": points}]
    validate(s)
    col = Column(s, 45)
    assert col.depths == [0, 14, 16, 20, 24, 28, 29, 51]
    assert col.column.stresses(29)[0] == pytest.approx(
        10 * 115 + 4 * 125 + 7 * 120 + 8 * 132
    )
    s["regions"].append({"material": 0, "points": [[43, 4], [50, 4], [50, 8], [43, 8]]})
    assert Column(s, 45).material(26)["name"] == "Sandy fill"
    s["pile"]["x"] = 45
    s["enabled"]["pile"] = True
    _, layers, _ = analysis_inputs(s, "PileCapacityPanel")
    assert layers[2]["phi"] == 38 and layers[4]["phi"] == 32


def test_regions_are_simple_inside_section():
    s = initial_site()
    for pts in [
        [[12, 10], [18, 18], [18, 12], [12, 18]],
        [[0, 0], [8, 6], [4, 3]],
        [[0, 22], [65, 42], [65, 3]],
        [[0, -20], [5, 0], [8, 0]],
    ]:
        s["regions"] = [{"material": 1, "points": pts}]
        with pytest.raises(ValueError):
            validate(s)


def test_transformed_region_load_pond_and_slices():
    s = initial_site()
    s["regions"] = [{"material": 2, "points": [[41, 5], [49, 5], [49, 15], [41, 15]]}]
    s["conditions"] = [
        {"kind": "load", "left": 40, "right": 54, "value": 100, "end": 200},
        {"kind": "pond", "left": 0, "right": 10, "value": 24, "end": 0},
    ]
    cad.duplicate(s, "strip")
    _, adv, _ = analysis_inputs(s, "SlopePanel")
    assert len(adv["surcharges"]) == 3
    m = BishopSimplifiedMethod(20, 26, **adv)
    assert m._layer_at(-12, 20)["phi"] == 38
    assert m._column_weight(20, -22, 10, 1) == pytest.approx(
        10 * 115 + 4 * 125 + 5 * 120 + 13 * 132
    )
    assert m.ponds == [(-25, -15, 2)]
    for row in lines(s):
        row.reverse()
    _, rev, _ = analysis_inputs(s, "SlopePanel")
    assert rev["surcharges"][-1] == (36, 50, 200, 100)
    assert rev["regions"][0]["points"][0] == [49, -17]
    path = slope_overlay(
        s,
        {
            "x_entry": 36,
            "x_exit": 50,
            "path": [[36, 2], [42, 0], [50, 4]],
            "slices": [],
            "FS": 1.12,
        },
    )
    assert path["slip"][0] == (54, 24)
    assert (48, 22) in path["slip"]


def test_instance_targets_and_anchored_wall():
    s = initial_site()
    s["enabled"].update(wall=True, anchor=True)
    for k in ("wall", "footing", "pile"):
        key = cad.duplicate(s, k)
        assert cad.target(s, k) == key
    s["anchor:2"]["length"] = 42
    s["footing:2"]["width"] = 14
    s["pile:2"]["length"] = 65
    assert analysis_inputs(s, "TiebackPanel")[0]["bond_length"] == 42
    assert analysis_inputs(s, "BearingPanel")[0]["foundation_width"] == 14
    assert analysis_inputs(s, "LateralPilePanel")[0]["pile_length"] == 65
    cad.remove_copy(s, "wall:2")
    assert "anchor:2" not in s
    assert analysis_inputs(s, "TiebackPanel")[0]["bond_length"] == 16


def test_flow_saturated_flat_constant_head_and_balance():
    s = initial_site(False)
    with pytest.raises(ValueError, match="fixed head"):
        darcy(s)
    s["conditions"] = [{"kind": "head", "left": 0, "right": 10, "value": 40, "end": 0}]
    _mesh, h = darcy(s, 30)["flow"]
    assert np.allclose(h, 40)
    s["conditions"].append(
        {"kind": "flux", "left": 30, "right": 80, "value": 0.1, "end": 0}
    )
    data = darcy(s, 30)
    assert data["flow"][1].max() > 40 and abs(data["imbalance"]) < 1e-8
    s["conditions"].append(
        {"kind": "head", "left": 5, "right": 16, "value": 45, "end": 0}
    )
    with pytest.raises(ValueError, match="overlapping"):
        validate(s)


@pytest.fixture
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from gui.main_window import MainWindow, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    w.show()
    app.processEvents()
    yield w, app
    w.dirty = False
    w.overrides.clear()
    w.close()
    w.deleteLater()
    app.processEvents()


def test_stages_and_v1_migration(window, tmp_path):
    from gui.site_project import read_project

    w, _app = window
    data = read_project(Path(__file__).parents[1] / "examples/sites/Terrace.geo.json")
    assert data["version"] == 2 and data["site"] == initial_site()
    w.replace(data)
    w.spt._add_boring()
    ed = w.editor
    ed.new_stage()
    ed.select_object("footing")
    ed.duplicate_btn.click()
    ed.edit_object("width", 13)
    w.spt._add_boring()
    ed.change_stage(0)
    assert "footing:2" not in ed.site and "B-2" in ed.site["borings"]
    path = tmp_path / "stage.geo.json"
    w.save_to(path)
    w.replace(read_project(path))
    ed.change_stage(1)
    assert ed.site["footing:2"]["width"] == 13
    w.nav.setCurrentRow(2)
    p = w.stack.currentWidget()
    assert p.form.values()["foundation_width"] == 13
    p.on_run()
    assert ed.canvas.result["at"][0] == ed.site["footing:2"]["x"]
    w.view_button.click()
    assert w.stack.currentWidget() is ed
    ed.change_stage(0)
    assert ed.canvas.result is None
    d = json.loads(path.read_text())
    d["site"]["stages"][1]["state"]["footing:2"]["width"] = -1
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        read_project(path)


def test_mouse_drawing_dragging_boundary_and_flow(window):
    from PyQt6.QtTest import QTest

    from gui.qt import Qt

    w, app = window
    ed = w.editor
    c = ed.canvas
    left = Qt.MouseButton.LeftButton

    def click(x, y):
        app.processEvents()
        QTest.mouseClick(c, left, pos=c.pt(x, y).toPoint())
        app.processEvents()

    ed.add_material()
    ed.tools.buttons()[2].click()
    for x, y in [(10, 5), (24, 5), (22, 10), (10, 5)]:
        click(x, y)
    assert ed.site["regions"][0]["material"] == 3
    pos = c.pt(10, 5).toPoint()
    end = c.pt(9, 4).toPoint()
    QTest.mousePress(c, left, pos=pos)
    QTest.mouseMove(c, end)
    QTest.mouseRelease(c, left, pos=end)
    assert ed.site["regions"][0]["points"][0] == [9, 4]
    ed.undo.click()
    assert ed.site["regions"][0]["points"][0] == [10, 5]
    ed.bc_button.click()
    ed.bc_type.setCurrentIndex(ed.bc_type.findData("head"))
    click(2, 25)
    click(12, 22)
    assert ed.site["conditions"][0]["left"] == 2
    ed.points.item(2, 1).setText("50")
    ed.solve_flow()
    app.processEvents()
    assert np.allclose(c.result["flow"][1], 50)
    QTest.mouseMove(c, c.pt(40, 15).toPoint())
    assert "H 50.00" in ed.coords.text()
    ed.erase()
    assert not ed.site["conditions"] and not c.result
