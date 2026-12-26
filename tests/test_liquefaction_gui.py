"""Exercise real Qt inputs and the plotted results without opening a display."""
import os
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    pytest.importorskip("matplotlib")
    from gui.qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_shared_settings_csv_and_boring_edits(app, tmp_path):
    from gui.panels.liquefaction_panel import LiquefactionPanel
    from gui.panels.spt_panel import SPTPanel
    window = SimpleNamespace(borings_data={})
    spt = SPTPanel(window)
    spt._add_boring()
    for row in [(5, 8, 1), (10, 12, 1), (15, 18, 1), (20, 25, 4), (25, 30, 4)]:
        spt._insert(spt.table, row)
    spt.table.item(0, 3).setText("16")
    spt.table.item(0, 4).setText("0.8")
    spt.params._editors["gwt_depth"][1].setValue(3)
    spt._insert(spt.layer_table, [0, 115])
    spt._insert(spt.layer_table, [3, 125])
    panel = LiquefactionPanel(window)
    panel._refresh_borings()
    result, _ = panel.compute(panel.form.values())
    r = result["rows"][0]
    assert r["FC_pct"] == 16
    assert r["sigma_v_psf"] == 3*115+2*125
    assert result["gwt_depth_ft"] == 3
    assert window.borings_data["B-1"]["n60_values"][0] == pytest.approx(8*.8/.6*.8)
    csv = tmp_path / "test.csv"
    csv.write_text("depth_ft,tau_max_psf,sigma_v_eff_psf\n5,80,500\n25,120,1750\n")
    panel.load_csv(csv)
    panel.on_run()
    assert "0.104" in panel.results.toPlainText()
    assert "imported" in panel.canvas.figure.axes[0].get_title()
    panel.clear_btn.click()
    assert panel.profile is None
    panel.load_csv(csv)
    spt.table.item(0, 3).setText("150")
    assert "B-1" not in window.borings_data
    panel._refresh_borings()
    assert panel.profile is None and panel.results.toPlainText() == ""
    spt.table.item(0, 3).setText("16")
    spt._add_boring()
    spt._insert(spt.table, [12, 8, 2])
    assert not window.borings_data["B-2"]["unit_weight_layers"]
    spt.boring_combo.setCurrentText("B-1")
    assert spt.table.item(0, 3).text() == "16"
    assert spt.layer_table.rowCount() == 2
    panel._refresh_borings()
    panel.load_csv(csv)
    panel.boring_combo.setCurrentText("B-2")
    assert panel.profile is None
    spt.close()
    panel.close()


def test_all_excluded_omits_minimum_and_markers(app):
    from gui.panels.liquefaction_panel import LiquefactionPanel
    from soil_properties import store_n_values
    entry = store_n_values(dict(depths=[2, 7, 11], n_values=[2, 60, 15], soil_types=[2, 2, 6]))
    panel = LiquefactionPanel(SimpleNamespace(borings_data={"test": entry}))
    panel._refresh_borings()
    panel.on_run()
    output = panel.results.toPlainText()
    assert "0 calculated, 3 excluded" in output
    assert "Minimum FS" not in output and "99.00" not in output
    ax = panel.canvas.figure.axes[0]
    assert all(line.get_marker() != "o" for line in ax.lines)
    assert any("No calculated" in label.get_text() for label in ax.texts)
    panel.close()
