"""Calculation review covers the actual project, including partial stage records."""

import csv
import io
import json
import os
from copy import deepcopy
from zipfile import ZipFile

import pytest

from gui import cad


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


def text(book):
    return "\n".join(op[3] for page in book.pages for op in page if op[0] == "text")


def test_model_only_and_project_identity(window, tmp_path, monkeypatch):
    from gui.report_dialog import ReportDialog
    from gui.site_project import read_project

    site = deepcopy(window.editor.site)

    def examine(dialog):
        assert "No stored results" in text(dialog.book)
        dialog.details["client"].setText("Geotech & Co.")
        dialog.details["notes"].setPlainText("Check <foundation> " + "W" * 240)
        dialog.paper.setCurrentIndex(1)
        dialog.controls["all_soil"].setChecked(True)
        dialog.export(tmp_path / "review.pdf")
        assert (tmp_path / "review.pdf").read_bytes().startswith(b"%PDF-")
        assert "Geotech & Co." in text(dialog.book) and "Extended material" in text(
            dialog.book
        )
        dialog.remember()

    monkeypatch.setattr(ReportDialog, "exec", examine)
    window.report_btn.click()
    assert window.editor.site == site and window.dirty
    path = tmp_path / "site.geo.json"
    window.save_to(path)
    data = read_project(path)
    assert data["report"]["client"] == "Geotech & Co."
    window.replace(data)
    assert window.project_snapshot()["report"] == data["report"]
    data.pop("report")
    window.replace(data)
    assert not window.report_details


def test_stages_archive_and_csv(window, tmp_path):
    from gui import result_store
    from gui.qt import Qt
    from gui.report_dialog import ReportDialog
    from gui.site_project import read_project

    site = deepcopy(window.editor.site)
    cad.advance(site)
    site["stages"][1]["name"] = "New construction"
    site["conditions"] = [
        {"kind": "head", "left": 25, "right": 45, "value": 19, "end": 0}
    ]
    site["regions"] = [{"material": 0, "points": [[5, 20], [15, 20], [10, 18]]}]
    window.editor.commit(site)
    d = window.project_snapshot()
    r = d["results"][1]
    r["hydraulic"] = {
        "fields": {"head": [1.0, 3.0, 4.0], "psi": [1.0, 3.0, 3.0]},
        "nodes": [[0, 0], [1, 0], [0, 1]],
        "cells": [[0, 1, 2]],
        "warnings": ["Check boundary head."],
        "history": [[1, 1, 4, 0, 0]],
        "balance": 0.003,
        "residual": 0,
        "actions": {},
    }
    r["panels"]["BearingPanel"] = {
        "title": "Footing check",
        "overlay": {"label": "Ultimate bearing", "at": [15, 22]},
        "text": "Earlier calculation with no input capture",
    }
    result_store.validate_archive(d)
    dialog = ReportDialog(d, window)
    dialog.select(False)
    assert dialog.selected() == [1]
    path = tmp_path / "results.zip"
    dialog.export(path, True)
    contents = text(dialog.book)
    assert "Check boundary head" in contents
    assert "Original panel settings" in contents
    assert "Existing ground" not in contents
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert all(not k.startswith("stage-01") for k in z.namelist())
        assert z.read("Calculation review.pdf").startswith(b"%PDF-")
        nodes = csv.DictReader(
            io.StringIO(z.read("stage-02/hydraulic/nodes.csv").decode("utf-8-sig"))
        )
        assert list(nodes)[1]["head_ft"] == "3.0"
        model = tmp_path / "copy.geo.json"
        model.write_bytes(z.read("Model.geo.json"))
        assert read_project(model)["results"][1]["hydraulic"] == r["hydraulic"]
    dialog.stages.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert not dialog.ready() and not dialog.print_btn.isEnabled()
    dialog.select(True)
    assert dialog.ready() and "Existing ground" in text(dialog.book)
    dialog.reject()


def test_stale_and_unresolved_records(window, tmp_path):
    from gui.calculation_report import build_report
    from gui.report_data import write_package

    d = window.project_snapshot()
    d["results"][0]["safety"] = {
        "nodes": [[0, 0], [1, 0], [0, 1]],
        "cells": [[0, 1, 2]],
        "fields": {
            "mechanism": [0.1],
            "movement": [0, 0, 0.2],
            "head": [0.0, 0.0, 0.0],
            "psi": [0, 0, -1.0],
        },
        "ssr": {
            "factor": None,
            "lower": 1.0,
            "upper": None,
            "trials": [
                {
                    "factor": 1.3,
                    "status": "uncertain",
                    "iterations": 100,
                    "residual": 0.1,
                    "movement": 0.003,
                    "rate_ratio": 0.6,
                }
            ],
        },
        "history": [[1, 0, 0, 0, 0]],
        "balance": 0.0,
        "residual": 0.1,
        "warnings": ["Trial stalled."],
        "actions": {},
    }
    original = build_report(d, [0])
    assert "FS unresolved" in text(original) and "uncertain" in text(original)
    d["site"]["layers"][0]["phi"] += 1
    updated = build_report(d, [0])
    assert "Trial stalled" not in text(updated) and "No stored results" in text(updated)
    path = tmp_path / "snapshot.zip"
    write_package(path, d, [0], updated.pdf())
    with ZipFile(path) as z:
        assert "safety" not in json.loads(z.read("Model.geo.json"))["results"][0]
        assert "stage-01/safety/trials.csv" not in z.namelist()


def test_edits_discard_superseded_panel_report(window, app):
    site = deepcopy(window.editor.site)
    site["enabled"]["footing"] = True
    window.editor.commit(site)
    window.nav.setCurrentRow(window.panel_index("BearingPanel"))
    app.processEvents()
    window.solve_btn.click()
    p = window.stack.currentWidget()
    assert "BearingPanel" in window.project_snapshot()["results"][0]["panels"]
    item = window.editor.archive[0]["panels"]["BearingPanel"]
    assert item["review"]["settings"] and "plot" in item["review"]
    window.local_change(p)
    assert "BearingPanel" not in window.project_snapshot()["results"][0]["panels"]


def test_print_range_and_failed_export(window, tmp_path, monkeypatch):
    from gui import report_dialog
    from gui.qt import QtPrintSupport as P

    dialog = report_dialog.ReportDialog(window.project_snapshot(), window)
    device = P.QPrinter()
    device.setOutputFormat(P.QPrinter.OutputFormat.PdfFormat)
    device.setOutputFileName(str(tmp_path / "single.pdf"))
    dialog.book.print_to(device, 2, 2)
    assert (tmp_path / "single.pdf").read_bytes().startswith(b"%PDF-")

    def failure(*args):
        raise OSError("disk error")

    monkeypatch.setattr(report_dialog, "write_package", failure)
    dest = tmp_path / "preserve.zip"
    dest.write_bytes(b"original")
    with pytest.raises(OSError, match="disk error"):
        dialog.export(dest, True)
    assert dest.read_bytes() == b"original"
    dialog.reject()


def test_report_section_defaults_and_help(window):
    from gui.report_dialog import ReportDialog

    dialog = ReportDialog(window.project_snapshot(), window)
    assert {key for key, box in dialog.controls.items() if not box.isChecked()} == {
        "all_soil",
        "all_maps",
        "slices",
    }
    assert "inactive defaults" in dialog.controls["all_soil"].accessibleDescription()
    assert "slice geometry" in dialog.controls["slices"].accessibleDescription()
    dialog.close()


def test_archive_rejects_incomplete_slice_tables(window):
    from gui.result_store import validate_archive

    project = window.project_snapshot()
    panel = {
        "title": "Slope stability",
        "text": "Calculated",
        "overlay": {"label": "Critical slip"},
        "review": {
            "time": "2026-01-01",
            "note": "",
            "settings": [],
            "tables": {"slices": [["width_ft"], [[2.0]]]},
        },
    }
    project["results"][0]["panels"]["SlopePanel"] = panel
    with pytest.raises(ValueError, match="Missing slice table headings"):
        validate_archive(project)
