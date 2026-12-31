"""Versioned model documents and explicit calculator input transfers."""

import json
from copy import deepcopy
from pathlib import Path

from gui import cad, result_store
from gui.qt import QtCore
from gui.site_model import (
    ANALYSIS_OBJECT,
    analysis_inputs,
    number,
    selected_site,
    upgrade,
    validate,
)


def snapshot(site, spt, archive=None):
    d = {
        "version": 3,
        "units": "ft-pcf-psf",
        "site": deepcopy(site),
        "samples": deepcopy(spt._raw),
        "corrections": {
            k: v
            for k, v in spt.params.values().items()
            if k not in ("unit_weight", "gwt_depth")
        },
    }
    d["results"] = result_store.synchronize(d, archive or [])
    return d


def read_project(path):
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["version"] not in (1, 2, 3) or d["units"] != "ft-pcf-psf":
            raise ValueError("Unsupported project version or units.")
        if "report" in d:
            from gui.report_data import check_identity

            check_identity(d["report"])
        s = d["site"]
        if d["version"] == 1:
            if cad.defaults().keys() & s.keys():
                raise ValueError("Unexpected version 1 fields.")
            s.update(cad.defaults())
            for layer in s["layers"]:
                layer["k"] = 1.0
            d["version"] = 2
        # Before adding defaults, verify any stored basis against the original input.
        old_basis = list(result_store.signatures(d)) if d["version"] == 3 else []
        upgrade(s)
        if old_basis:
            for entry, old, new in zip(
                d["results"], old_basis, result_store.signatures(d)
            ):
                if entry.get("basis") == old:
                    entry["basis"] = new
        validate(s)
        if (
            not isinstance(d["samples"], dict)
            or d["samples"].keys() != s["borings"].keys()
        ):
            raise ValueError("Boring names and stations do not match.")
        for k, rows in d["samples"].items():
            if (
                not k.startswith("B-")
                or not isinstance(rows, list)
                or len(rows) > 10000
            ):
                raise ValueError("Invalid boring.")
            for r in rows:
                if (
                    not isinstance(r, list)
                    or len(r) != 5
                    or not all(isinstance(v, str) for v in r)
                ):
                    raise ValueError("Each SPT sample requires five cells.")
        limits = {
            "hammer_eff": (0.1, 1),
            "CB": (0.5, 1.5),
            "CS": (0.5, 1.5),
            "CR": (0.5, 1.5),
            "atm_pressure": (1, 5000),
        }
        if (
            not isinstance(d["corrections"], dict)
            or d["corrections"].keys() != limits.keys()
        ):
            raise ValueError("Missing or unexpected SPT correction.")
        for k, (lo, hi) in limits.items():
            number(d["corrections"][k], lo, hi, k)
        if d["version"] == 3:
            result_store.validate_archive(d)
        return d
    except (
        AttributeError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        RuntimeError,
        RecursionError,
    ) as e:
        raise ValueError("Invalid site project structure.") from e


def write_project(path, data):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    f = QtCore.QSaveFile(str(path))
    if (
        not f.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        or f.write(payload) != len(payload)
        or not f.commit()
    ):
        raise OSError(f.errorString())


def install_spt(spt, site, project):
    spt._loading = True
    combo = spt.boring_combo
    combo.blockSignals(True)
    try:
        spt._raw = deepcopy(project["samples"])
        spt._layers = {k: [] for k in spt._raw}
        combo.clear()
        combo.addItems(list(spt._raw))
        spt._prev_bid = combo.currentText()
        spt._load_table(spt._prev_bid)
        spt.params.apply_values(project["corrections"])
        spt.window_ref.borings_data.clear()
    finally:
        combo.blockSignals(False)
        spt._loading = False
    spt.link_site(site)


def transfer(panel, s):
    key = type(panel).__name__
    fields, extra, note = analysis_inputs(s, key)
    panel.form.apply_values(fields)
    if key in ("SolidPanel", "LEM3DPanel"):
        panel.site = extra
    elif key == "SlopePanel":
        panel.advanced = extra
        panel.region_colors = [
            cad.palette(s)[r["material"]]["color"] for r in s["regions"]
        ]
        panel.site_colors = [layer["color"] for layer in s["layers"]]
        panel.update_profile_fields()
        panel.advanced_button.setText("Advanced inputs active • Edit…")
    elif key == "PileCapacityPanel":
        panel.measured = extra
        panel.layers_button.setText(f"Edit measured layers ({len(extra)})…")
    elif key == "LateralPilePanel":
        editor = panel.editor
        editor.table.setRowCount(0)
        for i, lay in enumerate(extra):
            editor.add_row()
            combo = editor.table.cellWidget(i, 0)
            combo.setCurrentIndex(combo.findData(lay["model"]))
            for col, (name, _) in enumerate(editor.columns[1:], 1):
                editor.table.item(i, col).setText(str(lay.get(name, "")))
    elif key == "FootingSettlementPanel":
        panel.footing_site = selected_site(s)
    section = s["stages"][cad.stage_index(s)]["name"]
    kind = ANALYSIS_OBJECT.get(key)
    if kind:
        section += " · " + cad.title(cad.target(s, kind))
    return section + " · " + note
