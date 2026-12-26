"""Independent patch, constitutive, consolidation, construction and UI checks."""

import json
import os

import numpy as np
import pytest

from gui import cad, stages
from gui.site_model import initial_site
from section_fem import SoilLaw, frame


def column():
    s = initial_site(False)
    s.update(x=[0, 10], ground=[10, 10], water=[10, 10], borings={"B-1": 5})
    s["layers"][0].update(bottom=[0, 0], k=0.001, E=200.0, nu=0.25, ss=0.00001)
    s["analysis"].update(mesh=16, steps=1)
    return s


def uniform(s, q):
    s["conditions"] = [{"kind": "load", "left": 0, "right": 10, "value": q, "end": q}]


def test_confined_elastic_patch_and_unloading():
    s = column()
    s["analysis"]["coupled"] = False
    cad.advance(s)
    uniform(s, 1000)
    cad.advance(s)
    uniform(s, 0)
    base, loaded, unloaded = stages.run(s)
    # Constrained modulus E(1-v)/((1+v)(1-2v)) = 240,000 psf.
    assert max(loaded["fields"]["settlement"]) == pytest.approx(
        12 * 10 * 1000 / 240000, abs=1e-8
    )
    assert np.max(np.abs(loaded["fields"]["lateral"])) < 1e-8
    assert np.allclose(
        np.subtract(loaded["fields"]["vertical"], base["fields"]["vertical"]), 1000
    )
    assert np.max(np.abs(unloaded["fields"]["settlement"])) < 1e-8
    assert np.allclose(unloaded["fields"]["vertical"], base["fields"]["vertical"])


def test_biot_single_drainage_series_and_dissipation():
    s = column()
    s["analysis"]["mesh"] = 30
    cad.advance(s)
    uniform(s, 1000)
    s["analysis"]["days"] = 0.001
    for t in (1, 10, 1000):
        cad.advance(s)
        s["analysis"].update(days=t, steps=10)
    _, fast, day, hold, final = stages.run(s)
    cv = 0.001 / (62.4 / 240000 + 0.00001)
    B = 1 / (1 + 240000 * 0.00001 / 62.4)

    def analytical(time):
        wave = np.arange(1, 1000, 2) * np.pi / 2
        f = wave**2 * cv / 100
        decay = np.exp(-f * (time - 0.001)) * (-np.expm1(-f * 0.001)) / (f * 0.001)
        return 0.5 * (1 - B * (2 * decay / wave**2).sum()), 1000 * B * (
            2 * decay * np.sin(wave) / wave
        ).sum()

    assert max(fast["fields"]["excess"]) < 1000
    for t, r, tolerance in (
        (0.001, fast, 0.06),
        (1.001, day, 0.012),
        (11.001, hold, 0.045),
    ):
        ref_s, ref_p = analytical(t)
        y = np.array(r["nodes"])[:, 1]
        assert np.mean(np.array(r["fields"]["excess"])[y == 0]) == pytest.approx(
            ref_p, rel=tolerance
        )
        assert np.mean(np.array(r["fields"]["settlement"])[y == 10]) == pytest.approx(
            ref_s, rel=tolerance
        )
    assert max(final["fields"]["excess"]) < 0.001
    assert max(final["fields"]["settlement"]) == pytest.approx(0.5, abs=1e-6)


def test_local_plastic_return_and_tangent():
    law = SoilLaw(*[np.array([v]) for v in (200000, 0.3, 25, 100)], True)
    start = np.array([[-800.0, -800.0, -800.0, 0]])
    strain = np.array([[0.0, 0, 0, 0.025]])
    stress, D, dl = law.update(start, strain)
    p = stress[0, :3].mean()
    q = np.sqrt(3) * abs(stress[0, 3])
    assert dl[0] > 0 and q + law.a[0] * p == pytest.approx(law.b[0])
    for k in range(4):
        d = np.eye(4)[[k]] * 1e-7
        diff = (
            law.update(start, strain + d)[0] - law.update(start, strain - d)[0]
        ) / 2e-7
        assert D[0, :, k] == pytest.approx(diff[0], abs=1e-4)
    # Hydrostatic tension returns to the cone tip.
    tip, _, _ = law.update(start, np.array([[0.1, 0.1, 0.1, 0]]))
    assert np.allclose(tip[0, :3], law.b / law.a)


def test_frame_rigid_modes_axial_and_bending():
    K = frame(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), 2000, 100)
    assert np.allclose(K @ [3, 1, 3, 2, 3, 3], 0)
    assert K @ [0, 0, 0.01, 0, 0.02, 0] == pytest.approx([-20, 0, 0, 0, 20, 0])
    # Simply supported center force P=48EI*d/L^3.
    assert K[3, 3] == pytest.approx(48 * 100 / 8)


def test_structure_load_transfer_activation_and_carry():
    s = column()
    s["analysis"].update(coupled=False)
    s["enabled"]["pile"] = True
    s["pile"].update(x=5, length=7, shear=1800, spacing=5)
    cad.advance(s)
    r, hold = stages.run(s)
    forces = np.array(r["actions"]["pile"]["forces"])
    assert np.abs(forces).max() > 1
    assert np.allclose(forces.sum(axis=0), 0, atol=1e-6)
    assert np.allclose(r["fields"]["lateral"], hold["fields"]["lateral"])
    assert np.allclose(hold["actions"]["pile"]["forces"], forces)
    for part in stages.sections(s):
        part["analysis"]["interaction"] = False
    bare = stages.run(s)[-1]
    assert max(bare["fields"]["lateral"]) > max(r["fields"]["lateral"])
    assert bare["actions"] == {}


def test_hydraulic_stages_retain_head_across_transient_steps():
    s = column()
    s["conditions"] = [{"kind": "head", "left": 0, "right": 10, "value": 11, "end": 0}]
    s["analysis"].update(flow="steady")
    cad.advance(s)
    s["conditions"][0]["value"] = 10
    s["analysis"].update(flow="transient", days=0.001)
    steady, step = stages.run(s, True)
    assert np.allclose(steady["fields"]["head"], 11)
    assert 10 < max(step["fields"]["head"]) <= 11.00001
    assert step["balance"] < 1e-6
    s["conditions"] = []
    with pytest.raises(ValueError, match="fixed head"):
        stages.run(s, True)


def test_excavation_and_material_change():
    s = column()
    s["analysis"]["coupled"] = False
    cad.advance(s)
    s["ground"] = [8, 8]
    s["water"] = [8, 8]
    records = stages.run(s)
    assert min(records[-1]["fields"]["step"]) < 0
    assert "interpolated" in " ".join(records[-1]["warnings"])
    assert np.isfinite(records[-1]["fields"]["vertical"]).all()


def test_archived_fields_overlays_and_invalidation(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from gui.main_window import MainWindow, QtWidgets, read_project
    from gui.stage_dialog import StageDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    w.show()
    app.processEvents()
    try:
        ed = w.editor
        ed.new_stage()
        ed.select_object("footing")
        ed.enabled.click()
        ed.edit_object("q", 4000)
        w.nav.setCurrentRow(2)
        w.stack.currentWidget().on_run()
        w.nav.setCurrentRow(0)
        dlg = StageDialog(ed)
        dlg.calculate(False)
        dlg.view()
        app.processEvents()
        assert ed.canvas.result["field"] == "settlement"
        saved = tmp_path / "results.geo.json"
        w.save_to(saved)
        w.replace(read_project(saved))
        assert "BearingPanel" in ed.archive[1]["panels"]
        assert ed.results.findData("analysis.settlement") > 0
        ed.change_stage(0)
        assert "analysis" in ed.archive[0]
        ed.change_stage(1)
        ed.edit_object("q", 4500)
        assert "analysis" in ed.archive[0] and not ed.archive[1]["panels"]
        assert "analysis" not in ed.archive[1]
        ed.change_stage(0)
        ed.edit_layer("phi", 30.0)
        assert not any("analysis" in r for r in ed.archive)
        d = json.loads(saved.read_text())
        d["results"][1]["analysis"]["cells"][0][0] = -1
        saved.write_text(json.dumps(d))
        with pytest.raises(ValueError, match="triangle"):
            read_project(saved)
    finally:
        w.dirty = False
        w.overrides.clear()
        w.close()
        w.deleteLater()
        app.processEvents()
