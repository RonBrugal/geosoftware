"""Numerical and end-to-end checks for advanced section analysis."""

import numpy as np
import pytest

from fem_contact import traction
from gui import cad, stages, result_store
from gui.site_model import initial_site, validate
from gui.site_results import section_mesh
from mohr_coulomb import MohrCoulomb
from section_fem import interpolation, strain_matrix


def column():
    s = initial_site(False)
    s.update(x=[0, 20], ground=[10, 10], water=[0, 0], borings={"B-1": 5})
    s["layers"][0].update(
        bottom=[0, 0], nu=0.25, E=200, c=200, phi=30, gamma=120, sat=130
    )
    s["analysis"].update(order=2, mesh=16, coupled=False, steps=1)
    return s


def load(s, q, left=0, right=20):
    s["conditions"] = [dict(kind="load", left=left, right=right, value=q, end=q)]


def slope():
    # RS2 slope stability verification Part II, Pruska 56-2.
    s = column()
    s.update(x=[0, 15, 25, 40], ground=[8, 8, 15, 15], water=[-1] * 4)
    # Similarity scaling with H=7 ft. Preserve c/(gamma H), E/(gamma H).
    s["layers"][0].update(
        bottom=[0] * 4,
        phi=10,
        nu=0.35,
        c=5 * 6.3659,
        gamma=18 * 6.3659,
        sat=18 * 6.3659,
        E=5000 * 6.3659 / 1000,
    )
    s["analysis"].update(plastic="mc", iterations=160, tolerance=0.07)
    return s


def test_mc_pure_shear_and_tensile_cutoff():
    zero = np.zeros((1, 4))
    law = MohrCoulomb(200000.0, 0.25, 0.0, 100.0, 0.0, 200.0)
    sig, _, dl = law.update(zero, np.array([[0.0, 0.0, 0.0, 0.01]]))
    assert sig[0] == pytest.approx([0, 0, 0, 100])
    assert dl[0] > 0
    sig, _, _ = law.update(zero, np.array([[0.01, 0.01, 0.01, 0]]))
    assert sig[0] == pytest.approx([200, 200, 200, 0])
    with pytest.raises(ValueError, match="dilation"):
        MohrCoulomb(1, 0.3, 10, 1, 15, 0)


def test_mc_edges_caps_and_consistent_tangent():
    strains = np.random.default_rng(321).normal(0, 0.005, (200, 4))
    start = np.zeros_like(strains)
    law = MohrCoulomb(np.full(len(start), 200000), 0.25, 30, 150, 7, 50)
    sig, D, _ = law.update(start, strains)
    xx, yy, zz, xy = sig.T
    r = np.hypot((xx - yy) / 2, xy)
    hi = np.maximum((xx + yy) / 2 + r, zz)
    lo = np.minimum((xx + yy) / 2 - r, zz)
    assert hi.max() <= 50 + 1e-7
    assert np.max(1.5 * hi - 0.5 * lo) <= 300 * np.cos(np.pi / 6) + 1e-7
    assert np.allclose(law.update(start, strains, tangent=False)[0], sig)
    for k in range(4):
        d = np.eye(4)[k] * 1e-8
        diff = (
            law.update(start, strains + d)[0] - law.update(start, strains - d)[0]
        ) / 2e-8
        assert np.allclose(D[:, :, k], diff, atol=0.001)
    assert not np.allclose(D, D.transpose(0, 2, 1))


def test_quadratic_reproduction_and_conforming_refinement():
    s = column()
    mesh, _, _ = section_mesh(s, 16, order=2, refinements=[np.array([0, 5, 10])])
    x, y = mesh.xy.T
    u = np.column_stack((x * x + 2 * x * y, y * y))
    e = np.einsum(
        "eij,ej->ei", strain_matrix(mesh.grad), u[mesh.mechanical].reshape(-1, 12)
    )
    a, b = mesh.qpoints.T
    assert np.allclose(e, np.column_stack((2 * a + 2 * b, 2 * b, 0 * b, 2 * a)))
    assert np.allclose(interpolation(mesh, mesh.qpoints) @ u[:, 0], a * a + 2 * a * b)
    assert mesh.area.sum() == pytest.approx(200.0)
    assert np.allclose(
        mesh.coupling.sum(axis=2).reshape(-1, 4, 12).sum(1),
        (strain_matrix(mesh.grad)[:, :2, :].sum(1) * mesh.area[:, None])
        .reshape(-1, 4, 12)
        .sum(1),
    )
    load(s, 1000, left=3, right=9)
    f = stages.surface_load(s, mesh).reshape(-1, 2)
    assert f[:, 1].sum() == pytest.approx(-6000)
    assert f[:, 1] @ x == pytest.approx(-36000)


def test_ko_gravity_zero_and_supports():
    s = column()
    s["analysis"].update(initial="k0", k0=0.55)
    fields = stages.run(s)[0]["fields"]
    assert np.allclose(
        fields["horizontal"], 0.55 * np.array(fields["vertical"]), atol=1e-7
    )
    s["analysis"].update(initial="zero", weight=False, base="y")
    load(s, 1000)
    r = stages.run(s)[0]
    assert max(r["fields"]["settlement"]) == pytest.approx(0.5)
    assert np.allclose(r["fields"]["vertical"], 1000)
    s["analysis"].update(left="free", right="free")
    with pytest.raises(ValueError, match="rigid body"):
        stages.run(s)


def test_adaptive_pass_restarts_from_previous_stage():
    s = column()
    load(s, 1000, 8, 12)
    base = stages.run(s)[0]
    s["analysis"]["adapt"] = 2
    r = stages.run(s)[0]
    assert len(r["cells"]) > len(base["cells"])
    assert max(r["fields"]["settlement"]) == pytest.approx(
        max(base["fields"]["settlement"]), rel=0.12
    )
    result_store.validate_record(r)


def test_biot_drainage_and_load_ramp():
    s = column()
    s.update(water=[10] * 2)
    s["layers"][0].update(k=0.0001, ss=1e-5)
    s["analysis"].update(coupled=True, drain="sealed", ramp=0, steps=3)
    load(s, 1000)
    r = stages.run(s)[0]
    assert np.allclose(
        r["fields"]["excess"], 1000 / (1 + 240000 * 1e-5 / 62.4), rtol=0.001
    )
    s["analysis"].update(drain="both", ramp=1)
    r = stages.run(s)[0]
    y = np.array(r["nodes"])[:, 1]
    assert np.allclose(np.array(r["fields"]["excess"])[(y == 0) | (y == 10)], 0)
    assert r["history"][0][4] < r["history"][-1][4]


def test_interface_opening_slip_and_unloading():
    rel = np.array([[0.1, -0.01], [0.1, 0.02], [0.0, -0.01]])
    t, D, slip, gap = traction(rel, np.zeros(3), 10000, 2000, 0.3, 5)
    assert np.allclose(t, [[35, -100], [0, 0], [0, -100]])
    assert D[0, 0, 1] == pytest.approx(-3000.0)
    assert gap[1] == pytest.approx(0.02)
    assert slip[0] == pytest.approx(0.0825)
    rel[0, 0] = slip[0]
    assert traction(rel, slip, 10000, 2000, 0.3, 5)[0][0, 0] == pytest.approx(0.0)


def test_contact_beam_equilibrium_and_history():
    s = column()
    s["enabled"]["footing"] = True
    s["footing"].update(x=10, depth=0, q=1000, width=8, friction=10)
    s["analysis"].update(interaction="contact", steps=4)
    cad.advance(s)
    r, n = stages.run(s)
    contact = r["actions"]["footing"]["contact"]
    shear, normal = np.array(contact["tractions_psf"]).T
    assert max(abs(shear) + normal * np.tan(np.radians(10))) < 1e-6
    assert (normal.sum() - 0.5 * (normal[0] + normal[-1])) * 8 / (
        len(normal) - 1
    ) == pytest.approx(-8000, rel=1e-6)
    assert np.allclose(r["fields"]["settlement"], n["fields"]["settlement"])
    assert np.allclose(
        n["actions"]["footing"]["contact"]["slip_in"], contact["slip_in"]
    )
    result_store.validate_record(n)


def test_anchor_reaches_pullout_capacity():
    s = column()
    s["enabled"].update(wall=True, anchor=True)
    s["wall"].update(x=10, height=8)
    s["anchor"].update(length=6, pullout=10)
    s["analysis"].update(interaction="contact", steps=4, order=1)
    load(s, 1000, left=10)
    r = stages.run(s)[0]
    a = r["actions"]["anchor"]
    assert a["pullout_in"] > 0
    assert np.linalg.norm(a["forces"][1]) == pytest.approx(10 / s["anchor"]["spacing"])
    assert max(r["actions"]["wall"]["contact"]["gap_in"]) > 0


def test_strength_reduction_below_unity_and_overlay():
    s = slope()
    r = stages.run(s, safety=True)[0]
    result_store.validate_record(r)
    info = r["ssr"]
    assert info["lower"] < info["factor"] < info["upper"] < 1.0
    assert info["factor"] == pytest.approx(0.67, abs=0.1)
    assert max(r["fields"]["mechanism"]) > 0
    assert result_store.display(r, "mechanism")["cellwise"]
    assert "Equilibrium" in result_store.report(dict(safety=r, panels={}))


def test_unloaded_has_no_false_safety_factor():
    s = column()
    s["analysis"].update(weight=False, initial="zero")
    r = stages.run(s, safety=True)[0]
    assert r["ssr"]["factor"] is None
    assert r["ssr"]["upper"] is None
    assert "unresolved" in result_store.display(r, "movement")["label"]


def test_stage_controls_and_ssr_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from gui.main_window import MainWindow, QtWidgets, read_project
    from gui.stage_dialog import StageDialog, Advanced
    from pathlib import Path

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    try:
        w.replace(
            read_project(
                Path(__file__).parents[1] / "examples/sites/SSR-slope.geo.json"
            )
        )
        ed = w.editor
        dlg = StageDialog(ed)
        assert dlg.rows[0]["plastic"].currentData() == "mc"
        config = Advanced(dlg, dlg.advanced[0], True)
        assert config.values()["order"] == 2
        config.controls["iterations"].setValue(160)
        config.controls["tolerance"].setValue(0.07)
        dlg.advanced[0].update(config.values())

        def fail(*args):
            pytest.fail(str(args[-1]))

        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", fail)
        dlg.calculate(False, True)
        assert dlg.field.currentData() == "safety.mechanism"
        dlg.view()
        assert ed.canvas.result["field"] == "mechanism"
        path = tmp_path / "advanced.geo.json"
        w.save_to(path)
        w.replace(read_project(path))
        assert ed.results.findData("safety.mechanism") > 0
        ed.edit_layer("dilation", 1.0)
        assert "safety" not in ed.archive[0]
    finally:
        w.dirty = False
        w.overrides.clear()
        w.close()
        w.deleteLater()
        app.processEvents()
