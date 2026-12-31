"""Physical and numerical invariants of the displacement safety solver."""

import numpy as np
import pytest

from examples.verify_engine import column
from fem_reduction import adaptive_search, triangular_search
from fem_reinforcement import Reinforcement
from fem_trial import localization, yield_error
from gui import result_store, stages
from gui.site_results import section_mesh
from mohr_coulomb import MohrCoulomb

BLOCK = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])
CELLS = np.array([[0, 1, 2], [0, 2, 3]])
SOIL = {"E": 20000.0, "nu": 0.25, "c": 15.0, "phi": 20.0, "gamma": 18.0}
BAR = {
    "name": "grid",
    "points": [[2.0, 5.0], [12.0, 5.0]],
    "EA": 1000.0,
    "capacity": 100.0,
    "prestress": 0.0,
    "bond_strength": 5.0,
    "bond_stiffness": 20.0,
}


def test_bond_series_solution_and_history():
    mesh, *_ = section_mesh(column(), 4, order=2)
    bars = Reinforcement(mesh, [BAR], {})
    u = np.zeros_like(mesh.xy)
    u[:, 0] = mesh.xy[:, 0] * 0.003
    u = u.ravel()
    # 10 length, 5 tributary per end. Bar and two springs each have k=100.
    trial = bars.response(u)["grid"]
    assert trial["tension"] == pytest.approx([1.0])
    assert trial["slip"] == pytest.approx([-0.01, 0.01])
    assert trial["strain_increment"] == pytest.approx([0.001])
    action, tangent = bars.evaluate(u)
    np.testing.assert_allclose(tangent @ u, action, atol=1e-10)
    assert abs(sum(trial["transfer"])) < 1e-10
    assert bars.response(u * 50)["grid"]["tension"] == pytest.approx([25.0], abs=1e-6)
    np.testing.assert_allclose(bars.history()["grid"]["slip"], 0)
    bars.evaluate(u * 50, accept=True)
    stored = Reinforcement(mesh, [BAR], bars.history())
    assert stored.response(u * 0)["grid"]["tension"] == pytest.approx([25.0], abs=1e-5)


def test_reinforced_safety_predictor_and_stage_round_trip():
    out = triangular_search(
        BLOCK, CELLS, **SOIL, reinforcement=[BAR], trial_factors=[1.0, 0.9]
    )
    assert out["elastic_residual"] < 1e-7
    assert all("grid" in t["reinforcement"] for t in out["trials"])
    s = column(2, reinforcement=[BAR], iterations=30, adapt=1)
    r = stages.run(s, safety=True)[0]
    result_store.validate_record(r)
    assert "mesh_history" in r["ssr"]
    assert "slip" in r["actions"]["tie/grid"]
    assert "peak slip" in result_store.report({"safety": r, "panels": {}})


@pytest.mark.parametrize("phi", [0.0, 20.0, 35.0])
def test_exact_compression_threshold(phi):
    from fem_mesh import split

    x, z = split(BLOCK, CELLS)[0].T
    p = 50.0
    c = 15.0
    f = np.sqrt((2 * c / p) ** 2 + 4 * c * np.tan(np.radians(phi)) / p)
    r = triangular_search(
        BLOCK,
        CELLS,
        E=20000.0,
        nu=0.25,
        phi=phi,
        c=c,
        gamma=0,
        tension=c,
        reduce_tension=False,
        loads=[((0.0, 10.0, p), (20.0, 10.0, p), "vertical")],
        fixed=np.c_[x == 0, z == 0],
        trial_factors=[f * 0.98, f * 1.02],
        iterations=400,
        initial_iterations=32,
    )
    assert [t["status"] for t in r["trials"]] == ["equilibrium", "flow"]
    assert r["factor"] is None
    assert r["trials"][1]["plastic_area"] > 0.95


def test_yield_and_participation_checks():
    law = MohrCoulomb(np.array([20000.0]), 0.25, 20.0, 10.0, tension=2.0)
    assert yield_error(law, np.array([[3.0, 0.0, 0.0, 0.0]])) > 0
    assert localization(np.array([2.0, 0.0]), np.ones(2)) == pytest.approx(0.5)


def test_mesh_transfer_and_invalid_budget():
    with pytest.raises(ValueError, match="rebuild"):
        adaptive_search(BLOCK, CELLS, **SOIL, nodal_pressure=np.zeros(9))
    with pytest.raises(ValueError, match="budget"):
        triangular_search(BLOCK, CELLS, **SOIL, initial_iterations=40, iterations=20)
    with pytest.raises(ValueError, match="straight"):
        triangular_search(
            BLOCK,
            CELLS,
            **SOIL,
            reinforcement=[dict(BAR, points=[[1, 3], [2, 4], [3, 3]])],
        )


def test_mesh_study_requires_same_side_of_unity_and_has_refined_cells():
    from fem_reduction import mesh_record

    a = {"factor": 0.995, "lower": 0.99, "upper": 1.0}
    b = {"factor": 1.005, "lower": 1.0, "upper": 1.01}
    assert not mesh_record(b, 10, a)["stable"]
    assert mesh_record(dict(b, lower=1.001), 10, dict(b, lower=1.002))["stable"]
    # Two heterogeneous materials exercise element-to-parent transfer.
    r = adaptive_search(
        BLOCK,
        CELLS,
        passes=1,
        E=[20000.0, 22000.0],
        nu=0.25,
        c=[5.0, 6.0],
        phi=12.0,
        gamma=18.0,
        kh=0.7,
        tolerance=0.09,
        iterations=60,
        initial_iterations=20,
    )
    assert len(r["mesh_history"]) == 2
    assert len(r["triangles"]) > 2
    assert len(r["triangles"]) == len(r["shear"])
    assert any(t["extensions"] for t in r["trials"])


def test_small_strain_slip_editor_roundtrip():
    from gui.qt import QtWidgets as W
    from gui.stage_ties import TieEditor

    app = W.QApplication.instance() or W.QApplication([])
    editor = TieEditor([BAR])
    assert editor.lines() == [BAR]
    editor.table.item(0, 5).setText("")
    with pytest.raises(ValueError, match="bond"):
        editor.lines()
    editor.close()
    app.processEvents()


def test_bond_active_set_extreme_stiffness_and_slack():
    from fem_bond import Bond

    # A third compressed segment goes slack. Equal force increments in
    # adjoining segments must respect both tensile and tributary shear caps.
    item = dict(BAR, EA=1e7)
    bond = Bond(item, np.array([1.0, 3.0, 1.0]), np.tile([1.0, 0.0], (3, 1)), {})
    for trial in (
        np.array([0.02, 0.01, -0.01]),
        np.array([0.6, 0.5, -0.1]),
        np.zeros(3),
    ):
        f, sliding = bond._active_set(trial)
        q = bond.D.T @ f
        ds = q / bond.spring + sliding
        np.testing.assert_allclose(
            np.clip(bond.k * (trial - bond.D @ ds), 0, bond.capacity), f, atol=1e-7
        )
        assert np.max(abs(q) - bond.shear) < 1e-8
        assert np.all(sliding * q >= -1e-10)
        np.testing.assert_allclose((abs(q) - bond.shear) * sliding, 0, atol=1e-8)


def test_legacy_stage_defaults_to_adaptive_confirmation():
    from gui import cad
    from gui.qt import QtWidgets as W
    from gui.stage_dialog import Advanced

    app = W.QApplication.instance() or W.QApplication([])
    old = cad.options()
    del old["confirm_flow"]
    dialog = Advanced(None, old, True)
    assert dialog.values()["confirm_flow"] is False
    dialog.controls["confirm_flow"].setCurrentIndex(1)
    assert dialog.values()["confirm_flow"] is True
    assert "confirm_flow" not in old
    dialog.close()
    app.processEvents()
