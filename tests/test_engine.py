"""Regression, analytical and state-transfer tests for the extended engine."""

from copy import deepcopy

import numpy as np
import pytest

from examples.verify_engine import checks, column, dynamic_column, load
from fem_dynamics import G, consistent_mass, impedance, modes, reservoir_mass
from fem_finite import FiniteElastic
from fem_materials import CamClay, JointedRock
from fem_sensitivity import study
from fem_thermal import temperature
from gui import cad, result_store, stages
from gui.site_results import section_mesh
from mohr_coulomb import HoekBrown
from section_fem import Body, SoilLaw, interpolation


def test_reference_table():
    for name, unit, expected, actual, tolerance in checks():
        assert actual == pytest.approx(expected, abs=tolerance), name


@pytest.mark.parametrize("order", [1, 2, 4])
def test_radial_mass_patch_and_load_moment(order):
    s = column(order, radial=True)
    m, _, _ = section_mesh(s, 4, order=order)
    x, y = m.xy.T
    M = consistent_mass(m, 120 / G)
    assert M[::2, ::2].sum() == pytest.approx(120 / G * 20**2 / 2 * 10)
    assert x @ M[::2, ::2] @ x == pytest.approx(120 / G * 20**4 / 4 * 10)
    load(s, 100.0)
    forces = stages.surface_load(s, m)[1::2]
    assert forces.sum() == pytest.approx(-100 * 20**2 / 2)
    assert forces @ x == pytest.approx(-100 * 20**3 / 3)
    n = np.ones(len(m.cells))
    body = Body(
        m,
        SoilLaw(200000 * n, 0.25 * n, n, n, False),
        stages.restraints(m, s["analysis"]),
        x < 0,
        n,
        n,
    )
    u = np.column_stack((x * 2, y * 3)).ravel()
    assert np.allclose(np.einsum("eij,ej->ei", body.B, u[body.dofs]), [2, 3, 2, 0])
    assert u @ (body.Q @ np.ones(len(x))) == pytest.approx(7 * m.volume.sum())
    assert u @ (body.Q @ x) == pytest.approx(7 * 20**3 / 3 * 10)
    pts = np.array([[2.1, 4.6], [8.05, 1.8], [17.0, 5.4]])
    assert interpolation(m, pts) @ (x + y) ** order == pytest.approx(
        pts.sum(1) ** order
    )


def test_radial_groundwater_and_anisotropy():
    s = column(1, radial=True)
    s.update(x=[2, 20])
    s["layers"][0].update(k=2, ky_ratio=0.1)
    m, _, _ = section_mesh(s, 120)
    x, _y = m.xy.T
    assert np.allclose(m.k, [2, 0.2])
    heads = {i: float(x[i] == 20) for i in np.flatnonzero((x == 2) | (x == 20))}
    result = m.solve(heads)
    assert result["head"] == pytest.approx(np.log(x / 2) / np.log(10), abs=4e-4)
    assert result["reactions"][x == 20].sum() == pytest.approx(
        20 / np.log(10), rel=0.001
    )


@pytest.mark.parametrize("which", ["hb", "joint", "mcc"])
def test_stress_returns_and_algorithmic_tangents(which):
    stress = np.array([[-1000.0, -1000, -1000, 0]])
    if which == "hb":
        law = HoekBrown(1e6, 0.25, 2000, 10, 80, 0.1, 5)
        de = np.array([[0.0, -0.008, 0, 0.01]])
    elif which == "joint":
        law = JointedRock(1e6, 0.25, 1e6, 0.4e6, 0, [(0, 30, 200, 0, 0)])
        de = np.array([[0.0, -0.001, 0, 0.01]])
    else:
        law = CamClay(stress, 0.3, 0.12, 0.03, 1.2, 0.8, 1300.0)
        de = np.array([[0.0, -0.02, 0, 0.003]])
    sig, D, mult = law.update(stress, de)
    assert mult[0] > 0
    tangent = np.stack(
        [
            (law.update(stress, de + v)[0] - law.update(stress, de - v)[0])[0] / 2e-8
            for v in np.eye(4) * 1e-8
        ],
        axis=1,
    )
    assert D[0] == pytest.approx(tangent, rel=2e-6, abs=0.001)
    a, b, c, t = sig[0]
    if which == "hb":
        lo, _, hi = np.linalg.eigvalsh([[a, t, 0], [t, b, 0], [0, 0, c]])
        assert hi - lo == pytest.approx(
            (law.ucs * (law.s - law.mb * hi / law.ucs) ** law.a)[0]
        )
    elif which == "joint":
        assert t == pytest.approx(200 - b * np.tan(np.pi / 6))
    else:
        assert law.pc[0] == 1300
        law.commit(stress, de)
        assert law.pc[0] > 1300
        p = -(a + b + c) / 3
        q2 = ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) / 2 + 3 * t * t
        assert p * (law.pc[0] - p) == pytest.approx(q2 / 1.2**2)


def test_mixed_laws_and_history():
    s = column(1, plastic="mixed", steps=4, initial="k0", weight=True)
    clay = s["layers"][0]
    clay.update(law="mcc", pc=1100, bottom=[5, 5])
    rock = dict(clay, law="hb", bottom=[0, 0])
    s["layers"].append(rock)
    load(s, 1000)
    state, r = stages.solve_stage(s)
    assert np.any(state["pc"] == 0)
    assert np.any(state["pc"] > 1100)
    snapshot = state["pc"].copy()
    s["analysis"]["mesh"] = 30
    load(s, 900)
    next_state, r = stages.solve_stage(s, state)
    assert np.array_equal(state["pc"], snapshot)
    assert next_state["pc"].max() >= snapshot.max() * 0.99
    result_store.validate_record(r)


def test_creep_across_stages():
    s = column(1, plastic="creep", days=15.0, ramp=0.0)
    load(s, 1000.0)
    cad.advance(s)
    f = stages.run(s)[-1]["fields"]
    assert max(f["settlement"]) == pytest.approx(0.5 * (1 + 0.25 * (1 - np.exp(-1))))
    assert min(f["creep_vertical"]) > 0


def test_heat_advection_and_freezing():
    s = column()
    m, _, _ = section_mesh(s, 30)
    v = np.ones(len(m.cells))
    y = m.xy[:, 1]
    T = temperature(
        m,
        0.1 * y,
        30 * v,
        55 * v,
        1.0,
        0.0,
        None,
        flux=np.column_stack((v * 0, v * 0.03)),
    )
    pe = 112.32 * 0.03 * 10 / 30
    assert T == pytest.approx(np.expm1(pe * y / 10) / np.expm1(pe), abs=0.002)
    old = np.full_like(y, 1.0)
    ice = temperature(m, old, 30 * v, 55 * v, -2.0, 1.0, 5.0, latent=3500 * v)
    no_ice = temperature(m, old, 30 * v, 55 * v, -2.0, 1.0, 5.0)
    assert np.all(ice >= no_ice - 1e-8)
    assert np.max(ice - no_ice) > 0.3
    assert np.all(ice >= -2.0)


def test_finite_rigid_rotation_and_geometric_tangent():
    body, _ = dynamic_column(2)
    xy = body.mesh.xy
    model = FiniteElastic(body)
    _f, s, J, _ = model.evaluate((xy @ np.array([[0, 1], [-1, 0]]) - xy).ravel())
    assert np.allclose(s, 0, atol=1e-7)
    assert np.allclose(J, 1.0)
    u = (xy * np.array([0.01, -0.1])).ravel()
    d = np.sin(np.arange(len(u))) * 1e-7
    K = model.evaluate(u, True)[3]
    diff = model.evaluate(u + d)[0] - model.evaluate(u - d)[0]
    assert np.linalg.norm(diff - 2 * K @ d) < 1e-7 * np.linalg.norm(diff)


def test_viscous_boundary_and_water_added_mass():
    body, _integrator = dynamic_column()
    m = body.mesh
    rho = np.full(len(m.cells), 120 / G)
    C = impedance(body, rho, "base")
    assert C[::2, ::2].sum() == pytest.approx(20 * np.sqrt(rho[0] * 80000))
    assert C[1::2, 1::2].sum() == pytest.approx(20 * np.sqrt(rho[0] * 240000))
    edge = np.flatnonzero(m.xy[:, 0] == 0)
    edge = edge[np.argsort(m.xy[edge, 1])]
    added = reservoir_mass(m, edge, 10, 10)
    # Integral of [1-z²+sqrt(1-z²)]/2 over unit depth.
    mass = 0.7412 * 62.4 / G * 100 * (2 / 3 + np.pi / 4) / 2
    assert added[::2, ::2].sum() == pytest.approx(mass, rel=0.001)
    assert not added[1::2, 1::2].sum()


def test_newmark_single_mode_conserves_energy():
    body, integrator = dynamic_column(1)
    M, K = integrator.M, integrator.K
    freq, shapes = modes(K, M, body.free, 1)
    omega = 2 * np.pi * freq[0]
    dt = 1 / (100 * freq[0])
    from fem_dynamics import Newmark

    opts = dict(cad.options(), seconds=dt * 25, steps=25)
    integrator = Newmark(body, np.full(len(body.mesh.cells), 120.0), opts)
    state = {
        "velocity": shapes[:, 0].reshape(-1, 2),
        "u": np.zeros_like(body.mesh.xy),
        "acceleration": np.zeros_like(body.mesh.xy),
    }
    stress = np.zeros((len(body.mesh.cells), 4))
    force = np.zeros(2 * body.n)
    initial = body.members.copy()
    for j in range(1, 26):
        body.members = initial.copy()
        rhs = integrator.prepare(state, body, force, j)
        du, stress, *_ = body.increment(stress, rhs, np.zeros(body.n), None)
        state["u"] += du.reshape(-1, 2)
        integrator.accept(state, du, j)
    v = state["velocity"].ravel()
    u = state["u"].ravel()
    assert v @ (M @ v) + u @ (K @ u) == pytest.approx(1.0, abs=2e-10)
    assert omega * u @ (M @ shapes[:, 0]) == pytest.approx(1.0, abs=1e-6)


def test_dynamic_stage_and_invalid_options():
    s = column(
        1, dynamic=True, axis="y", seconds=0.05, steps=20, accel=0.1, frequency=5
    )
    r = stages.run(s)[0]
    result_store.validate_record(r)
    assert r["motion"]["trace"][-1][1] == pytest.approx(0.1)
    assert max(r["fields"]["pga"]) > 0
    s["analysis"].update(motion=[x[1] for x in r["motion"]["trace"]])
    assert np.allclose(stages.run(s)[0]["motion"]["trace"], r["motion"]["trace"])
    s["analysis"].update(motion=[], frequency=500.0)
    with pytest.raises(ValueError, match="Nyquist"):
        stages.run(s)
    s["analysis"].update(dynamic=False, finite=True, coupled=True)
    with pytest.raises(ValueError, match="Finite elasticity"):
        stages.run(s)


def test_variably_saturated_rest_and_loading():
    s = column(
        1,
        flow="richards_biot",
        weight=True,
        initial="gravity",
        coupled=True,
        steps=2,
        change_k=True,
    )
    s["water"] = [5.0, 5.0]
    s["conditions"] = [{"kind": "head", "value": 5, "end": 0, "left": 0, "right": 20}]
    r = stages.run(s)[0]
    assert np.allclose(r["fields"]["head"], 5)
    assert min(r["fields"]["saturation"]) < 1
    assert r["balance"] < 1e-8
    load(s, 100)
    r = stages.run(s)[0]
    assert min(r["fields"]["relative_k"]) < 1
    assert max(r["fields"]["head"]) > 5
    assert r["balance"] < 1e-7
    result_store.validate_record(r)


def test_endpoint_ranking():
    site = column(1)
    load(site, 1000.0)
    before = deepcopy(site)
    E = ("layers", 0, "E")
    k = ("layers", 0, "k")
    d = study(
        site,
        {E: (100, 400), k: (0.1, 10)},
        {"u": lambda r: max(r[0]["fields"]["settlement"])},
        threshold=5,
        corners=True,
    )
    assert len(d["vertices"]) == 2
    assert d["parameters"][E]["total"] == pytest.approx(100.0)
    assert d["parameters"][k]["total"] == pytest.approx(0.0)
    assert site == before


def test_compliant_base_retains_initial_reactions():
    s = column(
        1,
        dynamic=True,
        initial="gravity",
        weight=True,
        seconds=0.08,
        steps=16,
        viscous="both",
        left="free",
        right="free",
        base="free",
    )
    rest = stages.run(s)[0]
    assert max(rest["fields"]["pga"]) < 1e-10
    s["analysis"].update(accel=0.1, frequency=5.0)
    wave = stages.run(s)[0]
    assert wave["motion"]["incident"]
    assert max(wave["fields"]["pga"]) > 0.01


def test_thermal_pressurization_and_heave():
    s = column(
        2,
        coupled=True,
        weight=True,
        initial="gravity",
        thermal="steady",
        temp_top=20.0,
        temp_base=20.0,
        water_expansion=200.0,
        drain="sealed",
    )
    s["water"] = [10.0, 10.0]
    f = stages.run(s)[0]["fields"]
    # Uniform heating in a sealed laterally confined column.
    eps = 1e-5 * 10 * 1.25 / 0.75
    pressure = ((0.42 * 200e-6 + 0.58 * 30e-6) * 10 - eps) / (1 / 240000 + 1e-5 / 62.4)
    assert f["excess"] == pytest.approx([pressure] * len(f["excess"]), rel=1e-5)
    assert min(f["settlement"]) == pytest.approx(
        -120 * (eps + pressure / 240000), rel=1e-5
    )


def test_grid_tension_cap_slack_and_stage_activation():
    from fem_reinforcement import Reinforcement

    bar = {
        "name": "a",
        "EA": 1e5,
        "capacity": 50.0,
        "prestress": 0.0,
        "points": [[0, 5], [20, 5]],
    }
    s = column(2, reinforcement=[bar])
    mesh, _, _ = section_mesh(s, 4, order=2)
    ties = Reinforcement(mesh, [bar], {})
    u = np.zeros_like(mesh.xy)
    u[:, 0] = mesh.xy[:, 0] * 0.001
    ties.evaluate(u.ravel(), True)
    assert ties.actions()["tie/a"]["tension"] == pytest.approx([50.0])
    ties.evaluate(-u.ravel(), True)
    assert ties.actions()["tie/a"]["tension"] == pytest.approx([0.0])
    bar.update(prestress=25.0, points=[[1, 5], [19, 5]])
    cad.advance(s)
    r1, r2 = stages.run(s)
    assert r1["actions"]["tie/a"]["tension"][0] < 25.0
    assert np.allclose(r2["fields"]["step"], 0.0, atol=1e-9)
    result_store.validate_record(r2)


def test_failure_retry_does_not_change_model(monkeypatch):
    old = stages._solve
    s = column(1, retries=1)
    before = deepcopy(s)

    def solve(section, *args):
        if section["analysis"]["steps"] == 1:
            raise ArithmeticError("test retry")
        return old(section, *args)

    monkeypatch.setattr(stages, "_solve", solve)
    r = stages.run(s)[0]
    assert len(r["history"]) == 2
    assert s == before
    assert "Restarted" in r["warnings"][-1]


def test_gui_name_settings_and_saved_fields(tmp_path):
    from pathlib import Path

    from gui.main_window import MainWindow, QtWidgets, read_project
    from gui.stage_dialog import Advanced, StageDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    try:
        w.replace(
            read_project(
                Path(__file__).parents[1] / "examples/sites/Harmonic-base.geo.json"
            )
        )
        assert "geo freeware" in w.windowTitle()
        panel = StageDialog(w.editor)
        options = Advanced(panel, panel.advanced[0], True).values()
        assert options["dynamic"] and options["viscous"] == "sides"
        panel.calculate(False)
        assert panel.field.findData("analysis.pga") >= 0
        path = tmp_path / "motion.geo.json"
        w.save_to(path)
        doc = read_project(path)
        assert len(doc["results"][0]["analysis"]["motion"]["trace"]) == 161
        w.replace(doc)
        assert w.editor.results.findData("analysis.pga") >= 0
    finally:
        w.dirty = False
        w.close()
        app.processEvents()


def test_sealed_flow_only_and_radial_units():
    s = column(1, flow="richards_biot", radial=True, coupled=True)
    s["water"] = [5.0, 5.0]
    r = stages.run(s, only_flow=True)[0]
    assert np.allclose(r["fields"]["head"], 5)
    assert "ft³/day/rad" in result_store.report({"hydraulic": r, "panels": {}})
