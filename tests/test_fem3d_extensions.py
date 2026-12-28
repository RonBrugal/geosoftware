import numpy as np
import pytest

from fem3d import Mesh, Solid
from fem3d_extensions import AxialPile, RetentionField, diffusion, loft
from fem3d_project import example, prepare, run
from slope_seepage import Gardner, VanGenuchten


def test_unloading_and_capacity():
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2], 1)
    p = AxialPile(m, [2, 1, 0], 10000, 1000, 2, 1000, 1)
    s = Solid(m, 1000, 0.2, piles=[p])
    u = np.zeros_like(m.xyz)
    u[2, 2] = -0.02
    fix = np.ones_like(u, bool)
    a = s.solve(0 * u, fix, prescribed=u)
    assert a.pile_state[0]["head"] == pytest.approx(5.0)
    u[2, 2] += 0.001
    b = s.solve(0 * u, fix, prescribed=u, previous=a)
    assert 0 < b.pile_state[0]["head"] < 5
    assert np.allclose(b.reaction.sum(0), 0)


def test_hss_virgin_stiffness():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    mat = {
        "model": "hss",
        "phi": 35,
        "c": 1,
        "nu": 0.2,
        "pc": 200,
        "E_50": 20000,
        "E_ur": 60000,
        "E_oed": 20000,
        "p_ref": 100,
        "G_0": 100000,
        "gamma07": 0.0001,
    }
    s = Solid(m, 60000, 0.2, strength=mat)
    u = np.zeros_like(m.xyz)
    u[:, 2] = 1e-8 * m.xyz[:, 1]
    r = s.solve(
        0 * u, np.ones_like(u, bool), prescribed=u, initial=[-100] * 3 + [0] * 3
    )
    assert r.effective[0, 4] / 1e-8 == pytest.approx(100000, rel=0.002)


def test_sliding_and_normal_bond():
    m = Mesh.box([0, 0.5, 1], [0, 1], [0, 1, 2], 2)
    m, c = m.split_plane(2, 1, kn=1000, kt=500, mu=0.2, sliding=True)
    s = Solid(m, 1000, 0.2, contacts=c)
    u = np.zeros_like(m.xyz)
    u[np.unique(m.cells[m.points.reshape(-1, 4, 3).mean(1)[:, 2] > 1])] = [
        0.2,
        0,
        -0.01,
    ]
    r = s.solve(0 * u, np.ones_like(u, bool), prescribed=u)
    assert 0 < c.weights @ r.contact["pressure"] < 10
    assert np.allclose(r.reaction.sum(0), 0)
    assert np.max(r.contact["shear"][:, 0]) == pytest.approx(2.0)


def test_cyclic_sand_and_undrained():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    p = {
        "model": "cyclic",
        "nu": 0.25,
        "c": 0,
        "phi_cv": 28,
        "phi": 35,
        "p_ref": 100,
        "kg_e": 600,
        "kb_e": 800,
        "kg_p": 300,
        "bulk_power": 0.5,
        "plastic_power": 0.5,
        "densification": 1,
        "n160": 15,
        "post_factor": 0.2,
    }
    s = Solid(m, 10000, 0.25, strength=p)
    u = np.zeros_like(m.xyz)
    u[:, 0] = 0.0001 * m.xyz[:, 2]
    fix = np.ones_like(u, bool)
    a = s.solve(0 * u, fix, initial=[-100] * 3 + [0] * 3, prescribed=u)
    b = s.solve(0 * u, fix, previous=a, prescribed=-u)
    assert b.history[0, 6] >= 1
    u[:, 2] = -0.001 * m.xyz[:, 2]
    t = Solid(m, 1000, 0).solve(0 * u, fix, prescribed=u, undrained=10000, steps=2)
    assert np.allclose(t.pressure, 10)


def test_finite_plastic_shear_and_objectivity():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    s = Solid(m, 1000, 0.25, strength={"phi": 0, "c": 2, "tension": 20})
    u = np.zeros_like(m.xyz)
    u[:, 0] = 0.12 * m.xyz[:, 2]
    r = s.finite(0 * u, np.ones_like(u, bool), prescribed=u, steps=3)
    assert np.all(r["plastic"] > 0)
    assert np.allclose(np.ptp(np.linalg.eigvalsh(r["cauchy"]), axis=1), 4)
    u[:] = 0
    u[:, 2] = -0.001 * m.xyz[:, 2]
    f = np.zeros_like(u)
    f[:, 2] = -0.01 * (m.xyz[:, 2] == 1)
    fix = np.ones_like(u, bool)
    fix[:, 2] = m.xyz[:, 2] == 0
    t = s.finite(f, fix, steps=2)
    assert t["reaction"][:, 2].sum() == pytest.approx(0.04)


def test_layers_and_loft():
    a = np.array([[0, 0], [1, 0], [0, 1]])
    m = loft(a, [[0, 1, 2]], [(0, a), (1, a * 2)], 1)
    assert m.volume.sum() == pytest.approx(7 / 6)
    law = RetentionField(
        (m.vertices[:, 1] > 0).astype(int),
        [Gardner(1, 0.05, 0.3), VanGenuchten(1, 2, 0.04, 0.4)],
    )
    s = Solid(m, 100, 0.2)
    h = next(s.richards(1, law, 0, {0: 0}, [1]))
    assert np.allclose(h["flux"], 0)
    h = next(diffusion(s, 1, 1, 0, {0: 1}, [1]))
    assert h[2].sum() > 0


def test_stage_controls():
    d = example()
    d.update(
        stages=[["one", "Base, Cap", 1, 0, 3]],
        loads=[],
        bars=[["one", 0, 0, -16, 0, 0, 0, 300]],
        restraints=[["one", "X", 15, "Y"]],
        flow=[["one", 2, 1, 1, 0.01, 2]],
    )
    model = prepare(d)
    result = next(run(model))
    assert result.residual < 1e-7
    assert np.all(model[-1][0]["pressure"] >= 0)
    d.update(bars=[], flow=[], terrain=[[0, 0, 0], [30, 0, 1], [0, 24, 0], [30, 24, 1]])
    solid = prepare(d)[0]
    assert solid.mesh.volume.sum() == pytest.approx(30 * 24 * 16.5)


def test_spring_dynamics():
    from examples.verify_fem3d_extended import oscillator

    def check(case, measure, unit, value, reference):
        assert value == pytest.approx(reference, rel=0.001)

    oscillator(check)


def test_terrain_load_uses_physical_elevation():
    d = example()
    d.update(
        stages=[["one", "Base, Cap", 0, -16, 1]],
        loads=[["one", 0, 30, 0, 24, 2, 10]],
        terrain=[[0, 0, 2], [30, 0, 2], [0, 24, 2], [30, 24, 2]],
    )
    model = prepare(d)
    assert model[-1][0]["load"][:, 2].sum() == pytest.approx(-7200)
