import numpy as np
import pytest

from examples.verify_fem3d_coupling import cantilever, shaking
from fem3d import Mesh, Solid
from fem3d_interaction import BondedBeam, beam_nodes
from fem3d_limit import refine_tetrahedra, section_ssr
from fem3d_slope import adaptive, displacement_search, terrain


def test_conforming_weak_horizon():
    z = np.array([[1, 1.2], [1, 1.2]])
    mesh, zone = terrain([0, 2], [0, 1], [0 * z, z, z + 0.003, z + 1], [1, 3, 1])
    assert mesh.volume[zone == 1].sum() == pytest.approx(0.006)
    refined, parent = refine_tetrahedra(mesh, zone == 1)
    assert refined.volume[zone[parent] == 1].sum() == pytest.approx(0.006)
    with pytest.raises(ValueError):
        terrain([0, 2], [0, 1], [z, z - 0.5], [1])


def test_transverse_interface():
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2], 1)
    ids = np.flatnonzero((m.xyz[:, :2] == 0).all(1))
    m, beam = beam_nodes(m, ids)
    member = BondedBeam(m, beam, ids, 100, 20, 30, 100, 2, 1, 0.1, lateral_capacity=1.0)
    u = np.zeros_like(m.xyz)
    u[beam, :2] = [0.015, 0.02]
    f, K, state = member.evaluate(u)
    assert np.linalg.norm(state["lateral_force"], axis=1) == pytest.approx(np.ones(3))
    assert np.allclose(f.reshape(-1, 3).sum(0), 0)
    du = np.random.default_rng(12).normal(size=u.shape)
    num = (member.evaluate(u + 1e-7 * du)[0] - member.evaluate(u - 1e-7 * du)[0]) / 2e-7
    assert np.allclose(K @ du.ravel(), num, atol=1e-7)
    u[beam, :2] *= 0.9
    assert np.all(
        np.linalg.norm(member.evaluate(u, state)[2]["lateral_force"], axis=1) < 1
    )


def test_bond_and_bending_mesh_convergence():
    for (v, a), (w, b) in zip(cantilever(16), cantilever(64)):
        assert abs(w / b - 1) < min(0.025, abs(v / a - 1))


def test_dynamic_storage_and_drainage():
    closed, drained = shaking(), shaking(True)
    for rows in [closed, drained]:
        assert rows[-1, 1] > 0
        assert abs(rows[:, 4]).max() < 1e-9
    assert closed[-1, 2] == 0
    assert drained[-1, 2] > 0


def test_settlement_control():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 1000, 0)
    fixed = m.xyz == 0
    load = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -1])
    for r in s.consolidate(
        fixed,
        np.ones(8, bool),
        0.01,
        10,
        [1, 2],
        load,
        control=(load, lambda t: 0.01 * t),
    ):
        assert r["load_factor"] == pytest.approx(10 * r["time"])
        assert np.sum(load * r["displacement"]) == pytest.approx(0.01 * r["time"])


def test_displacement_threshold_and_solver_failure():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    s = Solid(m, 1e4, 0.25, strength={"c": 100, "phi": 25, "dilation": 3})
    f = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -1])
    assert displacement_search(s, f, m.xyz == 0, 0.1)["status"] == "below"
    assert displacement_search(s, f, m.xyz == 0, 1e-6)["status"] == "threshold"
    assert (
        displacement_search(s, 1e5 * f, m.xyz == 0, 0.1, max_iter=1)["status"]
        == "unresolved"
    )


def test_seam_and_pressure_guards():
    kw = {"surface": [(0, 1), (1, 0.5)], "materials": [(1, 10, 20)]}
    with pytest.raises(ValueError):
        next(section_ssr(**kw, water=[(0, 0.2), (1, 0.2)], ru=0.2))
    with pytest.raises(ValueError):
        next(section_ssr(**kw, seam_divisions=2))


def test_mesh_convergence_requires_repetition(monkeypatch):
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)

    def fake(mesh, **kwargs):
        return {
            "lower": 1.4,
            "upper": 1.401,
            "unstable": {"strain": np.ones((len(mesh.cells), 6))},
        }

    monkeypatch.setattr("fem3d_slope.strength_reduction", fake)
    result = adaptive(m, lambda m, ids: {})
    assert len(result["history"]) == 3
    assert result["status"] == "mesh criterion met"
    assert np.all(result["parents"] < len(m.cells))


def test_elastic_mask_and_envelope_cuts():
    from scipy.sparse import block_diag, csr_matrix

    from fem3d_limit import solve_cones

    # Two series segments, one elastic. The weak tangent caps the plastic segment.
    B = block_diag([csr_matrix([[-1.0, 0], [0, 1], [0, 0]])] * 2, format="csr")
    args = (B, np.ones(2), [1, 10], 0, np.zeros(4), np.array([1.0, 0, 1, 0]))
    r = solve_cones(*args, elastic=[True, False], tangents=[(5.0, 0.0)])
    assert r["multiplier"] == pytest.approx(10)
    with pytest.raises(ValueError):
        solve_cones(*args, elastic=True)


def test_constant_viscous_displacement():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 1000, 0)
    load = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -10])
    out = list(
        s.consolidate(
            m.xyz == 0, np.ones(8, bool), 0.01, 10, [1.0, 2.0], load, viscosity=1.0
        )
    )
    assert [r["displacement"][:, 2].min() for r in out] == pytest.approx(
        [-0.005, -0.0075]
    )


def test_monolithic_shaking_no_source_agrees_newmark():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 1e4, 0.3, gamma=19)
    fixed = np.broadcast_to((m.xyz[:, 2] == 0)[:, None], m.xyz.shape)
    times = np.arange(1, 5) * 0.02

    def excitation(t):
        return [t, 0, 0]

    ref = list(s.earthquake(fixed, 9.81, 0.02, map(excitation, [0, *times])))
    for step, (_, state, v, a) in zip(
        s.consolidate(
            fixed,
            np.ones(8, bool),
            0.1,
            9.81,
            times,
            np.zeros_like(m.xyz),
            acceleration=excitation,
        ),
        ref[1:],
        strict=True,
    ):
        assert np.allclose(step["displacement"], state.displacement, atol=1e-12)
        assert np.allclose(step["velocity"], v)
        assert np.allclose(step["acceleration"], a)


def test_partial_surcharge_and_ponding_resultants():
    from examples.verify_fem3d_xslope import hydrostatic_edges, surface_loads
    from fem3d_limit import section

    v = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    t = np.array([[0, 1, 2], [0, 2, 3]])
    nodes = section(v, t)[0]
    load = surface_loads(v, t, [((0.5, 1.0, 2.0), (1.5, 1.0, 4.0))])
    assert load[:, 1].sum() == pytest.approx(-3)
    assert nodes[:, 0] @ load[:, 1] == pytest.approx(-3 - 1 / 6)
    pond = hydrostatic_edges(v, t, np.array([[0.0, 1.5], [2.0, 1.5]]), 10)
    assert pond.sum(axis=0) == pytest.approx([0, -10])


def test_interface_limit_reduction():
    from fem3d_interaction import interface_limit

    assert interface_limit(np.array([-10, 2]), 1, 0.5, 2) == pytest.approx([3, 0.5])
