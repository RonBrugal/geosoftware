"""Checks independent of access to external manuals and model archives."""

import numpy as np
import pytest

from examples.verify_fem3d_embankment import embankment
from examples.verify_fem3d_trigger import intact, stress
from fem3d import Mesh, Solid
from fem3d_interaction import CyclicPressureCurve, JointNetwork
from fem3d_paths import split_network
from fem3d_transfer import ShaftSoil, slip_force


def test_projected_skeleton_reproduces_affine_strain_and_derivative():
    mesh = Mesh.box([0, 1], [0, 1], [0, 1])
    s = Solid(mesh, 2500, 0.3, mean_dilatation=True)
    plain = Solid(mesh, 2500, 0.3)
    u = mesh.xyz @ np.arange(9).reshape(3, 3)
    assert np.allclose(s.strain(u), plain.strain(u))
    u = mesh.xyz**2
    strain = s.strain(u)
    div = strain[:, :3].sum(1).reshape(s.n, s.q)
    assert np.allclose(div, div[:, :1])
    assert np.allclose(strain[:, 3:], plain.strain(u)[:, 3:])
    assert np.allclose(
        s.internal(np.einsum("ijk,ik->ij", s.D, strain)), s.stiffness() @ u.ravel()
    )
    assert not np.allclose(strain, plain.strain(u))
    with pytest.raises(ValueError):
        Solid(Mesh.box([0, 1], [0, 1], [0, 1], 1), 2000, 0.2, mean_dilatation=True)


def test_projected_skeleton_preserves_biot_virtual_work():
    m = Mesh.box([0, 1], [0, 1], [0, 1])
    p = m.vertices[:, 2] * 3
    lock = np.ones_like(m.xyz, bool)
    plain, projected = [Solid(m, 1000, 0.25, mean_dilatation=b) for b in [False, True]]
    a, b = [s.solve(m.xyz * 0, lock, pressure=p) for s in (plain, projected)]
    assert np.allclose(a.reaction, b.reaction)
    result = next(
        projected.consolidate(
            lock, np.ones(len(p), bool), 0.1, 9.81, [1], m.xyz * 0, boundary_pressure=p
        )
    )
    assert np.allclose(result["reaction"], a.reaction)


def test_contact_search_includes_interface_reaction():
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2])
    m, c = m.split_plane(2, 1, kn=1e4, kt=500, mu=0.5)
    lock = np.ones_like(m.xyz, bool)
    lock[:, 2] = m.xyz[:, 2] == 0
    load = m.traction((m.vertices[m.faces, 2] == 2).all(1), [0, 0, -5])
    s = Solid(m, 1000, 0, contacts=c)
    result = s.solve(load, lock, backtrack=True)
    assert c.area @ result.contact["pressure"] == pytest.approx(5)
    assert result.residual < 1e-8


def test_joint_search_keeps_only_accepted_history():
    m = Mesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]],
        [[0, 1, 2, 3], [0, 2, 1, 4]],
        1,
    )
    m, a, b = split_network(m, [[0, 1, 2]])
    joint = JointNetwork(m, a, b, 1000, 500, 1, 10)
    s = Solid(m, 1000, 0.2, piles=[joint])
    fixed = np.ones_like(m.xyz, bool)
    fixed[b, 0] = False
    u = 0 * m.xyz
    u[m.xyz[:, 2] == -1, 0] = 0.03
    r = s.solve(m.xyz * 0, fixed, prescribed=u, backtrack=True)
    history = r.pile_state[0]
    assert np.max(history["total"]) > 0
    assert np.allclose(history["total"], joint.evaluate(r.displacement)[2]["total"])


def test_conforming_half_valley_volumes_and_boundaries():
    for level in range(3):
        m, p, skin, tags = embankment(level)
        # Integrate (35+2h) times each section width over h=0..25
        # below crest. The bank widens as elevation increases.
        assert np.allclose(
            np.bincount(tags, weights=m.volume),
            [16791.66666667, 877500, 42052.08333333, 29385.41666667],
        )
        assert np.all(p >= 0)
        assert np.isclose(p.max(), 27 * 9.81)
        assert np.all(m.vertices[m.faces[skin], 2] >= 75)
        assert not np.any((m.vertices[m.faces[skin], 0] == 180).all(1))


def pile(d, soil, divisions=50):
    return slip_force(
        10,
        2.23,
        [0, 0, -1],
        [1, 0, 0],
        d,
        1.1e7,
        [220000, 900000],
        [5000, 5000, 10000],
        divisions=divisions,
        soil=soil,
    )


def test_shaft_depth_limits_and_balance():
    soil = ShaftSoil(20, 18, 20, (1, 0.5), 3)
    p = pile([0.02, 0, 0], soil)
    q = pile([0.04, 0, 0], soil)
    assert 0 < p["force"][0] < q["force"][0] < 2 * p["force"][0]
    assert np.linalg.norm(p["balance"]) < 1e-7
    assert np.allclose(pile([-0.02, 0, 0], soil)["force"], -p["force"])
    assert np.allclose(pile([0, 0, 0], soil)["force"], 0)
    assert np.allclose(pile([0.02, 0, 0], soil, 100)["force"], p["force"], rtol=0.01)
    with pytest.raises(ValueError):
        pile([0.02, 0, 0], ShaftSoil(20, 18, 20, (1, 0.5), 3, multiplier=0))


def test_ground_slope_changes_local_cover():
    soil = ShaftSoil(20, 18, 20, (1, 0.5), 3, dip=25, direction=90)
    z = np.array([0.5, 1.0])
    k, a = soil.properties(z, np.array([0.6, 0, -0.8]), [1] * 3)
    j, b = soil.properties(z, np.array([-0.6, 0, -0.8]), [1] * 3)
    assert np.all(k < j) and np.all(a < b)
    with pytest.raises(ValueError):
        soil.properties(z, np.array([1, 0, 0]), [1] * 3)


def test_cyclic_staged_fit_preserves_cycle_exponent():
    g = np.array([0.0001, 0.0005, 0.001])
    n = np.array([5, 10, 20])
    curve = CyclicPressureCurve(0.5, 1, 0.8, 43, 0.0001)
    d = np.cumsum(np.diff(np.r_[0, n]) * (g / 0.001) ** (1.5 / 0.8))
    r = 1 - 1 / (1 + 0.25 * d**0.8)
    fit = curve.fit_stages(g, n, r)
    assert np.allclose([fit.A, fit.b, fit.m], [0.25, 1.5, 0.8])
    with pytest.raises(ValueError):
        curve.fit_stages(g, [5, 5, 6], r)


def test_implicit_stress_control_and_sliding():
    law = intact()
    strain, p, state, error, _ = law.undrained_stress(1.0, 10000)
    assert strain > 0 and error < 1e-8
    assert p * law.storage == pytest.approx(state[-1][0])
    assert state[2][0, :, 0].sum() == pytest.approx(1)
    end = list(stress(32, 12.4))[-1]
    assert end[1] == 2 and end[4] < 1e-8
    assert end[2] > 0.9 and end[5] > 1
    assert "1 sliding" in end[-1]


def test_implicit_coupled_pressure_for_prescribed_shear():
    m = Mesh.box([0, 1], [0, 1], [0, 1])
    s = Solid(m, 30000, 0.3, gamma=18)
    law = intact()
    g = 0.002
    motion = np.c_[g * m.xyz[:, 2], m.xyz[:, 1:] * 0]
    r = next(
        s.consolidate(
            np.ones_like(m.xyz, bool),
            np.zeros(len(m.vertices), bool),
            None,
            9.81,
            [1],
            0 * m.xyz,
            storage=law.storage,
            cyclic=law,
            implicit_pressure=True,
            acceleration=lambda t: np.zeros(3),
            prescribed=lambda t: motion,
            tol=1e-12,
        )
    )
    p = r["pressure"].mean()
    tau, _, src, *_ = law.response([[g, 0]], p, 30000 / 2.6)
    assert np.allclose(r["pressure"], p)
    assert p * law.storage == pytest.approx(src[0])
    assert np.allclose(r["effective"][:, 5], tau[0, 0])


def test_incompressible_pressure_is_a_multiplier():
    m = Mesh.box([0, 1], [0, 1], [0, 1])
    s = Solid(m, 500, 0.3)
    fixed = m.xyz == 0
    fixed[:, :2] = True
    f = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -10])
    result = next(s.incompressible(fixed, [1], f))
    assert np.max(abs(result["displacement"])) < 1e-10
    assert np.allclose(result["pressure"], 10)
    assert np.allclose(result["effective"], 0)
    with pytest.raises(ValueError):
        next(Solid(m, 500, 0.3, biot=0.9).incompressible(fixed, [1], f))
    with pytest.raises(ValueError):
        next(
            Solid(
                m, 500, 0.3, strength={"phi": 20, "c": 1.0, "dilation": 5.0}
            ).incompressible(fixed, [1], f)
        )


def test_implicit_mobility_with_free_shear_and_tied_pressures():
    m = Mesh.box([0, 1], [0, 1], [0, 1])
    s = Solid(m, 30000, 0.3, gamma=18)
    law = intact()
    lock = np.ones_like(m.xyz, bool)
    lock[:, 0] = m.xyz[:, 2] == 0
    load = m.traction((m.vertices[m.faces, 2] == 1).all(1), [5, 0, 0])
    groups = [3 * np.flatnonzero(m.xyz[:, 2] == z) for z in (0.5, 1.0)]
    result = list(
        s.consolidate(
            lock,
            np.zeros(len(m.vertices), bool),
            None,
            9.81,
            [0.25, 0.5],
            load,
            storage=law.storage,
            cyclic=law,
            implicit_pressure=True,
            acceleration=lambda t: np.zeros(3),
            ties=groups,
            pressure_ties=[np.arange(len(m.vertices))],
            max_cuts=3,
        )
    )
    assert result[-1]["pressure"].min() > 0
    for r in result:
        assert np.ptp(r["pressure"]) == pytest.approx(0.0)
        assert r["fluid_residual"] < 1e-8 and r["mechanical_residual"] < 1e-8


def test_arc_duncan_commits_only_converged_increments_and_ties():
    from fem3d_paths import arc_path

    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    s = Solid(
        m,
        5000,
        0.3,
        strength={
            "model": "duncan",
            "K": 300,
            "n": 0.55,
            "nu": 0.3,
            "p_ref": 100.0,
            "c": 50.0,
            "phi": 30.0,
            "rf": 0.83,
            "tension": 5,
        },
    )
    fixed = np.ones_like(m.xyz, bool)
    top = m.xyz[:, 2] == 1
    fixed[top, 2] = False
    ties = [3 * np.flatnonzero(top) + 2]
    f = m.xyz * 0
    f[np.flatnonzero(top)[0], 2] = -5
    state = s.solve(f * 0, fixed, ties=ties)
    original = state.history.copy()
    for q, r in arc_path(s, fixed, f, 0.02, 5, previous=state, ties=ties, scale=0.1):
        expected = s.solve(q * f, fixed, previous=state, ties=ties)
        assert r.residual < 1e-8
        assert np.allclose(r.displacement, expected.displacement, atol=1e-10)
        assert np.allclose(r.history, expected.history)
        assert np.ptp(r.displacement[top, 2]) == pytest.approx(0.0)
        state = r
    assert np.max(state.history) > np.max(original)


def test_arc_rejects_cancelling_tied_load():
    from fem3d_paths import arc_path

    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    s = Solid(m, 5000, 0.3)
    f = m.xyz * 0
    f[0, 0] = 1
    f[1, 0] = -1
    fixed = np.ones_like(m.xyz, bool)
    fixed[:2, 0] = False
    with pytest.raises(ValueError, match="No work"):
        next(arc_path(s, fixed, f, 0.1, 1, ties=[[0, 3]]))
