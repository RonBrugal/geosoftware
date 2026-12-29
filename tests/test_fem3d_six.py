import numpy as np
import pytest

from examples.verify_fem3d_core import cube
from fem3d import Mesh, Solid
from fem3d_bounds import kinematic_bound, static_bound
from fem3d_interaction import (
    BondedBeam,
    BondEnvelope,
    CyclicMobility,
    CyclicPressureCurve,
    beam_nodes,
)
from fem3d_limit import limit3d
from fem3d_paths import adaptive_path


def test_static_column_and_kinematic_enclosure():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)

    def bc(p):
        return np.empty((0, 3)) if np.all(p[:, 2] == 1) else np.eye(3)

    a = static_bound(m, bc, [0, 0, -1], 0.5, 0, tension=0.8, tol=0.01)
    assert a["lower"] <= 0.8 <= a["upper"]
    assert a["stable"]["equilibrium_error"] < 1e-6
    fixed = np.broadcast_to(m.xyz[:, 2, None] == 1, m.xyz.shape)
    b = kinematic_bound(
        m, fixed, Solid(m, 1, 0.2, gamma=1).gravity(), 0.5, 0, tension=0.8, tol=0.01
    )
    assert b["upper"] >= 0.8


def test_bound_geometry_errors():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    with pytest.raises(ValueError):
        static_bound(m, lambda p: np.array([[1, 1, 1]]), [0, 0, -1], 1, 0)
    with pytest.raises(ValueError):
        kinematic_bound(m, m.xyz == 0, m.xyz, 1, 0)


def specimens():
    m, (_, _, z) = cube()
    # Separate specimens avoid confinement from dissimilar neighbouring zones.
    both = Mesh(
        np.vstack([m.vertices, m.vertices + [2, 0, 0]]),
        np.vstack([m.corners, m.corners + len(m.xyz)]),
        1,
    )
    return (
        both,
        np.tile(m.xyz == 0, (2, 1)),
        np.tile(z, (2, 1)),
        both.vertices[both.corners].mean(1)[:, 0] < 1,
    )


def test_mixed_rock_and_soil():
    m, lock, z, mask = specimens()
    rock = (np.full(len(mask), 100.0), 2.0, 0.04, 0.5, 1.0)
    for b, expected in [(mask, 12), (~mask, 12), (False, 12), (True, 20)]:
        result = limit3d(m, lock, 6, 0, 0 * z, z, rock=rock, rock_mask=b)
        assert result["multiplier"] == pytest.approx(expected, rel=1e-5)
    with pytest.raises(ValueError):
        limit3d(m, lock, 10, 0, z, z, rock_mask=mask)


def test_mixed_rock_reduction():
    m, lock, z, a = specimens()
    law = (100.0, 2.0, np.full(len(a), 0.04), 0.5, 2.0)
    for level, sign in [(9, 1), (11, -1)]:
        r = limit3d(m, lock, 5, 0, z * 0, level * z, margin=True, rock=law, rock_mask=a)
        assert r["reserve"] * sign > 0


def test_adaptive_path_reject_and_repeat():
    m, (_, _, z) = cube()
    s = Solid(m, 100, 0.3)
    start = s.solve(0 * z, m.xyz == 0)
    # Exact linear response for a force path.
    rows = list(
        adaptive_path(s, m.xyz == 0, [0.5, 1], lambda q: {"load": q * z}, initial=start)
    )
    assert rows[-1]["substeps"] == 2
    assert np.allclose(
        rows[-1]["state"].displacement, s.solve(z, m.xyz == 0).displacement
    )
    assert not start.displacement.any()
    with pytest.raises(ValueError):
        list(adaptive_path(s, m.xyz == 0, [1], lambda q: {"load": q * z, "steps": 2}))


def test_adaptive_duncan_commit():
    m, (_, _, z) = cube()
    spec = {
        "model": "duncan",
        "K": 100,
        "nu": 0.3,
        "p_ref": 100.0,
        "n": 0.5,
        "c": 5.0,
        "phi": 30.0,
        "rf": 0.75,
        "plastic": False,
    }
    s = Solid(m, 100, 0.3, strength=spec)
    a = s.solve(z * 0, m.xyz == 0)

    def path(max_cuts):
        return next(
            adaptive_path(
                s,
                m.xyz == 0,
                [1.0],
                lambda q: {"load": 8 * q * z},
                initial=a,
                rtol=0.005,
                max_cuts=max_cuts,
            )
        )

    with pytest.raises(ArithmeticError):
        path(0)
    row = path(10)
    assert row["rejected"] > 0 and row["max_ratio"] <= 1
    assert not a.displacement.any() and not a.history.any()
    fine = s.solve(8 * z, m.xyz == 0, steps=128)
    assert np.allclose(
        row["state"].displacement, fine.displacement, rtol=0.05, atol=1e-9
    )


def test_undrained_then_open():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 1000.0, 0.2)
    top = m.vertices[:, 2] == 1
    f = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -10])
    fixed = np.c_[np.ones((len(m.xyz), 2), bool), m.xyz[:, 2] == 0]
    a = next(s.consolidate(fixed, ~np.ones_like(top), None, 10, [1], f, storage=1e-5))
    expected = 10 / (1 + 1e-5 * 1000 * 0.8 / (1.2 * 0.6))
    assert np.allclose(a["pressure"], expected)
    assert a["drained_volume"] == 0
    b = next(s.consolidate(fixed, top, 1.0, 10, [1], f, storage=1e-5, initial=a))
    assert b["pressure"].max() < expected and b["drained_volume"] > 0
    assert b["fluid_residual"] < 1e-9
    assert np.allclose(a["pressure"], expected)
    with pytest.raises(ValueError):
        next(s.consolidate(fixed, top, None, 10, [1], f))


def test_hinge_tangent_and_balance():
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2], 1)
    ids = np.flatnonzero((m.xyz[:, :2] == 0).all(1))
    m, b = beam_nodes(m, ids)
    member = BondedBeam(m, b, ids, 100, 50, 40, 100, 2, 1, 0.1, moment_capacity=0.8)
    u = m.xyz * 0
    u[b[1], 0] = 0.02
    f, K, h = member.evaluate(u)
    assert np.linalg.norm(h["moment"]) == pytest.approx(0.8)
    assert np.allclose(f.reshape(-1, 3).sum(0), 0)
    d = np.random.default_rng(3).normal(size=u.shape)
    num = (member.evaluate(u + 1e-7 * d)[0] - member.evaluate(u - 1e-7 * d)[0]) / 2e-7
    assert np.allclose(num, K @ d.ravel(), atol=1e-6)
    assert np.linalg.norm(member.evaluate(u * 0.9, h)[2]["moment"]) < 0.8


def test_install_remove_beam():
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2], 1)
    ids = np.flatnonzero((m.xyz[:, :2] == 0).all(1))
    m, b = beam_nodes(m, ids)
    member = BondedBeam(m, b, ids, 100, 50, 40, 100, 2, 1, 0.1)
    s = Solid(m, 2000, 0.3, piles=[member])
    lock = np.ones_like(m.xyz, bool)
    u = 0 * m.xyz
    u[ids, 2] = 0.02
    a = s.solve(u * 0, lock, member_active=[False], prescribed=u)
    assert a.pile_state == (None,)
    r = s.solve(u * 0, lock, previous=a, member_active=[True], prescribed=u)
    assert np.allclose(r.pile_state[0]["shaft"], 0)
    u[ids, 2] += 0.01
    h = s.solve(u * 0, lock, previous=r, prescribed=u)
    assert np.allclose(h.pile_state[0]["shaft"], -0.4)
    removed = s.solve(u * 0, lock, previous=h, member_active=[False], prescribed=u)
    again = s.solve(u * 0, lock, previous=removed, member_active=[True], prescribed=u)
    assert np.allclose(again.pile_state[0]["shaft"], 0)


def test_envelope_return():
    law = BondEnvelope([0, 0.1, 0.2, 0.4], [0, 10, 15, 8], [2])
    f, k, p, h = law.evaluate(np.array([0.15]), 0.0, 0.0)
    assert f[0] == pytest.approx(25)
    assert k[0] == pytest.approx(100)
    assert law.evaluate(np.array([0.12]), p, h)[0][0] == pytest.approx(19)
    assert law.evaluate(np.array([0.3]), p, h)[1][0] == pytest.approx(-70)
    assert law.evaluate(np.array([0.5]), p, h)[0][0] == pytest.approx(16)


def test_mobility_return_consistent_derivatives():
    fit = CyclicPressureCurve(0.2, 1.0, 0.5, 43.0, 1.0e-4)
    model = CyclicMobility(fit, 34, 22, 4)

    def trial(q):
        return model.response(np.array([q]), 10.0, 9000.0)

    for g in [0.0006, 0.004, 0.012, -0.009]:
        stress, kt, _, ds, _ = trial(g)
        plus = trial(g + 1.0e-9)
        minus = trial(g - 1.0e-9)
        assert np.allclose(kt, (plus[0] - minus[0]) / 2.0e-9, atol=1.0e-4)
        assert np.allclose(ds, (plus[2] - minus[2]) / 2.0e-9, atol=1.0e-6)
        assert abs(stress[0]) <= 33 * np.tan(np.deg2rad(34)) + 1e-10
    assert abs(model.response(np.array([0.01]), 42.0, 9000.0)[0][0]) < abs(
        trial(0.01)[0][0]
    )


def test_mobility_dynamic_interior():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    law = CyclicMobility(CyclicPressureCurve(0.2, 1.0, 0.5, 43.0, 1.0e-4), 34, 22, 4)
    s = Solid(m, 30000, 0.3, gamma=18)
    fixed = np.ones_like(m.xyz, bool)
    fixed[m.xyz[:, 2] > 0, 0] = False
    forces = m.traction((m.vertices[m.faces, 2] == 1).all(1), [4, 0, 0])
    r = next(
        s.consolidate(
            fixed,
            np.zeros(len(m.vertices), bool),
            None,
            9.81,
            [0.3],
            forces,
            acceleration=lambda t: np.zeros(3),
            cyclic=law,
            storage=law.storage,
        )
    )
    assert (
        r["pressure"].mean() > 0
        and r["mechanical_residual"] < 1e-7
        and r["fluid_residual"] < 1e-8
    )


def test_trace_area_orientation_and_intersections():
    from fem3d_traces import trace_mesh

    m = Mesh.box([0, 1, 2], [0, 1], [0, 1, 2], 1)
    faces = np.sort(
        m.corners[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3),
        axis=1,
    )
    f = np.unique(faces, axis=0)
    facets = f[
        np.all(m.vertices[f, 0] == 1, axis=1) | np.all(m.vertices[f, 2] == 1, axis=1)
    ]
    nodes, cells, pairs = trace_mesh(m, facets)
    assert len(cells) == 8
    assert len(pairs) == 12
    assert sum(w for _, _, _, w in pairs) == pytest.approx(4)
    assert np.sum((nodes == [1, 1]).all(1)) == 4
    for a, b, t, w in pairs:
        assert np.allclose(nodes[a], nodes[b])
        assert np.linalg.norm(t) == pytest.approx(1)
        # Left node belongs to triangles on the left of the directed cut.
        tri = cells[np.any(cells == a, axis=1)]
        assert np.min((nodes[tri].mean(1) - nodes[a]) @ np.array([-t[1], t[0]])) > 0
    with pytest.raises(ValueError):
        trace_mesh(m, facets, end=0.5)


@pytest.mark.parametrize("material", [None, (10.0, 30.0, 5.0)])
def test_sliding_block_trace(material):
    from fem3d_traces import trace_reduction

    mesh = Mesh.sweep(
        [[0, 0], [4, 0], [3, 2], [1, 1], [2, 2]],
        [[0, 1, 3], [3, 1, 2], [3, 2, 4]],
        [0, 1],
        1,
    )
    joint = np.array([[2, 3, 8], [2, 7, 8]])
    r = trace_reduction(mesh, joint, 1, (0, 30), material)
    expected = np.tan(np.pi / 6) / 0.5
    assert r["lower"] <= expected <= r["upper"]
