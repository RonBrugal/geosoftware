import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.verify_fem3d_queries import sample
from fem3d import Mesh, Solid
from fem3d_blocks import BlockSystem
from fem3d_bounds import refine_bound
from fem3d_interaction import (
    BiaxialMobility,
    CyclicMobility,
    CyclicPressureCurve,
    GroutRock,
)
from fem3d_paths import DuncanChang, duncan_step
from fem3d_transfer import slip_force


def spec():
    return {
        "model": "duncan",
        "K": 300,
        "Kur": 1500,
        "n": 0.5,
        "phi": 32,
        "c": 2,
        "rf": 0.8,
        "p_ref": 100,
        "nu": 0.3,
        "plastic": False,
        "integration": "midpoint",
    }


def test_confined_midpoint_tangent_and_history():
    s = np.array([[-110.0, -90.0, -80.0, 3.0, 0.0, 0.0]])
    m = DuncanChang(s, spec(), None)
    old = m.history.copy()
    for sign in [-1, 1]:
        de = np.array([[sign * 0.0001, 0.0, 0.0, 0.00002, 0.0, 0.0]])
        _trial, D, _ = m.update(s, de)
        for j in range(6):
            eps = np.eye(6)[j] * 1e-8
            derivative = (m.update(s, de + eps)[0] - m.update(s, de - eps)[0]) / 2.0e-8
            assert np.allclose(derivative, D[:, :, j], rtol=1.0e-6, atol=1.0e-5)
        assert np.array_equal(old, m.history)
    m.commit(s, -abs(de))
    assert m.history[0, 0] > old[0, 0]
    with pytest.raises(ValueError):
        DuncanChang(s, dict(spec(), plastic=True), None)


def test_global_predictor_replays_original_state():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    s = Solid(m, 20000, 0.3, strength=spec())
    fixed = np.ones_like(m.xyz, bool)
    prev = s.solve(0 * m.xyz, fixed, initial=[-100, -100, -100, 0, 0, 0])
    u = -0.0001 * m.xyz
    state = duncan_step(s, prev, fixed, 0 * m.xyz, prescribed=u)
    assert np.allclose(state.displacement, u)
    assert np.all(state.effective[:, :3] < -100)
    assert s.advanced["integration"] == "midpoint" and np.all(prev.displacement == 0)
    assert np.allclose(prev.history, 0)


def system():
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2], 1)
    f = np.unique(
        np.sort(
            m.corners[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3),
            axis=1,
        ),
        axis=0,
    )
    return BlockSystem(m, f[(m.vertices[f, 2] == 1).all(1)])


def test_spatial_block_friction_and_finite_rotation():
    b = system()
    assert len(b.center) == 2
    fixed = np.broadcast_to((b.mesh.xyz[:, 2] == 0)[:, None], b.mesh.xyz.shape)
    forces = (b.center[:, 2] > 1)[:, None] * [0.4, 0, -1.0]
    result = b.capacity(fixed, forces, 0.1, np.degrees(np.arctan(0.5)))
    assert result["lower"] <= 1.5 <= result["upper"]
    before = b.geometry()[0]
    rot = Rotation.from_rotvec([1.3, -0.6, 0.1])
    b.move(rot.apply(b.center) - b.center, np.tile(rot.as_rotvec(), (2, 1)))
    x, _, _, opening = b.geometry()
    assert np.allclose(x, rot.apply(before)) and np.allclose(opening, 0)
    result2 = b.capacity(fixed, rot.apply(forces), 0.1, np.degrees(np.arctan(0.5)))
    assert result2["lower"] <= 1.5 <= result2["upper"]
    assert np.linalg.norm(result2["stable"]["contact_force"].sum(0)) == pytest.approx(
        np.linalg.norm(forces)
    )


def test_detached_blocks_cannot_carry_load():
    b = system()
    b.move((b.center[:, 2] > 1)[:, None] * [0, 0, 0.1], np.zeros((2, 3)))
    assert np.allclose(b.geometry()[3], 0.1)
    fixed = np.broadcast_to((b.mesh.xyz[:, 2] == 0)[:, None], b.mesh.xyz.shape)
    with pytest.raises(ArithmeticError):
        b.capacity(fixed, np.ones((2, 3)), 1, 30)


def test_increment_limit_cuts_and_rollback():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(
        m, 1000, 0.25, strength={"c": 1, "phi": 0, "dilation": 0, "tension": 1.0e6}
    )
    u = np.zeros_like(m.xyz)
    u[:, 0] = 0.02 * m.xyz[:, 2]

    def run(limit, cuts):
        return list(
            s.consolidate(
                np.ones_like(u, bool),
                np.zeros(len(m.vertices), bool),
                None,
                9.81,
                [1.0],
                0 * u,
                prescribed=lambda t: t * u,
                storage=0.001,
                plastic_limit=limit,
                max_cuts=cuts,
            )
        )

    base = run(None, 0)[-1]
    cap = base["peak_plastic_increment"] * 0.35
    with pytest.raises(ArithmeticError, match="increment limit"):
        run(cap, 0)
    r = run(cap, 6)
    assert len(r) > 1 and max(a["peak_plastic_increment"] for a in r) <= cap
    assert r[-1]["plastic_volume_fraction"] == pytest.approx(1.0)
    assert np.allclose(base["plastic"], r[-1]["plastic"])


def test_bound_refinement_keeps_best_and_rebuilds():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)

    def solve(mesh, ids):
        assert np.allclose(np.bincount(ids, mesh.volume), m.volume)
        return {
            "lower": 0.7,
            "upper": 1 + len(ids) * 0.01,
            "stable": {"residual": 1.0e-9},
            "unstable": {"strain": np.ones((4 * len(ids), 6))},
        }

    a, b = list(refine_bound(m, solve, endpoint="upper", levels=2))
    assert b["cells"] > a["cells"] and b["best"] == a["estimate"]


def test_grout_damage_and_tangent():
    law = GroutRock([1, 1], 0.04, 2000, 1, 0.4, 0.01, 30, [0, 0.25], 100, 3, 0.01)

    def run(d):
        return law.evaluate(np.full(2, d), 0.0, 0.0)

    f, k, slip, total = run(0.006)
    assert f[1] > f[0] > 0 and np.all(k < 0)
    assert np.allclose(k, (run(0.00600001)[0] - run(0.00599999)[0]) / 2.0e-8)
    assert np.allclose(law.evaluate(slip, slip, total)[0], 0.0)
    assert np.all(law.evaluate(np.full(2, -0.004), slip, total)[-1] > total)


def test_two_component_derivatives_and_scalar_limit():
    curve = CyclicPressureCurve(0.2, 1.0, 0.5, 43.0, 1.0e-4)
    law = BiaxialMobility(curve, 34, 22, 4)
    g = np.array([[0.0042, 0.002], [0.00051, -0.0002]])
    h = law.response(0.2 * g, 10.0, 9000.0)[-1]
    _, D, _, ds, _ = law.response(g, 10.0, 9000.0, h)
    for j in range(2):

        def value(step, j=j):
            return law.response(g + np.eye(2)[j] * step, 10.0, 9000.0, h)

        a, b = value(1.0e-9), value(-1.0e-9)
        assert np.allclose((a[0] - b[0]) / 2.0e-9, D[:, :, j], atol=2.0e-5)
        assert np.allclose((a[2] - b[2]) / 2.0e-9, ds[:, j], atol=1.0e-6)
    one = CyclicMobility(curve, 34, 22, 4)
    before = prior = None
    for value in [0, 0.004, -0.001, 0.002]:
        a = one.response([value], 10.0, 9000.0, prior)
        b = law.response([[value, 0]], 10.0, 9000.0, before)
        assert np.allclose(a[0], b[0][:, 0]) and np.allclose(a[2], b[2])
        prior, before = a[-1], b[-1]


def test_coupled_horizontal_excitation():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    law = BiaxialMobility(CyclicPressureCurve(0.2, 1.0, 0.5, 43.0, 1.0e-4), 34, 22, 4)
    s = Solid(m, 30000, 0.3, gamma=18)
    fixed = np.ones_like(m.xyz, bool)
    fixed[m.xyz[:, 2] > 0, :2] = False
    forces = m.traction((m.vertices[m.faces, 2] == 1).all(1), [4.0, 2.0, 0])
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
    assert r["pressure"].mean() > 0 and r["fluid_residual"] < 1.0e-8
    assert np.all(np.linalg.norm(r["displacement"][:, :2], axis=0) > 0)


def test_slip_force_rotation_and_balance():
    R = Rotation.from_rotvec([1, 0.2, 0.03])
    x = [[0, 0, -1], [1, 0, 0], [0.01, 0.002, 0.003]]

    def run(a):
        return slip_force(10, 3, *a, 1e5, [2e4, 3e4], [2000, 3000, 1000], divisions=30)

    a, b = run(x), run(R.apply(x))
    assert np.allclose(a["balance"], 0, atol=1.0e-7)
    assert np.allclose(R.apply(a["force"]), b["force"])


def test_water_query_interpolates_pressure_and_rejects_outside():
    m = Mesh.box([0, 1], [0, 2], [0, 1], 1)
    h = m.vertices @ [3, 4, 5]
    assert sample(m, h, 0.2, 0.6) == pytest.approx(7.6)
    with pytest.raises(ValueError):
        sample(m, h, 1.1, 0)


def test_corner_pressure_exact_work_and_validation(monkeypatch):
    import fem3d_limit

    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    fixed = np.zeros_like(m.xyz, bool)
    solid = Solid(m, 1.0, 0.2)
    p = 10 * (1 - m.vertices[:, 2])
    s = (p[m.corners] @ m.L.T).ravel()[:, None] * np.array([1, 1, 1, 0, 0, 0])
    expected = solid.internal(s).reshape(-1, 3)

    def check(mesh, lock, c, phi, dead, load, **kwargs):
        assert np.allclose(load, expected, atol=1e-12)
        return {"multiplier": float(c) / 2}

    monkeypatch.setattr(fem3d_limit, "limit3d", check)
    out = fem3d_limit.strength_reduction(m, fixed, 2, 0, m.xyz * 0, nodal_pressure=p)
    assert out["lower"] <= 1 <= out["upper"]
    with pytest.raises(ValueError):
        fem3d_limit.strength_reduction(
            m, fixed, 2, 0, m.xyz * 0, pressure=1, nodal_pressure=p
        )


def test_shared_pressure_unknown_balances_summed_sources():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 3000, 0.25)
    rate = np.zeros(len(m.vertices))
    rate[0] = 0.01

    def run(groups):
        return next(
            s.consolidate(
                np.ones_like(m.xyz, bool),
                np.zeros(len(rate), bool),
                None,
                9.81,
                [0.5],
                m.xyz * 0,
                storage=0.1,
                pressure_ties=groups,
                sources=rate,
            )
        )

    r = run([np.arange(len(rate))])
    assert np.allclose(r["pressure"], 0.05)
    assert r["fluid_residual"] < 1.0e-10 and np.linalg.norm(r["balance"]) > 0.001
    with pytest.raises(ValueError):
        run([[1, 2], [1, 3]])


def test_block_rotation_sign_and_eccentric_load():
    from fem3d_blocks import rigid_modes

    point = np.array([[2.0, -1.0, 1.0]])
    omega = np.array([1.0, 0.2, -0.1])
    assert np.allclose(
        rigid_modes(point) @ np.r_[np.zeros(3), omega], np.cross(omega, point)
    )
    b = system()
    fixed = np.broadcast_to((b.mesh.xyz[:, 2] == 0)[:, None], b.mesh.xyz.shape)
    upper = (b.center[:, 2] > 1)[:, None]
    forces = upper * [0.4, 0, -1.0]
    # A positive moment about y adds to the clockwise couple at the base.
    with pytest.raises(ArithmeticError):
        b.capacity(fixed, forces, 0.1, 30, moments=upper * [0, 0.4, 0])
    r = b.capacity(fixed, forces, 0.1, 30, moments=upper * [0, -0.4, 0])
    assert r["lower"] > 1
