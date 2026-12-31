"""Three-dimensional patch, equilibrium, material, flow, staging and transient tests."""

import numpy as np
import pytest

from fem3d import Solid, constitutive, tensor
from fem3d_mesh import Mesh


@pytest.mark.parametrize("order", [1, 2])
def test_affine_patch(order):
    m = Mesh.box([0, 1, 2], [0, 0.4, 1], [0, 0.5, 1], order)
    assert m.volume.sum() == pytest.approx(2)
    s = Solid(m, 12000, 0.3)
    u = m.xyz @ np.array(
        [[0.01, 0.003, 0.005], [0.004, 0.02, 0.006], [0.009, 0.01, 0.03]]
    )
    assert np.allclose(s.strain(u), [0.01, 0.02, 0.03, 0.007, 0.016, 0.014])
    fixed = np.zeros_like(u, bool)
    fixed[m.face_nodes(m.faces)] = True
    r = s.solve(np.zeros_like(u), fixed, prescribed=u)
    assert r.displacement == pytest.approx(u, abs=1e-11)
    assert np.allclose(r.reaction.sum(0), 0, atol=1e-10)
    assert np.allclose(np.cross(m.xyz, r.reaction).sum(0), 0, atol=1e-10)


def cube(order=2):
    m = Mesh.box([0, 1], [0, 1], [0, 1], order)
    x, y, z = m.xyz.T
    fixed = np.column_stack([x == 0, y >= 0, z == 0])
    top = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -1])
    side = m.traction((m.vertices[m.faces, 0] == 1).all(1), [-1, 0, 0])
    return m, fixed, top, side


@pytest.mark.parametrize("order", [1, 2])
def test_plaxis_cube(order):
    m, fixed, top, side = cube(order)
    r = Solid(m, 1000, 0.25).solve(top + side, fixed)
    assert np.allclose(r.displacement, -0.000625 * m.xyz * [1, 0, 1])
    assert np.allclose(r.effective, [-1, -0.5, -1, 0, 0, 0])
    assert np.allclose(r.reaction.sum(0), [1, 0, 1])


def test_yield_and_restart():
    m, fixed, top, side = cube()
    s = Solid(m, 1000, 0.25, strength={"phi": 30, "c": 1})
    initial = s.solve(top + side, fixed)
    cap = m.plane(2, 1)
    fixed[cap, 2] = True
    u = np.zeros_like(top)
    u[cap, 2] = -0.009
    r = s.solve(side, fixed, previous=initial, prescribed=u, steps=5)
    assert -r.reaction[cap, 2].sum() == pytest.approx(3 + 2 * np.sqrt(3))
    assert np.all(r.plastic > 0) and np.all(initial.plastic == 0)
    fixed[cap, 2] = False
    trial = next(s.reduce_strength(initial, top + side, fixed, [1.2]))
    assert trial["converged"] and trial["increment"] < 1e-10


@pytest.mark.parametrize(
    "law",
    [
        {"phi": 30, "c": 1},
        {"model": "hb", "ucs": 25, "mi": 8, "gsi": 45, "disturbance": 0},
    ],
)
def test_rotation_invariance(law):
    m, _, _, _ = cube()
    s = Solid(m, 1000, 0.25, strength=law)
    x = np.tile([-30, -10, -2, 0, 0, 0.0], (len(s.D), 1))
    rot = np.linalg.qr(np.array([[1, 2, 3], [3, 1, 2], [2, 3, 1.0]]))[0]
    t = rot @ tensor(x) @ rot.T
    v = t[:, [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
    a = constitutive(x, s.D, s.law)
    b = constitutive(v, s.D, s.law)
    assert a[2].min() > 0
    assert np.allclose(rot @ tensor(a[0]) @ rot.T, tensor(b[0]), atol=1e-8)


def test_flow_and_pressure():
    m = Mesh.box([0, 0.5, 1], [0, 1], [0, 1])
    s = Solid(m, 1000, 0.25)
    h, q, r = s.flow(
        np.tile([2, 3, 4], (len(m.cells), 1)),
        {i: x for i, (x, _, _) in enumerate(m.vertices) if x != 0.5},
    )
    assert np.allclose(q, [-2, 0, 0])
    assert h == pytest.approx(m.vertices[:, 0])
    assert abs(r.sum()) < 1e-12
    a = s.solve(
        np.zeros_like(m.xyz), np.ones_like(m.xyz, bool), pressure=np.ones(len(h)) * 7
    )
    assert a.reaction[m.plane(2, 1), 2].sum() == pytest.approx(-7)


def test_transient_mass_and_consolidation():
    m = Mesh.box([0, 1], [0, 1], np.linspace(0, 10, 9))
    s = Solid(m, 50000, 0, gamma=20)
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 2] = m.xyz[:, 2] == 0
    assert 1 / s.modes(fixed, 9.81, 1)[0][0] == pytest.approx(0.25542, rel=1e-4)
    assert s.mass(9.81).sum() == pytest.approx(600 / 9.81)
    f = m.traction((m.vertices[m.faces, 2] == 10).all(1), [0, 0, -1])
    hist = list(s.history(fixed, 9.81, 0.005, [f] * 6))
    assert hist[-1][1][0, :, 2].min() < 0
    drains = m.vertices[:, 2] == 10
    t = list(s.consolidate(fixed, drains, 0.01, 9.81, [0.1, 1, 1000], f))
    assert np.max(abs(t[0]["balance"][~drains])) < 1e-10
    assert t[-1]["displacement"][:, 2].min() == pytest.approx(-10 / 50000, rel=0.002)
    assert t[0]["pressure"].max() > t[-1]["pressure"].max()


def test_staging_and_inactive_load():
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2])
    s = Solid(m, 1000, 0.25, gamma=10)
    fixed = m.xyz == 0
    first = s.solve(s.gravity(), fixed)
    on = m.vertices[m.corners, 2].mean(1) < 1
    second = s.solve(s.gravity(on), fixed, previous=first, active=on, steps=3)
    assert second.reaction[:, 2].sum() == pytest.approx(10)
    third = s.solve(s.gravity(on), fixed, previous=second)
    assert np.array_equal(third.active, on)
    assert first.reaction[:, 2].sum() == pytest.approx(20)
    assert np.allclose(second.effective[np.repeat(~on, 4)], 0)
    with pytest.raises(ValueError):
        s.solve(s.gravity(), fixed, active=on)


def test_platen_and_bonded_bar():
    m, fixed, f, _ = cube()
    top = m.plane(2, 1)
    f[4, 2] -= 0.1
    r = Solid(m, 1000, 0.25, bars=[(0, 1, 1000)]).solve(f, fixed, ties=[3 * top + 2])
    assert np.ptp(r.displacement[top, 2]) < 1e-12
    assert r.reaction[:, 2].sum() == pytest.approx(-f[:, 2].sum())
    with pytest.raises(ValueError):
        Solid(m, 1000, 0.25).solve(f, fixed, ties=[[0, 1]])


def test_invalid_mesh_and_unrestrained_system():
    with pytest.raises(ValueError):
        Mesh(np.zeros((4, 3)), [[0, 1, 2, 3]])
    m, _, top, _ = cube()
    with pytest.raises(ArithmeticError):
        Solid(m, 1000, 0.25).solve(top, np.zeros_like(top, bool))
    with pytest.raises(ValueError):
        Solid(m, 1000, 0.5)


def test_surface_data_validation():
    m, _, _, _ = cube()
    with pytest.raises(ValueError, match="traction"):
        m.traction(np.ones(len(m.faces), bool), -100)
    with pytest.raises(ValueError, match="section"):
        Mesh.sweep([[0], [1], [2]], [[0, 1, 2]], [0, 1])


def test_rejected_consolidation_step_restarts_from_last_accepted_state(monkeypatch):
    """A failure after one Newton update must not seed the two smaller steps."""
    mesh = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    solid = Solid(mesh, 5000.0, 0.25, gamma=18.0)
    gravity = solid.gravity()

    def run(times):
        return list(
            solid.consolidate(
                mesh.xyz == 0,
                mesh.vertices[:, 2] == 1,
                0.01,
                10.0,
                times,
                lambda time: gravity * time,
                storage=0.001,
                max_cuts=1,
            )
        )

    expected = run([0.5, 1.0])
    original = solid.internal
    calls = 0

    def fail_once(stress):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ArithmeticError("Reject the first trial after updating displacement")
        return original(stress)

    monkeypatch.setattr(solid, "internal", fail_once)
    actual = run([1.0])
    assert [step["cut_depth"] for step in actual] == [1, 1]
    for trial, direct in zip(actual, expected, strict=True):
        for key in (
            "time",
            "displacement",
            "pressure",
            "effective",
            "plastic",
            "balance",
        ):
            np.testing.assert_allclose(trial[key], direct[key], atol=1e-12)


@pytest.mark.parametrize(
    "constraints, message",
    [
        ({"ties": [[0, 1]]}, "Invalid consolidation constraint"),
        ({"pressure_ties": [[0, 0]]}, "Invalid corner pressure tie"),
        ({"pressure_ties": [[0, 1], [1, 2]]}, "Invalid corner pressure tie"),
    ],
)
def test_consolidation_rejects_blocked_and_overlapping_ties(constraints, message):
    mesh = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    solid = Solid(mesh, 1000.0, 0.25)
    fixed = np.zeros_like(mesh.xyz, bool)
    fixed[0, 0] = True
    with pytest.raises(ValueError, match=message):
        next(
            solid.consolidate(
                fixed,
                np.zeros(len(mesh.vertices), bool),
                None,
                10.0,
                [1.0],
                np.zeros_like(mesh.xyz),
                **constraints,
            )
        )


def test_cyclic_loading_preserves_displacement_control_weights():
    """Cyclic pressure integration and displacement control use different weights."""
    from fem3d_interaction import CyclicMobility, CyclicPressureCurve

    mesh = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    solid = Solid(mesh, 30000, 0.3, gamma=18)
    law = CyclicMobility(CyclicPressureCurve(0.2, 1.0, 0.5, 43.0, 1e-4), 34, 22, 4)
    fixed = np.ones_like(mesh.xyz, bool)
    fixed[mesh.xyz[:, 2] > 0, 0] = False
    top = (mesh.vertices[mesh.faces, 2] == 1).all(axis=1)
    pattern = mesh.traction(top, [4, 0, 0])

    def target(time):
        return 0.003 * time

    steps = solid.consolidate(
        fixed,
        np.zeros(len(mesh.vertices), bool),
        None,
        9.81,
        [0.1, 0.2, 0.3],
        pattern,
        acceleration=lambda _: np.zeros(3),
        cyclic=law,
        storage=law.storage,
        control=(pattern, target),
    )
    for step, time in zip(steps, [0.1, 0.2, 0.3], strict=True):
        assert np.sum(step["displacement"] * pattern) == pytest.approx(target(time))
        assert step["pressure"].mean() > 0
        assert step["mechanical_residual"] < 1e-8
        assert step["fluid_residual"] < 1e-8
