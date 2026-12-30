from dataclasses import replace

import numpy as np
import pytest

from examples.verify_fem3d_trigger import intact
from fem3d import Mesh, Solid, substep_return
from fem3d_group import GroupPile, interpolate, pile_group
from fem3d_limit import localized_reduction
from fem3d_paths import DuncanChang
from fem3d_transfer import ShaftSoil, slip_force


@pytest.mark.parametrize("order", [1, 2])
def test_embedded_interpolation(order):
    m = Mesh.box([0, 1], [0, 1], [0, 1], order)
    p = np.array([[0.1, 0.35, 0.4], [0.5, 0.5, 0.5], [1, 0.91, 0]])
    S = interpolate(m, p)
    np.testing.assert_allclose(S @ m.xyz, p, atol=1e-14)
    if order == 2:
        np.testing.assert_allclose(S @ (m.xyz**2), p**2, atol=1e-14)
    with pytest.raises(ValueError):
        interpolate(m, [[1.01, 0, 0]])


def fixture():
    m = Mesh.box([0, 0.5, 1], [0, 0.5, 1], [-1, -0.5, 0], 1)
    p = GroupPile(
        [0.25, 0.3, 0],
        [0, 0, -1],
        [1, 0, 0],
        1,
        0.42,
        [0.01, 0.002, 0],
        10000,
        [1, 1],
        [1500, 1800, 1000],
        ShaftSoil(10, 25, 18, (0.5, 0.5), 2, lateral_interaction=True),
        8,
    )
    return Solid(m, 20000, 0.25), p


def test_group_rigid_host_limit():
    s, p = fixture()
    result = pile_group(s, np.ones_like(s.mesh.xyz, bool), [p])
    single = slip_force(
        p.length,
        p.depth,
        p.axis,
        p.transverse,
        p.motion,
        p.EA,
        p.EI,
        p.shaft,
        divisions=p.divisions,
        soil=p.soil,
    )
    np.testing.assert_allclose(result["forces"][0], single["force"], atol=1e-7)


def test_soil_transfers_load_to_unloaded_pile():
    s, p = fixture()
    q = replace(p, head=[0.75, 0.3, 0], motion=[0, 0, 0])
    fixed = np.repeat((s.mesh.xyz[:, 2] == -1)[:, None], 3, axis=1)
    r = pile_group(s, fixed, [p, q])
    inv = pile_group(s, fixed, [q, p])
    assert np.linalg.norm(r["forces"][1]) > 1e-5
    np.testing.assert_allclose(r["balance"], 0, atol=1e-7)
    np.testing.assert_allclose(r["forces"], inv["forces"][::-1], atol=1e-7)


def test_local_return_tangent():
    s = Solid(
        Mesh.box([0, 1], [0, 1], [0, 1], 1),
        1000,
        0.25,
        strength={"phi": 20, "c": 1, "dilation": 0, "tension": 1.0e6},
    )
    stress = np.tile([-4.0, -5, -6, 0, 0, 0], (len(s.D), 1))
    x = np.array([0.002, -0.003, -0.014, 0.003, 0.001, 0.004])

    def evaluate(y):
        return substep_return(stress, np.tile(y, (len(stress), 1)), s.D, s.law, 3)

    _, J, m = evaluate(x)
    assert min(m) > 0
    fd = np.column_stack(
        [
            (evaluate(x + h)[0][0] - evaluate(x - h)[0][0]) / 2e-8
            for h in np.eye(6) * 1e-8
        ]
    )
    np.testing.assert_allclose(J[0], fd, atol=2e-5)


def test_pressure_event():
    law = intact(dilation_memory=True)
    a = list(law.stress_cycles(12.4, 30000 / 2.6, samples=16, cycles=1, ru_limit=0.1))
    assert a[-2][2] < 0.1 * law.sigma <= a[-1][2]
    assert a[-1][0] < 1
    with pytest.raises(ValueError):
        list(law.stress_cycles(1, 1, ru_limit=2))


def test_dilation_hold():
    law = intact(dilation_memory=True)
    first = law.response([[0.012, 0]], 0, 10000)
    state = list(first[-1])
    state[2] = state[2] * (0.9 * law.friction * 43 / first[0][0, 0])
    a = law.response([[0.012, 0]], 0, 10000, state)
    b = law.response([[0.012, 0]], 0, 10000, a[-1])
    assert a[-1][3][0] > 0
    assert abs(b[2][0]) < 1.0e-12


def test_duncan_state_history():
    p = {
        "K": 300,
        "Kur": 3000,
        "c": 0,
        "phi": 35.5,
        "p_ref": 100,
        "nu": 0.35,
        "n": 0.55,
        "rf": 0.83,
        "plastic": False,
        "state_exponent": 0.25,
    }
    initial = np.array([[-200.0, -150, -100, 0, 0, 0]])
    law = DuncanChang(initial, p, None)
    old = law.history.copy()
    law.refresh(initial * 0.5)
    np.testing.assert_allclose(law.history, old)
    assert law.D[0, 3, 3] > DuncanChang(initial * 0.5, p, None).D[0, 3, 3]
    law.refresh(2 * initial)
    np.testing.assert_allclose(law.history, old * 2**0.25)


def test_localized_indicator(monkeypatch):
    import fem3d_limit

    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)

    def solve(mesh):
        return {
            "unstable": {
                "strain": np.tile([0.0, 0, 0, 1.0, 0, 0], (len(mesh.points), 1))
            }
        }

    monkeypatch.setattr(fem3d_limit, "strength_reduction", solve)
    levels = list(localized_reduction(m, lambda mesh, ids: {}))
    assert levels[1]["cells"] > levels[0]["cells"]
    for r in levels:
        assert r["participation"] == pytest.approx(1)
        np.testing.assert_allclose(r["centroid"], 0.5)


def test_pressure_reversal_near_mobility():
    law = intact(dilation_memory=True)
    last = list(
        law.stress_cycles(12.4, 30000 / 2.6, samples=128, cycles=2, ru_limit=0.95)
    )[-1]
    assert 1.98 < last[0] < 2
    assert 0.95 <= last[2] / law.sigma < 0.951
    assert last[3] < 1e-8


@pytest.mark.parametrize("full_path", [True, False])
def test_state_tangent(full_path):
    spec = {
        "K": 300,
        "Kur": 3000,
        "n": 0.55,
        "c": 0,
        "phi": 35.5,
        "nu": 0.35,
        "p_ref": 100,
        "rf": 0.83,
        "state_exponent": 0.25,
        "full_path": full_path,
        "integration": "midpoint",
        "plastic": False,
    }
    s = np.array([[-200.0, -150, -100, 0, 0, 0]])
    m = DuncanChang(s, spec, None)
    m.history += 0.025
    de = np.zeros((1, 6))
    de[0, 3] = 0.00003

    def response(x):
        return m.update(s, x)

    J = response(de)[1][0]
    fd = np.column_stack(
        [
            (response(de + h)[0][0] - response(de - h)[0][0]) / 2e-9
            for h in np.eye(6) * 1e-9
        ]
    )
    np.testing.assert_allclose(J, fd, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("order", [1, 2])
def test_face_impedance_power(order):
    m = Mesh.box([0, 1], [0, 1], [0, 1], order)
    x, _, z = m.xyz.T
    s = Solid(m, 1000, 0.25, gamma=19.62)
    C = s.absorbing((z[m.faces] == 0).all(1), 9.81, consistent=True)
    # Integral of x^2 dA on the unit square. Test normal and tangential power.
    for j, mod in enumerate([400.0, 400.0, 1200.0]):
        v = np.zeros(m.ndof)
        v[j::3] = x
        assert v @ (C @ v) == pytest.approx(np.sqrt(2 * mod) / 3)
    assert np.max(abs((C - C.T).data), initial=0) < 1e-12


def test_wave_solver_matches_direct():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    s = Solid(m, 1000, 0.25, gamma=20)
    z = m.xyz[:, 2]
    force = m.traction((z[m.faces] == 1).all(1), [0, 0, -1])

    def history(tol):
        return np.array(
            [
                r
                for _, r in s.history(
                    np.zeros_like(m.xyz, bool),
                    9.81,
                    0.002,
                    [force, force, 0 * force],
                    absorbing=(z[m.faces] == 0).all(1),
                    consistent_boundary=True,
                    iterative_tol=tol,
                )
            ]
        )

    np.testing.assert_allclose(history(1e-11), history(None), atol=1e-9)
