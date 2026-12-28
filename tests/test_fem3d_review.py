import numpy as np
import pytest

from examples.verify_fem3d_core import cube
from examples.verify_fem3d_inputs import sample, wedge
from examples.verify_fem3d_interaction import pile
from fem3d import Mesh, Solid
from fem3d_interaction import ByrnePressure, JointNetwork
from fem3d_limit import limit3d, strength_reduction
from fem3d_paths import split_network


def test_joint_network_history():
    m = Mesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]],
        [[0, 1, 2, 3], [0, 2, 1, 4]],
        1,
    )
    m, left, right = split_network(m, [[0, 1, 2]])
    joint = JointNetwork(
        m, left, right, 1000, 500, 3, 30, tension=1, residual=1, distance=0.02
    )
    u = np.zeros_like(m.xyz)
    u[right] = -0.01 * joint.n + [0.01, 0, 0]
    f, K, state = joint.evaluate(u)
    assert np.allclose(f.reshape(-1, 3).sum(0), 0)
    assert np.allclose(state["normal"], -10)
    assert np.allclose(state["shear"], 5)
    u[right] += [0.01, 0, 0]
    f, K, state = joint.evaluate(u)
    assert state["total"].min() > 0
    perturb = np.zeros_like(u)
    perturb[right] = [0.1, 0.2, 0.3]
    assert np.allclose(
        (joint.evaluate(u + 1e-7 * perturb)[0] - f) / 1e-7,
        K @ perturb.ravel(),
        atol=1e-4,
    )
    u[right] = 0.01 * joint.n
    f, _, opened = joint.evaluate(u, state)
    assert np.allclose(f, 0) and opened["broken"].all()
    u[right] = -0.01 * joint.n + [0.1, 0, 0]
    closed = joint.evaluate(u, opened)[2]
    assert np.allclose(closed["shear"], 10 * np.tan(np.radians(30)))


def test_tension_and_margin():
    m, (_, _, d) = cube()
    fixed = m.xyz == 0
    v = limit3d(m, fixed, 10, 0, 0 * d, -d, tension=1.0)
    assert v["multiplier"] == pytest.approx(1, abs=1e-5)
    b = strength_reduction(m, fixed, 1, 0, d, margin=True, tension=1)
    assert b["lower"] <= 2 <= b["upper"]
    assert b["stable"]["reserve"] >= 0 > b["unstable"]["reserve"]


def test_beam():
    data = np.array(list(pile()))
    assert np.allclose(data[:, 1], data[:, 2])
    assert data[5, 1] == pytest.approx(12)
    assert data[5, 3] > 0 and data[5, 4] > 0 and data[-1, 1] < 0


def test_halfcycle():
    law = ByrnePressure(15, 20000, 100)
    _, old = law.advance([0.004])
    p, new = law.advance([0.003], old)
    assert p[0] == pytest.approx(20000 * 0.5 * 8.7 * 15 ** (-1.25) * 0.002)
    assert new[-1][0] > 0 and old[-1][0] == 0
    m, _ = cube()
    s = Solid(m, 5000, 0.25, gamma=20)
    ag = np.zeros((40, 3))
    ag[:, 0] = np.sin(np.arange(40) * 0.6)
    res = list(
        s.earthquake(
            np.repeat((m.xyz[:, 2] == 0)[:, None], 3, axis=1),
            9.81,
            0.005,
            ag,
            cyclic_pressure=law,
        )
    )
    assert 0 < max(res[-1][1].pressure) <= 100


def test_input_checks():
    assert wedge() == pytest.approx(0.280, abs=0.001)
    for case in ("E44", "3D30", "3D31"):
        assert abs(sample(case)[-1]) < 1e-10


def test_hoek_brown_unconfined_reduction():
    from scipy.sparse import csr_matrix

    from fem3d_limit import solve_cones

    # Unit compressive load with zero lateral stress gives UCS * s**a / F.
    result = solve_cones(
        csr_matrix([[-1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        np.ones(1),
        0,
        0,
        np.zeros(2),
        np.array([1.0, 0.0]),
        rock=(100, 2, 0.25, 0.5, 2),
    )
    assert result["multiplier"] == pytest.approx(25)


def test_reject_mixed_rock_section():
    from fem3d_limit import section_ssr

    with pytest.raises(ValueError, match="homogeneous"):
        next(
            section_ssr(
                [(0, 3), (2, 1)],
                [(0, 0, 20), (1, 20, 21)],
                layers=[[(0, 0.5), (2, 0.5)]],
                rock=(100, 2, 0.25, 0.5),
            )
        )
