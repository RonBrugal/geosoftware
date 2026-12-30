import numpy as np
import pytest

from examples.verify_fem3d_core import sand
from examples.verify_fem3d_trigger import intact
from fem3d_mesh import Mesh
from fem3d_transfer import _reaction


@pytest.mark.parametrize("order", [1, 2])
def test_clipped_face_moment(order):
    mesh = Mesh(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]]),
        np.array([[0, 1, 2, 3]]),
        order,
    )
    mask = (mesh.vertices[mesh.faces, 1] == 0).all(1)
    h = 0.5
    f = mesh.water_load(mask, h, 1.0)
    np.testing.assert_allclose(f.sum(0), [0, h * h / 2 - h**3 / 6, 0])
    assert f[:, 1] @ mesh.xyz[:, 2] == pytest.approx(h**3 / 6 - h**4 / 12)
    assert not mesh.water_load(mask, 0).any()
    with pytest.raises(ValueError):
        mesh.water_load(mask, np.nan)


def test_crossed_volume():
    mesh = Mesh.crossed([0, 1, 3], [0, 1, 2], [0, 1, 4])
    assert mesh.volume.sum() == pytest.approx(24)
    mask = (mesh.vertices[mesh.faces, 2] == 4).all(1)
    np.testing.assert_allclose(mesh.water_load(mask, 5, 1.0).sum(0), [0, 0, -6])


@pytest.mark.parametrize("coupled", [True, False])
def test_yield_tangent(coupled):
    x = np.array([0.5, -0.2, 0.3])

    def evaluate(u):
        return _reaction(
            u, np.array([100.0, 200.0, 300.0]), np.array([10.0, 30.0, 20.0]), coupled
        )

    force, J = evaluate(x)
    diff = np.column_stack(
        [(evaluate(x + d)[0] - evaluate(x - d)[0]) / 2e-6 for d in np.eye(3) * 1e-6]
    )
    np.testing.assert_allclose(J, diff, atol=1e-7)
    if coupled:
        assert np.linalg.norm(force[:2] / [10, 30]) < 1


def test_trigger_localization():
    law = intact()
    steps = list(law.stress_cycles(8.6, 30000 / 2.6, samples=16, limit=0.0005))
    assert 0 < steps[-1][0] < 0.25
    assert abs(steps[-2][1]) < 0.0005 <= abs(steps[-1][1])
    assert max(row[3] for row in steps) < 1e-8
    with pytest.raises(ValueError):
        list(law.stress_cycles(1, 1, samples=7))


def test_rigid_elastic_strip():
    data = []
    sand(lambda *row: data.append(row), rigid=True, elastic_steps=1)
    assert data[-1][0] == 30
    assert min(r[2] for r in data) > 0
    assert max(r[3] for r in data) < 1.0e-6


@pytest.mark.parametrize("order", [1, 2])
def test_static_exterior_energy(order):
    from fem3d import Solid

    m = Mesh.box([0, 1], [0, 1], [0, 1], order)
    s = Solid(m, 1000, 0.25)
    outer = (m.vertices[m.faces, 0] == 1).all(1)
    K = s.far_field(outer, [0, 0, 0])
    # u_x=1/x throughout the exterior cone. Integral of x^-4 times
    # cone area x^2 from 1 to infinity is unity.
    u = np.zeros(m.ndof)
    u[::3] = 1
    assert u @ (K @ u) == pytest.approx(1200.0)
    with pytest.raises(ValueError):
        s.far_field(outer, [1, 0, 0])


def test_shared_host_transfer():
    from fem3d_transfer import elastic_shafts

    # Both shafts couple to a common translating rigid plate on a spring.
    P = np.ones((3, 1))
    m = ([0, 1, 3], 100, 4, P, [2, 0, 0])
    u, bars, error = elastic_shafts([[10]], [m, m])
    assert u[0] == pytest.approx(0.4)
    assert error < 1.0e-12
    assert sum(bars[0]["transfer"]) == pytest.approx(2)
    np.testing.assert_allclose(bars[0]["displacement"], bars[1]["displacement"])
    with pytest.raises(ValueError):
        elastic_shafts([[10]], [([0, 0, 1], 100, 4, P, [2, 0, 0])])
