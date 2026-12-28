import numpy as np
import pytest

from examples.verify_fem3d_core import cube, planes
from fem3d import Mesh, Solid
from fem3d_limit import footing, refine_tetrahedra, strength_reduction
from fem3d_paths import Link, free_field, joint_stiffness, split_network
from fem3d_water import Tabulated


def test_capacity():
    data = []
    planes(lambda name, unit, q, ref: data.append(q / ref), False)
    assert len(data) == 6 and np.allclose(data, 1, rtol=1e-5)
    assert footing(3, 15, 30, 100, 0, 0, False, divisions=8)[
        "multiplier"
    ] == pytest.approx(100 * (2 + np.pi), rel=0.05)


def test_strength_and_refinement():
    m, (_, _, d) = cube()
    r = strength_reduction(m, m.xyz == 0, 1, 0, d)
    assert r["lower"] <= 2 <= r["upper"]
    new, parents = refine_tetrahedra(m, m.volume)
    assert len(new.cells) > len(m.cells)
    assert np.allclose(np.bincount(parents, new.volume), m.volume)
    assert all(np.any(np.ptp(face, axis=0) == 0) for face in new.vertices[new.faces])


def test_split_and_link():
    m = Mesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]],
        [[0, 1, 2, 3], [0, 2, 1, 4]],
        1,
    )
    m, left, right = split_network(m, [[0, 1, 2]])
    assert len(m.xyz) == 8
    K, traction = joint_stiffness(m, left, right, 100, 10)
    u = np.zeros_like(m.xyz)
    u[right] = [1, 0, 1]
    assert np.allclose(traction(u), [[100], [10]])
    assert np.allclose((K @ u.ravel()).reshape(-1, 3).sum(0), 0)
    l = Link(m, [left[0, 0], right[0, 0]], [1, 0, 0], 10, 0, 5, 1)
    _, _, state = l.evaluate(u)
    assert state["force"][0] == 5
    assert l.evaluate(0.9 * u, state)[2]["force"][0] == pytest.approx(4)


def test_freefield():
    m, _ = cube()
    f = free_field(
        Solid(m, 1000, 0.25, gamma=20),
        (m.xyz[m.faces, 0] == 0).all(1),
        10,
        0.01,
        [0, 1, 1],
    )
    v, force = f(0.02)
    assert not np.any(v[m.xyz[:, 2] == 0])
    assert v[:, 0].min() < 0 and np.linalg.norm(force) > 0


def test_injection():
    curve = Tabulated([[0, 1], [2, 0.01]], [[0, 0.4], [2, 0.2]])
    assert np.allclose(curve(-1), [0.1, 0.3, 0.1])
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(
        m, 1000, 0.25, strength={"phi": 20, "c": 10, "dilation": 0, "tension": 10}
    )
    top = m.vertices[:, 2] == 1
    r = next(
        s.consolidate(
            m.xyz == 0,
            top,
            0.01,
            10,
            [0.1],
            0 * m.xyz,
            storage=0.001,
            sources=(~top) * 0.001,
            boundary_pressure=0.01,
        )
    )
    assert np.allclose(r["pressure"][top], 0.01)
    assert max(abs(r["balance"][~top])) < 1e-8


def test_newton_flow():
    m, _ = cube()
    s = Solid(m, 1000, 0.25)
    curve = Tabulated([[0, 1], [2, 0.01]], [[0, 0.4], [2, 0.2]])
    r = next(
        s.richards(
            1, curve, 0, {0: 0.2, 7: 0.2}, [1], steady=True, conductivity_tangent=True
        )
    )
    assert np.allclose(r["head"], 0.2)


def test_turn():
    from fem3d_paths import miter_sweep

    # Linear section from x=0 to 1. Centroid at 1/3 so a right turn
    # shortens the total centroid path by two thirds.
    triangle = [[0, 0], [1, 0], [0, 1]]
    cells = [[0, 1, 2]]
    m = miter_sweep(triangle, cells, [[0, 0], [0, 5], [5, 5]], spans=3)
    assert m.volume.sum() == pytest.approx(0.5 * (10 - 2 / 3))
    with pytest.raises(ValueError):
        miter_sweep(triangle, cells, [[0, 0], [0, 0.5], [5, 0.5]])
