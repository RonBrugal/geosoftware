from dataclasses import replace
from itertools import product
from math import factorial

import numpy as np
import pytest

from examples.verify_fem3d_horizons import horizons
from examples.verify_fem3d_trigger import intact
from fem3d import Mesh, Solid
from fem3d_group import GroupPile, pile_group
from fem3d_paths import duncan_controlled
from fem3d_sector import sector
from fem3d_transfer import ShaftSoil


def test_cubic_tetrahedron():
    m = Mesh(np.vstack([np.zeros(3), np.eye(3)]), [[0, 1, 2, 3]], cubic_rule=True)
    for powers in product(range(4), repeat=3):
        if sum(powers) <= 3:
            v = m.weights @ np.prod(m.points**powers, axis=1)
            assert v == pytest.approx(
                np.prod(list(map(factorial, powers))) / factorial(3 + sum(powers))
            )
    s = Solid(m, 100, 0.25)
    other = Solid(Mesh(m.vertices, m.corners), 100, 0.25)
    np.testing.assert_allclose(
        s.stiffness().toarray(), other.stiffness().toarray(), atol=1e-12
    )


def test_checkerboard():
    m = Mesh.box([0, 1, 3], [0, 1], [-1, 0, 2], 2, alternating=True)
    assert m.volume.sum() == pytest.approx(9)
    assert len(m.faces) == 32


def test_group_plastic_and_cap():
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
    q = replace(p, head=[0.75, 0.3, 0], motion=[0, 0, 0], transverse=[0, 1, 0])
    fixed = np.repeat((m.xyz[:, 2] == -1)[:, None], 3, axis=1)
    s = Solid(
        m, 20000, 0.25, strength={"c": 0.5, "phi": 0, "dilation": 0, "tension": 1e6}
    )
    r = pile_group(s, fixed, [p, q], increments=5, common_translation=True)
    a, b = r["displacements"]
    np.testing.assert_allclose(a[0], b[0], atol=1e-12)
    assert np.linalg.norm(r["cap_reaction"]) > 0.01
    np.testing.assert_allclose(r["balance"].sum(0), 0, atol=1e-7)
    assert r["plastic_multiplier"].max() > 0


def test_doubling():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    load = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -0.01])
    s = Solid(
        m,
        100,
        0.3,
        strength={
            "model": "duncan",
            "K": 100,
            "nu": 0.3,
            "p_ref": 100,
            "n": 0.5,
            "c": 5,
            "phi": 30,
            "rf": 0.75,
            "plastic": False,
        },
    )
    fixed = m.xyz == 0
    a = s.solve(load * 0, fixed)
    result, n = duncan_controlled(s, a, fixed, 0 * load, load)
    assert n >= 2 and result.displacement[:, 2].min() < 0
    np.testing.assert_allclose(a.displacement, 0)
    with pytest.raises(ArithmeticError):
        duncan_controlled(s, a, fixed, 0 * load, load, rtol=1e-14, atol=1e-18, depth=0)


def test_record_and_softening():
    law = intact(dilation_memory=True)
    law.degradation = 0.5
    assert 0 < law.stiffness_ratio(1) < 1
    a = list(law.stress_record([0, 0.25, 0.5], [0, 6, 0], 12000, substeps=2))
    b = list(law.stress_record(np.arange(5) / 8, [0, 3, 6, 3, 0], 12000))
    np.testing.assert_allclose(np.array(a)[:, :3], np.array(b)[::2, :3])
    with pytest.raises(ValueError):
        list(law.stress_record([0, 0], [0, 1], 12000))


@pytest.mark.parametrize("i", [7, 26, 30])
def test_slope_inputs(i):
    m, build = horizons(i)
    args = build(m, np.arange(len(m.cells)))
    assert args["load"][:, 2].sum() < 0
    if i == 7:
        assert args["load"][:, 0].sum() > 0
    if i == 30:
        assert 0 < args["rock_mask"].mean() < 1


def test_sector_translation():
    a = 0.02
    m, P = sector([0, 1, 2], [-1, 0], a)
    assert m.volume.sum() == pytest.approx(2 * np.sin(a))
    s = Solid(m, 100, 0.25, gamma=10)
    u = np.zeros_like(m.xyz)
    u[:, 2] = 1
    load = (s.mass(10) @ u.ravel()).reshape(-1, 3)
    for t, r in s.history(u.astype(bool) * False, 10, 0.1, [load] * 4, projection=P):
        np.testing.assert_allclose(r[0], 0.5 * u * t**2, atol=1e-12)
