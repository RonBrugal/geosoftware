import math

import numpy as np
import pytest

from examples.verify_lem3d import REFERENCES, fixed, model
from lem3d import METHODS, Ellipsoid, Grid, InvalidSurface, Soil, search, section


@pytest.mark.parametrize("method", METHODS)
def test_oblique_plane(method):
    g = Grid.build((0, 4, 0, 4), (20, 16), 10, [(0, 30, 20)])
    slip = 5 - 0.3 * g.x - 0.4 * g.y
    m = g.columns(slip, (2.0, 2.0, 11.0))
    r = m.solve(method)
    assert r.fs == pytest.approx(math.tan(math.radians(30)) / 0.5, rel=1e-6)
    assert r.azimuth == pytest.approx(math.degrees(math.atan2(0.4, 0.3)), abs=1.0e-4)
    assert r.error < 1.0e-6
    assert r.volume == pytest.approx(16 * 6.4)
    assert r.weight == pytest.approx(20 * r.volume)


def test_wedge_reference_and_direction():
    g, *_ = model("E38", 48)
    m = fixed("E38", g)
    exact = math.tan(math.radians(32)) / math.sqrt(5)
    for method in ("Janbu", "Bishop"):
        r = m.solve(method)
        assert r.fs == pytest.approx(exact)
        assert abs(r.fs / REFERENCES["E38"][1][method] - 1) < 0.04
        assert r.azimuth == pytest.approx(296.56505)


def test_saturation_stratigraphy_load_and_pressure():
    g = Grid.build(
        (0, 4, 0, 2),
        (4, 2),
        10,
        [(2, 25, 16, 18), (3, 30, 17, 20)],
        interfaces=[6],
        head=8,
        surcharge=5,
        gamma_w=10,
    )
    col = g.columns(4)
    assert col.volume == 48
    assert col.weight == 8 * (16 + 18 + 20) * 2
    np.testing.assert_allclose(col.W, 113)
    np.testing.assert_allclose(col.U, 40)
    np.testing.assert_allclose(col.C, 3)
    pond = Grid.build(
        (0, 4, 0, 2), (4, 2), 10, [(2, 25, 18)], head=11, gamma_w=10
    ).columns(8)
    np.testing.assert_allclose(pond.W, 46)
    np.testing.assert_allclose(pond.U, 30)


@pytest.mark.parametrize("kh,ru", [(0.0, 0.0), (0.12, 0.0), (0.0, 0.3)])
def test_force_equilibrium_with_pore_pressure_and_inertia(kh, ru):
    g = Grid.build(
        (0, 4, 0, 4), (20, 12), 10, [(0, 30, 20)], seismic=(kh, 0.0, 0.0), ru=ru
    )
    s = 0.5
    m = g.columns(5 - s * g.x)
    exact = math.tan(math.radians(30)) * (1 - kh * s - ru * (1 + s * s)) / (s + kh)
    assert m.solve("Janbu").fs == pytest.approx(exact, rel=1.0e-6)


def test_support_force_intersection_and_arm():
    g = Grid.build((0, 4, 0, 2), (20, 12), 10, [(0, 30, 20)])
    slip = lambda x, y: (5 - 0.5 * x, -0.5, 0.0)
    m = g.columns(
        slip,
        supports=[
            ((2, 1, 10), (2, 1, 0), (-20, 0, 0)),
            ((3, 1, 10), (3, 1, 9), (-30, 0, 0)),
        ],
    )
    assert sum(m.Hx) == pytest.approx(-20)
    assert sum(m.Mx) == pytest.approx(0)
    assert m.solve("Janbu").fs > g.columns(slip).solve("Janbu").fs


def test_rotated_ellipsoid_derivative():
    s = Ellipsoid((2, 1, 10), (4, 7, 5), 32, power=3.4)
    _z, x, y = s(1.0, 3.0)
    h = 1.0e-6
    assert x == pytest.approx((s(1 + h, 3)[0] - s(1 - h, 3)[0]) / (2 * h), abs=1.0e-7)
    assert y == pytest.approx((s(1, 3 + h)[0] - s(1, 3 - h)[0]) / (2 * h), abs=1.0e-7)


def test_search_finite_width_and_mirrored_section():
    profile = [(20, 25), (30, 25), (50, 35), (70, 35)]
    g = section(profile, [(3, 19.6, 20)], 50, shape=(72, 48), base=20)
    r = search(g, ("Spencer", "GLE", "Bishop"), family="sphere", samples=128, keep=4)
    for method in ("Spencer", "GLE", "Bishop"):
        assert abs(r[method].fs / REFERENCES["E1"][1][method] - 1) < 0.035
        assert r[method].error < 1.0e-6
    s = r["Spencer"].slip
    mirror = section(
        [(90 - x, z) for x, z in profile[::-1]],
        [(3, 19.6, 20)],
        50,
        shape=(72, 48),
        base=20,
    )
    u, v, w = s.center
    reflected = mirror.columns(Ellipsoid((90 - u, v, w), s.radii)).solve("Spencer")
    assert reflected.fs == pytest.approx(r["Spencer"].fs)
    assert math.cos(math.radians(reflected.azimuth)) == pytest.approx(1.0)


def test_reject_bad_geometry_and_unsupported_forcing():
    g = Grid.build((0, 4, 0, 4), (4, 4), 10, [(0, 30, 20)])
    with pytest.raises(InvalidSurface):
        g.columns(-1)
    with pytest.raises(InvalidSurface):
        g.columns(np.where((g.x > 1) & (g.x < 3), 11, 4))
    with pytest.raises(InvalidSurface):
        g.columns(4).solve("Janbu")
    with pytest.raises(InvalidSurface):
        g.columns(2, closed=True)
    with pytest.raises(ValueError):
        Grid.build((0, 1, 0, 1), (4, 2), 3, [(0, 20, 18)], head=2, ru=0.3)
    with pytest.raises(ValueError):
        Soil(-1, 20, 18)
    with pytest.raises(ValueError):
        g.columns(4).solve("unknown")


def test_public_examples_inventory():
    for prefix, count in (("E", 46), ("S", 26), ("D", 32)):
        for i in range(1, count + 1):
            page, values = REFERENCES[f"{prefix}{i}"]
            assert page > 0 and set(values) <= set(METHODS) and min(values.values()) > 0


def test_search_plan_resolves_transverse_slope():
    from lem3d import search_plan

    g = Grid.build(
        (0, 50, 20, 70),
        (36, 60),
        lambda x, y: np.interp(y, [20, 30, 50, 70], [25, 25, 35, 35]),
        [(3, 19.6, 20)],
        bottom=20,
    )
    r = search_plan(g, "Bishop", family="sphere", samples=64, keep=3)["Bishop"]
    assert r.azimuth == pytest.approx(270, abs=0.01)
    assert 1 < r.fs < 1.1
    assert g.columns(r.slip).solve("Bishop").fs == pytest.approx(r.fs)


def test_3d_terrain_input_dimensions():
    for i in (6, 7, 8, 11, 13, 26):
        g, *_ = model(f"D{i}", 60)
        assert g.top.shape == (40, 60)
        assert np.ptp(g.top) > 0
        if i in (6, 8, 11, 13, 26):
            assert np.ptp(g.top, axis=0).max() > 0
