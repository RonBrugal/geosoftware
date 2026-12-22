"""Checks for rigid settlement, including Settle3D Stress Manual §§14 and 16."""
import math

import numpy as np
import pytest

from rigid_foundation import _influence, _rectangle_solution
from settlements import RigidFoundationSettlement


def test_rigid_circle_closed_form_and_surface():
    m = RigidFoundationSettlement(modulus_ksf=100, poisson_ratio=.2, radius_ft=5)
    r = m.calculate(central_force_lb=100000)
    assert r['settlement_in'] == pytest.approx(1.152)
    assert r['area_ft2'] == pytest.approx(25 * math.pi)
    assert r['stiffness_lb_per_ft'] * r['settlement_ft'] == pytest.approx(100000)
    assert m.surface_ratios([-10, -5, 0, 5, 10]) == pytest.approx([1/3, 1, 1, 1, 1/3])


@pytest.mark.parametrize('aspect, plotted_mm', [
    (1, 82.7), (1.25, 74), (1.75, 61.6), (3, 44.7), (5, 32.4), (7, 25.9), (9, 21.7),
])
def test_rigid_rectangle_s16_and_rotation(aspect, plotted_mm):
    # Figs. 16.4-5, B=1 m, P=10 kN, E=100 kPa. Readings are approximate.
    ft, lb = 1 / .3048, 1000 / 4.4482216152605
    E = 100 * lb / ft**2 / 1000
    m = RigidFoundationSettlement(E, .2, width_ft=ft, length_ft=aspect*ft)
    r = m.calculate(central_force_lb=10*lb)
    rotated = RigidFoundationSettlement(E, .2, width_ft=aspect*ft, length_ft=ft)
    assert rotated.calculate(central_force_lb=10*lb) == r
    assert r['settlement_ft'] * 304.8 == pytest.approx(plotted_mm, rel=.02)
    assert m.calculate(net_pressure_psf=10*lb/r['area_ft2'])['settlement_ft'] == pytest.approx(
        r['settlement_ft'])


def test_contact_solution_at_independent_interior_points():
    # Check displacement between collocation nodes, away from singular edges.
    shape, x, y, pressure = _rectangle_solution(2)
    assert np.all(pressure > 0)
    points = np.array([[0, 0], [.12, .46], [.25, .75], [-.25, -.75]])
    w = _influence(x, y, points) @ pressure
    assert w == pytest.approx(np.ones(len(points)), abs=.005)
    finer = _rectangle_solution(2, divisions=24)[0]
    assert shape == pytest.approx(finer, rel=.001)


def test_rectangle_combined_resultant_and_scaling():
    m = RigidFoundationSettlement(100, .5, width_ft=2, length_ft=4)
    assert m.calculate()['settlement_ft'] == 0
    r = m.calculate(net_pressure_psf=1000, central_force_lb=2000)
    assert r['total_load_lb'] == 10000
    assert r['mean_pressure_psf'] == 1250
    assert m.calculate(central_force_lb=10000) == r
    larger = RigidFoundationSettlement(200, .5, width_ft=4, length_ft=8)
    assert larger.calculate(central_force_lb=10000)['settlement_ft'] == pytest.approx(
        r['settlement_ft'] / 4)
    w = m.surface_ratios([-2, -1, 0, 1, 2, 3])
    assert w[0] == w[4]
    assert list(w[1:4]) == [1, 1, 1]
    assert 1 > w[4] > w[5] > 0


@pytest.mark.parametrize('kw', [
    {}, dict(width_ft=1), dict(radius_ft=1, length_ft=1), dict(radius_ft=0),
    dict(width_ft=-1, length_ft=1), dict(radius_ft=1, poisson_ratio=.51),
    dict(radius_ft=math.nan), dict(width_ft=1, length_ft=math.inf),
])
def test_invalid_rigid_geometry_or_ratio(kw):
    with pytest.raises(ValueError):
        RigidFoundationSettlement(100, **kw)


def test_invalid_stiffness_and_loads():
    with pytest.raises(ValueError):
        RigidFoundationSettlement(0, radius_ft=1)
    m = RigidFoundationSettlement(100, radius_ft=2)
    with pytest.raises(ValueError):
        m.calculate(net_pressure_psf=-1)
    with pytest.raises(ValueError):
        m.calculate(central_force_lb=math.nan)
