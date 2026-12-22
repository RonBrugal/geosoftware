"""Independent manual benchmarks for the wall pressure routines."""
import math
import os

import numpy as np
import pytest

from lateral_earth_pressures import (
    DistributedLoad, LateralEarthPressure, LineLoad, LogSpiralEarthPressure,
    Strut, integrate_pressure,
)
from soil_properties import Stratums_and_SoilProps as Layer


def wall(h=15., g=120., phi=30., c=0., **kw):
    return LateralEarthPressure([Layer(h, g, phi, c)], h, **kw)


@pytest.mark.parametrize('phi,targets', [
    (15, [1.70, 1.88, 2.03, 2.15]),
    (20, [2.04, 2.29, 2.52, 2.72, 2.89]),
    (25, [2.47, 2.80, 3.14, 3.47, 3.76, 4.01]),
    (30, [3., 3.47, 3.96, 4.46, 4.94, 5.39, 5.78]),
    (35, [3.69, 4.34, 5.06, 5.83, 6.62, 7.41, 8.15, 8.82]),
    (40, [4.60, 5.53, 6.59, 7.78, 9.09, 10.47, 11.87, 13.24, 14.45]),
])
def test_caltrans_composite_moment_a13(phi, targets):
    for i, target in enumerate(targets):
        result = LogSpiralEarthPressure(15, 120, phi, wall_friction_delta=5*i).calculate_critical_passive()
        assert result['Kph'] == pytest.approx(target, rel=.003)
        if i:
            assert result['Pp_critical'] == min(t['Pp'] for t in result['trials'])


def test_spiral_limits_and_grid_independence():
    smooth = LogSpiralEarthPressure(10, 120, 30, 100, 0, 200).calculate_critical_passive()
    assert smooth['Pp_critical'] == pytest.approx(3*8000+2*100*10*math.sqrt(3))
    for h, gamma, n, segments in [(1, 18, 3, 60), (25, 115, 117, 500)]:
        result = LogSpiralEarthPressure(h, gamma, 30, wall_friction_delta=15,
                                        num_trials=n, spiral_segments=segments).calculate_critical_passive()
        assert result['Kph'] == pytest.approx(4.4575, abs=.0002)


@pytest.mark.parametrize('p,d,b,k', [(36, 24, -32, 1.20), (32, 14, 27, 13)])
def test_sloping_spiral_chart_comparisons(p,d,b,k):
    # These are different methods. Bound the observed chart discrepancies separately.
    a = LogSpiralEarthPressure(10, 125, p, wall_friction_delta=d, backfill_slope_deg=b)
    result = a.calculate_critical_passive()
    assert result['warnings']
    actual = result['Kph'] if b < 0 else result['Kph']/math.cos(math.radians(d))
    assert actual == pytest.approx(k, rel=.04 if b < 0 else .13)
    assert (result['critical_d'] < 0) == (b < 0)


@pytest.mark.parametrize('phi', range(25, 46))
def test_passive_wedge_matches_caltrans_4_3_24(phi):
    p, d = math.radians(phi), math.radians(2*phi/3)
    expected = (math.cos(p) / (math.sqrt(math.cos(d)) -
                math.sqrt(math.sin(p+d)*math.sin(p))))**2
    result = wall().calculate_coulomb_passive_wedge(15,120,phi)
    assert result['Pp_critical']/13500 == pytest.approx(expected, rel=1e-9)
    assert result['Pp_critical'] == min(t['Pp'] for t in result['trials'])
    assert result['warnings']


def test_steep_active_backfill_uses_full_angle_domain():
    r = wall().calculate_coulomb_active_wedge(30,125,30,delta=26.56,backfill_slope_deg=26.6)
    assert r['theta_critical_deg'] < 50
    assert r['Pa_critical']/(.5*125*30**2) == pytest.approx(.53770609)


def test_beal_rswall18():
    dry = wall().calculate_coulomb_active_wedge(4,19,35,delta=20)
    wet = wall().calculate_coulomb_active_wedge(4,19,35,delta=20,gwt_depth=.5,
                                              gamma_sat=20.81,gamma_w=9.81)
    assert dry['Pa_h_effective'] == pytest.approx(35.,abs=.05)
    assert wet['Pa_h_effective'] == pytest.approx(23.7,abs=.05)
    assert wet['P_water_on_wall_horizontal'] == pytest.approx(60.1,abs=.05)
    assert wet['Pa_h_total'] == pytest.approx(wet['Pa_h_effective']+60.08625)
    q = wall().calculate_coulomb_active_wedge(4,19,35,delta=20,surcharge=10)
    assert q['Pa_h_effective']-dry['Pa_h_effective'] == pytest.approx(9.21,abs=.005)
    assert q['Pa_v_effective']-dry['Pa_v_effective'] == pytest.approx(3.35,abs=.005)
    strip = wall(distributed_loads=[DistributedLoad(10,0,1000)])
    assert strip.calculate_coulomb_active_wedge(4,19,35,delta=20)['Pa_critical'] == pytest.approx(q['Pa_critical'])


def test_load_edges_and_saturation():
    # A line at the outer edge can control the loaded wedge.
    r = wall(line_loads=[LineLoad(1e5, 10)]).calculate_coulomb_active_wedge(15,120,30,delta=0)
    assert r['theta_critical_deg'] == pytest.approx(math.degrees(math.atan(1.5)))
    w = wall().calculate_coulomb_passive_wedge(10,18,30,delta=0,gwt_depth=0,
                                               gamma_sat=20,gamma_w=10)
    assert w['Pp_h_effective'] == pytest.approx(1500.)
    assert w['Pp_h_total'] == pytest.approx(2000.)


def test_bell_passive_and_units():
    for value, ksf in [(100, False), (.1, True)]:
        l = wall(c=value,layer_cohesion_in_ksf=ksf)
        z,p = l.calculate_pressure_profile('passive')
        assert p[0] == pytest.approx(200*math.sqrt(3))
        assert integrate_pressure(z,p)[0] == pytest.approx(40500+3000*math.sqrt(3))
        assert l.calculate_pressure_profile()[1][-1] == pytest.approx(600-200/math.sqrt(3))


def test_caltrans_73_two_layers():
    layers = [Layer(10,120,34,0,0),Layer(1,125,36,0,24)]
    l = LateralEarthPressure(layers,11,'coulomb')
    z,p = l.calculate_pressure_profile(num_points=12, construction_minimum=(72,10))
    assert p[10] == pytest.approx(411.6, abs=.5)
    assert p[11] == pytest.approx(284.88, abs=.6)


@pytest.mark.parametrize('near,far,depths,expected,precision', [
    (3,15,[2,4,6,8,10],[150.1,171.5,149.3,121.4,96.4],.06),
    (11,30,[5,10,15,55,60],[91,117,105,14,11],.5),
])
def test_caltrans_tables_5_2_and_8_1(near,far,depths,expected,precision):
    a = wall()
    assert [a.boussinesq_distributed_load(300,near,far,z) for z in depths] == pytest.approx(expected,abs=precision)
    assert a.boussinesq_distributed_load(300,near,far,0) == 0.
    b = wall(surcharge_method='elastic')
    assert a.boussinesq_distributed_load(300,near,far,5) == pytest.approx(
        2*b.boussinesq_distributed_load(300,near,far,5))


def test_line_and_strip_boundary_conditions():
    l = wall(h=10,distributed_loads=[DistributedLoad(300,11,30,elevation=5)])
    assert l.calculate_pressure_profile()[1][0] == pytest.approx(90.915, abs=.001)
    assert l.boussinesq_line_load(1000,2,5) == pytest.approx(59.4884,abs=.0001)
    assert l.boussinesq_line_load(1000,6,5) == pytest.approx(61.9188,abs=.0001)
    assert l.boussinesq_distributed_load(300,0,10,0) == pytest.approx(300)
    with pytest.raises(ValueError):
        l.calculate_coulomb_active_wedge(10,120,30)


def test_fhwa_appendix_a():
    l = wall(10,18,33,theory='fhwa',struts=[Strut(6.25),Strut(2.5)])
    z,p = l.calculate_pressure_profile(num_points=1201)
    assert max(p) == pytest.approx(43.6,abs=.05)
    assert integrate_pressure(z,p)[0] == pytest.approx(344.917,abs=.001)
    rr = l.calculate_strut_reactions(z,p+3.2)
    assert [a['reaction'] for a in rr] == pytest.approx([168,172,37],abs=.5)
    assert rr[-1]['kind'] == 'toe'
    assert len(l.calculate_strut_reactions(z,p,toe_support=False)) == 2
    assert l.calculate_shear_moment(z,p+3.2,rr)[0][-1] == pytest.approx(0,abs=1e-9)


def test_exact_tributaries_and_section_forces():
    z,p = np.array([0,4,11,15]), np.array([0,160,440,600])
    l = wall(struts=[Strut(3.75,8)])
    rr = l.calculate_strut_reactions(z,p)
    assert rr[0]['reaction'] == pytest.approx(36000)
    v,m = l.calculate_shear_moment(z,p,rr)
    assert v[-1] == pytest.approx(0.)
    assert m[-1] == pytest.approx(4500*5-4500*(15-3.75))
    l.struts = [Strut(1,4),Strut(7,8),Strut(12,3)]
    rr = l.calculate_strut_reactions(z,p)
    assert sum(row['reaction_per_width'] for row in rr) == pytest.approx(4500)
    assert rr[1]['reaction_per_width'] == pytest.approx(20*(9.5**2-4**2))


def test_nonphysical_inputs():
    with pytest.raises(ValueError):
        wall().calculate_coulomb_passive_wedge(10,100,45,delta=45)
    with pytest.raises(ValueError):
        wall().calculate_coulomb_active_wedge(10,100,30,c=5000)
    with pytest.raises(ValueError):
        LogSpiralEarthPressure(15,120,30,cohesion=100,backfill_slope_deg=10)
    with pytest.raises(ValueError):
        wall().calculate_coulomb_active_wedge(10,100,30,gwt_depth=1,gamma_sat=20)
    with pytest.raises(ValueError):
        wall().calculate_rankine_ka(float('nan'))
    with pytest.raises(ValueError):
        wall(distributed_loads=[DistributedLoad(10,50,0)])


def test_desktop_modes():
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    pytest.importorskip('PyQt6.QtWidgets')
    from gui.qt import QtWidgets
    from gui.panels.lateral_panel import LateralPanel
    from gui.panels.logspiral_panel import LogSpiralPanel
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = LateralPanel()
    v = panel.form.values()
    for mode in ('active','passive'):
        with pytest.raises(ValueError, match='slope'):
            panel.compute(dict(v,mode=mode,cohesion=0,alpha=35))
    ctx,_ = panel.compute(dict(v,cohesion=0,n_points=5))
    assert ctx[3] == pytest.approx((4500,10))
    assert panel.compute(dict(v,mode='shoring',cohesion=300))[0][3][0] == pytest.approx(3375)
    ctx,_ = panel.compute(dict(v,mode='fhwa',wall_height=25,gamma=115,anchor=10))
    assert max(ctx[1]) == pytest.approx(934.375)
    assert ctx[3][0] == pytest.approx(15572.916667)
    for i in range(5):
        panel.form._editors['mode'][1].setCurrentIndex(i)
        panel.on_run()
        assert 'Resultant thrust' in panel.results.toPlainText()
    log = LogSpiralPanel()
    for d, slope in [(0,0),(20,0),(24,-32)]:
        data = dict(log.form.values(),phi=36,wall_friction_delta=d,cohesion=0,surcharge=0,slope=slope)
        ctx,_ = log.compute(data)
        log.draw(log.canvas.clear(),data,ctx)
    assert app is not None
