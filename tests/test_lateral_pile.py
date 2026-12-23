"""Numerical regression checks for lateral soil, section and load control."""
import math

import numpy as np
import pytest

from lateral_pile import LateralAnalysisError, LateralPileCapacity as P, LateralPileGroup

FT = 1/.3048
KN = .0044482216152605
KPA = 1/KN/FT**2
PCF = KPA/FT


def test_lpile_25_elastic_subgrade():
    ei = 29e6*math.pi*(12**4-11**4)/64
    beta = (6000/(4*ei))**.25
    pile = P(1, 40, 10000, applied_moment=250000/12, EI=ei/144, n_nodes=241,
             layers=[dict(thickness=40, model='elastic', ks=6000*144)])
    r = pile.solve()
    assert r['y_head_in'] == pytest.approx((10000/beta+250000)/(2*ei*beta**2), rel=.001)
    assert r['M_max']*12 == pytest.approx(348922, rel=.001)
    assert min(r['shear']) == pytest.approx(-4588, rel=.002)


@pytest.mark.parametrize("fixed,expected", [(False, 792.06), (True, -581.05)])
def test_rspile_005_linear_gradient_head_restraint(fixed, expected):
    pile = P(FT, 24.38*FT, 155.68/KN, EI=1434836*FT**2/KN, n_nodes=121,
             head_fixity='fixed' if fixed else 'free', applied_moment=0 if fixed else 395.43*FT/KN,
             layers=[dict(thickness=25*FT, model='elastic', ks_gradient=1357.17*PCF)])
    r = pile.solve()
    assert r['M_max']*KN/FT == pytest.approx(expected, rel=.001)
    if fixed:
        assert r['slope'][0] == 0.


def test_equilibrium_small_load_overload_and_no_iteration_result():
    options = dict(EI=2e8, gamma=110, phi=0, cohesion=200, epsilon50=.02, n_nodes=121)
    p = P(1, 10, 100, **options)
    r = p.solve()
    assert p.weights @ r['soil_reaction'] == pytest.approx(100, abs=.001)
    assert abs(r['moment_error_lb_ft']) < .01
    assert p.plastic_limit() == pytest.approx(4934, abs=1.)
    for load in (5000, 20000):
        with pytest.raises(LateralAnalysisError, match='collapse|resistance'):
            P(1, 10, load, **options).solve()
    with pytest.raises(LateralAnalysisError, match="iteration"):
        P(1, 10, 1000, max_iter=1, **options).solve()
    with pytest.raises(LateralAnalysisError):
        P(1, 10, 50000, gamma=110, phi=32, n_nodes=121).solve()


def test_capacity_root_interpolation_and_unreached():
    p = P(1, 40, EI=2.e8, phi=35, gwt_depth=5, n_nodes=121)
    r = p.capacity(30000, service_limit_in=.12, rotation_limit=.01, moment_limit=70000,
                   shear_limit=22000, steps=6, safety_factor=2)
    assert r['governing'] == 'bending'
    assert r['ultimate_lb'] == pytest.approx(19238, abs=3)
    assert r['allowable_lb'] == r['ultimate_lb']/2
    assert r['service_lb'] == pytest.approx(10040, abs=2)
    assert r['limits_lb']['shear'] == pytest.approx(22000)
    assert r['curve'][-1]['load_lb'] == 30000
    incomplete = p.capacity(2000, service_limit_in=.5, shear_limit=10000, steps=2)
    assert incomplete['allowable_lb'] is incomplete['ultimate_lb'] is None
    assert p.load_deflection([0, 1000], eccentricity=2)[1]['M_head'] == 2000


def test_boring_inputs_and_gwt_at_grade():
    data = dict(depths=[10, 25], n160_values=[10, 15], soil_types=[1, 1],
                unit_weight_layers=[(0, 113), (7, 130)], spt_settings={'gwt_depth': 0})
    p = P.from_borings_data({'B': data}, 'B', 1, 25, 3000)
    assert [a['gamma'] for a in p.layers] == [113, 130, 130]
    assert p.gwt_depth == 0
    assert p._stress(p.layers[0], 0, 7) == pytest.approx(7*(113-62.4))
    dry = P.from_borings_data({'B': data}, 'B', 1, 25, 3000, gwt_depth=None)
    assert dry.solve()['y_head'] < p.solve()['y_head']
    data['n160_values'][0] = 151
    with pytest.raises(ValueError, match='measured'):
        P.from_borings_data({'B': data}, 'B', 1, 25, 3000)
    data['lateral_layers'] = [dict(thickness=30, model='soft_clay', c=500, gamma_sat=125)]
    assert P.from_borings_data({'B': data}, 'B', 1, 25, 3000).springs[1].model == 'soft_clay'


@pytest.mark.parametrize('phi', [30, 36])
def test_sand_stiffness_continuity(phi):
    a, b = [P(1.5, 40, 20000, phi=x).solve()['y_head'] for x in (phi-.01, phi)]
    assert a == pytest.approx(b, rel=.005)


def test_moving_ground_006_and_georgiadis():
    layers = [dict(thickness=2*FT, gamma=8*PCF, model='soft_clay', c=25*KPA, epsilon50=.02),
              dict(thickness=2*FT, gamma=8*PCF, model='reese_sand', phi=30, k_py=5400*PCF/1728),
              dict(thickness=11*FT, gamma=10*PCF, model='stiff_clay', c=100*KPA, epsilon50=.005)]
    ei = 200e6*math.pi/64*(.61**4-.57**4)
    p = P(.61*FT, 15*FT, EI=ei*FT**2/KN, n_nodes=101, layers=layers, georgiadis=True,
          soil_movement=lambda z: .03*FT if z <= 5*FT else 0.)
    assert p._spring(3*FT).depth/FT == pytest.approx(3.33, abs=.06)
    assert p._spring(5*FT).resistance(.03*FT)*KN*FT == pytest.approx(250.43, rel=.02)
    r = p.solve()
    assert r['y_head']*1000/FT == pytest.approx(41.4, abs=.5)
    assert r['M_max']*KN/FT == pytest.approx(562.25, rel=.02)
    assert r['V_max']*KN == pytest.approx(326.3, rel=.03)


@pytest.mark.parametrize('model,ref', [('stiff_clay', 1.063), ('modified_stiff_clay', 1.104)])
def test_lpile_13_with_thrust(model, ref):
    r = P(14/12, 25, 40000, EI=3.5e6*14**4/12/144, gamma=108, model=model,
          cohesion=2000, epsilon50=.005, axial_load=150000, n_nodes=121, k_py=500).solve()
    assert r['y_head_in'] == pytest.approx(ref, abs=.009)
    assert abs(r['force_error_lb']) < 1


def test_lpile_26_and_prescribed_head_movement():
    assert 12*P.section_moment(9491.0656, 0, 100000, 25, 1/12, .1317227/12) == pytest.approx(
        2934147.4, abs=.02)
    ei = 29e6*math.pi/64*(36**4-35**4)/144
    p = P(3, 60, EI=ei, free_length=25, axial_load=1e5, head_displacement=1/12,
          n_nodes=241, layers=[dict(thickness=35, model='elastic', ks=80000)])
    r = p.solve()
    assert r['y_head_in'] == 1.
    assert r['moment'][100]*12 == pytest.approx(300*r['P']+1.e5*(1-r['y_in'][100]), abs=1.)
    assert np.all(r['soil_reaction'][:100] == 0.)


def test_nonlinear_section_and_distributed_load():
    p = P(1, 40, 10000, moment_curvature=[(0, 0), (.00005, 10000), (.002, 155000)],
          distributed_load=[(0, 200), (20, 0), (40, 0)])
    r = p.solve()
    linear = P(1, 40, 10000, EI=2.e8, distributed_load=p.q).solve()
    assert r['y_head'] > linear['y_head']
    assert min(r['EI_profile']) < 2.e8
    assert p.weights @ r['soil_reaction'] == pytest.approx(12000, abs=.1)
    assert r['max_cut_error_lb_ft'] < 5.


def test_custom_curve_and_table_validation():
    layer = dict(thickness=15, model='custom', py=[(0, 0), (.01, 300), (.2, 1800)])
    p = P(1, 15, layers=[layer])
    assert p.springs[2].resistance(.005) == pytest.approx(150)
    assert p.springs[2].resistance(.4) == pytest.approx(1800)
    with pytest.raises(ValueError):
        P(1, 15, layers=[dict(layer, py=[(0, 0), (.1, 300), (.05, 700)])])
    with pytest.raises(ValueError):
        P(1, 15, EI=-1)


def test_cyclic_sand_and_matlock_and_wet_clay():
    for model in ['api_sand', 'reese_sand', 'soft_clay']:
        static, cyclic = [P(1, 30, model=model, loading=kind, cohesion=1000)._spring(1.)
                          for kind in ('static', 'cyclic')]
        assert cyclic.resistance(.5) < static.resistance(.5)
    wet = P(1, 30, model='wet_stiff_clay', k_py=500, cohesion=2000)._spring(5)
    assert wet.resistance(.035) > wet.resistance(.2) > 0
    with pytest.raises(ValueError, match="custom cyclic"):
        P(1, 30, model='stiff_clay', cohesion=2000, loading='cyclic')


def test_rollins_and_spread():
    p = P(1.5, 40, model='liquefied', soil_movement=[(0, .6), (10, 0), (40, 0)])
    spring = p._spring(2*FT)
    pd = 3.81*math.log(1.5*.3048)+5.6
    expected = pd*3.e-7*3**6.05*(2.8*3**.11*15)**(2.85*3**(-.41))
    assert spring.resistance(.015*FT)*KN*FT == pytest.approx(expected)
    assert spring.resistance(FT) == spring.resistance(.15*FT)
    assert p.solve()['y_head'] > 0


def test_group_common_translation_and_shear_recovery():
    p = P(1.5, 40)
    g = LateralPileGroup([(p, 3, 1.), (p, 3, .7), (p, 3, .65)])
    r = g.solve(head_displacement=.02)
    a, b, c = r['rows']
    assert a['row_load_lb'] > b['row_load_lb'] > c['row_load_lb']
    assert g.solve(lateral_load=r['P'])['y_head'] == pytest.approx(.02, abs=1e-7)
    assert p.P == 0 and p.head_displacement is None


def test_uniform_ground_translation_produces_no_curvature():
    r = P(1, 40, model='soft_clay', cohesion=2000, soil_movement=.01).solve()
    np.testing.assert_allclose(r['y'], .01)
    np.testing.assert_allclose(r['moment'], 0.)
    np.testing.assert_allclose(r['soil_reaction'], 0.)


def test_panel_manual_spt_water_capacity_and_overload(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from gui.qt import QtWidgets
    from gui.panels.lateral_pile_panel import LateralPilePanel
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    profile = dict(depths=[40.], soil_types=[1], n160_values=[10.])
    panel = LateralPilePanel(SimpleNamespace(borings_data={'B': profile}))
    panel._refresh_borings()
    values = panel.form.values()
    dry = panel.compute(values)[0]['y_head_in']
    wet = panel.compute(dict(values, water='depth', gwt_depth=0))[0]['y_head_in']
    assert dry < wet
    panel.form._editors['source'][1].setCurrentIndex(1)
    panel.form._editors['mode'][1].setCurrentIndex(2)
    panel.form._editors['service'][1].setValue(.15)
    panel.on_run()
    assert 'Limiting load' in panel.results.toPlainText()
    assert 'Load–deflection' in panel.canvas.figure.axes[-1].get_title()
    table = panel.editor.table
    table.cellWidget(0, 0).setCurrentText('Matlock soft clay')
    table.item(0, 5).setText('1000')
    opts = dict(panel.form.values(), mode='load')
    y1 = panel.compute(opts)[0]['y_head']
    table.item(0, 6).setText('0.02')
    assert panel.compute(opts)[0]['y_head'] > y1
    panel.editor.entries['rows'].setText('2,1 2,0.7')
    r, _ = panel.compute(dict(opts, mode='movement', head_in=.1))
    assert len(r['group_rows']) == 2
    panel.editor.entries['rows'].clear()
    panel.form._editors['mode'][1].setCurrentIndex(0)
    panel.form._editors['lateral_load'][1].setValue(1e7)
    panel.on_run()
    assert 'exceeds' in panel.results.toPlainText()
    assert not panel.canvas.figure.axes[0].lines
    panel.close()
    assert app is not None


def test_eccentric_load_must_remain_on_section_curve():
    pile = P(1, 40, moment_curvature=[(0., 0.), (.0001, 20000.)])
    with pytest.raises(LateralAnalysisError, match='Head moment'):
        pile.load_deflection([5000], eccentricity=5.)
    with pytest.raises(ValueError, match='finite'):
        pile.load_deflection([1000], eccentricity=math.nan)
    result = pile.capacity(20000, steps=4, eccentricity=5.)
    assert result['stop_reason'] and result['ultimate_lb'] is None
    assert result['allowable_lb'] is None
