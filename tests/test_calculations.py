"""
Characterization (golden) tests for the geotechnical calculators in main.py.

These lock in the *current* numeric behavior of the pure calculation methods so a
refactor can be verified to preserve results. They construct calculator objects
directly and call compute methods - they never invoke .run() / the CLI.

Expected values were captured from the code as it existed before the refactor.
Some of them encode pre-existing quirks (e.g. Rankine Ka coming out negative in the
near-surface tension zone); those are intentionally frozen here, not endorsed.
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402

REL = 1e-9


# --------------------------------------------------------------------------- #
# CLI input/output helpers
# --------------------------------------------------------------------------- #
def test_prompt_float_uses_entered_value(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "  12.5 ")
    assert main.prompt_float("x: ", 3.0) == pytest.approx(12.5)


def test_prompt_float_blank_falls_back_to_default(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "   ")
    assert main.prompt_float("x: ", "5") == pytest.approx(5.0)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert main.prompt_float("x: ", 7.5) == pytest.approx(7.5)


def test_prompt_int_blank_falls_back_to_default(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert main.prompt_int("n: ", 1) == 1
    monkeypatch.setattr("builtins.input", lambda _: " 4 ")
    assert main.prompt_int("n: ", 1) == 4


def test_parse_number_list_default_float():
    assert main.parse_number_list("1, 2.5 ,3") == pytest.approx([1.0, 2.5, 3.0])


def test_parse_number_list_int_cast():
    assert main.parse_number_list("4,5,6", int) == [4, 5, 6]


def test_print_header_format(capsys):
    main.print_header("Hello")
    out = capsys.readouterr().out
    assert out == "\n" + "=" * 70 + "\n" + "Hello\n" + "=" * 70 + "\n"


# --------------------------------------------------------------------------- #
# Module-level SPT conversions
# --------------------------------------------------------------------------- #
def test_convert_spt_to_n60_default_efficiency():
    assert main.convert_spt_to_n60(20, hammer_efficiency=0.6) == pytest.approx(20.0, rel=REL)


def test_convert_spt_to_n60_higher_efficiency():
    assert main.convert_spt_to_n60(20, hammer_efficiency=0.75) == pytest.approx(25.0, rel=REL)


def test_convert_spt_to_n160_overburden_correction():
    assert main.convert_spt_to_n160(
        20, hammer_efficiency=0.6, overburden_pressure=2000.0
    ) == pytest.approx(20.571825392998065, rel=REL)


def test_convert_spt_to_n160_zero_overburden_does_not_divide_by_zero():
    # Previously raised ZeroDivisionError; now CN is capped at 1.7 at the surface.
    assert main.convert_spt_to_n160(
        20, hammer_efficiency=0.6, overburden_pressure=0.0
    ) == pytest.approx(20 * 1.7, rel=REL)


def test_convert_spt_to_n160_cn_capped_at_1p7():
    # Very low (but positive) overburden would give CN >> 1.7 uncapped.
    assert main.convert_spt_to_n160(
        10, hammer_efficiency=0.6, overburden_pressure=1.0
    ) == pytest.approx(10 * 1.7, rel=REL)


# --------------------------------------------------------------------------- #
# DrainedModulus.calculate_e_from_formula
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("soil_type,n60,expected", [
    (1, 20, 350),
    (2, 20, 175),
    (3, 20, 1220.0),
    (4, 20, 352.0),    # gravelly sand, N60 > 15 branch
    (4, 10, 192.0),    # gravelly sand, N60 <= 15 branch
    (5, 20, 224.0),
    (6, 20, 156.0),
])
def test_drained_modulus_e_from_formula(soil_type, n60, expected):
    dm = main.DrainedModulus(None)
    assert dm.calculate_e_from_formula(soil_type, n60) == pytest.approx(expected, rel=REL)


def test_drained_modulus_unknown_soil_type_returns_none():
    dm = main.DrainedModulus(None)
    assert dm.calculate_e_from_formula(99, 20) is None


def test_calculate_modulus_does_not_duplicate_on_rerun(capsys):
    data = {'B1': {'depths': [5.0, 10.0], 'soil types': [1, 1], 'n60_values': [20, 20]}}
    dm = main.DrainedModulus(data)
    dm.calculate_modulus()
    dm.calculate_modulus()
    capsys.readouterr()
    # E has one entry per layer, not doubled by the second run.
    assert len(data['B1']['E']) == 2
    assert data['B1']['E'] == pytest.approx([350.0, 350.0], rel=REL)


# --------------------------------------------------------------------------- #
# Stratums_and_SoilProps - cohesion correlation
# --------------------------------------------------------------------------- #
def test_stratums_uses_cohesion_correlation_for_clayey_sand():
    # Type 5 (clayey sand): cohesion correlation = 0.02 + 0.003 * n.
    s = main.Stratums_and_SoilProps(n_value=20, soil_type=5)
    assert s.cohesion == pytest.approx(0.02 + 0.003 * 20, rel=REL)


def test_stratums_cohesionless_sand_is_zero():
    s = main.Stratums_and_SoilProps(n_value=20, soil_type=1)
    assert s.cohesion == 0


def test_stratums_explicit_cohesion_overrides_correlation():
    s = main.Stratums_and_SoilProps(n_value=20, soil_type=5, cohesion=0.5)
    assert s.cohesion == pytest.approx(0.5, rel=REL)


def test_stratums_unspecified_soil_defaults_cohesion_zero():
    s = main.Stratums_and_SoilProps(unit_weight=120.0, phi=30.0)
    assert s.cohesion == 0


# --------------------------------------------------------------------------- #
# N60.calculate_n60 - no duplicate accumulation on re-run
# --------------------------------------------------------------------------- #
def test_calculate_n60_does_not_duplicate_on_rerun(monkeypatch, capsys):
    # Blank input -> each prompt accepts its default.
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    data = {'B1': {'depths': [5.0, 10.0, 15.0], 'n_values': [10, 15, 20]}}
    n = main.N60(data)
    n.calculate_n60()
    n.calculate_n60()
    capsys.readouterr()
    assert len(data['B1']['n60_values']) == 3
    assert len(data['B1']['n160_values']) == 3


# --------------------------------------------------------------------------- #
# TerzaghiBearingCapacity
#
# Regression coverage for the gamma_sat / gamma_eff constructor fix. Before the
# fix the constructor referenced self.gamma_sat before assigning it, so the class
# could not even be instantiated.
# --------------------------------------------------------------------------- #
def _terzaghi():
    return main.BearingCapacity(
        cohesion=0.0, friction_angle=30.0, unit_weight=120.0,
        foundation_depth=3.0, foundation_width=5.0, gwt_depth=2.0,
        foundation_length=5.0, load_inclination=0.0, gamma_sat=125.0,
    )


def test_terzaghi_constructs_and_sets_gamma_eff():
    t = _terzaghi()
    assert t.gamma_sat == pytest.approx(125.0, rel=REL)
    # buoyant unit weight = saturated - unit weight of water (62.4 pcf)
    assert t.gamma_eff == pytest.approx(62.6, rel=REL)


def test_terzaghi_gamma_sat_defaults_to_moist_unit_weight():
    t = main.BearingCapacity(
        cohesion=100.0, friction_angle=0.0, unit_weight=110.0,
        foundation_depth=4.0, foundation_width=6.0, gwt_depth=1.0,
    )
    assert t.gamma_sat == pytest.approx(110.0, rel=REL)
    assert t.gamma_eff == pytest.approx(47.6, rel=REL)


def test_terzaghi_bearing_capacity_factors():
    nc, nq, ng = _terzaghi().calculate_bearing_capacity_factors()
    # Nc = (Nq - 1) * cot(phi); for phi = 30 deg this is the textbook 30.14.
    # Nq is unchanged; Ng now uses Brinch Hansen Ng = 1.5*(Nq-1)*tan(phi).
    assert nc == pytest.approx(30.13962779151908, rel=REL)
    assert nq == pytest.approx(18.40112221870866, rel=REL)
    assert ng == pytest.approx(15.06981389575953, rel=REL)


def test_terzaghi_ultimate_and_allowable_capacity():
    t = _terzaghi()
    res = t.calculate_ultimate_bearing_capacity()
    # q is the effective surcharge: gamma*gwt + gamma_eff*(D-gwt) = 120*2 + 62.6*1
    assert t.q == pytest.approx(302.6, rel=REL)
    assert res['qu'] == pytest.approx(11213.980391496281, rel=REL)
    assert _terzaghi().calculate_allowable_bearing_capacity(3.0) == pytest.approx(
        3737.9934638320938, rel=REL
    )


def _terzaghi_gwt(gwt_depth):
    return main.BearingCapacity(
        cohesion=0.0, friction_angle=30.0, unit_weight=120.0,
        foundation_depth=3.0, foundation_width=5.0, gwt_depth=gwt_depth,
        foundation_length=5.0, load_inclination=0.0, gamma_sat=125.0,
    )


def test_terzaghi_deep_water_table_sets_surcharge():
    # gwt_depth > D + B: previously self.q was never assigned (AttributeError).
    # Full moist surcharge q = gamma * D; gamma stays moist below the base.
    t = _terzaghi_gwt(100.0)
    res = t.calculate_ultimate_bearing_capacity()
    assert t.q == pytest.approx(360.0, rel=REL)
    assert t.gamma == pytest.approx(120.0, rel=REL)
    assert res['qu'] == pytest.approx(14370.24314369014, rel=REL)


def test_terzaghi_water_table_within_failure_zone():
    # D < gwt_depth <= D + B: moist surcharge, but gamma below the base is
    # interpolated between buoyant (62.6) and moist (120).
    t = _terzaghi_gwt(5.0)
    res = t.calculate_ultimate_bearing_capacity()
    assert t.q == pytest.approx(360.0, rel=REL)
    assert t.gamma == pytest.approx(85.56, rel=REL)
    assert res['qu'] == pytest.approx(13591.736557835204, rel=REL)


# --------------------------------------------------------------------------- #
# LateralEarthPressure - Rankine Ka / Kp profiles
# --------------------------------------------------------------------------- #
@pytest.fixture
def lep():
    return main.LateralEarthPressure([], 10.0)


@pytest.fixture
def boring_data():
    return {'B1': {'depths': [5.0, 10.0, 15.0], 'cohesion': [100.0, 100.0, 100.0]}}


def test_rankine_ka_profile(lep, boring_data):
    res = lep.calculate_rankine_ka_profile(
        'B1', boring_data, gamma=120.0, phi=math.radians(30), alpha=0.0
    )
    assert res['ka_values'] == pytest.approx(
        [0.14088324360345839, 0.23710828846839593, 0.26918330342337504], rel=REL
    )
    assert res['critical depth'] == pytest.approx([2.8867513459481287] * 3, rel=REL)


def test_rankine_ka_cohesionless_matches_classic(lep):
    # c = 0, alpha = 0, phi = 30 deg -> Ka = (1-sin)/(1+sin) = 1/3.
    bd = {'B': {'depths': [10.0], 'cohesion': [0.0]}}
    res = lep.calculate_rankine_ka_profile('B', bd, gamma=120.0, phi=math.radians(30), alpha=0.0)
    assert res['ka_values'][0] == pytest.approx(1.0 / 3.0, rel=1e-9)


def test_rankine_ka_clamped_to_zero_in_tension_zone(lep):
    # Above the critical depth (z_crit = 2.89 ft here) the Rankine active
    # pressure is tensile; Ka is clamped to 0 rather than reported negative.
    # At z = 1 ft (< z_crit) the raw coefficient is ~ -0.63.
    bd = {'B': {'depths': [1.0, 10.0], 'cohesion': [100.0, 100.0]}}
    res = lep.calculate_rankine_ka_profile('B', bd, gamma=120.0, phi=math.radians(30), alpha=0.0)
    assert res['ka_values'][0] == 0.0
    assert res['ka_values'][1] > 0.0  # below z_crit, unaffected by the clamp


def test_rankine_kp_profile(lep, boring_data):
    # Rankine passive coefficient (Mazindrani & Ganjale): the active expression
    # with the sqrt term ADDED. Decreases with depth toward the cohesionless 3.0.
    res = lep.calculate_rankine_kp_profile(
        'B1', boring_data, gamma=120.0, phi=math.radians(30), alpha=0.0
    )
    assert res['kp_values'] == pytest.approx(
        [3.5773502691896257, 3.2886751345948126, 3.1924500897298753], rel=REL
    )


def test_rankine_kp_cohesionless_matches_classic(lep):
    # c = 0, alpha = 0, phi = 30 deg -> Kp = (1+sin)/(1-sin) = 3.
    bd = {'B': {'depths': [10.0], 'cohesion': [0.0]}}
    res = lep.calculate_rankine_kp_profile('B', bd, gamma=120.0, phi=math.radians(30), alpha=0.0)
    assert res['kp_values'][0] == pytest.approx(3.0, rel=1e-9)


def test_rankine_ka_unknown_boring_raises(lep, boring_data):
    with pytest.raises(ValueError):
        lep.calculate_rankine_ka_profile('NOPE', boring_data, gamma=120.0, phi=0.5)


# --------------------------------------------------------------------------- #
# LateralEarthPressure - single-value cohesionless Rankine K (used by the FHWA/
# Peck envelopes and the pressure profile, which previously referenced these
# undefined methods and raised AttributeError).
# --------------------------------------------------------------------------- #
def test_rankine_ka_single_value_classic(lep):
    # phi = 30 deg -> Ka = tan^2(45 - 15) = 1/3.
    assert lep.calculate_rankine_ka(30.0) == pytest.approx(1.0 / 3.0, rel=1e-9)


def test_rankine_kp_single_value_is_reciprocal_of_ka(lep):
    # phi = 30 deg -> Kp = tan^2(45 + 15) = 3 = 1 / Ka.
    assert lep.calculate_rankine_kp(30.0) == pytest.approx(3.0, rel=1e-9)
    assert lep.calculate_rankine_kp(30.0) == pytest.approx(
        1.0 / lep.calculate_rankine_ka(30.0), rel=1e-9)


def test_fhwa_and_peck_envelopes_no_longer_crash(lep):
    # The trapezoid needs anchor elevations, unlike the uniform Peck diagram.
    with pytest.raises(ValueError, match="anchor depths"):
        lep.calculate_fhwa_envelope(1.0, 'sand')
    lep.struts = [main.Strut(4.0)]
    assert isinstance(lep.calculate_fhwa_envelope(1.0, 'sand'), float)
    assert isinstance(lep.calculate_peck_envelope(1.0, 'sand'), float)


# --------------------------------------------------------------------------- #
# LateralEarthPressure - Coulomb active wedge
# --------------------------------------------------------------------------- #
def test_coulomb_active_wedge(lep):
    res = lep.calculate_coulomb_active_wedge(
        wall_height=10.0, gamma=120.0, phi=30.0, c=0.0
    )
    assert res['theta0_deg'] == pytest.approx(59.99999999999999, rel=REL)
    # Caltrans 4-3-22, with default wall friction 2 phi/3. The previous
    # regression locked in the biased maximum of a five-point quadratic.
    phi, delta = map(math.radians, (30, 20))
    k = math.cos(phi)**2 / (math.cos(delta) * (
        1 + math.sqrt(math.sin(phi+delta)*math.sin(phi)/math.cos(delta)))**2)
    assert res['theta_critical_deg'] == pytest.approx(55.983967, abs=1e-5)
    assert res['Pa_critical'] == pytest.approx(6000*k, rel=REL)
    assert res['Pa_h_total'] == pytest.approx(6000*k*math.cos(delta), rel=REL)
    assert res['Pa_critical'] == max(t['Pa'] for t in res['trials'])


# --------------------------------------------------------------------------- #
# TiebackAnchorCapacity
# --------------------------------------------------------------------------- #
@pytest.fixture
def tieback():
    return main.TiebackAnchorCapacity(bond_length=25.0, bond_diameter=6.0, soil_type=4)


def test_tieback_soil_grout_bond(tieback):
    res = tieback.soil_grout_bond_capacity()
    assert res['bond_stress_ult'] == pytest.approx(140.0, rel=REL)
    assert res['bond_area_in2'] == pytest.approx(5654.8667764616275, rel=REL)
    assert res['Q_ult'] == pytest.approx(791.6813487046278, rel=REL)
    assert res['Q_allow'] == pytest.approx(395.8406743523139, rel=REL)


def test_tieback_steel_tension(tieback):
    res = tieback.steel_tension_capacity()
    assert res['A_ps'] == pytest.approx(0.868, rel=REL)
    assert res['T_ult'] == pytest.approx(234.35999999999999, rel=REL)
    assert res['T_lockoff'] == pytest.approx(140.61599999999999, rel=REL)
    assert res['T_allow'] == pytest.approx(140.61599999999999, rel=REL)


def test_tieback_governing_capacity(tieback):
    res = tieback.governing_capacity()
    assert res['governing_mode'] == 'Steel tendon (lock-off)'
    assert res['governing_capacity'] == pytest.approx(140.61599999999999, rel=REL)


# --------------------------------------------------------------------------- #
# Slope stability - factor of safety for one fixed circle, per method
# --------------------------------------------------------------------------- #
# Fixed trial circle on the default geometry (H=20, beta=30). Deterministic and
# fast (no grid search). Each method's FS for this exact circle is frozen.
FIXED_CIRCLE = (15.0, 45.0, 50.0)

SLOPE_FS = {
    main.OrdinaryMethodOfSlices: 1.841479670403154,
    main.BishopSimplifiedMethod: 2.038445682064994,
    main.JanbuSimplifiedMethod: 1.9214970984597664,
    # Spencer and Swedish use the residual-checked roots (see test_slope_stability).
    main.SpencerMethod: 2.0376069097200666,
    main.MorgensternPriceMethod: 2.038672331199979,
    main.ModifiedSwedishMethod: 2.272202672890583,
}


@pytest.mark.parametrize("cls,expected_fs", list(SLOPE_FS.items()),
                         ids=[c.__name__ for c in SLOPE_FS])
def test_slope_stability_fixed_circle_fs(cls, expected_fs):
    obj = cls(slope_height=20.0, slope_angle_deg=30.0)
    result = obj.analyze_circle(*FIXED_CIRCLE)
    assert result['FS'] == pytest.approx(expected_fs, rel=1e-6)


# --------------------------------------------------------------------------- #
# Pile geotechnical capacity - alpha/beta methods
# --------------------------------------------------------------------------- #
def test_pile_sand_skin_and_end_bearing():
    # Homogeneous dense sand, driven 1-ft circular pile, 40 ft embedment, dry.
    pile = main.PileGeotechnicalCapacity(
        pile_diameter=1.0, embedded_length=40.0, phi=32.0, gamma=120.0)
    r = pile.calculate_capacity()
    assert r['Q_s'] == pytest.approx(144499.1037066987, rel=REL)
    assert r['Q_p'] == pytest.approx(12034.215952996003, rel=REL)
    assert r['Q_ult_comp'] == pytest.approx(151820.93067931, rel=REL)
    assert r['Q_allow_comp'] == pytest.approx(50606.97689310333, rel=REL)
    # Component bookkeeping invariants
    assert r['Q_ult_comp'] == pytest.approx(r['Q_s'] + r['Q_p'] - r['W'], rel=REL)
    assert r['Q_ult_tension'] == pytest.approx(r['Q_s'] + r['W'], rel=REL)


def test_pile_clay_end_bearing_is_nine_cu():
    # Pure clay (phi = 0) uses the alpha-method and q_p = 9 * c_u.
    cu = 1000.0
    pile = main.PileGeotechnicalCapacity(
        pile_diameter=1.0, embedded_length=40.0, phi=0.0, cohesion=cu, gamma=120.0)
    r = pile.calculate_capacity()
    tip_area = math.pi / 4.0
    assert r['Q_p'] == pytest.approx(9.0 * cu * tip_area, rel=REL)
    assert r['Q_s'] == pytest.approx(104719.75511965978, rel=REL)


def test_pile_tension_excludes_end_bearing():
    # Uplift cannot mobilize point bearing, so skin-only < skin + end bearing.
    pile = main.PileGeotechnicalCapacity(
        pile_diameter=1.0, embedded_length=40.0, phi=32.0, gamma=120.0)
    r = pile.calculate_capacity()
    assert r['Q_s'] < (r['Q_s'] + r['Q_p'])
    assert r['Q_p'] > 0.0


def test_pile_drilled_K0_below_driven_skin_friction():
    # Drilled/bored piles relax K toward K0 = 1 - sin(phi) < K_driven, so skin
    # friction is lower than an identical driven pile.
    common = dict(pile_diameter=1.0, embedded_length=40.0, phi=32.0, gamma=120.0)
    driven = main.PileGeotechnicalCapacity(pile_type='driven', **common)
    drilled = main.PileGeotechnicalCapacity(pile_type='drilled', **common)
    assert drilled.calculate_capacity()['Q_s'] < driven.calculate_capacity()['Q_s']
    assert drilled.calculate_capacity()['Q_s'] == pytest.approx(
        67926.24498808736, rel=REL)


def test_pile_from_borings_data_builds_layers():
    borings = {'B-1': {'depths': [10.0, 25.0, 40.0],
                       'n_values': [15, 20, 25],
                       'soil types': [1, 4, 3]}}
    pile = main.PileGeotechnicalCapacity.from_borings_data(
        borings, 'B-1', pile_diameter=1.0, embedded_length=35.0)
    assert len(pile.layers) == 3
    assert [round(l['top'], 3) for l in pile.layers] == [0.0, 10.0, 25.0]
    # Tip at 35 ft sits in the third layer, so all three layers add skin friction.
    assert len(pile.skin_friction_capacity()['layers']) == 3


def test_pile_invalid_geometry_raises():
    with pytest.raises(ValueError):
        main.PileGeotechnicalCapacity(pile_diameter=0.0, embedded_length=40.0)
    with pytest.raises(ValueError):
        main.PileGeotechnicalCapacity(pile_diameter=1.0, embedded_length=-5.0)


# --------------------------------------------------------------------------- #
# Lateral pile capacity - p-y (nonlinear Winkler) finite-difference solver
# --------------------------------------------------------------------------- #
LAT_COMMON = dict(pile_diameter=1.0, pile_length=40.0, lateral_load=10000.0,
                  EI=2.0e8, phi=35.0, gamma=120.0, gwt_depth=5.0, n_nodes=121)


def test_lateral_pile_free_head_boundary_conditions():
    r = main.LateralPileCapacity(head_fixity='free', applied_moment=0.0,
                                 **LAT_COMMON).solve()
    assert r['converged']
    # Free head: applied moment is honored at the top, and the head shear equals
    # the applied lateral load.
    assert r['moment'][0] == pytest.approx(0.0, abs=1.0)
    assert r['shear'][0] == pytest.approx(LAT_COMMON['lateral_load'], rel=1e-3)
    # Tip is a free end.
    assert r['moment'][-1] == pytest.approx(0.0, abs=1.0)
    assert r['shear'][-1] == pytest.approx(0.0, abs=1.0)
    # Frozen response values (deterministic FD solve).
    assert r['y_head_in'] == pytest.approx(0.11946545686431952, rel=1e-4)
    assert r['M_max'] == pytest.approx(32495.097503715875, rel=1e-4)


def test_lateral_pile_free_head_honors_applied_moment():
    r = main.LateralPileCapacity(head_fixity='free', applied_moment=15000.0,
                                 **LAT_COMMON).solve()
    assert r['moment'][0] == pytest.approx(15000.0, rel=1e-3)


def test_lateral_pile_fixed_head_zero_slope_and_restraint():
    r = main.LateralPileCapacity(head_fixity='fixed', **LAT_COMMON).solve()
    assert r['converged']
    # Fixed head: zero rotation at the cap and a restraining moment develops.
    assert r['slope'][0] == pytest.approx(0.0, abs=1e-4)
    assert abs(r['M_head']) > 1.0e3
    assert r['M_head'] == pytest.approx(-39182.073695578474, rel=1e-4)


def test_lateral_pile_fixed_head_deflects_less_than_free():
    free = main.LateralPileCapacity(head_fixity='free', **LAT_COMMON).solve()
    fixed = main.LateralPileCapacity(head_fixity='fixed', **LAT_COMMON).solve()
    assert abs(fixed['y_head']) < abs(free['y_head'])


def test_lateral_pile_from_borings_data():
    borings = {'B-1': {'depths': [10.0, 25.0, 40.0],
                       'n_values': [12, 18, 30],
                       'soil types': [1, 4, 3]}}
    pile = main.LateralPileCapacity.from_borings_data(
        borings, 'B-1', pile_diameter=1.5, pile_length=35.0,
        lateral_load=20000.0)
    r = pile.solve()
    assert r['converged']
    assert len(r['z']) == pile.n_nodes
    assert r['p_y_curves']  # p-y curves are produced


def test_lateral_pile_invalid_inputs_raise():
    with pytest.raises(ValueError):
        main.LateralPileCapacity(pile_diameter=1.0, pile_length=40.0,
                                 lateral_load=1.0, head_fixity='bogus')
    with pytest.raises(ValueError):
        main.LateralPileCapacity(pile_diameter=1.0, pile_length=40.0,
                                 lateral_load=1.0, n_nodes=5)


# --------------------------------------------------------------------------- #
# Consolidation settlement of clay - primary (Terzaghi) and secondary (creep)
# --------------------------------------------------------------------------- #
def _clay(**kw):
    base = dict(clay_top_depth=10.0, clay_thickness=10.0, e0=0.9, Cc=0.3,
                gamma_clay=110.0, gamma_above=120.0, gwt_depth=0.0,
                delta_sigma=1000.0, n_sublayers=1)
    base.update(kw)
    return main.ConsolidationSettlement(**base)


def test_consolidation_primary_nc():
    # Normally consolidated: virgin compression Cc only.
    r = _clay().primary_settlement()
    assert r['S_primary_in'] == pytest.approx(6.593928211608164, rel=1e-9)
    assert r['sublayers'][0]['state'] == 'NC'


def test_consolidation_primary_oc_recompression_plus_virgin():
    # sigma_p between sigma0 and sigma_f -> Cr leg then Cc leg.
    s0 = _clay()._sigma0_at(15.0)
    r = _clay(Cr=0.05, sigma_p_psf=s0 + 400.0).primary_settlement()
    assert r['sublayers'][0]['state'] == 'OC (recompression + virgin)'
    assert r['S_primary_in'] == pytest.approx(3.8529658666075695, rel=1e-9)


def test_consolidation_primary_oc_recompression_only():
    # sigma_p above sigma_f -> stays on the recompression line (Cr only).
    s0 = _clay()._sigma0_at(15.0)
    r = _clay(Cr=0.05, sigma_p_psf=s0 + 5000.0).primary_settlement()
    assert r['sublayers'][0]['state'] == 'OC (recompression)'
    assert r['S_primary_in'] == pytest.approx(1.0989880352680275, rel=1e-9)


def test_consolidation_oc_settles_less_than_nc():
    nc = _clay().primary_settlement()['S_primary_in']
    s0 = _clay()._sigma0_at(15.0)
    oc = _clay(Cr=0.05, sigma_p_psf=s0 + 5000.0).primary_settlement()['S_primary_in']
    assert oc < nc


def test_consolidation_terzaghi_time_factor_round_trip():
    CS = main.ConsolidationSettlement
    assert CS.time_factor_for_U(0.50) == pytest.approx(0.1963, abs=1e-3)
    assert CS.time_factor_for_U(0.90) == pytest.approx(0.848, abs=1e-3)
    assert CS.U_for_time_factor(CS.time_factor_for_U(0.50)) == pytest.approx(0.50, abs=1e-3)
    assert CS.U_for_time_factor(CS.time_factor_for_U(0.90)) == pytest.approx(0.90, abs=1e-3)


def test_consolidation_secondary_and_total():
    r = _clay(Calpha=0.012, Cv=0.05, drainage='double',
              service_time_years=50.0, n_sublayers=5).calculate()
    assert r['t_primary_years'] == pytest.approx(1.5453264694791153, rel=1e-9)
    assert r['S_primary_in'] == pytest.approx(6.6864231633186035, rel=1e-9)
    assert r['S_secondary_in'] == pytest.approx(1.2119108850212088, rel=1e-9)
    assert r['S_total_in'] == pytest.approx(7.898334048339812, rel=1e-9)


def test_consolidation_secondary_needs_cv():
    # Without Cv there is no end-of-primary time, so secondary is reported n/a.
    sec = _clay().calculate()['S_secondary_in']
    assert sec is None


def test_consolidation_footing_2to1_stress():
    clay = _clay(delta_sigma=None, applied_pressure=2000.0,
                 footing_B=10.0, footing_L=20.0, footing_depth=0.0)
    # 2:1 method at z=15 ft: q*B*L / ((B+z)(L+z)).
    assert clay._delta_sigma_at(15.0) == pytest.approx(457.14285714285717, rel=1e-9)


def test_consolidation_invalid_inputs_raise():
    with pytest.raises(ValueError):
        main.ConsolidationSettlement(clay_top_depth=5.0, clay_thickness=0.0,
                                     e0=0.9, Cc=0.3, delta_sigma=1000.0)
    with pytest.raises(ValueError):  # neither delta_sigma nor footing load
        main.ConsolidationSettlement(clay_top_depth=5.0, clay_thickness=10.0,
                                     e0=0.9, Cc=0.3)
