"""Independent benchmarks for foundation stress, strain and service-time totals."""
import math

import pytest

from settlements import ConsolidationSettlement, MatFoundationSettlement


def mat(B, L, depths, *, D=0, q=1, E=None, **kwargs):
    data = {'depths': depths, 'E': E if E is not None else [100] * len(depths)}
    m = MatFoundationSettlement(B, L, D, {'A': data}, **kwargs)
    m.set_uniform_load(q)
    return m


@pytest.mark.parametrize('ratio, expected', [(1, 0.336107581), (2, 0.480701333), (4, 0.539823408)])
def test_settle3_stress_problem_1(ratio, expected):
    # Integrated Boussinesq solution under center at z = B; unit q.
    for B, L in [(1, ratio), (ratio, 1)]:
        m = mat(B, L, [0, 2, 3, 4, 1000], D=2)
        stress = m.calculate_stress_under_footing('A')
        assert stress[:2] == [0, 1]
        assert stress[2] == pytest.approx(expected, abs=1e-9)
        assert 1 > stress[2] > stress[3] > stress[4] > 0
        assert stress[4] == pytest.approx(3 * B * L / (2 * math.pi * 998**2), rel=1e-5)


def test_settle3_strip_problem_6():
    m = mat(10, 1e7, [10], q=100)
    alpha = 2 * math.atan(5 / 10)
    assert m.calculate_stress_under_footing('A')[0] == pytest.approx(
        100 / math.pi * (alpha + math.sin(alpha)), rel=1e-10)


def test_point_and_patch_loads():
    m = mat(10, 20, [2], q=0)
    m.add_point_load(1000)
    assert m.calculate_stress_under_footing('A')[0] == pytest.approx(3000 / (8 * math.pi))
    with pytest.raises(ValueError, match='contact'):
        m.get_total_settlement('A')
    with pytest.raises(ValueError, match='contact'):
        m.add_point_load(1000, contact_width=11, contact_length=5)
    m.add_point_load(1000, contact_width=2, contact_length=5)
    patch = mat(2, 5, [2], q=100)
    assert m.calculate_stress_under_footing('A') == patch.calculate_stress_under_footing('A')
    assert m.get_total_settlement('A') == patch.get_total_settlement('A')


@pytest.mark.parametrize('method', ['constrained', 'elastic'])
def test_layer_integration_against_independent_stress_quadrature(method):
    # S6 infinite strip. Integrate vertical and transverse stress with the
    # plane strain condition sigma_longitudinal = nu*(sigma_z + sigma_x).
    nu = 0.3
    m = mat(10, 1e7, [1, 5, 13], D=3, q=100, E=[10, 100, 200],
            method=method, poisson_ratio=nu)
    layers = m.calculate_settlement('A')
    assert [row['thickness'] for row in layers] == [2, 8]
    for layer, (start, end, E) in zip(layers, [(0, 2, 100000), (2, 10, 200000)]):
        dz = (end - start) / 5000
        total = 0
        for i in range(5000):
            alpha = 2 * math.atan(5 / (start + (i + 0.5) * dz))
            sz = 100 / math.pi * (alpha + math.sin(alpha))
            sx = 100 / math.pi * (alpha - math.sin(alpha))
            if method == 'elastic':
                strain = (sz - nu * (sx + nu * (sz + sx))) / E
            else:
                strain = sz / (E * (1 - nu) / ((1 + nu) * (1 - 2 * nu)))
            total += strain * dz
        assert layer['settlement'] == pytest.approx(total, rel=1e-7)


@pytest.mark.parametrize('nu', [0, 0.3, 0.5])
def test_elastic_half_space_center(nu):
    # Closed-form flexible square center settlement, B=10 ft, q=100 psf.
    m = mat(10, 10, [1e10], q=100, method='elastic', poisson_ratio=nu)
    expected = 4 * math.asinh(1) / math.pi * 100 * 10 * (1 - nu**2) / 100000
    assert m.get_total_settlement('A') == pytest.approx(expected, rel=1e-8)


def test_settle3_s9_homogeneous_profile_invariant_to_sampling():
    # 5 x 10 m, q = 100 kPa, E = 10 MPa, nu = 0.30, 500 ft profile.
    # Target from integrated 1D strain, not the rounded Settle3 plot.
    ft_per_m = 1 / 0.3048
    psf_per_kpa = 1000 * 0.3048**2 / 4.4482216152605
    for depths in [[500], [0, 0.1, 1, 50, 500]]:
        m = mat(5 * ft_per_m, 10 * ft_per_m, depths, q=100 * psf_per_kpa,
                E=[10 * psf_per_kpa] * len(depths), poisson_ratio=0.30)
        assert m.get_total_settlement('A') * 304.8 == pytest.approx(55.7301383, abs=1e-6)


@pytest.mark.parametrize('depths,E', [([0], [100]), ([2, 2], [100, 200]),
                                     ([1, 2], [100]), ([1], [0]), ([2], [float('nan')])])
def test_invalid_mat_profiles(depths, E):
    with pytest.raises(ValueError):
        mat(5, 5, depths, E=E).calculate_settlement('A')


def test_constrained_incompressible_limit_rejected():
    with pytest.raises(ValueError, match='Poisson'):
        mat(5, 5, [1], poisson_ratio=0.5)


def clay(t, cv=0.01):
    return ConsolidationSettlement(5, 20, 0.9, 0.3, delta_sigma=1000,
                                   Cv=cv, service_time_years=t)


@pytest.mark.parametrize('t', [0, 0.03, 1, 2, 5, 15, 50, 200])
def test_service_total_is_history_endpoint(t):
    c = clay(t)
    r = c.calculate()
    ts = [row['time_years'] for row in r['time_history']]
    assert ts == sorted(set(ts)) and ts[-1] == t
    end = c.settlement_vs_time([t])[0]
    assert r['S_primary_in'] == r['S_primary_ultimate_in']
    assert r['S_primary_service_in'] == end['S_primary_in']
    assert r['S_total_in'] == end['S_total_in']
    assert r['S_total_in'] == r['S_primary_service_in'] + r['S_secondary_in']
    if t <= 1:
        u = math.sqrt(4 * 0.01 * t * 365.25 / (100 * math.pi))
        assert r['S_total_in'] == pytest.approx(u * r['S_primary_in'])
    if t == 50:
        assert r['S_secondary_in'] > 0


def test_no_cv_keeps_ultimate_and_withholds_service_total(capsys):
    c = clay(1, None)
    r = c.calculate()
    assert r['S_primary_in'] > 0
    assert r['S_total_in'] is r['S_primary_service_in'] is r['U_service'] is None
    c.print_results()
    text = capsys.readouterr().out
    assert 'Ultimate primary' in text and 'Service total unavailable' in text


def test_high_consolidation_fraction_is_not_clamped():
    c = clay(1)
    assert c.U_for_time_factor(c.time_factor_for_U(0.9999)) == pytest.approx(0.9999)
    assert c.time_factor_for_U(1) == math.inf
