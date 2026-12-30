"""Mechanics checks independent of any verification target."""

import math

import numpy as np
import pytest

from fem3d_capacity import bonded_cable_map
from fem3d_limit import equivalent_associated
from mohr_coulomb import MohrCoulomb, PowerEnvelope
from slope_stability import SpencerMethod


def test_static_tension_and_elastic_mask():
    law = MohrCoulomb([1000, 1000], 0.3, 20, 10, tension=3, reduce_tension=False)
    law.elastic_mask = np.array([False, True])
    reduced = law.reduced(2.0)
    np.testing.assert_allclose(reduced.cut, 3.0)
    stress = np.full((2, 4), 0.0)
    stress[:, :3] = 6
    s, _, p = reduced.update(stress, stress * 0, tangent=False)
    np.testing.assert_allclose(s[:, 0], [3, 6])
    assert p[0] > 0 and p[1] == 0
    assert MohrCoulomb(1000, 0.3, 20, 10, tension=3).reduced(2.0).cut[0] == 1.5


@pytest.mark.parametrize("factor", [0.8, 1.0, 1.5])
def test_power_tangency(factor):
    # Exact contact pressures, including low confinement. The non-associated
    # return of a symmetric overstress preserves mean principal stress.
    normal = np.geomspace(1.0e-3, 1.0e3, 41)
    A, b = 1.1, 0.73
    shear = A * normal**b / factor
    slope = b * shear / normal
    center = normal + slope * shear
    radius = shear * np.hypot(1, slope)
    expected = np.c_[radius - center, -center - radius, -center, np.zeros_like(center)]
    trial = expected.copy()
    trial[:, 0] += radius * 0.1
    trial[:, 1] -= radius * 0.1
    law = PowerEnvelope(np.full(len(center), 50000), 0.4, A, b).reduced(factor)
    for tangent in [True, False]:
        projected, _, strain = law.update(trial, trial * 0, tangent=tangent)
        np.testing.assert_allclose(projected, expected, rtol=3.0e-5, atol=1.0e-9)
        assert min(strain) > 0


def test_linear_power_mirrors_mc_with_corner_returns():
    rng = np.random.default_rng(204)
    x = rng.normal(size=(500, 4)) * 50
    E = np.full(len(x), 3.0e4)
    angle = math.degrees(math.atan(0.65))
    p = PowerEnvelope(E, 0.35, 0.65, 1.0)
    mc = MohrCoulomb(E, 0.35, angle, 0)
    for f in (0.7, 1.8):
        stress, D, _ = p.reduced(f).update(x, x * 0)
        ref, refD, _ = mc.reduced(f).update(x, x * 0)
        np.testing.assert_allclose(stress, ref, atol=2.0e-9)
        np.testing.assert_allclose(D, refD, atol=2.0e-6)
    with pytest.raises(ValueError):
        PowerEnvelope(E, 0.35, 0.6, 0.4)


def test_order_independent_shaft_transfer():
    p = np.c_[np.arange(5), np.zeros(5)]
    spans = [[4, 3], [1, 2], [2, 3], [1, 0]]
    G, C, b = bonded_cable_map(
        p, spans, [0, 0], [4, 0], 100, spacing=2, development=(0, 4)
    )
    # 12.5 per unit length. Satisfying each end limit alone is insufficient.
    assert np.all(C @ [5, 20, 15, 30] <= b)
    assert np.max(C @ [5, 10, 5, 40] - b) > 0
    np.testing.assert_allclose((G @ [5, 20, 15, 30]).reshape(-1, 2).sum(0), 0.0)
    assert np.all(C @ [0, 0, 0, 0] <= b)


def test_davis_identity_and_dissipation():
    c, phi = equivalent_associated(10, 30, 30)
    assert c == pytest.approx(10.0)
    assert phi == pytest.approx(30.0)
    c, phi = equivalent_associated(10, 30, 0.0)
    assert c == pytest.approx(5 * math.sqrt(3))
    assert math.tan(math.radians(phi)) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        equivalent_associated(2, 30, 40)


def test_seam_search_preserves_elevations_and_rechecks_slices():
    m = SpencerMethod(10, 30, gamma=18, cohesion=7, phi=20, num_slices=32)
    path = [(0, 0), (8, 1), (15, 4), (21, 10)]
    r = m.refine_surface(
        path,
        iterations=15,
        horizontal_only=True,
        confirm_slices=96,
        resolve_layers=True,
    )
    assert r["converged"]
    assert [p[1] for p in r["path"][1:-1]] == [1, 4]
    assert r["mesh_change"] < 0.01
    assert r["FS"] == pytest.approx(
        m.analyze_surface(r["path"], 96, resolve_layers=True)["FS"]
    )
    with pytest.raises(ValueError):
        m.refine_surface(path, confirm_slices=10)


def test_prescribed_trials_do_not_report_strength_search():
    from fem_reduction import triangular_search

    args = (
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
    )
    params = {
        "E": 30000.0,
        "nu": 0.25,
        "gamma": 18,
        "c": 1000.0,
        "phi": 20,
        "iterations": 32,
    }
    result = triangular_search(*args, **params, trial_factors=[1.0, 1.1])
    assert result["factor"] is None
    assert result["upper"] is None
    assert [t["status"] for t in result["trials"]] == ["equilibrium", "equilibrium"]
    for invalid in [[], [1, 1], [-1], [float("nan")]]:
        with pytest.raises(ValueError):
            triangular_search(*args, **params, trial_factors=invalid)


def test_extended_search_omits_uncertain_factors_and_rejects_inconsistent_results():
    from examples.audit_reversals import extended_bracket

    rows = [
        {"factor": 0.8, "status": "equilibrium"},
        {"factor": 0.9, "status": "uncertain"},
        {"factor": 1.0, "status": "flow"},
    ]
    assert extended_bracket(rows) == {"lower": 0.8, "upper": 1.0, "geo": 0.9}
    with pytest.raises(ValueError):
        extended_bracket(rows + [{"factor": 1.1, "status": "equilibrium"}])


def test_reversal_accounting_keeps_acceptance_separate_from_proximity():
    from examples.audit_reversals import pair, summarize

    def comparison(ref, previous, current):
        return pair("example", "A", "A", "test", ref, previous, current)

    rows = [
        comparison(0.99, 1.01, 0.992),
        comparison(0.98, 1.01, 1.012),
        comparison(1.02, 1.01, 0.98),
        comparison(1.12, None, None),
        comparison(1.2, None, 1.201),
    ]
    assert [x["old_seven"] for x in rows] == [True, True, False, False, False]
    assert rows[1]["within_5"] and rows[1]["above_one_reference_below"]
    assert rows[2]["within_5"] and rows[2]["below_one_reference_above"]
    assert not rows[3]["within_5"]
    stats, problems = summarize(rows)
    assert [x["numerical"] for x in stats] == [3, 3, 4]
    assert [x["above_one_ref_below"] for x in stats] == [2, 1, 1]
    assert [x["below_one_ref_above"] for x in stats] == [0, 1, 1]
    assert not problems[0]["all_within"]
    assert problems[0]["reversals"] == 1


def test_ng_power_conductivity_uses_suction_head():
    from examples.verify_reversal_cut import gardner

    kr, theta, storage = gardner(np.array([10.0, 0.0, -1.0, -2.0]))
    assert theta is storage is None
    assert kr[0] == kr[1] == 1.0
    assert kr[2] == pytest.approx(1 / (1 + 7.479))
    assert kr[3] == pytest.approx(1 / (1 + 7.479 * 2**2.908))
