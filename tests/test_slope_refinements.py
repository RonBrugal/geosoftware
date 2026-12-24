"""Regression checks for unit-aware flow and constrained failure searches."""

import numpy as np
import pytest

from slope_analysis import bedding_paths, dry_crest_margin, noncircular_multimodal
from slope_seepage import Gardner, RichardsMesh, fit_hydraulics, section_discharge
from slope_stability import BishopSimplifiedMethod as Bishop
from slope_stability import SpencerMethod as Spencer
from slope_water import rapid_drawdown, search_drawdown


def square(k):
    return RichardsMesh(
        [[0, 0], [1, 0], [1, 1], [0, 1]],
        [[0, 1, 2], [0, 2, 3]],
        k,
        Gardner(1.0, 0.1, 0.4),
    )


def test_flow_time_and_width():
    heads = {0: 2, 1: 1, 2: 1, 3: 2}
    seconds = square(1.0e-5).solve(heads)
    minutes = square(6.0e-4).solve(heads)
    for solution, unit in [(seconds, "s"), (minutes, "min")]:
        assert section_discharge(
            solution, [1, 2], model_time=unit, report_time="min", width=2
        ) == pytest.approx(0.0012)
        assert section_discharge(
            solution, [0, 3], model_time=unit, report_time="s"
        ) == pytest.approx(-1.0e-5)
        with pytest.raises(ValueError):
            section_discharge(solution, [1, 1], model_time=unit, report_time="min")


def test_adaptive_flow_retries_and_reports_storage():
    m = square(0.1)
    old = np.full(4, -1.0)
    h = lambda time: {"heads": {0: -1 + time, 1: -1 + time}}
    r = m.advance(old, 1.0, h, head_error=0.003)
    steps = r["substeps"]
    assert len(steps) > 2 and sum(s["dt"] for s in steps) == pytest.approx(1.0)
    assert max(s["head_error"] for s in steps) <= 0.003
    assert r["head"][0] == pytest.approx(0.0)
    assert np.all(old == -1.0)
    z = m.xy[:, 1]
    diff = m._water(r["head"] - z)[0] - m._water(old - z)[0]
    assert diff.sum() == pytest.approx(r["storage_change"])
    assert abs(r["volume_error"]) < 1e-7
    with pytest.raises(ArithmeticError):
        m.advance(old, 1.0, h, head_error=1.0e-10, max_halvings=0)


def test_calibrate_with_withheld_flux():
    def model(p, gradients=(1.0, 2.0, 3.0)):
        mesh = square(p[0])
        return [
            section_discharge(
                mesh.solve({0: 1 + g, 1: 1, 2: 1, 3: 1 + g}),
                [1, 2],
                model_time="s",
                report_time="s",
            )
            for g in gradients
        ]

    fit = fit_hydraulics(model, [0.1, 0.2, 0.3], [0.2], ([0.01], [1.0]))
    assert fit["converged"] and not fit["at_bound"].any()
    assert model(fit["parameters"], [4.0])[0] == pytest.approx(0.4, rel=1e-4)
    with pytest.raises(ValueError):
        fit_hydraulics(model, [0.1], [1.0], ([0.01], [1.0]))


def test_exact_bedding_contacts():
    m = Spencer(
        10,
        25,
        ground=[(0, 0), (20, 10), (30, 10)],
        layers=[
            {"gamma": 20, "c": 3, "phi": 25, "bottom_elev": 1.3},
            {"gamma": 20, "c": 5, "phi": 30, "bottom_elev": -20},
        ],
    )
    [p] = bedding_paths(m, [(0, -2), (10, 0), (25, 3)], [0], [25], [5], [20])
    assert (10, 0) in p
    r = m.analyze_surface(p, 10, resolve_layers=True)
    assert any(t["right"] == pytest.approx(16.5) for t in r["slices"])
    for t in r["slices"]:
        x = t["x_mid"]
        assert t["c_base"] == (5 if x < 16.5 else 3)


def clay():
    return Spencer(
        18,
        26.565,
        ground=[(-18, 0), (0, 0), (36, 18), (72, 18)],
        layers=[
            {"gamma": 20, "c": 60, "phi": 0, "bottom_elev": 0},
            {"gamma": 20, "c": 84, "phi": 0, "bottom_elev": -20},
        ],
        num_slices=30,
    )


def test_crack_search_preserves_input_and_checks_both_meshes():
    m = clay()
    p = [(-14.0, 0), (3.0, -14), (20.0, -17), (37.0, -12), (52.0, -4), (65.0, 18)]
    result = noncircular_multimodal(
        m,
        paths=[p],
        samples=0,
        entry_range=(-18, 0),
        exit_range=(40, 72),
        crack_depths=[3, 6],
        refinement="pattern",
        iterations=2,
        confirm_slices=60,
        check_crest=True,
        resolve_layers=True,
    )
    r = result["critical"]
    assert m.crack_depth == 0 and p[-1][1] == 18
    assert r and r["crack_depth"] > 0 and r["crest_margin"] >= 0
    assert r["num_slices"] > 50 and r["coarse_FS"] > 0 and not r["warnings"]
    assert result["n_valid"] + sum(result["rejected"].values()) == result["n_trials"]
    assert dry_crest_margin(m, m.analyze_surface(p)) < 0


def test_drawdown_stage_search_never_mixes_circles():
    m = Bishop(
        78,
        20,
        ground=[(0, 0), (145, 58), (205, 78), (240, 78)],
        gamma=135,
        phi=45,
        cohesion=0,
        num_slices=40,
    )
    arcs = [(86.199, 181.025, 148.565), (90, 180, 150), (87, 184, 151)]
    args = {"initial": 72, "final": 37, "r_envelope": (60, 23)}
    fixed = [rapid_drawdown(m, c, **args) for c in arcs]
    s = search_drawdown(m, circles=arcs, iterations=0, allow_tension=True, **args)
    assert s["n_trials"] == 3 and s["n_valid"] == 3
    for key in ("initial", "second", "third"):
        t = s["critical_by_stage"][key]
        assert t["FS"] == pytest.approx(min(r[key]["FS"] for r in fixed))
        assert t["history"][key]["FS"] == t["FS"]
    assert s["FS"] == pytest.approx(min(r["FS"] for r in fixed))
    assert s["stages"] is s["critical_by_stage"]["third"]["history"]
    assert len({s["stages"][key]["R"] for key in s["critical_by_stage"]}) == 1
    assert m.ponds == [] and m.water_line is None


def test_trial_crack_pool_load_and_failed_grid():
    m = Bishop(
        110,
        20,
        ground=[(0, 0), (222, 74), (312, 110), (400, 110)],
        gamma=135,
        phi=30,
        cohesion=0,
        num_slices=50,
        crack_depth=10,
    )
    r = rapid_drawdown(m, (169.5, 210, 210), 112, 24, r_envelope=(1200, 16))
    assert r["initial"]["crack_thrust"] == pytest.approx(62.4 * (10**2 / 2 + 2 * 10))
    assert r["second"].get("crack_thrust", 0) == 0
    failed = search_drawdown(
        m, 112, 24, circles=[(0, 1000, 1)], iterations=0, r_envelope=(1200, 16)
    )
    assert failed["FS"] is None and not failed["converged"]
