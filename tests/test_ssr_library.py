"""Fast invariants for the optional, multi-hour external FEM regression suite."""

from collections import Counter

import pytest

from examples.audit_ssr import checked, compare, read, register, regressions
from examples.verify_ssr_followup import tightened
from examples.verify_ssr_library import REFERENCE, SUITES, jobs


def test_complete_solver_inventory():
    counts = Counter(k for k, _ in jobs(SUITES))
    assert counts["matched"] == counts["xslope"] == counts["refined"] == 17
    assert (
        counts["native"] == 15 and counts["projects"] == 113 and counts["walls"] == 11
    )
    archive = list(register())
    assert Counter(row["source"] for group, row in archive if group == "primary") == {
        "RS2": 118,
        "XSLOPE": 149,
        "PLAXIS": 47,
    }
    reference = read(REFERENCE)
    assert len({r["case"] for r in reference}) == 17
    assert sum(bool(r["Geo"]) for r in reference) == 11
    for row in reference:
        assert float(row["X_lower"]) < float(row["XSLOPE"]) < float(row["X_upper"])


def trial(factor, status):
    return {
        "factor": factor,
        "status": status,
        "active_area": 0.1,
        "residual": 1e-8 if status == "equilibrium" else 0.02,
        "yield_error": 0.0,
    }


def test_evidence_required_for_a_point_and_rechecks():
    r = {
        "factor": None,
        "lower": 0.98,
        "upper": 1.02,
        "trials": [trial(0.98, "equilibrium"), trial(1.02, "flow")],
    }
    checked(r, 0.02)
    with pytest.raises(ValueError, match="Inconsistent"):
        checked(dict(r, factor=1), 0.02)
    out = tightened(r, lambda f: trial(f, "equilibrium" if f <= 1 else "flow"))
    assert out["lower"] == 1 and out["upper"] < 1.02
    assert out["factor"] == (out["lower"] + out["upper"]) / 2
    # An inconclusive long retest invalidates the corresponding short endpoint.
    out = tightened(r, lambda f: trial(f, "uncertain"))
    assert out["upper"] is None and out["factor"] is None


def test_regression_detects_crossings_even_inside_five_percent():
    source = {
        "case": "A",
        "source": "XSLOPE",
        "method": "archive",
        "unit": "FS",
        "geo": 0.99,
        "reference": 0.99,
    }
    r = compare(source, {"geo": 1.01}, 0.99, "x", "primary")
    assert r["within_5"] and r["review"] == "review crossing"
    assert list(regressions([r])) == ["A new crossing"]
    r = compare(
        source, {"factor": None, "lower": 0.98, "upper": 1.04}, 0.99, "x", "primary"
    )
    assert r["within_5"] is None and r["difference_pct"] is None
    assert list(regressions([r])) == ["A lost resolution"]


def test_ceiling_probe_requires_interior_trial_and_complete_budget(tmp_path):
    import json

    from examples.audit_ssr import ceiling

    result = {"lower": 0.9, "upper": 0.98, "factor": None}
    path = tmp_path / "check-test.json"
    extra = tmp_path / "ceiling-check-test.json"
    short = dict(trial(0.94, "flow"), iterations=6000)
    extra.write_text(json.dumps(short))
    with pytest.raises(ValueError, match="Incomplete"):
        ceiling(path, result)
    extra.write_text(json.dumps(dict(short, iterations=16000)))
    assert ceiling(path, result)[1]["factor"] == pytest.approx(0.92)
    extra.write_text(json.dumps(dict(short, iterations=16000, status="uncertain")))
    assert ceiling(path, result)[1]["factor"] is None
