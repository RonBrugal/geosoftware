"""Independent mechanics and screening checks for the contact-aware searches."""

import math

import pytest

from slope_analysis import noncircular_multimodal
from slope_mechanics import pullout_transfer
from slope_stability import BishopSimplifiedMethod as Bishop
from slope_stability import SpencerMethod as Spencer
from slope_water import rapid_drawdown, search_drawdown


def test_pullout_compatibility():
    # Half a tributary bar in series with a single elastic spring.
    assert pullout_transfer([20.0], 2, 100, 0.2, 0.1) == pytest.approx(5)
    assert pullout_transfer([20.0] * 4, 2, 100, 0.2, 20) == pytest.approx(80)
    assert pullout_transfer([20.0], 2, 100, 0.2, 0) == 0.0
    with pytest.raises(ValueError):
        pullout_transfer([1.0], 1, 0, 1, 1)


def test_distributed_resultant_and_moment():
    def run(distribute):
        d = {
            "x": 20,
            "y": 10,
            "length": 100,
            "capacity": 500,
            "spacing": 2,
            "adhesion": 20,
            "facing": 100,
            "facing_length": 1,
            "distribute_bond": distribute,
        }
        return Bishop(
            40, math.degrees(math.atan(0.5)), cohesion=600, supports=[d]
        ).analyze_circle(20, 70, 80)

    a, b = run(False), run(True)
    shares = b["support_results"][0]["load_shares"]
    assert len(shares) > 2 and sum(t[2] for t in shares) == pytest.approx(1.0)
    assert sum(t["horizontal"] for t in b["slices"]) == pytest.approx(-250)
    assert a["FS"] == pytest.approx(b["FS"])


def test_connection_skips_facing_bond_and_limits_transfer():
    d = {
        "x": 20,
        "y": 10,
        "length": 100,
        "capacity": 500,
        "facing_length": 60,
        "facing": 90,
        "adhesion": 3,
    }

    def run(**p):
        return Bishop(
            40, math.degrees(math.atan(0.5)), supports=[dict(d, **p)]
        ).analyze_circle(20, 70, 80)["support_results"][0]

    r = run()
    assert r["through_facing"] and r["anchored"] == 40
    assert r["force"] == 90 and r["limits"]["interface"] == pytest.approx(240)
    assert (
        run(pullout_law={"slip": 0, "slip_yield": 0.1, "axial_rigidity": 100})["force"]
        == 0
    )


def test_contact_slices_and_review():
    layers = [{"gamma": 135, "c": 0, "phi": 45, "bottom_elev": z} for z in [40, -10]]
    m = Bishop(
        78,
        20,
        ground=[(0, 0), (145, 58), (205, 78), (240, 78)],
        layers=layers,
        num_slices=32,
        resolve_contacts=True,
    )
    x, y, r = 86.199, 181.025, 148.565
    t = m.analyze_circle(x, y, r)
    edges = [s["right"] for s in t["slices"]]
    assert 145 in edges and any(
        abs(b - x - math.sqrt(r * r - (y - 40) ** 2)) < 1e-7 for b in edges
    )
    assert not t["contact_review"]["side_checked"]


def test_drawdown_replayed_after_opening():
    m = Bishop(
        78,
        20,
        ground=[(0, 0), (145, 58), (205, 78), (240, 78)],
        gamma=135,
        phi=45,
        cohesion=0,
        num_slices=40,
    )
    arc = (86.199, 181.025, 148.565)
    opt = {"initial": 72, "final": 37, "r_envelope": (60, 23), "iterate_strength": True}
    t = search_drawdown(m, circles=[arc], iterations=0, crack_limit=10, **opt)
    assert t["converged"] and m.crack_depth == 0
    r = rapid_drawdown(m, arc, **opt)
    assert t["FS"] == pytest.approx(r["FS"])
    assert r["third"]["strength_iterations"] >= 1
    for s in r["third"]["slices"]:
        if "su" in s:
            assert s["resisting"] / s["base_length"] == pytest.approx(
                min(s["su"], s["stress_path"]["drained_strength"])
            )
    with pytest.raises(ValueError):
        search_drawdown(m, crack_limit=4, crack_depths=[5], **opt)


def test_seam_search_fine_audit():
    m = Spencer(
        10,
        26.565,
        layers=[
            {"gamma": 19, "phi": p, "c": 2, "bottom_elev": z}
            for z, p in [(0, 30), (-0.01, 10), (-30, 30)]
        ],
        num_slices=20,
    )
    kw = {
        "entry_range": (-5, 0),
        "exit_range": (21, 30),
        "seam_samples": 16,
        "samples": 0,
        "limit": 1,
        "iterations": 2,
        "allow_tension": True,
        "confirm_slices": 50,
        "audit_slices": 100,
        "mesh_tolerance": 0.05,
    }
    t = noncircular_multimodal(m, **kw)
    r = t["critical"]
    assert r["num_slices"] > 90 and r["mesh_change"] <= 0.05
    assert r["confirmation_FS"] > 0 and r["contact_review"]["side_checked"]
    with pytest.raises(ValueError):
        noncircular_multimodal(m, **dict(kw, audit_slices=49))


def test_adaptive_opening_and_endpoint_sensitivity():
    ground = [(0, 0), (100, 40), (140, 60), (180, 60)]
    arc = (81.067, 104.449, 87.285)
    m = Bishop(60, 20, ground=ground, gamma=128, cohesion=350, phi=32.7, num_slices=50)
    kw = {"initial": 47, "final": 15, "r_envelope": (650, 13)}
    a = rapid_drawdown(m, arc, **kw)
    b = rapid_drawdown(m, arc, **kw, endpoint="upper")
    assert any("sensitivity" in w for w in b["warnings"])
    assert b["second"]["FS"] >= a["second"]["FS"]
    assert a["initial"]["contact_review"]["crest_only"]
    s = search_drawdown(
        m, circles=[arc], iterations=0, method="two_stage", crack_limit=12, **kw
    )
    assert s["n_trials"] > 1 and s["requires_review"]
    assert s["critical_by_stage"]["second"]["crack_depth"] > 0
    assert not s["critical"]["contact_review"]["base_indices"]
    assert not m.crack_depth


def test_drawdown_audit_withholds_mesh_sensitive_result():
    m = Bishop(
        78,
        20,
        ground=[(0, 0), (145, 58), (205, 78), (240, 78)],
        gamma=135,
        phi=45,
        cohesion=0,
        num_slices=30,
    )
    kw = {
        "initial": 72,
        "final": 37,
        "r_envelope": (60, 23),
        "circles": [(86.199, 181.025, 148.565)],
        "iterations": 0,
        "audit_slices": 120,
    }
    t = search_drawdown(m, **kw, mesh_tolerance=1e-10)
    assert t["FS"] is None and t["audit_failures"]["third"]["reason"] == "mesh change"
    assert "third" not in t["critical_by_stage"] and t["requires_review"]
    t = search_drawdown(m, **kw, mesh_tolerance=0.05)
    assert t["FS"] is None and t["audit_failures"]["third"]["reason"] == "stress"
    m.crack_depth = 1
    t = search_drawdown(m, **kw, mesh_tolerance=0.05)
    assert (
        t["critical"]["num_slices"] == 120
        and t["stages"]["initial"]["num_slices"] == 120
    )
