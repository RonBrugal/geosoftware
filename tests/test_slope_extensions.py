"""Independent mechanics checks for the extended limit equilibrium options."""

import math

import numpy as np
import pytest

from slope_analysis import (
    newmark,
    noncircular_multimodal,
    response_surface,
    seismic_envelope,
    sliding_history,
    spatial_field,
)
from slope_mechanics import hoek_brown, ito_matsui, pile_transfer
from slope_stability import (
    BishopSimplifiedMethod,
    CorpsOneMethod,
    CorpsTwoMethod,
    LoweKarafiathMethod,
    ModifiedSwedishMethod,
    OrdinaryMethodOfSlices,
    SarmaMethod,
    SpencerMethod,
)
from slope_water import search_drawdown
from slope_wedges import sarma


@pytest.mark.parametrize(
    "method", [CorpsOneMethod, CorpsTwoMethod, LoweKarafiathMethod, SarmaMethod]
)
def test_planar_solution(method):
    model = method(10, 45, ground=[(0, 0), (5, 9), (10, 10)], phi=30, cohesion=0)
    r = model.analyze_surface([(0, 0), (10, 10)])
    assert r["FS"] == pytest.approx(math.tan(math.radians(30)), rel=1e-6)
    assert abs(r["force_residual"]) < 1.0e-7


def test_chord_method():
    kw = {"gamma": 20, "cohesion": 3, "phi": 19.6}
    arc = (-0.896, 30.527, 30.527)
    m = CorpsOneMethod(10, math.degrees(math.atan(0.5)), **kw)
    r = m.analyze_circle(*arc)
    angle = math.degrees(
        math.atan2(
            m.surface_y(r["x_exit"]) - m.surface_y(r["x_entry"]),
            r["x_exit"] - r["x_entry"],
        )
    )
    ref = ModifiedSwedishMethod(10, m.beta_deg, interslice_angle_deg=angle, **kw)
    assert r["FS"] == pytest.approx(ref.analyze_circle(*arc)["FS"])


def test_sarma_inclined_faces():
    # Uniform planar slip with two wedges and arbitrary internal face.
    w = {"V": 50, "length": 5, "angle": 20, "phi": 15, "c": 1, "U": 5}
    expected = (
        5 + (50 * math.cos(math.radians(20)) - 5) * math.tan(math.radians(15))
    ) / (50 * math.sin(math.radians(20)))
    for angle in (-20, 0, 25):
        answer = sarma([w, w], [{"angle": angle, "length": 2, "phi": 10, "c": 1}])
        assert answer["FS"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        sarma([w, w], [])


def test_hoek_brown_tangency_and_bedding():
    # GSI 100 gives a=0.5, mb=mi and s=1. Compute tangent at sigma3=0.
    assert hoek_brown(100 / 7, 100, 100, 10) == pytest.approx(100 * math.sqrt(6) / 7)
    layer = {
        "bottom_elev": -100,
        "gamma": 20,
        "phi": 0,
        "hoek_brown": {"sci": 100, "gsi": 100, "mi": 10},
    }
    model = BishopSimplifiedMethod(10, 26.565, layers=[layer])
    arc = (-0.896, 30.527, 30.527)
    intact = model.analyze_circle(*arc)
    jointed = BishopSimplifiedMethod(
        10, 26.565, layers=[dict(layer, joints=[[20, 90, 2, 18]])]
    ).analyze_circle(*arc)
    assert 0 < jointed["FS"] < intact["FS"]
    with pytest.raises(ValueError):
        hoek_brown(0, 100, 105, 10)


def test_ito_matsui_clay_limit_and_transfer():
    c = 10
    assert ito_matsui(3, 1, c, 0, 100) == pytest.approx(
        ito_matsui(3, 1, c, 0.00001, 100), rel=1e-5
    )
    with pytest.raises(ValueError):
        ito_matsui(1, 1, 10, 20, 50)
    pile = {
        "x": 7.5,
        "y": 5,
        "length": 15,
        "angle": 90,
        "spacing": 2.4,
        "ito_diameter": 0.8,
        "capacity": 1e7,
        "mode": "passive",
    }
    m = BishopSimplifiedMethod(
        10,
        math.degrees(math.atan2(10, 15)),
        gamma=20,
        cohesion=10,
        phi=20,
        supports=[pile],
    )
    r = m.analyze_circle(-3.5945319455, 28.80338192, 29.0268010789)
    assert r["FS"] == pytest.approx(1.43, rel=0.035)
    result = r["support_results"][0]
    assert result["force"] == pytest.approx(result["limits"]["arching"] / 2.4)
    assert result["V"] == 0
    assert result["H"] < 0


def test_pile_soil_movement_limit():
    response = pile_transfer(
        10,
        30,
        movement=0.01,
        moment_limit=1500,
        shear_limit=5000,
        pile={
            "pile_diameter": 1,
            "layers": [{"thickness": 30, "model": "elastic", "ks": 50000}],
        },
    )
    assert 0 < response["movement"] < 0.01
    assert abs(response["maximum_moment"]) == pytest.approx(1500)
    assert 0 < response["shear"] < 5000


def test_pressure_domain_and_resultant():
    kw = {
        "pressure_points": [(1, 0, 0), (2, 0, 0), (2, 5, 0)],
        "cohesion": 10,
        "phi": 25,
    }
    arc = (-0.896, 30.527, 30.527)
    assert (
        BishopSimplifiedMethod(10, 26.565, **kw).analyze_circle(*arc)[
            "extrapolated_slices"
        ]
        > 0
    )
    assert not BishopSimplifiedMethod(
        10, 26.565, pressure_extrapolation="reject", **kw
    ).analyze_circle(*arc)["converged"]
    a, b = [
        OrdinaryMethodOfSlices(
            40, 26.565, phi=20, cohesion=600, ru=0.25, ordinary_pressure=opt
        ).analyze_circle(20, 70, 80)
        for opt in ("base", "vertical")
    ]
    assert a["FS_other_pressure"] == pytest.approx(b["FS"])
    assert b["FS_other_pressure"] == pytest.approx(a["FS"])


def test_spatial_and_response():
    z = spatial_field(
        [[0, 0], [0.1, 0], [0, 10]], (2, 1), mean=1, sd=0.2, samples=5000, seed=21
    )
    assert np.corrcoef(z.T)[0, 1] > 0.9 and abs(np.corrcoef(z.T)[0, 2]) < 0.05
    spec = {"x": {"mean": 0, "sd": 1}, "y": {"mean": 0, "sd": 1}}
    r = response_surface(
        lambda x, y: [1 + x * 0.1, 1.2 + 0.1 * y * y],
        spec,
        training=20,
        samples=2000,
        validation=30,
    )
    assert r["validation_rmse"] < 1e-12
    assert r["pf"] == pytest.approx(0.5, abs=0.04)
    with pytest.raises(ValueError):
        response_surface(lambda **kw: 1, spec, training=5)


def test_sliding_stop_and_reverse():
    acc = [0.3, -0.5, 0.0, 0.0, 0.0]
    h = sliding_history(acc, 0.1, 0.1)
    assert h["displacement"] == pytest.approx(newmark(acc, 0.1, 0.1)["displacement"])
    reverse = sliding_history(acc, 0.1, 0.1, reverse=0.1)
    assert reverse["velocities"][2] < 0
    assert reverse["velocity"] == 0
    assert sliding_history(acc, 0.1, 0.1, period=1)["acceleration"] != acc
    p = BishopSimplifiedMethod(40, 26.565, phi=20, cohesion=600, ru=0.25)
    r = seismic_envelope(p, acc, 0.1, circles=[(20, 70, 80)])
    assert 0 < r["critical"]["ky"] < 1


def test_swarm_reproducible_and_layer_seeds():
    m = SpencerMethod(
        10,
        26.565,
        layers=[
            {"gamma": 19, "phi": 28, "c": 5, "bottom_elev": z} for z in [0, -1, -30]
        ],
    )

    def run():
        return noncircular_multimodal(
            m,
            entry_range=(-5, 0),
            exit_range=(21, 30),
            samples=0,
            limit=1,
            iterations=2,
            track_layers=True,
            swarm_steps=2,
            particles=4,
            seed=44,
            allow_tension=True,
        )

    a = run()
    assert a["n_trials"] > 80
    assert a["critical"]["FS"] == pytest.approx(run()["critical"]["FS"])


def test_drawdown_starts():
    m = BishopSimplifiedMethod(
        78, 20, ground=[(0, 0), (145, 58), (205, 78), (240, 78)], gamma=135, phi=45
    )
    kw = {
        "initial": 72,
        "final": 37,
        "circles": [(86.199, 181.025, 148.565), (90, 180, 150), (87, 184, 151)],
        "r_envelope": (60, 23),
        "iterations": 2,
        "allow_tension": True,
    }
    a = search_drawdown(m, **kw, starts=3)
    assert a["FS"] <= search_drawdown(m, **kw)["FS"] + 1e-10
    with pytest.raises(ValueError):
        search_drawdown(m, **kw, starts=0)


def test_crossing_rule_requires_review_and_strict_limit():
    from slope_analysis import comparison_status

    assert comparison_status(0.991, 1.001027) == "review"
    assert comparison_status(0.991, 1.001027, error_free=True) == "adequate"
    assert comparison_status(0.991, 1.001027, error_free=False) == "error"
    assert comparison_status(0.98, 1.029, error_free=True) == "discrepancy"
    assert comparison_status(1.01, 0.99, error_free=True) == "review"
    assert comparison_status(1.01, None) == "unsolved"
