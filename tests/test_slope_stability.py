"""Independent slope checks. Reference locations in SLOPE.md."""

import math

import pytest

import slope_stability as sl

beta = math.degrees(math.atan(0.5))
circle = (20, 70, 80)


@pytest.mark.parametrize(
    "cls,ref",
    [
        (sl.BishopSimplifiedMethod, 1.763),
        (sl.SpencerMethod, 1.760),
        (sl.MorgensternPriceMethod, 1.760),
    ],
)
def test_slide21_ru(cls, ref):
    r = cls(40, beta, phi=20, cohesion=600, ru=0.25).analyze_circle(*circle)
    assert r["FS"] == pytest.approx(ref, abs=0.006)
    assert abs(r["moment_residual"]) < 1e-7


def test_ordinary_pressure_conventions():
    model = sl.OrdinaryMethodOfSlices

    def fs(which):
        return model(
            40,
            beta,
            phi=20,
            cohesion=600,
            ru=0.25,
            num_slices=200,
            ordinary_pressure=which,
        ).analyze_circle(*circle)["FS"]

    # Fredlund & Krahn and Slide report different results in Table 21.2.
    assert fs("base") == pytest.approx(1.607, abs=0.002)
    # Projecting the vertical pore resultant reduces the friction deduction.
    r = model(40, beta, phi=20, cohesion=600, ru=0.25, num_slices=200).analyze_circle(
        *circle
    )
    # Apply the no-friction-in-tension rule separately to each convention.
    delta = sum(
        max(0, (s["W"] - s["u"] * s["width"]) * s["cos"])
        - max(0, s["W"] * s["cos"] - s["u"] * s["base_length"])
        for s in r["slices"]
    )
    assert fs("vertical") - r["FS"] == pytest.approx(
        delta * math.tan(math.radians(20)) / r["sum_driving"]
    )
    assert fs("vertical") == pytest.approx(1.687, abs=0.003)


@pytest.mark.parametrize(
    "cls", [sl.SpencerMethod, sl.MorgensternPriceMethod, sl.ModifiedSwedishMethod]
)
def test_external_equilibrium(cls):
    r = cls(
        40,
        beta,
        phi=20,
        cohesion=600,
        kh=0.1,
        kv=0.05,
        ru=0.2,
        surcharges=[(66, 100, 100, 300)],
        reinforcement=[(75, 36, 500, 15)],
    ).analyze_circle(*circle)
    assert r["converged"]
    horizontal = vertical = moment = 0.0
    for s in r["slices"]:
        a = math.radians(s["alpha_deg"])
        N = s["N_eff"] + s["u"] * s["base_length"]
        T = (
            600 * s["base_length"] + max(s["N_eff"], 0) * math.tan(math.radians(20))
        ) / r["FS"]
        fx = T * math.cos(a) - N * math.sin(a) - s["horizontal"]
        fy = N * math.cos(a) + T * math.sin(a) - s["vertical"]
        horizontal += fx
        vertical += fy
        moment += s["x_mid"] * fy - s["base_y"] * fx + s["couple"]
    assert abs(horizontal) < 1e-4 and abs(vertical) < 1e-4
    if cls is not sl.ModifiedSwedishMethod:
        assert abs(moment) < 0.001


def test_slide1_and_shallow_limit():
    p = sl.BishopSimplifiedMethod(10, beta, gamma=20, phi=19.6, cohesion=3)
    assert p.analyze_circle(-0.896, 30.527, 30.527)["FS"] == pytest.approx(
        0.987, abs=0.002
    )
    r = sl.BishopSimplifiedMethod(20, 30, phi=29.5).search_critical_circle(
        n_centers=4, n_radii=3
    )
    assert r["critical"]["FS"] == pytest.approx(
        math.tan(math.radians(29.5)) / math.tan(math.radians(30)), abs=1e-4
    )
    assert any("shallow" in w for w in r["warnings"])


def test_slide44_multiple_contacts():
    p = sl.JanbuSimplifiedMethod(
        6,
        math.degrees(math.atan(6 / 6.43)),
        gamma=19.5,
        phi=38.6,
        cohesion=0.39,
        janbu_corrected=False,
    )
    r = p.analyze_circle(-6.39, 13.674, 15.057)
    assert r["contact_count"] == 4
    assert r["FS"] == pytest.approx(0.957, abs=0.008)
    assert r["FS_corrected"] > r["FS"]
    assert all(s["height"] > 0 for s in r["slices"])


def test_reject_failed_solutions():
    p = sl.SpencerMethod(
        50, math.degrees(math.atan(50 / 40)), gamma=100, phi=0, cohesion=1000
    )
    r = p.analyze_circle(21.232, 105.519, 107.634)
    assert r["FS"] is None and not r["converged"]
    for kwargs in (
        {"FS": math.nan},
        {"FS": 1, "force_residual": 0.001},
        {"FS": 1, "moment_residual": math.inf},
    ):
        assert not p._valid(dict(converged=True, **kwargs))


@pytest.mark.parametrize(
    "cls",
    [
        sl.SpencerMethod,
        sl.MorgensternPriceMethod,
        sl.BishopSimplifiedMethod,
        sl.JanbuSimplifiedMethod,
        sl.ModifiedSwedishMethod,
        sl.OrdinaryMethodOfSlices,
    ],
)
def test_zero_strength(cls):
    r = cls(20, 30, phi=0).search_critical_circle(n_centers=3, n_radii=2)
    assert r["critical"] is None and r["n_valid"] == 0 and r["rejected"]


def test_noncircular_plane_and_loads():
    path = [(0, 0), (25, 10)]
    p = sl.JanbuSimplifiedMethod(10, beta, janbu_corrected=False)
    r = p.search_surfaces([path])["critical"]
    assert r["FS"] == pytest.approx(math.tan(math.radians(30)) / 0.4)
    loaded = sl.JanbuSimplifiedMethod(
        10, beta, surcharges=[(17, 24, 10, 30)], kh=0.05, reinforcement=[(20, 9, 80, 0)]
    ).analyze_surface(path)
    assert sum(s["vertical"] - s["W"] for s in loaded["slices"]) == pytest.approx(140)
    assert sum(
        s["horizontal"] - 0.05 * s["W"] for s in loaded["slices"]
    ) == pytest.approx(-80)
    with pytest.raises(ValueError):
        p.analyze_surface([(0, 0), (20, 10), (25, 10)])
    with pytest.raises(ValueError):
        sl.BishopSimplifiedMethod(10, beta).analyze_surface(path)


def test_crack_and_groundwater():
    r = sl.SpencerMethod(
        10,
        beta,
        cohesion=10,
        gamma=20,
        gamma_w=9.81,
        crack_depth=2,
        crack_water=2,
        water_line=[(0, 0), (20, 6)],
    ).analyze_surface([(0, 0), (12, 2), (22, 8)])
    assert r["converged"]
    assert sum(s["horizontal"] for s in r["slices"]) == pytest.approx(19.62)
    assert max(s["u"] for s in r["slices"]) > 0
    assert sl.BishopSimplifiedMethod(10, beta, gwt_depth=0)._water_elev(
        10
    ) == pytest.approx(5)
    assert sl.BishopSimplifiedMethod(10, beta)._water_elev(10) == -math.inf


def test_material_and_search_limits():
    layers = [
        {"boundary": [(0, 0), (20, 2)], "gamma": 100, "gamma_sat": 110, "phi": 30},
        {"bottom_elev": -10, "gamma": 120, "phi": 20},
    ]
    p = sl.BishopSimplifiedMethod(10, beta, layers=layers, water_line=[(0, 0), (20, 4)])
    assert p._column_weight(10, -2, 5, 1) == pytest.approx(3 * 120 + 110 + 300)
    r = p.search_critical_circle(
        n_centers=4,
        n_radii=4,
        entry_range=(0, 0),
        exit_range=(20, 40),
        min_depth=1,
        max_depth_below_toe=4,
    )
    assert r["critical"]
    assert all(
        abs(t["x_entry"]) < 1.0e-6
        and 20 - 1.0e-6 <= t["x_exit"] <= 40 + 1.0e-6
        and p.analyze_circle(t["xc"], t["yc"], t["R"])["lowest"] >= -4.00001
        for t in r["trials"]
    )


def test_flow_and_force_profiles():
    p = sl.MorgensternPriceMethod(
        10,
        beta,
        water_line=[(0, 0), (10, 5)],
        inclined_water=True,
        force_function=[(0, 1), (0.3, 1), (0.6, 0), (1, 0)],
    )
    assert p._pressure(5, 0) == pytest.approx(2 * 62.4)
    assert p.interslice_factor(0.45) == pytest.approx(0.5)
    sp = sl.SpencerMethod(40, beta, phi=20, cohesion=600)
    mp = sl.MorgensternPriceMethod(
        40, beta, phi=20, cohesion=600, force_function="constant"
    )
    assert mp.analyze_circle(*circle)["FS"] == pytest.approx(
        sp.analyze_circle(*circle)["FS"]
    )


@pytest.mark.parametrize("kind", ["linear", "thin_plate"])
def test_pressure_grid(kind):
    points = [(0, 0, 5), (30, 0, 35), (0, 12, 29), (30, 12, 59)]
    p = sl.JanbuSimplifiedMethod(
        10, beta, pressure_points=points, pressure_interpolation=kind
    )
    r = p.analyze_surface([(0, 0), (25, 10)])
    for s in r["slices"]:
        assert s["u"] == pytest.approx(5 + s["x_mid"] + 2 * s["base_y"])
    if kind == "linear":
        assert p.analyze_surface([(-5, 0), (0, -1), (25, 10)])["FS"] is None


def test_depth_limit_applies_to_arc_only():
    p = sl.SpencerMethod(
        6, math.degrees(math.atan(6 / 6.43)), phi=32, gamma=18, cohesion=6
    )
    r = p.search_critical_circle(
        xc_range=(-2, -1),
        yc_range=(9, 11),
        n_centers=3,
        n_radii=2,
        entry_range=(0, 0),
        exit_range=(6.43, 10),
        max_depth_below_toe=0,
        refine=False,
    )
    assert r["critical"]["lowest"] == pytest.approx(0, abs=1e-7)
