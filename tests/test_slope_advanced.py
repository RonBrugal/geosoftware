"""Analytic checks and regression cases for extended slope analysis."""

import math

import numpy as np
import pytest

from slope_analysis import critical_acceleration, multimodal, newmark, reliability
from slope_stability import BishopSimplifiedMethod as Bishop
from slope_stability import SpencerMethod as Spencer
from slope_water import DarcyMesh, rapid_drawdown

circle = (20, 70, 80)
beta = math.degrees(math.atan(0.5))


@pytest.mark.parametrize("method", [Bishop, Spencer])
def test_power_and_directional_reduce_to_linear(method):
    soil = {"gamma": 120, "phi": 20, "c": 600, "bottom_elev": -50}

    def calc(**kw):
        return method(40, beta, layers=[dict(soil, **kw)]).analyze_circle(*circle)

    r = calc()
    for t in (
        calc(power=[math.tan(math.radians(20)), 1, 600, 0], phi=0, c=0),
        calc(directional=[(-90, 600, 20), (90, 600, 20)], phi=0, c=0),
    ):
        assert t["FS"] == pytest.approx(r["FS"], rel=1e-7)
    t = calc(directional=[(-90, 0, 0), (0, 100, 20), (90, 200, 40)])
    for s in t["slices"]:
        assert s["c_base"] == pytest.approx(100 + s["alpha_deg"] * 100 / 90)


def test_reservoir_thrust_and_buoyancy():
    model = Spencer(40, beta, gamma=120, phi=20, cohesion=600, ponds=[(0, 80, 20)])
    r = model.analyze_circle(*circle)
    assert -sum(s["horizontal"] for s in r["slices"]) == pytest.approx(
        0.5 * 62.4 * 20**2
    )
    assert sum(s.get("pond_vertical", 0) for s in r["slices"]) == pytest.approx(
        0.5 * 62.4 * 20 * 40
    )

    def fs(z):
        return Spencer(
            40,
            beta,
            cohesion=600,
            ponds=[(-200, 300, z)],
            water_line=[(-200, z), (300, z)],
            num_slices=200,
        ).analyze_circle(*circle)["FS"]

    assert fs(100) == pytest.approx(fs(50), rel=0.002)


def test_support_limits():
    def calc(**kw):
        props = {"x": 20, "y": 10, "length": 100, "capacity": 10000, "spacing": 2}
        return Bishop(
            40, beta, cohesion=600, supports=[dict(props, **kw)]
        ).analyze_circle(*circle)

    t = calc(bond=100)
    f = t["support_results"][0]
    assert f["governing"] == "pullout"
    assert f["anchored"] == pytest.approx(100 - math.sqrt(80**2 - 60**2))
    assert f["force"] == pytest.approx(50 * f["anchored"])
    assert calc(length=5)["support_results"] == []
    assert calc(moment=500, lever=2, shear=300)["support_results"][0]["force"] == 125
    assert calc(stiffness=100, displacement=0.5)["support_results"][0]["force"] == 25
    assert t["FS"] > calc(bond=100, mode="passive")["FS"] > calc(length=5)["FS"]
    with pytest.raises(ValueError):
        calc(moment=500)


def test_darcy():
    mesh = DarcyMesh(
        [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]],
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        2,
        ky=3,
        storage=1,
    )
    boundary = {0: 2, 1: 1, 2: 1, 3: 2}
    r = mesh.solve(boundary)
    assert r["head"][4] == pytest.approx(1.5)
    np.testing.assert_allclose(r["flux"], np.tile([2, 0], (4, 1)), atol=1e-12)
    assert sum(r["reactions"]) == pytest.approx(0)
    p = mesh.pressures(r["head"])
    assert p([(0.5, 0.5)])[0] == pytest.approx(9.81)
    assert math.isnan(p([(-1, 0.5)])[0])
    assert 0 < mesh.solve(boundary, previous=np.zeros(5), dt=0.01)["head"][4] < 1.5


def test_stages():
    model = Bishop(
        100,
        18.435,
        ground=[(0, 0), (300, 100), (373, 100)],
        gamma=124.8,
        cohesion=312,
        phi=30,
        num_slices=50,
    )
    args = model, (87.28, 319.953, 318.831), 100, 0
    r = rapid_drawdown(*args, method="b_bar")
    assert r["FS"] == pytest.approx(1.212, abs=0.003)
    t = rapid_drawdown(*args, r_envelope=(500, 10))
    assert t["third"]["FS"] <= t["second"]["FS"]
    assert model.water_line is None and not model.ponds
    with pytest.raises(ValueError):
        rapid_drawdown(*args)


def test_monte_carlo():
    variables = {"x": {"mean": 1.0, "sd": 0.1}}

    def sample():
        return reliability(lambda x: [x, 4], variables, seed=39, samples=5000)

    r = sample()
    assert sample() == r
    assert abs(r["pf"] - 0.5) < 0.025
    assert r["mean"] == pytest.approx(1.0, abs=0.005)
    assert r["interval"][0] < r["pf"] < r["interval"][1]
    assert (
        reliability(lambda x: None if x < 1 else x, variables, samples=200)["rejected"]
        > 0
    )


def test_dynamic():
    m = Bishop(40, beta, phi=20, cohesion=600)
    k = critical_acceleration(m, circle)
    assert k > 0 and m.kh == 0
    m.kh = k
    assert m.analyze_circle(*circle)["FS"] == pytest.approx(1)
    # One second accelerating at 1 followed by 0.5 s to stop at -2.
    r = newmark([2, -1, -1], 1, 1, g=1)
    assert r == {"displacement": 0.75, "velocity": 0.0}


def test_separated_candidates():
    m = Bishop(40, beta, cohesion=600)
    modes = multimodal(m, limit=2, separation=10, n_centers=4, n_radii=4, iterations=8)
    a, b = modes
    assert a["FS"] <= b["FS"]

    def loc(r):
        return r["x_entry"], r["x_exit"], r["yc"] - r["R"]

    assert math.dist(loc(a), loc(b)) >= 10


def test_helix_and_wall():
    from slope_mechanics import helical_limits, wall_thrust

    h = {
        "plates": [3, 4, 5],
        "diameter": 0.2,
        "shaft": 0.1,
        "c": 15,
        "phi": 35,
        "effective_stress": 90,
        "head": 80,
    }
    limits = helical_limits(3.5, **h)
    assert limits["pullout_shallow"] == pytest.approx(73.5309, abs=0.0001)
    assert limits["stripping_shallow"] == pytest.approx(104.5103, abs=0.0001)
    assert wall_thrust([[0, 0], [1, 125]], 5, 5) == pytest.approx((312.5, 10 / 3))
    p = {
        "x": 20,
        "y": 10,
        "length": 100,
        "angle": 90,
        "capacity": 5000,
        "wall_pressure": [[0, 0], [1, 100]],
    }
    r = Bishop(40, beta, cohesion=600, supports=[p]).analyze_circle(*circle)
    a = r["support_results"][0]
    assert a["force"] == pytest.approx(200)
    assert a["y"] == pytest.approx(10 - 40 / 3)
    assert a["H"] == -a["force"]


@pytest.mark.parametrize(
    "family,expected",
    [
        ("angle", 25.0),
        (
            "strength",
            math.degrees(
                math.atan((math.tan(math.radians(15)) + math.tan(math.radians(35))) / 2)
            ),
        ),
    ],
)
def test_angle_relative_to_bedding(family, expected):
    from slope_mechanics import strength_at

    s = {"x_mid": 4, "alpha_deg": 25}
    strength_at(
        {
            "directional": [[0, 10, 15], [20, 100, 35]],
            "dip_profile": [[0, 5], [4, 15]],
            "directional_interpolation": family,
        },
        s,
    )
    assert s["relative_angle"] == 10
    assert s["phi_base"] == pytest.approx(expected)
    assert s["c_base"] == 55


def test_matric_suction_and_crest_crack():
    m = Bishop(
        40,
        beta,
        pressure_points=[(-200, -200, -10), (-200, 200, -10), (300, 0, -10)],
        layers=[{"gamma": 120, "c": 10, "phi": 30, "phi_b": 15, "bottom_elev": -50}],
    )
    r = m.analyze_circle(*circle)
    assert r["slices"][0]["c_base"] == pytest.approx(
        10 + 10 * math.tan(math.radians(15))
    )
    m = Bishop(
        2,
        33.69,
        ground=[(0, 5), (10, 5), (13, 7), (21, 7), (24, 5)],
        gamma=20,
        phi=30,
        cohesion=5,
        crack_depth=1.001,
    )
    r = m.analyze_circle(11.15, 6, 5.34)
    assert r["converged"]
    assert r["end_heights"][1] == pytest.approx(7 - m.crack_depth)


def test_helical_capacity_at_actual_intersection():
    # The lower circular arc crosses a horizontal anchor 3.5 m from its head.
    info = {
        "plates": [3, 4, 5],
        "diameter": 0.2,
        "shaft": 0.1,
        "c": 15,
        "phi": 35,
        "effective_stress": 90,
        "head": 80,
    }
    x = 20 + math.sqrt(80**2 - 60**2) - 3.5
    support = {"x": x, "y": 10, "length": 5, "capacity": 85, "helix": info}
    r = Bishop(40, beta, cohesion=600, supports=[support]).analyze_circle(*circle)
    assert r["support_results"][0]["governing"] == "pullout_shallow"
    assert r["support_results"][0]["force"] == pytest.approx(73.5309, abs=0.0001)
