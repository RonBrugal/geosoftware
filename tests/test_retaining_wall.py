"""Static wall calculations, independent limits and published examples."""
from dataclasses import replace
import math
import os

import pytest

from lateral_earth_pressures import LateralEarthPressure, caquot_kerisel
from retaining_wall import (Action, Foundation, RetainingWall, Soil, WallSection, Water,
                            base_uplift, check_base, global_stability, run_wall)
from soil_properties import Stratums_and_SoilProps as Layer


def beal(width=1.5, q=0., wet=False):
    return RetainingWall(WallSection(4, width, 23), Soil(19, 35, 20, 20.81),
                         Foundation(35, 10.69 if wet else 18.5, 35), .6,
                         water=Water(.6, 3.5, method="average") if wet else None,
                         surcharge=q, passive_fraction=1 if wet else 0.)


@pytest.mark.parametrize("phi,delta,beta,ref,component", [
    (25, 7.5, -5, 2.58, "kp"),    # FHWA GEC 4 Fig. 17
    (32, 14, 27, 13, "kp"),       # Caltrans Ch. 4
    (36, 24, -32, 1.20, "kph"),   # Caltrans 7-3
    (30, 15, 0, 4.7, "kp"),       # Caltrans 8-1 uses inclined coefficient directly
])
def test_chart(phi, delta, beta, ref, component):
    a = caquot_kerisel(phi, delta, beta)
    assert getattr(a, component) == pytest.approx(ref, rel=.02)
    assert a.kph == pytest.approx(a.kp*math.cos(math.radians(delta)))
    assert math.hypot(a.kph, a.kpv) == pytest.approx(a.kp)


def test_grid_and_pressure_profile():
    for p in [10, 15, 20, 25, 30, 35, 40, 42.5, 45]:
        values = [caquot_kerisel(p, d*p) for d in (0, .1, .35, .5, .7, .9, 1)]
        assert all(a.kp < b.kp for a,b in zip(values, values[1:]))
        assert values[-1].reduction == 1.
        assert values[0].kpv == 0
    assert caquot_kerisel(30, 15).reduction == .746
    w = LateralEarthPressure([Layer(5, 18, 30, 0, 15)], 5, "caquot_kerisel")
    assert w.calculate_pressure_profile("passive")[1][-1] == pytest.approx(
        5*18*caquot_kerisel(30, 15).kph)
    with pytest.raises(ValueError):
        w.calculate_pressure_profile()
    w.uniform_surcharge = 2
    with pytest.raises(ValueError):
        w.calculate_pressure_profile("passive")


@pytest.mark.parametrize("args", [(30, -1, 0), (30, 31, 0), (45, 20, 35), (9, 2, 0),
                                  (30, 10, -28), (30, 10, 31), (math.nan, 0, 0)])
def test_no_chart_extrapolation(args):
    with pytest.raises(ValueError):
        caquot_kerisel(*args)


def test_uplift_arms():
    u = base_uplift(3, 0, 4, 10)
    assert (u.v, u.x, u.moment) == pytest.approx((-60, 2, -120))
    assert base_uplift(3, 4, 0, 10).x == pytest.approx(1)
    assert base_uplift(3, 0, 4, 10, "average").x == pytest.approx(1.5)
    assert base_uplift(3, 4, 4, 10).v == -120
    d = base_uplift(3, 2, 4, 10, profile=[(0, 2), (1, 0), (3, 4)])
    assert (d.v, d.x) == pytest.approx((-50, (10/3+40*7/3)/50))
    for profile in [[(0, 2), (2, 4)], [(0, 2), (1, -1), (3, 4)],
                    [(0, 2), (2, 1), (1, 2), (3, 4)]]:
        with pytest.raises(ValueError):
            base_uplift(3, 2, 4, 10, profile=profile)


def test_rswall18():
    dry = beal().analyze()
    assert dry["eccentricity"] == pytest.approx(.246, abs=.0005)
    assert dry["sliding_resistance"] == pytest.approx(105.5, abs=.05)
    assert dry["q_effective"] == pytest.approx(150, abs=.5)
    assert dry["q_max"] > dry["q_effective"]
    assert beal(1.75, 10).analyze()["eccentricity"] == pytest.approx(.288, abs=.0005)
    wet = beal(3, wet=True)
    r = wet.analyze()
    assert (r["uplift"], r["passive"]) == pytest.approx((60.3, 14.7), abs=.05)
    forces = {a.name: a for a in r["actions"]}
    assert r["fs_uplift"] == pytest.approx(1+r["normal"]/r["uplift"])
    assert forces["Active soil"].h == pytest.approx(23.7, abs=.05)
    assert forces["Passive soil"].h == pytest.approx(-r["passive"]*math.cos(math.radians(20)))
    assert forces["Passive soil"].v < 0
    assert r["normal"] == pytest.approx(276+8.63199-60.3315-5.01773, abs=.0001)
    assert r["net_moment"] == pytest.approx(sum(a.moment for a in r["actions"]))
    linear = replace(wet, water=Water(.6, 3.5)).analyze()
    assert linear["uplift"] == pytest.approx(r["uplift"])
    assert linear["uplift_x"] == pytest.approx(3*(.6+2*3.5)/(3*(.6+3.5)))
    assert linear["eccentricity"] > r["eccentricity"]
    assert linear["fs_overturning"] < r["fs_overturning"]
    assert linear["fs_sliding"] == pytest.approx(r["fs_sliding"])


@pytest.mark.parametrize("height,sliding,e,bearing,capacity", [
    (20.25, 2.14, 1.79, 4.37, 15983), (23.3, 1.90, 2.33, 3.16, 14480)])
def test_fhwa_tx_05_04485_1(height, sliding, e, bearing, capacity):
    w = RetainingWall(WallSection(height, 15, 125), Soil(125, 30),
                      Foundation(30, 125, 30, inclination=False), surcharge=250)
    assert w.analyze()["fs_sliding"] == pytest.approx(sliding, abs=.005)
    r = w.analyze([Action("Traffic", v=15*250, x=7.5)])
    assert r["eccentricity"] == pytest.approx(e, abs=.005)
    assert r["fs_bearing"] == pytest.approx(bearing, abs=.005)
    assert r["q_ultimate"] == pytest.approx(capacity, rel=.001)


@pytest.mark.parametrize("x,qt,qh,length", [(1.5, 40, 40, 3), (1, 80, 0, 3),
                                          (.5, 160, 0, 1.5), (2.5, 0, 160, 1.5)])
def test_contact(x, qt, qh, length):
    r = check_base(3, [Action("weight", v=120, x=x)], Foundation(30, 20, 25, ultimate=240))
    assert (r["q_toe"], r["q_heel"], r["contact_width"]) == pytest.approx((qt, qh, length))
    assert r["q_effective"]*r["effective_width"] == pytest.approx(120)
    assert r["fs_bearing"] == pytest.approx(240/r["q_effective"])


def test_loss_of_contact_and_reverse():
    base = Foundation(30, 20, 20)
    for a in [Action("uplift", v=-100, x=1), Action("toe", h=200, z=1),
              Action("heel", h=-200, z=1)]:
        r = check_base(2, [Action("mass", v=100, x=1), a], base)
        assert r["warnings"] and r["q_max"] is None and r["fs_bearing"] is None
    r = check_base(2, [Action("mass", v=100, x=1), Action("reverse", h=-50, z=1)], base)
    assert r["fs_reverse"] == pytest.approx(2*math.tan(math.radians(20)))
    assert r["fs_heel"] == 2.


def test_footing_and_overburden():
    w = RetainingWall(WallSection(4, 3, 24, .5, .5, 2), Soil(18, 30, 0, 20),
                      Foundation(30, 10, 25), 1, water=Water(.75, 2, 10),
                      surcharge=12, surcharge_on_heel=True)
    r = w.analyze()
    expected = .5*3*24 + 3.5*.5*24 + (.25*18+.25*20)*.5 + 2*(2*18+1.5*20) + 24
    assert r["normal"] == pytest.approx(expected - 3*10*(.75+2)/2)
    assert r["passive_used"] == 0
    assert r["shear"] == pytest.approx((.5*18*16-.5*8*4+4*12)/3+5*(4-.75**2))
    assert sum(a.v for a in WallSection(4, 2, 24, top=1).weights()) == 144
    assert sum(a.moment for a in WallSection(4, 2, 24, top=1).weights()) == pytest.approx(176)


def test_bearing_inclination_and_base_adhesion():
    f = Foundation(0, 15, 0, cohesion=40, adhesion=10, overburden=5)
    assert f.bearing(3, 90, 0) == pytest.approx((math.pi+2)*40+5)
    assert f.bearing(3, 90, 125) == 0
    assert check_base(3, [Action("W", v=30, x=1.5)], f)["sliding_resistance"] == 30
    f = Foundation(30, 18, 25)
    assert f.bearing(3, 90, 30) < f.bearing(3, 90, 0)


def test_global_homogeneous_limit():
    from slope_stability import BishopSimplifiedMethod
    wall = RetainingWall(WallSection(4, 2, 19), Soil(19, 30), Foundation(30, 19, 30))
    circle = (-1, 6, 7)
    ref = BishopSimplifiedMethod(4, 89.99999, gamma=19, phi=30, num_slices=8000)
    fs = ref.analyze_circle(*circle)["FS"]
    assert global_stability(wall, slices=900, circles=[circle])["fs"] == pytest.approx(fs, abs=.0005)
    with pytest.raises(ValueError):
        global_stability(wall, circles=[(0, 5, 5)])
    wet = beal(3, wet=True)
    r = global_stability(wet, grid=4)
    assert 0 < r["fs"] < global_stability(beal(3), grid=4)["fs"]
    assert r["fs"] == pytest.approx(global_stability(wet, circles=[r["circle"]])["fs"])


def test_invalid_wall():
    for fn in [lambda: WallSection(4, 3, 24, toe=1), lambda: WallSection(4, 3, 24, top=4),
               lambda: Foundation(30, 10, 31), lambda: replace(beal(), water=Water(.7, 1)),
               lambda: replace(beal(), passive_fraction=1.01),
               lambda: replace(beal(), water=Water(0, 2), back_slope=5),
               lambda: replace(beal(), retained=Soil(20, 30), water=Water(0, 2)).analyze()]:
        with pytest.raises(ValueError):
            fn()


def test_terminal(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "")
    run_wall()
    assert "fs_overturning" in capsys.readouterr().out


def test_desktop():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from gui.qt import QtWidgets
    from gui.panels.wall_panel import WallPanel
    from gui.panels.lateral_panel import LateralPanel
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = WallPanel()
    opts = panel.form._editors
    opts["water"][1].setCurrentIndex(2)
    opts["fraction"][1].setValue(1)
    opts["base_delta"][1].setValue(35)
    panel.on_run()
    assert "Uplift 60.33" in panel.results.toPlainText()
    opts["units"][1].setCurrentIndex(1)
    panel.on_run()
    assert "lb/ft" in panel.results.toPlainText()
    assert "Sliding FS 2.018" in panel.results.toPlainText()
    opts["units"][1].setCurrentIndex(0)
    assert panel.form.values()["height"] == pytest.approx(4.)
    p = LateralPanel()
    p.form._editors["mode"][1].setCurrentIndex(5)
    p.on_run()
    assert "Horizontal Kph 4.5764" in p.results.toPlainText()
    assert app is not None

def test_sloping_grade_requires_suitable_bearing_input():
    wall = replace(beal(3), front_slope=-12, passive_fraction=.5)
    assert wall.analyze()["fs_bearing"] is None
    rated = replace(wall, foundation=replace(wall.foundation, ultimate=350))
    assert rated.analyze()["q_ultimate"] == 350
    with pytest.raises(ValueError):
        global_stability(wall)
