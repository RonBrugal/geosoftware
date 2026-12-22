"""Analytical checks and cases from the RSPile manuals cited in PILE_CAPACITY.md."""

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from pile_capacity import PileGeotechnicalCapacity as P
from pile_methods import KPA, aashto_shaft, aashto_toe, nordlund_shaft, tomlinson
from soil_properties import store_n_values

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "piles"
KN = 0.0044482216152605


def example(name):
    return json.loads((EXAMPLES / (name + ".json")).read_text())


def test_midlayer_water_exact_integral_and_weight():
    a = P(1, 40, phi=32, gwt_depth=20).calculate_capacity()
    b = P(1, 40, [dict(thickness=20, phi=32)] * 2, gwt_depth=20).calculate_capacity()
    assert a["Q_s"] == pytest.approx(math.pi * 40 * 2088 * math.tan(math.radians(25.6)))
    assert a["Q_s"] == pytest.approx(b["Q_s"])
    assert a["W"] == pytest.approx(math.pi / 4 * (150 * 40 - 62.4 * 20))
    assert a["Q_gross"] == pytest.approx(a["Q_ult_comp"] + a["W"])


def test_shared_weights_and_bounded_phi():
    b = store_n_values(
        {
            "depths": [1, 5],
            "n_values": [68, 69],
            "soil types": [1, 1],
            "unit_weight_layers": [(0, 105), (2, 135)],
        }
    )
    p = P.from_borings_data({"b": b}, "b", 1, 5)
    assert max(x["phi"] for x in p.layers) <= 45
    assert p.end_bearing_capacity()["sigma_v_tip"] == pytest.approx(615)
    assert p.warnings and p.calculate_capacity()["Q_p"] < 1e6
    b["n160_values"] = [500, 600]
    assert P.from_borings_data({"b": b}, "b", 1, 5).layers == p.layers


def test_no_silent_count_or_depth_fallback():
    for data in [
        dict(depths=[10], soil_types=[1], n160_values=[10]),
        dict(depths=[5, 4], soil_types=[1, 1], n_values=[10, 20]),
        dict(depths=[10], soil_types=[6], n_values=[12]),
    ]:
        with pytest.raises(ValueError):
            P.from_borings_data({"b": data}, "b", 1, 10)
    assert P(1, 20, [{"thickness": 10}]).warnings
    with pytest.raises(ValueError):
        P(1, 20, [{"thickness": 10}], extend=False)


@pytest.mark.parametrize(
    "kw",
    [
        dict(phi=90),
        dict(phi=math.nan),
        dict(fs=0),
        dict(fs=-1),
        dict(shape="open_pipe", wall_thickness=0.6),
        dict(soft_depth=3, local_scour=2),
        dict(gamma_sat=60, gwt_depth=0),
        dict(layers=[dict(thickness=10, phii=30)]),
    ],
)
def test_validation(kw):
    with pytest.raises(ValueError):
        P(1, 10, **kw)


def test_mixed_shaft_and_layer_boundary_choice():
    mixed = P(1, 10, phi=30, cohesion=500, alpha=0.5)
    assert mixed.skin_friction_capacity()["Q_s"] - P(1, 10).skin_friction_capacity()[
        "Q_s"
    ] == pytest.approx(250 * 10 * math.pi)
    layers = [dict(thickness=10, su=1000), dict(thickness=10, su=2000)]
    assert P(1, 10, layers).end_bearing_capacity()["q_p"] == 18000
    assert P(1, 10, layers, tip_side="above").end_bearing_capacity()["q_p"] == 9000


def test_independent_scour_and_drag_accounting():
    soil = [dict(thickness=20, su=1000, alpha=1, loss=0.25)]
    for kw, shaft, sv in [
        (dict(long_scour=4, local_scour=1), 15, 1920),
        (dict(local_scour=5), 15, 2400),
        (dict(soft_depth=4), 16, 2400),
        (dict(soft_depth=4, drag_depth=4), 12, 2400),
        (dict(stage="driving", drag_depth=4), 15, 2400),
        (dict(stage="restrike", local_scour=5), 20, 2400),
    ]:
        r = P(1, 20, soil, **kw).calculate_capacity()
        assert r["Q_s"] == pytest.approx(shaft * 1000 * math.pi)
        assert r["end_bearing"]["sigma_v_tip"] == pytest.approx(sv)
        assert r["Q_p"] == pytest.approx(9000 * math.pi / 4)


def test_chart_nodes():
    kd, cf, ratio = nordlund_shaft(35, 0.093 / 0.3048**2, "concrete", 1.0)
    assert (kd, cf, ratio) == pytest.approx((1.75, 1, 1))
    assert tomlinson(3000, 20, "sand_over_clay") == pytest.approx(2250)
    assert tomlinson(3000, 40, "sand_over_clay") == pytest.approx(1200)
    with pytest.raises(ValueError):
        nordlund_shaft(49, 1, "pipe")


def test_steel_area_and_open_pipe_stage():
    p = P(1, 20, shape="h", steel_area=0.12, flange_width=1.2)
    assert p.pile_weight() == pytest.approx(0.12 * 20 * 490)
    assert p.perimeter == 4.4
    args = dict(shape="open_pipe", wall_thickness=0.05, phi=0, cohesion=1000, gwt_depth=0)
    p = P(1, 20, **args)
    s = P(1, 20, stage="driving", **args)
    assert p.end_bearing_capacity()["tip_area"] == pytest.approx(math.pi / 4)
    assert s.end_bearing_capacity()["tip_area"] == pytest.approx(math.pi / 4 * (1 - 0.9**2))
    assert s.skin_friction_capacity()["Q_s"] == pytest.approx(
        1.9 * p.skin_friction_capacity()["Q_s"]
    )
    assert p.pile_weight() == pytest.approx((490 - 62.4) * 20 * p.material_area)
    args.update(shape="closed_pipe")
    assert P(1, 20, **args).pile_weight() == pytest.approx(
        20 * (490 * p.material_area - 62.4 * math.pi / 4)
    )


def test_rspl_driven_and_rock():
    r = P.analyze_model(example("D1-ultimate"))
    assert r["Q_gross"] / 1000 == pytest.approx(259.11, abs=1.2)
    b = example("B1-ultimate")
    r = P.analyze_model(b)
    assert r["Q_p"] * KN == pytest.approx(12046, abs=5)
    assert r["Q_gross"] * KN == pytest.approx(55366, rel=0.02)
    del b["layers"][0]["closed_joints"]
    with pytest.raises(ValueError):
        P.analyze_model(b)


def test_effective_cohesion_is_not_su():
    r = P(
        1, 10, [dict(thickness=10, kind="effective", c=20, Nc=7, Nq=60, beta=0.6)]
    ).calculate_capacity()
    assert r["Q_s"] == pytest.approx(0.6 * 600 * 10 * math.pi)
    assert r["end_bearing"]["q_p"] == 7 * 20 + 60 * 1200


def test_bored_ks_delta_and_optional_limit():
    b = example("B3a-ultimate")
    r = P.analyze_model(b)
    assert r["end_bearing"]["sigma_v_tip"] / KPA == pytest.approx(381.08)
    assert r["Q_p"] * KN == pytest.approx(381.08 * 75 * math.pi / 4)
    assert r["Q_s"] * KN == pytest.approx(2948, abs=10)
    assert P.analyze_model(dict(b, toe_limit=5000))["end_bearing"]["q_p"] == 5000


def test_bored_aashto_full_and_intermediate():
    b = example("B3b-ultimate")
    r = P.analyze_model(b)
    assert r["Q_gross"] / 1000 == pytest.approx(343, abs=1)
    assert "truncated" in " ".join(r["warnings"])
    b.update(embedded_length=19)
    assert P.analyze_model(b)["Q_gross"] / 1000 == pytest.approx(236.3, abs=2)
    assert aashto_shaft(60) == pytest.approx((148.7 + 7 * 2.11) * KPA)
    assert aashto_toe(85) == pytest.approx(75 * 57.54 * KPA)


def test_helical_governing_cylinder_and_shallow():
    h = example("H1c")
    r = P.analyze_model(h)
    assert r["Q_gross"] * KN == pytest.approx(184.176, abs=0.01)
    assert r["gross_uplift"] * KN == pytest.approx(278.188, abs=0.01)
    assert r["cylinders"][0] * KN == pytest.approx(0.55 * math.pi * 0.5 * 70)
    p = P(1, 10, helices=[(2, 2)], phi=0, cohesion=500)
    r = p.calculate_capacity()
    assert r["shallow"] and r["gross_uplift"] == pytest.approx(500 * math.pi * 2 * 2)


def test_downdrag_peak_and_equilibrium():
    a = example("Axial-0.0025")
    t = P.analyze_model(a)["transfer"]
    assert t["peak_force"] * KN == pytest.approx(2485, rel=0.01)
    assert abs(t["residual"] * KN) < 0.00001
    a["transfer"].update(settlement=[])
    assert max(map(abs, P.analyze_model(a)["transfer"]["force"])) == 0
    a["transfer"].update(head_load=1e10)
    with pytest.raises(ValueError):
        P.analyze_model(a)


def test_transfer_toe_only_and_tension():
    p = P(1, 10, shape="square", layers=[dict(thickness=10, unit_shaft=0, unit_toe=5000)])
    opts = dict(tz=[(0, 0), (0.01, 1)], qz=[(0, 0), (0.02, 1)], modulus=1e8, head_load=2500)
    t = p.load_transfer(**opts)
    assert t["toe_reaction"] == pytest.approx(2500)
    assert t["head_displacement"] == pytest.approx(0.01 + 10 * 2500 / 1e8)
    t = P(1, 10).load_transfer(**dict(opts, head_load=-500))
    assert t["toe_reaction"] == 0 and t["head_displacement"] < 0


def test_pile_panel_and_all_examples():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    pytest.importorskip("matplotlib")
    from gui.panels.pile_capacity_panel import PileCapacityPanel
    from gui.qt import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    data = {"B": dict(depths=[40], n60_values=[10], soil_types=[1])}
    panel = PileCapacityPanel(SimpleNamespace(borings_data=data))
    panel._refresh_borings()
    dry = panel.compute(panel.form.values())[0]
    panel.form._editors["water"][1].setCurrentIndex(1)
    wet = panel.compute(panel.form.values())[0]
    assert wet["gwt_depth"] == 0 and wet["Q_s"] < dry["Q_s"]
    panel.form._editors["source"][1].setCurrentIndex(1)
    panel.measured = [dict(thickness=40, kind="clay", c=1100, gamma=120)]
    assert panel.compute(panel.form.values())[0]["end_bearing"]["q_p"] == 9900
    panel.form._editors["source"][1].setCurrentIndex(2)
    for path in EXAMPLES.glob("*.json"):
        panel.model.setPlainText(path.read_text())
        panel.on_run()
        assert "Gross" in panel.results.toPlainText(), panel.results.toPlainText()
        panel.canvas.canvas.draw()
    panel.close()
    app.processEvents()


def test_boring_extension_follows_weight_boundaries():
    entry = dict(
        depths=[5], soil_types=[1], n60_values=[20], unit_weight_layers=[(0, 100), (8, 130)]
    )
    p = P.from_borings_data({"B": entry}, "B", 1, 12)
    assert p.end_bearing_capacity()["sigma_v_tip"] == 8 * 100 + 4 * 130
    assert "extrapolated" in " ".join(p.warnings)
