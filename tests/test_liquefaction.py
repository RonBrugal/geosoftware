"""Independent arithmetic and regression checks for the SPT triggering workflow."""
import math
import pytest

from liquefaction import Liquefaction, StressProfile
from soil_properties import compute_n_values, store_n_values, effective_overburden
from soil_profile import SoilColumn


def analyze(depths=(10,), counts=(10,), soils=(2,), pga=.2, profile=None, **extra):
    entry = dict(depths=depths, n160_values=counts, soil_types=soils, **extra)
    profiles = {"A": profile} if profile else None
    return Liquefaction({"A": entry}, 7.5, pga, 2, stress_profiles=profiles).analyze_boring("A")


def test_exclusions_not_counted_or_printed_as_numerical_safety_factors(capsys):
    a = dict(depths=[1, 2, 4, 5, 6], n160_values=[15, 10, 30, 20, 9],
             soil_types=[1, 2, 2, 6, 8])
    result = Liquefaction({"A": a}, 7.5, .2, 2).print_report()["A"]
    report = capsys.readouterr().out
    assert result["minimum_fs"] is None
    assert result["computed_count"] == result["triggered_count"] == 0
    assert result["excluded_count"] == 5
    assert all(r["FS"] is None for r in result["rows"])
    assert "review saturation" in report and "No calculated safety factors" in report
    assert "99.00" not in report


def test_zero_demand_and_mixed_profile():
    assert analyze(pga=0)["minimum_fs"] is None
    result = analyze([1, 4, 12, 19], [4, 6, 31, 10], [1, 2, 2, 2])
    assert result["computed_count"] == 2
    assert result["minimum_fs"] == min(result["rows"][i]["FS"] for i in [1, 3])
    assert result["triggered_count"] == 2


def test_piecewise_weights_partial_layers_water_and_rod_fallback():
    layers = [(0, 100), (3, 125), (10, 135)]
    data = dict(depths=[3, 8, 14], n_values=[10, 10, 10], soil_types=[2]*3,
                fines_content=[1, None, 21], rod_corrections=[.75, None, 1],
                unit_weight_layers=layers)
    store_n_values(data, gwt_depth=4, hammer_efficiency=.6, rod_length_correction=.9,
                   atmospheric_pressure=2000)
    assert data["n60_values"] == [7.5, 9, 10]
    assert effective_overburden(8, 4, 120, layers) == pytest.approx(925 - 62.4*4)
    assert data["n160_values"][2] == pytest.approx(10*math.sqrt(2000/(1715 - 624)))
    result = Liquefaction({"A": data}, 7.5, .2).analyze_boring("A")
    rows = result["rows"]
    assert [r["sigma_v_psf"] for r in rows] == [300, 925, 1715]
    assert [r["N160"] for r in rows] == data["n160_values"]
    assert [r["FC_pct"] for r in rows] == [1, 5, 21]
    assert result["gwt_depth_ft"] == 4
    # Recalculate using a changed water level, without editing the stored boring.
    alt = Liquefaction({"A": data}, 7.5, .2, 9).analyze_boring("A")["rows"]
    assert alt[1]["FS"] is None
    assert alt[2]["N160"] == pytest.approx(10*math.sqrt(2000/(1715 - 312)))
    assert data["spt_settings"]["gwt_depth"] == 4


def test_topic_06_sample_at_11m():
    entry = dict(depths=[11/.3048], n_values=[8], soil_types=[2],
                 fines_content=[21], rod_corrections=[1],
                 unit_weight_layers=[(0, 19/.157087463846), (1.8/.3048, 20/.157087463846)])
    store_n_values(entry, hammer_efficiency=.75, gwt_depth=1.8/.3048)
    r = Liquefaction({"B": entry}, 6.9, .28).analyze_boring("B")["rows"][0]
    assert r["FS"] == pytest.approx(.6187, abs=.0001)
    assert r["N1_60cs"] == pytest.approx(13.4411, abs=.0001)


def test_measured_fines_override_and_blank_fallback():
    data = dict(depths=[5, 10], n160_values=[8, 8], soil_types=[2, 2], fines_content=[15, 22])
    rows = Liquefaction({"B": data}, 7.5, .2, 1, fines_content={"B": [0, None]}).analyze_boring("B")["rows"]
    assert [r["FC_pct"] for r in rows] == [0, 22]
    assert [r["FC_source"] for r in rows] == ["override", "sample"]


@pytest.mark.parametrize("layers", [[(1, 120)], [(0, 120), (0, 122)], [(0, -1)],
                                     [(0, 130), (6, 125), (4, 100)], [(0, math.nan)]])
def test_bad_layers_rejected(layers):
    with pytest.raises(ValueError):
        SoilColumn(2, layers=layers)


@pytest.mark.parametrize("kwargs", [dict(counts=[]), dict(counts=[5, 8]), dict(soils=[2, 2]),
                                    dict(fines_content=[-1]), dict(fines_content=[101]),
                                    dict(fines_content=[math.nan]), dict(pga=-.1),
                                    dict(depths=[math.inf]), dict(counts=[-1])])
def test_invalid_inputs_do_not_get_a_safe_classification(kwargs):
    with pytest.raises(ValueError):
        analyze(**kwargs)


def test_invalid_spt_corrections_and_effective_stress():
    with pytest.raises(ValueError):
        compute_n_values([10], [5], rod_corrections=[0])
    with pytest.raises(ValueError):
        compute_n_values([10, 20], [5, 6], rod_corrections=[.9])
    with pytest.raises(ValueError):
        compute_n_values([10], [5], unit_weight=55, gwt_depth=0)


def test_import_si_units_interpolate_stresses_before_division(tmp_path):
    path = tmp_path / "motion.csv"
    path.write_text("depth_m,tau_max_kPa,sigma_v_eff_kPa\n1.524,5,20\n4.572,25,60\n")
    profile = StressProfile.from_csv(path)
    result = analyze(profile=profile)
    r = result["rows"][0]
    assert result["stress_source"] == "motion.csv"
    assert r["tau_max_psf"] == pytest.approx(15/.047880259)
    assert r["CSR"] == pytest.approx(.65*15/40)
    assert r["CSR_empirical"] == pytest.approx(.65*.2*1200/(1200-62.4*8)*(1-.00765*3.048))
    assert r["FS"] == analyze(pga=0, profile=profile)["minimum_fs"]
    assert r["FS"] == pytest.approx(r["CRR_7_5"]*r["MSF"]*r["K_sigma"]/r["CSR"])
    assert "motion.csv" in "\n".join(Liquefaction.summary(result))


def test_no_extrapolation_or_silent_fallback():
    profile = StressProfile("analysis", [(10, 100, 500)])
    assert analyze(profile=profile)["rows"][0]["CSR"] == pytest.approx(.13)
    for depth in [9, 11]:
        with pytest.raises(ValueError, match="does not cover"):
            analyze(depths=[depth], profile=profile)
    assert analyze(profile=StressProfile("zero", [(10, 0, 600)]))["minimum_fs"] is None
    with pytest.raises(ValueError, match="unknown boring"):
        Liquefaction({}, 7.5, .2, 2, stress_profiles={"missing": profile})


@pytest.mark.parametrize("body", ["", "4,8,0", "10,-1,220", "10,nan,500", "10,1,inf",
                                  "1,2", "1,2,3,4", "5,1,5\n5,2,4", "7,1,4\n4,2,4"])
def test_invalid_csv_data(tmp_path, body):
    path = tmp_path / "profile.csv"
    path.write_text("depth_ft,tau_max_psf,sigma_v_eff_psf\n" + body)
    with pytest.raises(ValueError):
        StressProfile.from_csv(path)


def test_reject_ambiguous_units(tmp_path):
    path = tmp_path / "motion.csv"
    path.write_text("depth_ft,tau_max_kpa,sigma_v_eff_psf\n10,5,20\n")
    with pytest.raises(ValueError, match="header"):
        StressProfile.from_csv(path)


def test_cli_retains_boring_and_imports_stresses(monkeypatch, capsys, tmp_path):
    import main
    path = tmp_path / "test.csv"
    path.write_text("depth_ft,tau_max_psf,sigma_v_eff_psf\n10,80,500\n")
    answers = iter(["1", "1", "B", "9", "2", "10", "6",
                    "2", "1", ".75", "", "", "", "4", "", "",
                    "21", ".85", "0:115,4:125", "7",
                    "5", "", "", "", "", str(path), "16"])
    monkeypatch.setattr("builtins.input", lambda *args: next(answers))
    main.main_menu()
    output = capsys.readouterr().out
    assert "GWT 4 ft" in output and "2 layers" in output and "test.csv" in output
    assert "0.104" in output and "21.0" in output
