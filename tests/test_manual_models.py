"""Stress-path, coupling and equilibrium checks for the manual comparison."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import fem_hardening as hard
from examples.compare_plaxis import comparison
from examples.verify_engine import column, dynamic_column, load
from examples.verify_hardening import isotropic
from fem_concrete import CRACK, Concrete
from fem_continuation import finite_path, trace
from fem_dynamics import G
from fem_finite import FiniteElastic, FiniteIncremental
from fem_members import PlasticBeam, member_mass
from fem_thermal import vapor_balance, vapor_density
from gui import cad, result_store, stages
from gui.site_results import section_mesh
from mohr_coulomb import HoekBrown
from section_fem import frame


def material(**params):
    m = column(1)["layers"][0]
    m.update(c=0.0, pc=1e6, p_ref=1000.0)
    m.update(params)
    return m


def isotropic_stress(p=1000.0):
    return -p * hard.I[None, :]


def test_benchmark_review_keeps_error_and_bracket():
    rows = list(comparison(lambda *args: (1.1, 1.0, 1.2), "56-4"))
    assert len(rows) == 3
    for row in rows:
        assert row[5:8] == [1.1, 1.0, 1.2]
        assert row[8] > 10
        assert row[9] == "Accepted by user"
    assert next(comparison(lambda *args: (1.0, 0.9, 1.1), "57-1"))[-1] == ""


@pytest.mark.parametrize(
    "law", ["hs", "hss", "soft", "ssc", "cyclic", "adp", "so", "sov", "concrete"]
)
def test_staged_history_and_saved_fields(law):
    s = column(1, plastic=law, weight=True, initial="k0", steps=2)
    if law == "concrete":
        s["layers"][0].update(E=500000.0)
    load(s, 100.0)
    r = stages.run(s)[0]
    result_store.validate_record(r)
    assert r["residual"] < 1e-8
    assert max(r["fields"]["settlement"]) > 0
    if law == "concrete":
        assert min(r["fields"]["concrete_age"]) == pytest.approx(29.0)
    else:
        assert np.isfinite(r["fields"]["hardening"]).all()


def test_hyperbolic_E50_and_unloading_Eur():
    stress = isotropic_stress()
    m = material()
    law = hard.HardeningSoil(stress, m)
    old = law.history.copy()
    q = 1000.0  # half the failure deviator for φ = 30° at σ3 = 1000
    axial = q / (m["E_50"] * 1000)
    elastic = q / (m["E_ur"] * 1000)
    r = m["nu"] * elastic + 0.5 * (axial - elastic)
    de = np.array([[r, -axial, r, 0.0]])
    sig, D, mult = law.update(stress, de)
    assert np.allclose(sig, [[-1000, -2000, -1000, 0]], atol=1e-6)
    assert mult[0] == pytest.approx(2 * (axial - elastic))
    assert np.array_equal(law.history, old)
    law.commit(stress, de)
    unload = np.array([[-m["nu"], 1.0, -m["nu"], 0.0]]) * elastic * 0.1
    result = law.integrate(sig, unload)
    assert np.allclose(result[0] - sig, [[0.0, 100.0, 0.0, 0.0]])
    assert result[1][0, hard.SHEAR] == pytest.approx(mult[0])


def test_cap_compaction_equation_6_27_and_history():
    stress = isotropic_stress()
    m = material(pc=1000.0, m_power=0.0)
    law = hard.HardeningSoil(stress, m)
    compression = 0.001
    sig, h, _ = law.integrate(stress, -hard.I[None, :] * compression / 3)
    expected = 1000 + law.Kref * compression / law.ratio
    assert -sig[0, 0] == pytest.approx(expected)
    assert h[0, hard.PC] == pytest.approx(expected)
    assert h[0, hard.BULK] > 0.0
    s = column(1, weight=True, initial="k0", plastic="hs", steps=3)
    s["layers"][0].update(pc=10.0)
    load(s, 100)
    cad.advance(s)
    first, second = stages.run(s)
    assert np.allclose(first["fields"]["pc"], second["fields"]["pc"])
    assert np.allclose(first["fields"]["compaction"], second["fields"]["compaction"])


def test_small_strain_branch_and_reversal():
    sig = isotropic_stress()
    law = hard.HardeningSoil(sig, material(), small=True)
    de = np.array([[0.0, 0.0, 0.0, 1e-4]])
    h = law.history.copy()
    ratio = law.overlay(de, h)
    assert ratio[0] == pytest.approx(law.g_ratio / (1 + 0.385 * np.sqrt(0.75)))
    unload = law.overlay(-de, h)
    assert unload > ratio
    assert h[0, hard.REVERSALS] == 1
    assert law.history[0, hard.REVERSALS] == 0


def test_isotropic_soft_soil_manual_table_17_12():
    trials = list(isotropic())
    for pressure, ref, value in trials:
        assert value == pytest.approx(ref, rel=0.025)
    assert trials[0][2] == pytest.approx(trials[2][2], abs=1e-9)


@pytest.mark.parametrize("model", ["ssc", "sov"])
def test_constant_pressure_log_creep_independent_of_steps(model):
    sig = isotropic_stress()
    m = material(pc=1000.0, mu_star=0.005, rate0=0.005)
    law = (
        hard.SoftSoil(sig, m, creep=True)
        if model == "ssc"
        else hard.SekiguchiOhta(sig, dict(m, phi=0.0), viscous=True)
    )
    time = 0.0
    for dt in (0.25, 0.75, 9.0, 90.0):
        law.dt = dt
        comp = m["mu_star"] * np.log((time + dt + 1) / (time + 1))
        de = -comp * hard.I[None, :] / 3
        result = law.integrate(sig, de)
        assert np.allclose(result[0], sig, atol=1e-6)
        law.commit(sig, de)
        time += dt
        assert law.history[0, hard.BULK] == pytest.approx(0.005 * np.log1p(time))


def test_anisotropic_clay_direction_and_lab_interpolation():
    m = hard.degraded_clay(
        material(),
        10,
        [
            [1, 2e5, 1000, 600, 800, 0.02, 0.04, 0.03],
            [100, 1e5, 600, 400, 500, 0.04, 0.06, 0.05],
        ],
    )
    stress = np.zeros((2, 4))
    law = hard.AnisotropicClay(stress, m)
    assert np.allclose(law.peak_strain(np.array([1.0, 0.0, -1.0])), [0.03, 0.04, 0.05])
    de = np.array([[0.1, -0.1, 0.0, 0.0], [-0.1, 0.1, 0.0, 0.0]])
    sig = law.integrate(stress, de)[0]
    assert np.allclose((sig[:, 0] - sig[:, 1]) / 2, [800.0, -500.0])
    assert np.allclose(sig[:, :3].sum(1), 0.0)


def test_cyclic_sand_undrained_contraction_and_reversal():
    sig = isotropic_stress()
    law = hard.CyclicSand(sig, material())
    pressure = []
    for j in range(4):
        for d in (1, -1, -1, 1):
            de = np.array([[0.0, 0.0, 0.0, 0.0002 * d]])
            new, h, mult = law.integrate(sig, de)
            assert np.allclose(
                (new - sig)[0, :3],
                law.K[0] * (h[0, hard.BULK] - law.history[0, hard.BULK]),
            )
            law.commit(sig, de)
            sig = new
        pressure.append(-sig[0, 0])
    assert np.all(np.diff(pressure) < 0)
    assert np.all(np.diff(pressure, 2) > 0)
    assert law.history[0, hard.REVERSALS] >= 6


def test_concrete_tension_energy_age_and_compressive_branches():
    m = material(E=500000.0, nu=0.0, age=0.0, creep=0.0)
    zero = np.zeros((1, 4))
    law = Concrete(zero, m, 1.0, dt=1.0)
    assert law.E[0] == pytest.approx(500000000 * m["day_E"])
    law = Concrete(zero, m, 1.0, dt=28.0)
    assert law.compression(0.0) == pytest.approx(m["fc_initial"] * m["fc28"])
    assert law.compression(m["fc_strain"]) == pytest.approx(m["fc28"])
    assert law.compression(1.0) == pytest.approx(m["fc_res"] * m["fc28"])
    assert law.ultimate[0] * law.ft[0] / 2 == pytest.approx(m["Gt"])
    de = zero.copy()
    de[0, 1] = 0.5 * (law.ultimate[0] + law.ft[0] / law.E[0])
    result, h, _ = law.integrate(zero, de)
    assert h[0, CRACK] == pytest.approx(0.5 * law.ultimate[0])
    assert result[0, 1] == pytest.approx(0.5 * law.ft[0])


def test_vapor_no_flux_and_saturation_limit():
    s = column(1)
    mesh, _, _ = section_mesh(s, 8, True)
    z = mesh.xy[:, 1]
    T = 10 + z
    por = np.full(len(mesh.cells), 0.42)
    assert vapor_density(20, 0) > vapor_density(20, -1000)
    assert np.allclose(vapor_balance(mesh, por, z, T, z, T - 10.0, 1), 0.0, atol=1e-15)
    exchange = vapor_balance(mesh, por, z - 5, T, z - 5, T, 1.0)
    assert abs(exchange).max() > 1e-10
    assert abs(exchange.sum()) < 1e-14


@pytest.mark.parametrize("mode", ["freezing", "advection"])
def test_iterated_heat_mass_equilibrium(mode):
    s = column(
        1,
        flow="richards_biot",
        coupled=True,
        thermal=mode,
        temp=1.0,
        temp_base=1.0,
        temp_top=-0.1 if mode == "freezing" else 20.0,
        days=0.5,
        steps=2,
    )
    s["water"] = [5.0, 5.0]
    r = stages.run(s)[0]
    result_store.validate_record(r)
    assert r["balance"] < 1e-7 and r["residual"] < 1e-8
    assert min(r["fields"]["vapor"]) > 0.0
    if mode == "freezing":
        assert max(r["fields"]["ice_fraction"]) == pytest.approx(0.1)


def test_rotated_darcy_tensor_and_internal_heads():
    s = column(1, flow="darcy", drains=[[5, 0, 10, 4], [15, 0, 10, 6]])
    r = stages.run(s, only_flow=True)[0]
    xy = np.array(r["nodes"])
    assert np.allclose(r["fields"]["head"], np.clip((xy[:, 0] - 5) / 5 + 4, 4, 6))
    s["layers"][0].update(k=4.0, ky_ratio=0.25, k_angle=45.0)
    m, _, _ = section_mesh(s, 8)
    assert np.allclose(m.darcy_flux(m.xy[:, 0]), [-2.5, -1.5])
    assert np.allclose(m.K.toarray(), m.K.toarray().T)


def test_biot_coefficient_pressure_response():
    s = column(1, coupled=True, drain="sealed", steps=1, weight=True, initial="gravity")
    s["water"] = [10.0, 10.0]
    s["layers"][0]["biot"] = 0.75
    load(s, 1000.0)
    fields = stages.run(s)[0]["fields"]
    p = 1000 * 0.75 / (0.75**2 + 240000 * 1e-5 / 62.4)
    assert np.allclose(fields["excess"], p, rtol=0.001)


def test_pile_vertical_equilibrium_tip_and_history():
    s = column(1, interaction="contact", steps=4)
    s["enabled"]["pile"] = True
    s["pile"].update(
        x=10,
        length=8,
        axial=20000,
        shear=0,
        skin_top=300,
        skin_base=800,
        toe_limit=25000,
    )
    cad.advance(s)
    first, second = stages.run(s)
    for r in (first, second):
        a = r["actions"]["pile"]
        shear = np.array(a["contact"]["tractions_psf"])[:, 0]
        skin = (
            (shear.sum() - 0.5 * (shear[0] + shear[-1]))
            * 8
            / (len(shear) - 1)
            * np.pi
            * 1.5
        )
        assert a["toe_lb"] + skin == pytest.approx(20000.0, rel=1e-6)
        assert 0 < a["toe_lb"] < 25000 * np.pi * 1.5**2 / 4
    assert second["actions"]["pile"]["toe_lb"] == pytest.approx(
        first["actions"]["pile"]["toe_lb"]
    )


def test_contact_moment_plateau_and_mass_conservation():
    pts = np.column_stack((np.arange(6), np.zeros(6)))
    M = member_mass(pts, 600.0)
    assert M[::2, ::2].sum() * G == pytest.approx(3000.0)
    beam = PlasticBeam(
        dict(
            local=np.zeros(12),
            ends=pts[[0, -1]],
            stiffness=(1e7, 1e6),
            object=dict(moment_limit=1000.0),
            rotation=np.zeros(4),
        )
    )
    assert np.allclose(beam.evaluate(np.zeros(12))[1].toarray(), frame(pts, 1e7, 1e6))
    s = column(1, interaction="contact", steps=8)
    s["enabled"]["footing"] = True
    s["footing"].update(
        x=10, depth=0, q=1000, width=8, friction=20, moment_limit=1000.0
    )
    r = stages.run(s)[0]
    result_store.validate_record(r)
    assert max(r["actions"]["footing"]["moments"]) == pytest.approx(1000.0)


@pytest.mark.parametrize("dynamic", [True, False])
def test_contact_coupled_modes(dynamic):
    s = column(1, interaction="contact", steps=4)
    s["enabled"]["footing"] = True
    s["footing"].update(x=10, depth=0, q=1000, width=8, friction=20, line_weight=200.0)
    if dynamic:
        s["analysis"].update(
            dynamic=True,
            seconds=0.04,
            base="xy",
            steps=20,
            accel=0.02,
            axis="y",
            motion_secondary=(0.01 * np.sin(np.arange(21))).tolist(),
        )
    else:
        s["analysis"].update(flow="richards_biot", coupled=True)
        s["water"] = [10.0, 10.0]
    r = stages.run(s)[0]
    result_store.validate_record(r)
    assert r["residual"] < 1e-8
    if dynamic:
        assert max(r["fields"]["pga_secondary"]) >= 0.0099
    else:
        assert max(r["fields"]["head"]) > 10.0


def test_finite_plasticity_log_strain_and_objectivity():
    s = column(1, finite=True, plastic="mc", steps=4, top_shift=5.0)
    f = stages.run(s)[0]["fields"]
    assert np.allclose(f["vertical"], -240000 * np.log(1 - 5 / 120))
    body, _ = dynamic_column(1)
    xy = body.mesh.xy
    old = np.tile([-1000.0, -500.0, -500.0, 0.0], (len(body.mesh.cells), 1))
    model = FiniteIncremental(body, old, np.zeros(xy.size))
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    sig = model.evaluate((xy @ rotation.T - xy).ravel())[1]
    assert np.allclose(sig, [-500.0, -1000.0, -500.0, 0.0])


def test_arc_length_turning_point_and_fem():
    def cubic(u):
        return u - u**3, csr_matrix([[1 - 3 * u[0] ** 2]])

    path = trace(cubic, [0.0], [1.0], 10, 0.1)
    assert max(p.load_factor for p in path) == pytest.approx(0.384)
    assert path[-1].u[0] == pytest.approx(1.0)
    assert abs(path[-1].load_factor) < 1e-7
    body, _ = dynamic_column(1)
    load = np.zeros(body.n * 2)
    load[2 * body.mesh.top] = 1.0
    path = finite_path(FiniteElastic(body), load, 3, 0.001)
    assert np.all(np.diff([p.load_factor for p in path]) > 0.0)


def test_rock_reduction_at_fixed_confinement():
    law = HoekBrown(200000.0, 0.25, 50000.0, 12.0, 60.0, 0.3)
    h = np.array([-250.0])
    a, b, c = law.envelope(h, slice(None))
    r, _, d = law.reduced(2.0).envelope(h, slice(None))
    assert np.allclose((r - 1) * h - d, 0.5 * ((a - 1) * h - c))


def test_free_field_column_nearly_uniform_surface():
    s = column(
        1,
        steps=40,
        base="xy",
        left="free",
        right="free",
        dynamic=True,
        viscous="free_field",
        axis="x",
        seconds=0.16,
        accel=0.05,
        frequency=4.0,
    )
    r = stages.run(s)[0]
    top = np.array(r["fields"]["lateral"])[np.array(r["nodes"])[:, 1] == 10.0]
    assert np.ptp(top) < 0.02 * abs(top.mean())


def test_table_17_1_undrained_pressure_trends():
    from examples.verify_hardening import triaxial

    points = list(triaxial(60, undrained=True))
    # Approximate plotted values from Fig. 17-4, 1% axial strain, kPa.
    for point, reference in zip(points[1::6], [88.0, 111.0, 153.0], strict=True):
        assert point[1] == pytest.approx(0.01)
        assert point[3] == pytest.approx(reference, abs=12.0)
    # Loose specimen remains contractive. Dilation changes the pressure
    # trend in the dense specimen.
    assert points[5][-1] > points[1][-1]
    assert points[16][-1] < points[13][-1]


def test_multiphysics_trial_does_not_advance_creep_twice():
    s = column(
        1,
        plastic="creep",
        days=30.0,
        ramp=0.0,
        weight=True,
        initial="gravity",
        flow="richards_biot",
        coupled=True,
        thermal="advection",
        temp=20.0,
        temp_base=20.0,
        temp_top=20.0,
    )
    s["water"] = [10.0, 10.0]
    load(s, 100.0)
    f = stages.run(s)[0]["fields"]
    s["analysis"]["thermal"] = "off"
    g = stages.run(s)[0]["fields"]
    assert np.allclose(g["creep_vertical"], f["creep_vertical"])
