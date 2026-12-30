"""Independent checks for traction, material and strength-reduction changes."""

import numpy as np
import pytest
from openpyxl import Workbook

import fem_hardening as hard
from examples.verify_fem3d_xslope import workbook_controls, workbook_loads, zone_masks
from fem3d_limit import section
from fem_reduction import triangular_search, unsaturated_strength
from fem_tractions import SectionBoundary, edge_weights
from gui.site_model import soil
from mohr_coulomb import HoekBrown, MohrCoulomb


def mesh(z=1.0):
    v = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, z], [0.0, 1.0]])
    t = np.array([[0, 1, 2], [0, 2, 3]])
    return v, t


def test_linear_edge_consistency():
    np.testing.assert_allclose(edge_weights(0.0, 1.0, 2.0, 8.0), [2 / 6, 8 / 6, 10 / 3])
    np.testing.assert_allclose(edge_weights(0.25, 0.75, 3, 3).sum(), 1.5)
    np.testing.assert_allclose(edge_weights(0, 1, 1, 1, [0, 2]).sum(), 2 * np.pi)


@pytest.mark.parametrize("reverse", [False, True])
def test_normal_and_vertical_partial_slope(reverse):
    v, t = mesh(2.0)
    if reverse:
        t = t[:, ::-1]
    b = SectionBoundary(v, t)
    a, z = (0.5, 1.25, 4.0), (1.5, 1.75, 8.0)
    if reverse:
        a, z = z, a
    normal = b.distributed([(a, z, "normal")])
    vertical = b.distributed([(a, z, "vertical")])
    np.testing.assert_allclose(normal.sum(0), [3, -6])
    np.testing.assert_allclose(vertical.sum(0), [0, -6 * np.hypot(1, 0.5)])
    nodes = section(v, t)[0]
    # Integral of x times the tapered vertical resultant, x = .5 to 1.5.
    assert -nodes[:, 0] @ normal[:, 1] == pytest.approx(6 + 1 / 3)
    with pytest.raises(ValueError, match="Unmatched"):
        b.distributed([((0, 1, 4), (2, 3, 8), "normal")])


def test_submerged_triangle_and_surcharge():
    v, t = mesh(2.0)
    b = SectionBoundary(v, t)
    nodes = section(v, t)[0]
    wet = b.hydrostatic([[0, 1.5], [2, 1.5]], 10)
    np.testing.assert_allclose(wet.sum(0), [1.25, -2.5])
    assert -nodes[:, 0] @ wet[:, 1] == pytest.approx(2.5 / 3)
    np.testing.assert_allclose(b.ponded(10 * (1.5 - nodes[:, 1])), wet, atol=1e-13)
    q = b.surcharge(0.7, 0.9, 10)
    np.testing.assert_allclose(q.sum(0), [0, -2])
    assert -nodes[:, 0] @ q[:, 1] == pytest.approx(1.6)


def test_mid_edge_water_kink_and_radial_area():
    v, t = mesh()
    b = SectionBoundary(v, t)
    # A short triangular pool whose three internal stations miss every node.
    line = [[0, 1], [0.1, 1], [0.2, 2], [0.4, 1], [2, 1]]
    np.testing.assert_allclose(b.hydrostatic(line, 10).sum(0), [0, -1.5])
    a = SectionBoundary(v, t, axis=True)
    np.testing.assert_allclose(a.surcharge(0.5, 1, 8).sum(0), [0, -6 * np.pi])
    with pytest.raises(ValueError):
        b.hydrostatic(line[::-1], 10)
    with pytest.raises(ValueError):
        b.ponded(np.full(b.size, np.nan))


def test_interior_vertical_step_pressure_points_inward():
    v = np.array([[0.0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])
    t = np.array([[0, 1, 4], [0, 4, 6], [4, 5, 6], [1, 2, 3], [1, 3, 4]])
    b = SectionBoundary(v, t)
    np.testing.assert_allclose(b.hydrostatic([[0, 2], [2, 2]], 10).sum(0), [-5, -10])


def test_zones_distinguish_held_and_unlimited_strength():
    def box(x, y):
        return [(x, -1), (y, -1), (y, 1), (x, 1)]

    pts = np.c_[np.arange(5), np.zeros(5)]
    zones = [
        ("ssr reduce", box(0.5, 4.5)),
        ("ssr hold", box(1.5, 2.5)),
        ("ssr elastic", box(2.5, 3.5)),
    ]
    excluded, elastic = zone_masks(zones, pts)
    assert excluded.tolist() == [True, False, True, True, False]
    assert elastic.tolist() == [False, False, False, True, False]
    with pytest.raises(ValueError):
        zone_masks([("ssr reduce", [(0, 0), (1, 0), (2, 0)])], pts)


def test_read_versioned_workbook_and_direction():
    w = Workbook()
    sheet = w.active
    sheet.title = "main"
    sheet["D5"] = 27
    sheet["D14"] = "Spencer"
    sheet["D24"] = "manual"
    assert workbook_controls(w) == (0, "roller", "manual")
    sheet["D5"] = 28
    sheet["D14"] = -0.2
    sheet["D24"] = "fixed"
    sheet["D25"] = "auto"
    assert workbook_controls(w) == (-0.2, "fixed", "auto")
    loads = w.create_sheet("dloads")
    for i in range(2):
        for j in range(3):
            loads.cell(7 + i, j + 2, i + j)
            loads.cell(7 + i, j + 6, i + j + 1)
    loads["H5"] = "vertical"
    from io import BytesIO

    from openpyxl import load_workbook

    file = BytesIO()
    w.save(file)
    assert workbook_loads(load_workbook(file, read_only=True)) == [
        ((0, 1, 2), (1, 2, 3), "normal"),
        ((1, 2, 3), (2, 3, 4), "vertical"),
    ]


def test_suction_only_increases_shear_intercept_once():
    c, p = unsaturated_strength(5, [-30, -5, 0, 30], 45, 10)
    np.testing.assert_allclose(c, [15, 10, 5, 5])
    np.testing.assert_allclose(p, [0, 0, 0, 30])
    with pytest.raises(ValueError):
        unsaturated_strength(1, -2, 90)


@pytest.mark.parametrize("rock", [False, True])
def test_spectral_shortcut_including_repeated_principal_stresses(rock):
    rng = np.random.default_rng(16)
    stress = rng.normal(0, 110, (250, 4))
    stress[:50, 3] = 0
    stress[:35, 0] = stress[:35, 1]
    stress[:15, 2] = stress[:15, 0]
    E = np.full(len(stress), 5000.0)
    law = (
        HoekBrown(E, 0.3, 900, 10, 40, 0, 5, 2)
        if rock
        else MohrCoulomb(E, 0.3, 30, 20, 5, 8)
    )
    a, _, c = law.update(stress, 0 * stress, True)
    b, _, d = law.update(stress, 0 * stress, False)
    np.testing.assert_allclose(a, b, atol=1e-10)
    np.testing.assert_allclose(c, d, atol=1e-12)


def test_triangular_section_seed_and_no_spurious_collapse():
    r = triangular_search(
        *mesh(),
        E=30000.0,
        nu=0.25,
        gamma=18,
        c=1000,
        phi=10,
        water=[[0, 1.1], [2, 1.1]],
        loads=[((0.2, 1, 3), (1.6, 1, 5), "vertical")],
        iterations=50,
    )
    assert r["elastic_residual"] < 1e-11
    assert r["lower"] == 8 and r["upper"] is None and r["factor"] is None
    assert r["shear"].shape == (2, 4)


def sand(**params):
    m = soil("Sand", "sand", [], 0)
    m.update(
        c=0,
        nu=0.2,
        E_50=20,
        E_ur=60,
        E_oed=20,
        phi=35,
        dilation=5,
        k_nc=0.43,
        p_ref=100.0,
        pc=100.0,
        e0=0.8,
    )
    m.update(params)
    return m


@pytest.mark.parametrize("width", [4, 6])
def test_shear_cap_consistency_and_transaction(width):
    sig = np.zeros((2, width))
    sig[:, :3] = -100
    de = np.zeros_like(sig)
    de[0, :3] = [0.0002, -0.001, 0.0002]
    de[1, :3] = -0.0003
    law = hard.HardeningSoil(sig, sand())
    old = law.history.copy()
    trial, h, _ = law.integrate(sig, de)
    p = hard.principal(trial)[0]
    assert h[0, hard.SHEAR] > 0 and h[0, hard.BULK] > 0
    np.testing.assert_allclose(law.equiv(p), h[:, hard.PC], atol=1e-6)
    np.testing.assert_allclose(law.demand(p), h[:, hard.SHEAR], atol=1e-9)
    np.testing.assert_array_equal(law.history, old)
    law.commit(sig, de)
    np.testing.assert_allclose(law.history, h)


def test_dilatancy_ceases_at_maximum_void_ratio():
    sig = np.array([[-100.0, -345.0, -100.0, 0.0]])
    de = np.array([[0.0005, -0.001, 0.0005, 0.0]])
    off = hard.HardeningSoil(sig, sand(pc=10000))
    on = hard.HardeningSoil(sig, sand(pc=10000, hs_emax=0.8))
    a = off.integrate(sig, de)[0]
    b = on.integrate(sig, de)[0]
    assert a[0, :3].sum() < b[0, :3].sum()
    assert b[0, :3].sum() == pytest.approx(sig[0, :3].sum())
    with pytest.raises(ValueError):
        hard.HardeningSoil(sig, sand(hs_emax=0.7))


def test_cutoff_does_not_mutate_failure_flow():
    sig = np.array([[-100.0, -345.0, -100.0, 0.0]])
    law = hard.HardeningSoil(sig, sand(pc=10000, hs_emax=0.8))
    trial = np.array([[-100.0, -500.0, -100.0, 0.0]])
    before = law.failure.flow.copy()
    after, _ = law.limit(trial.copy(), np.zeros(1))
    assert after[:, :3].sum() == pytest.approx(trial[:, :3].sum())
    np.testing.assert_array_equal(law.failure.flow, before)


def test_nodal_suction_in_section_integration():
    kw = {
        "E": 30000.0,
        "nu": 0.25,
        "gamma": 18,
        "c": 1000.0,
        "phi": 20,
        "phi_b": 15,
        "iterations": 32,
    }
    r = triangular_search(
        *mesh(), nodal_pressure=np.full(9, -12.0), suction_cap=10.0, **kw
    )
    np.testing.assert_allclose(
        r["effective_cohesion"], 1000 + 10 * np.tan(np.deg2rad(15))
    )
    with pytest.raises(ValueError):
        triangular_search(
            *mesh(), nodal_pressure=np.full(9, -12.0), water=[[0, 2], [2, 2]], **kw
        )


def test_development_length_and_end_anchorage():
    from fem3d_capacity import developed_cables

    pts = np.c_[np.arange(5), np.zeros(5)]
    spans = np.array([[0, 1], [2, 3], [1, 2], [3, 4]])
    result = developed_cables(
        pts,
        spans,
        pts[0],
        pts[-1],
        100.0,
        spacing=2.0,
        development=(2.0, 2.0),
        anchor=(10.0, 0.0),
    )
    np.testing.assert_allclose([v[2] for v in result], [17.5, 37.5, 42.5, 12.5])
    with pytest.raises(ValueError):
        developed_cables(pts, spans[:-1], pts[0], pts[-1], 100.0)


def test_local_window_preserves_interfaces_and_parent_materials():
    from fem_mesh import refine_window

    v = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [2.0, 1.0]]
    )
    t = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [3, 4, 5]])
    nodes, cells, parent = refine_window(v, t, (0.0, 0.0, 0.1, 0.1), 0.19)
    assert len(parent) == len(cells) > len(t)
    assert len(np.unique(cells)) == len(nodes)
    a, b, c = nodes[cells].transpose(1, 0, 2)
    area = np.linalg.det(np.stack((b - a, c - a), axis=-1)) / 2
    assert np.all(area > 0.0)
    assert np.allclose(np.bincount(parent, area), 0.5)
    edges, count = np.unique(
        np.sort(cells[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2)),
        axis=0,
        return_counts=True,
    )
    x, y = nodes[edges[count == 1]].mean(1).T
    assert ((x == 0) | (x == 2) | (y == 0) | (y == 1)).all()
    assert set(count) == {1, 2}
    with pytest.raises(ValueError):
        refine_window(v, t, (0.0, 0.0, 1.0, 1.0), 0)


def test_elastic_face_is_exact_and_must_be_present():
    from examples.verify_fem3d_xslope import elastic_partition

    rows = [
        [1, "Soil", 0.0, 0.0, "mc"],
        [2, "Soil (skin)", 0.0, 0.0, "mc"],
        [3, "Base", 0.0, 0.0, "elastic"],
    ]
    assert elastic_partition(rows, ["Soil (skin)"]).tolist() == [False] * 3 + [True] * 6
    with pytest.raises(ValueError, match="Unknown"):
        elastic_partition(rows, ["skin"])
    with pytest.raises(ValueError, match="No yielding"):
        elastic_partition(rows, ["Soil", "Soil (skin)"])


def test_original_mesh_audit_keeps_larger_error(monkeypatch):
    from examples import verify_section_topology
    from examples.audit_section_update import apply_topology

    monkeypatch.setattr(verify_section_topology, "ORIGINAL", ("a",))
    coarse = {
        "archive": "a.xslz",
        "case": "A",
        "density": "12",
        "geo": "1.05",
        "reference": "1.05",
    }
    rows = {"a.xslz": coarse}
    native = dict(coarse, density="original", geo="1.23", triangles="300")
    evidence = apply_topology(rows, {}, [native])
    assert rows["a.xslz"]["geo"] == "1.23"
    assert evidence[0]["remesh_geo"] == "1.05"
    with pytest.raises(ValueError, match="Mismatched"):
        apply_topology(rows, {}, [dict(native, reference="2.0")])


def test_reject_invalid_sheet_limit():
    from examples.verify_fem3d_split import solve

    with pytest.raises(ValueError, match="sheet strength"):
        solve(None, sheet_strength=0)
