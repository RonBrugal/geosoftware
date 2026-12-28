"""Independent balances, limiting cases and restarts for 3D extensions."""

import numpy as np
import pytest

from fem3d import Mesh, Solid
from fem3d_analysis import Contacts
from fem3d_project import example, prepare, run
from fem3d_structure import Structure, frame, shell
from slope_seepage import VanGenuchten


def box(order=1):
    return Mesh.box([0, 1], [0, 1], [0, 1], order)


@pytest.mark.parametrize("kind", ["hs", "hss", "ss", "ssc"])
def test_material_history(kind):
    m = box()
    props = {
        "model": kind,
        "phi": 35,
        "nu": 0.2,
        "c": 1,
        "pc": 100,
        "E_ur": 60000,
        "E_50": 20000,
        "E_oed": 20000,
        "p_ref": 100,
        "G_0": 100000,
        "kappa_star": 0.02,
        "lambda_star": 0.1,
        "mu_star": 0.005,
    }
    s = Solid(m, 60000, 0.2, strength=props)
    fix = np.ones_like(m.xyz, bool)
    f = np.zeros_like(m.xyz)
    u = f.copy()
    u[:, 2] = m.xyz[:, 1] * 1e-6
    first = s.solve(
        f,
        fix,
        initial=(
            [-100, -110, -90, 0, 0, 0] if kind == "hss" else [-100, -100, -100, 0, 0, 0]
        ),
        prescribed=u,
    )
    assert first.effective[0, 4] > 0
    if kind == "hss":
        assert first.effective[0, 4] > 0.09
    second = s.solve(f, fix, previous=first, prescribed=u, days=1)
    if kind == "ssc":
        assert second.history[0, 1] > first.history[0, 1]
        assert second.effective[0, 2] > first.effective[0, 2]
    else:
        assert np.allclose(second.effective, first.effective)


def test_slip_and_reopen():
    m = box()
    c = Contacts([[0, 1]], [0, 0, 1], 0.5, 1000, 500, 0.3)
    s = Solid(m, 100, 0.25, contacts=c)
    u = np.zeros_like(m.xyz)
    fixed = np.ones_like(u, bool)
    u[1] = [0.04, 0, -0.01]
    r = s.solve(0 * u, fixed, prescribed=u)
    assert r.contact["pressure"][0] == pytest.approx(10)
    assert np.allclose(r.contact["shear"], [3, 0, 0])
    u[1, 2] = 0.01
    r = s.solve(0 * u, fixed, previous=r, prescribed=u)
    assert not r.contact["pressure"].any() and not r.contact["shear"].any()


def test_beam_cantilever_shell_rotation_and_pile():
    k = frame(np.zeros(3), np.array([2, 0, 0]), 500, 30, 10)
    d = np.linalg.solve(k[6:, 6:], [0, 1, 0, 0, 0, 0])
    assert d[1] == pytest.approx(8 / 90)
    m = box()
    p = m.xyz[[0, 1, 2]]
    omega = np.array([0.2, 0.3, -0.1])
    u = np.column_stack([np.cross(omega, p), np.tile(omega, (3, 1))])
    for membrane in (True, False):
        for thin in (True, False):
            K = shell(p, 1000, 0.25, 0.1, membrane, thin)
            assert np.allclose(K @ u.ravel(), 0)
    st = (
        Structure()
        .beam(0, 1, 500, 30, 10)
        .shell([0, 1, 2], 1000, 0.25, 0.1)
        .pile([1, 0], 500, 30, 10, 50, 80, 100)
    )
    s = Solid(m, 100, 0.25, structure=st)
    assert np.allclose(s.barK @ np.ones(m.ndof), 0, atol=1e-9)
    u = np.zeros_like(m.xyz)
    u[1, 2] = 0.1
    r = s.solve(0 * u, np.ones_like(u, bool), prescribed=u)
    assert st.forces(r.displacement)[0][2] == pytest.approx(-50)
    assert np.linalg.norm(st.forces(r.displacement)[-1]) > 0


@pytest.mark.parametrize("order", [1, 2])
def test_finite(order):
    m = box(order)
    s = Solid(m, 1000, 0)
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 2] = m.xyz[:, 2] == 0
    load = m.traction(
        (m.vertices[m.faces, 2] == 1).all(1), [0, 0, 500 * (0.8 - 1 / 0.8)]
    )
    result = s.finite(load, fixed, steps=3)
    assert np.allclose(result["jacobian"], 0.8)
    assert np.allclose(result["cauchy"][:, 2, 2], -225)
    u = m.xyz[:, [1, 0, 2]].copy()
    u[:, 0] *= -1
    r = s.finite(load * 0, np.ones_like(fixed), prescribed=u - m.xyz, steps=1)
    assert np.allclose(r["cauchy"], 0)


def test_unsaturated_balance():
    m = box()
    s = Solid(m, 1e4, 0.25)
    law = VanGenuchten(1, 2, 0.05, 0.4)
    bc = {i: -1 for i in m.plane(2, 0)}
    source = np.zeros(len(m.vertices))
    source[m.plane(2, 1)] = 0.0001
    r = next(
        s.richards(
            0.1,
            law,
            -1,
            bc,
            [0.2],
            source=source,
            permeability_feedback=True,
            mechanics=(m.xyz == 0, np.zeros_like(m.xyz), None),
        )
    )
    assert r["content"].sum() == pytest.approx(
        0.2 * (source.sum() + r["reaction"].sum()), abs=1e-9
    )
    assert r["pressure"].max() < 0
    assert r["mechanics"].displacement.min() < 0
    assert np.max(abs(r["reaction"][m.plane(2, 1)])) < 1e-9


def test_seismic_consistency_and_dashpots():
    m = box()
    s = Solid(m, 1000, 0.25, gamma=10)
    fixed = np.zeros_like(m.xyz, bool)
    fixed[m.xyz[:, 2] == 0] = True
    ag = np.array([[0.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0], [0.0, 0, 0]])
    M = s.mass(10)
    f = [-(M @ np.tile(a, len(m.xyz))).reshape(-1, 3) for a in ag]
    dyn = list(s.earthquake(fixed, 10, 0.01, ag))
    linear = list(s.history(fixed, 10, 0.01, f))
    for (_, r, v, a), (_, sol) in zip(dyn, linear):
        assert np.allclose([r.displacement, v, a], sol, atol=1e-9)
    mask = (m.vertices[m.faces, 2] == 1).all(1)
    C = s.absorbing(mask, 10)
    u = np.tile([1.0, 0, 0], len(m.xyz))
    assert u @ C @ u == pytest.approx(20)
    plastic = Solid(
        m, 1000, 0.25, gamma=10, strength={"phi": 30, "c": 0.05, "tension": 0.05}
    )
    out = list(plastic.earthquake(fixed, 10, 0.01, ag * 20, absorbing=mask))
    assert out[-1][1].plastic.max() > 0


def test_independent_stages():
    data = example()
    args = prepare(data)
    a, b, c = run(args)
    assert a.active.sum() > b.active.sum()
    assert (c.reaction - b.reaction)[:, 2].sum() == pytest.approx(40000)
    data["refine"] = False
    assert len(prepare(data)[0].mesh.cells) < len(a.mesh.cells)
    data["blocks"][1][5] = -5
    with pytest.raises(ValueError, match="Overlapping"):
        prepare(data)


@pytest.mark.parametrize("order", [1, 2])
def test_split_plane_contact(order):
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2], order)
    m, c = m.split_plane(2, 1, kn=1e4, kt=500, mu=0.5)
    assert c.area.sum() == pytest.approx(1)
    assert np.allclose(m.xyz[c.pairs[:, 0]], m.xyz[c.pairs[:, 1]])
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 2] = m.xyz[:, 2] == 0
    f = m.traction((m.vertices[m.faces, 2] == 2).all(1), [0, 0, -5])
    r = Solid(m, 1000, 0, contacts=c).solve(f, fixed)
    assert c.area @ r.contact["pressure"] == pytest.approx(5)
    if order == 1:
        assert np.allclose(r.displacement[m.plane(2, 2), 2], -0.0105)
