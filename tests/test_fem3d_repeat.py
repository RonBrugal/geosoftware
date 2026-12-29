import numpy as np
import pytest

from examples.verify_fem3d_core import cube
from examples.verify_fem3d_cyclic_lab import simulate
from examples.verify_fem3d_postpeak import path
from examples.verify_fem3d_xslope import lower_edges, water_at
from fem3d import Mesh, Solid
from fem3d_capacity import cables_map, section_links
from fem3d_interaction import CyclicPressureCurve
from fem3d_limit import limit3d, reduction, section
from fem3d_slope import mesh_envelope, stratigraphy


def test_rock_power_cone_confined():
    m, (x, y, z) = cube()
    for p in (0, 5):
        r = limit3d(
            m, m.xyz == 0, 0, 0, p * (x + y + z), z, rock=(100.0, 2.0, 0.04, 0.5, 1.0)
        )
        assert r["multiplier"] == pytest.approx(
            100 * (0.04 + 0.02 * p) ** 0.5, rel=1.0e-5
        )


def test_reinforced_strength_and_work():
    m, _ = cube()
    locked = np.ones_like(m.xyz, bool)
    top = np.argmax(m.xyz.sum(1))
    bottom = np.argmin(np.linalg.norm(m.xyz - [1, 1, 0], axis=1))
    locked[top, 2] = False
    f = np.zeros_like(m.xyz)
    f[top, 2] = 1

    def capacity(cables):
        return limit3d(m, locked, 1, 0, f * 0, f, cables=cables, tension=1)

    plain = capacity(())
    reinforced = capacity([(bottom, top, 5)])
    assert reinforced["multiplier"] == pytest.approx(plain["multiplier"] + 5, abs=1e-6)
    assert reinforced["interaction"][0] == pytest.approx(5)
    with pytest.raises(ValueError):
        cables_map(m.xyz, [(0, 0, 2)])


def test_split_interface_strength():
    nodes = np.array([[0.0, 0.0], [0.0, 0.0]])
    G, C, b = section_links(nodes, [], [(0, 1, [1.0, 0.0], 2.0, 3.0, 0.5, True)], [], 2)
    # Compressive force 8, reduced shear limit (2*3+8*.5)/2.
    force = G @ np.array([8.0, 5.0])
    assert np.allclose(force, [-5, -8, 5, 8])
    assert np.max(C @ [8, 5] - b) == pytest.approx(0)
    assert np.max(C @ [8, 5.1] - b) > 0


def test_quadratic_connectivity_preserved():
    tri = np.array([[0, 1, 2]])
    nodes, _, B, H, _ = section([[0.0, 0.0], [1, 0], [0, 1]], tri)
    _, _, M, G, _ = section(nodes, tri, connectivity=np.array([[0, 1, 2, 3, 5, 4]]))
    assert np.allclose(M.toarray(), B.toarray())
    assert np.allclose(G.toarray(), H.toarray())


def test_pinchout_volumes_and_face_continuity():
    for reverse in (False, True):
        m, ids = stratigraphy(
            [[0, 0], [1, 0], [0, 1], [1, 1]],
            [[0, 1, 2], [2, 1, 3]],
            [[0] * 4, [0, 1, 0, 1], [2] * 4],
            [2, 1],
            reverse=reverse,
        )
        assert np.bincount(ids, weights=m.volume) == pytest.approx([0.5, 1.5])
        centre = m.vertices[m.faces].mean(1)
        assert np.all(
            np.any(np.isclose(centre, [1, 1, 2]) | np.isclose(centre, 0), axis=1)
        )


def test_mesh_envelope_rejects_reversal():
    check = mesh_envelope(
        [{"lower": 0.99, "upper": 0.997}, {"lower": 1.002, "upper": 1.01}]
    )
    assert check["straddles"] and not check["consistent"]


def test_bracket_above_five():
    r = reduction(lambda f: {"multiplier": 6.1 / f}, expand=True)
    assert r["lower"] <= 6.1 <= r["upper"]


def test_lower_boundary():
    v = np.array([[0.0, 0.0], [2.0, 1.0], [2.0, 2.0], [0.0, 2.0]])
    assert set(lower_edges(v, np.array([[0, 1, 2], [0, 2, 3]]))) == {0, 1, 4}
    assert water_at(
        np.array([[0, 1], [1, 1], [0.5, 2], [2, 2]]), np.array([0.25, 0.75])
    ) == pytest.approx([1, 2])


def test_joint_postpeak():
    u, q, exact, res = np.array(list(path())).T
    assert np.all(np.diff(u) > 0)
    assert np.max(q) > 2.8 and q[-1] == pytest.approx(1)
    assert np.allclose(q, exact) and np.max(res) < 1.0e-8


def test_cyclic_pressure_control():
    law = CyclicPressureCurve(0.2, 1.0, 0.5, 43.0, 1.0e-4)
    ratio, residual = simulate(law, 0.002, 4)
    assert ratio == pytest.approx(0.8 / 1.8)
    assert residual < 1.0e-12
    with pytest.raises(ValueError):
        CyclicPressureCurve.fit([1] * 3, [1] * 3, [0.2] * 3, sigma0=43.0, storage=0.001)


def test_elastic_inclusions():
    m, (x, y, z) = cube()
    s = Solid(
        m,
        1.0e3,
        0.3,
        strength={
            "model": "duncan",
            "K": 300,
            "n": 0.55,
            "rf": 0.83,
            "nu": 0.3,
            "c": 0,
            "phi": 35.0,
            "p_ref": 100.0,
            "plastic": False,
            "elastic_E": 2000.0,
        },
    )
    r = s.solve(x + y + z, m.xyz == 0)
    assert np.allclose(r.displacement, -0.4 * m.xyz / 2000)
    assert not np.any(r.plastic)


def test_preconditioned_equilibrium():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 2)
    s = Solid(m, 5000.0, 0.25, gamma=18.0)

    def solve(reuse):
        return list(
            s.consolidate(
                m.xyz == 0,
                m.vertices[:, 2] == 1,
                0.01,
                10.0,
                [0.1, 0.5],
                s.gravity(),
                storage=0.001,
                reuse_lu=reuse,
            )
        )[-1]

    a, b = solve(False), solve(True)
    for k in ["displacement", "pressure"]:
        assert np.allclose(a[k], b[k], rtol=1.0e-8, atol=1.0e-9)


def test_continuum_softening_slip_history_and_tangent():
    from fem3d_analysis import material

    for width in (0.5, 1.0):
        m = Mesh.box([0, 1], [0, 1], [0, width], 1)
        s = Solid(
            m,
            2500,
            0.25,
            strength={
                "model": "softening_mc",
                "c": 3,
                "phi": 0,
                "residual_c": 1,
                "residual_phi": 0,
                "critical_slip": 0.02,
                "band_width": width,
                "tension": 100,
            },
        )
        stress = np.zeros((len(m.B), 6))
        law = material(s.advanced, stress, None, 0)
        de = stress.copy()
        de[:, 5] = 0.01 / width + 0.002
        sigma, D, _ = law.update(stress, de)
        assert np.allclose(sigma[:, 5], 2)
        assert np.allclose(D[:, 5, 5], -100 * width / (1 - 0.1 * width))
        assert not law.history.any()
        law.commit(stress, de)
        assert np.allclose(law.history, 0.01)
        disp = np.zeros_like(m.xyz)
        disp[:, 0] = de[0, 5] * m.xyz[:, 2]
        r = s.solve(np.zeros_like(disp), np.ones_like(disp, bool), prescribed=disp)
        assert np.allclose(r.history, 0.01)
        disp *= 3
        end = s.solve(
            np.zeros_like(disp), np.ones_like(disp, bool), prescribed=disp, previous=r
        )
        assert np.allclose(end.effective[:, 5], 1)
        assert np.allclose(r.history, 0.01)


def test_spatial_fabric_and_margin_scaling():
    m, (x, _y, z) = cube()
    fixed = m.xyz == 0
    n = np.tile(np.array([1, 0, 1]) / np.sqrt(2), (len(m.cells), 1))
    # Uniaxial compression on a plane at 45 degrees has shear equal to half the load.
    for scale in (1.0, 100.0):

        def result(q, scale=scale):
            return limit3d(
                m,
                fixed,
                100 * scale,
                0,
                x * 0,
                z * q * scale,
                planes=[(n, np.full(len(n), 2 * scale), 0)],
                margin=True,
            )

        assert result(3.9)["reserve"] > 0
        assert result(4.1)["reserve"] < 0


def test_toe_grading_does_not_change_volume():
    from examples.verify_fem3d_meshpair import graded

    for i in (16, 17):
        a, b = [graded(i, reverse)[0] for reverse in (False, True)]
        assert a.volume.sum() == pytest.approx(b.volume.sum())


def test_confined_rock_margin_sign():
    m, (x, y, z) = cube()
    p = 5
    for factor in (0.99, 1.01):
        q = factor * 100 * (0.04 + 0.02 * p) ** 0.5
        r = limit3d(
            m,
            m.xyz == 0,
            0,
            0,
            p * (x + y + z),
            q * z,
            rock=(100.0, 2.0, 0.04, 0.5, 1.0),
            margin=True,
        )
        assert (1 - factor) * r["reserve"] > 0
