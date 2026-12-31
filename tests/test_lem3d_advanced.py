from dataclasses import replace

import numpy as np
import pytest

from examples.verify_lem3d import fixed, model
from lem3d import Grid, InvalidSurface, Soil, search, section
from lem3d_geometry import Horizon, corner, loft
from lem3d_materials import (
    Bedding,
    HoekBrown,
    Member,
    PowerLaw,
    Reinforcement,
    Tabulated,
)
from lem3d_reliability import Variable, reliability, summarize
from lem3d_stages import bbar_drawdown, pool, richards_stages, three_stage
from slope_seepage import Gardner


def plane(x, y):
    return 5 - 0.4 * x, -0.4, 0.0


def slab(law=None):
    return Grid.build(
        (0, 4, 0, 3), (12, 8), lambda x, y: 10 - 0.4 * x, [Soil(2, 24, 20, law=law)]
    )


def test_loft_alignment_and_horizon_gradients():
    f = loft([(0, [(0, 2), (4, 6)]), (4, [(1, 4), (9, 12)])])
    assert f(3.5, 2) == pytest.approx(6)
    np.testing.assert_allclose(
        corner(np.array([-4.0, -2.0, 0]), np.array([0.0, 0.0, 0.0]), 2),
        [0, 0, 2 * np.sqrt(2) - 2],
    )
    h = Horizon.layer(slab(), 0, 0.25)
    z, dx, dy = h(np.array([1, 3]), np.array([0.5, 1.5]))
    np.testing.assert_allclose(z, [7.2, 6.6])
    np.testing.assert_allclose(dx, -0.3)
    np.testing.assert_allclose(dy, 0, atol=1.0e-12)


def test_refinement_adds_candidates_and_preserves_unmodified_trials():
    g = section(
        [(0, 10), (10, 10), (30, 20), (40, 20)],
        [(4, 26, 20), (1, 8, 19), (5, 30, 20)],
        40,
        layers=[[(0, 8), (40, 13)], [(0, 7.5), (40, 12.5)]],
        shape=(48, 32),
    )
    kw = {"samples": 64, "keep": 3}
    original = search(g, "Janbu", **kw)["Janbu"]
    extra = search(g, "Janbu", freeform=2, seams=(1,), **kw)["Janbu"]
    assert extra.trials > original.trials
    assert extra.fs <= original.fs + 1e-8
    assert g.columns(extra.slip).solve("Janbu").fs == pytest.approx(extra.fs)


@pytest.mark.parametrize("method", ["Spencer", "GLE"])
def test_steep_end_and_tension_controls(method):
    mass = fixed("E26", model("E26", 120)[0])
    r = mass.solve(method)
    assert r.error < 1e-6 and r.contact_limited > 0 and r.tensile_fraction > 0
    with pytest.raises(InvalidSurface):
        replace(mass, tension="reject").solve(method)


def test_hoek_brown_mohr_tangency_and_weak_plane():
    rock = HoekBrown(1500, 2, 0.025, 0.5)
    confinement = np.array([0.0, 10.0, 100.0])
    v = rock.s + rock.mb * confinement / rock.ucs
    q = 1 + rock.a * rock.mb * v ** (rock.a - 1)
    r = rock.ucs * v**rock.a / (q + 1)
    sigma = confinement + r
    c, t = rock.tangent(sigma, 0, 0)
    np.testing.assert_allclose(c + sigma * t, r * np.sqrt(q), rtol=1e-8)
    joint = Bedding(8, 35, ((30, 0, 1, 12, 1, 20),))
    c, t = joint.tangent(10, np.array([-np.tan(np.radians(30)), 0]), 0)
    np.testing.assert_allclose(c, [1, 8])
    np.testing.assert_allclose(t, np.tan(np.radians([12, 35])))


@pytest.mark.parametrize(
    "law",
    [
        PowerLaw(1, 40, 100, 0.7),
        HoekBrown(500, 1, 0.005, 0.55),
        Tabulated(((0, 3), (40, 25), (180, 70))),
    ],
)
def test_parallel_slab_nonlinear_strength(law):
    r = slab(law).columns(plane).solve("Janbu")
    stress = 100 / 1.16
    c, t = law.tangent(stress, -0.4, 0.0)
    assert r.fs == pytest.approx((c + stress * t) / (0.4 * stress), rel=2e-6)
    assert r.strength_error < 1e-6


def test_displacement_bond_and_bending_limits():
    g = slab()
    pile = Member(
        (2, 1, 9),
        (2, 1, 0),
        0.05,
        shear=100,
        lateral_k=10000,
        bearing=100,
        moment=20,
        arm=2,
    )
    nail = Member((3, 1, 4.2), (1, 1, 4.2), 0.05, tensile=50, axial_k=1000, bond=7)
    clear = replace(pile, toe=(2, 1, 8))

    def solve(*items):
        return g.columns(plane, supports=Reinforcement(items)).solve("Janbu")

    r = solve(pile, nail, clear)
    ids, force, tension, lateral = r.support_forces
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_allclose(force[:, 0], [-10, -7])
    np.testing.assert_allclose(tension, [0, 7])
    np.testing.assert_allclose(lateral, [10, 0])
    bare = g.columns(plane).solve("Janbu").fs
    assert r.fs > bare
    assert solve(replace(pile, displacement=0)).fs == pytest.approx(bare)


def test_immediate_pressure_and_dww_stages():
    g = pool(slab(), 11, internal=11)
    lower = bbar_drawdown(g, 10, 0.6)
    np.testing.assert_allclose(
        (g.columns(plane).U - lower.columns(plane).U) / g.columns(plane).area,
        0.6 * g.gamma_w,
    )
    after = pool(g, 8, internal=8)
    stages = three_stage(g, after, plane, "Janbu", {0: (12.0, 0.0)})
    assert stages["initial"].fs == pytest.approx(g.columns(plane).solve("Janbu").fs)
    assert stages["final"].fs <= stages["undrained"].fs + 1e-6
    with pytest.raises(ValueError):
        three_stage(after, g, plane, "Janbu", {0: (12.0, 0.0)})


def test_richards_uniform_head_remains_hydrostatic():
    g = Grid.build((0, 4, 0, 3), (12, 8), 10, [(3, 25, 18)], head=11)
    stages = list(
        richards_stages(
            g,
            lambda t, x, y: 11.0,
            [0.5, 1.0],
            0.1,
            Gardner(0.12, 0.06, 0.36),
            shape=(3, 2, 3),
            storage=0.0001,
        )
    )
    assert len(stages) == 2
    for stage, state in stages:
        np.testing.assert_allclose(state["head"], 11, atol=1e-8)
        np.testing.assert_allclose(
            stage.columns(plane).U, g.columns(plane).U, rtol=1e-8
        )


def test_reliability_holdout_and_unsolved_bounds():
    var = Variable(0, "phi", "uniform", 24, 0, 10, 38)
    result = reliability(slab(), [var], "Janbu", 24, seed=99, bank=[plane], train=10)
    angles = result["values"][:, 0]
    assert len(set(np.floor((angles - 10) * 24 / 28))) == 24
    expected = (np.tan(np.radians(angles)) + 2 * 1.16 / 100) / 0.4
    np.testing.assert_allclose(result["fs"], expected, rtol=1.0e-6)
    assert result["direct"]["pf_lower"] == np.mean(expected < 1)
    assert result["validation_mae"] < 0.05
    s = summarize([0.8, 1.2, np.nan])
    assert (s["pf_lower"], s["pf_upper"]) == (1 / 3, 2 / 3)


def test_beam_reaction_on_moving_mass_and_depth():
    from fem3d_transfer import slip_force
    from lem3d_materials import BeamPile, BeamRow

    p = BeamPile(
        (2, 1, 9),
        (2, 1, 0),
        (1, 0, 0),
        (0.01, 0, 0),
        20000,
        (3000, 3500),
        (100, 150, 500),
        divisions=20,
    )
    g = slab()
    col = g.columns(plane, supports=BeamRow([p]))
    np.testing.assert_allclose(col.supports.depth, 4.8)
    force = slip_force(
        9,
        4.8,
        (0, 0, -1),
        p.transverse,
        p.movement,
        p.EA,
        p.EI,
        p.springs,
        divisions=20,
    )["force"]
    result = col.solve("Janbu")
    np.testing.assert_allclose(result.support_forces[1][0], -force, rtol=1.0e-7)
    assert result.fs > g.columns(plane).solve("Janbu").fs
