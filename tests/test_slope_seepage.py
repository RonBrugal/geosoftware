"""Variably saturated flow, drawdown paths and multistart mechanism searches."""

import math

import numpy as np
import pytest

from slope_analysis import noncircular_multimodal, polyline_seed
from slope_seepage import Gardner, RichardsMesh, Tabulated, VanGenuchten, solve_section
from slope_stability import BishopSimplifiedMethod as Bishop
from slope_stability import SpencerMethod as Spencer
from slope_water import dww_strength, rapid_drawdown


def grid(n, m, width=1.0, height=1.0):
    nodes = [
        (width * i / n, height * j / m) for j in range(m + 1) for i in range(n + 1)
    ]
    triangles = []
    for j in range(m):
        for i in range(n):
            a = j * (n + 1) + i
            b = a + n + 1
            triangles.extend([(a, a + 1, b + 1), (a, b + 1, b)])
    return np.array(nodes), triangles


@pytest.mark.parametrize(
    "law",
    [
        VanGenuchten(0.75, 2.1, 0.05, 0.43),
        Gardner(0.42, 0.1, 0.4),
        Tabulated([0, 1, 3], [1, 0.5, 0.01], [0.45, 0.3, 0.1]),
    ],
)
def test_retention_and_capacity(law):
    p = np.array([-2.0, -0.1, 0.2])
    k, t, c = law(p)
    assert k[-1] == pytest.approx(1.0)
    assert (np.diff(k) > 0).all() and (np.diff(t) > 0).all()
    assert c == pytest.approx((law(p + 1e-6)[1] - law(p - 1e-6)[1]) / 2.0e-6)


def test_saturated_limit_and_drainage_face():
    xy, t = grid(20, 20, 10, 10)
    mesh = RichardsMesh(xy, t, 1.1574e-5, VanGenuchten(0.64, 4.65, 0.02, 0.35))
    x, z = xy.T
    both = (x == 0) | (x == 10)
    result = mesh.solve({i: 12 - x[i] / 10 for i in np.flatnonzero(both)})
    assert result["head"] == pytest.approx(12 - x / 10)
    face = (x == 10) & (z > 2)
    wet = both & ~face
    fixed = {i: 10.0 if x[i] == 0 else 2.0 for i in np.flatnonzero(wet)}
    r = mesh.solve(fixed, seepage=np.flatnonzero(face))
    active = r["seepage_nodes"]
    assert len(active) > 0 and max(r["pressure_head"][face]) <= 1e-7
    assert abs(r["pressure_head"][active]).max() < 1e-8
    assert max(r["reactions"][active]) <= 1e-12
    # RS2 groundwater verification 10, Table 10.1
    assert sum(r["reactions"][x == 0]) == pytest.approx(6.0659e-5, rel=0.005)
    assert abs(r["balance"]) < 2e-11
    with pytest.raises(ArithmeticError):
        mesh.solve(fixed, max_iter=1)
    with pytest.raises(ValueError):
        mesh.solve(fixed, seepage=[0])


@pytest.mark.parametrize("sign", [-1, 1])
def test_gardner_column(sign):
    xy, t = grid(1, 50, 0.002)
    z = xy[:, 1]
    mesh = RichardsMesh(xy, t, 1e-7, Gardner(1, 0, 0.4))
    r = mesh.solve({0: 0, 1: 0}, source=np.where(z == 1, sign * 1.0e-11, 0.0))
    exact = np.log(sign * 0.1 + (1 - sign * 0.1) * np.exp(-z))
    assert abs(r["pressure_head"] - exact).max() < 2e-5


def test_mixed_transient_conserves_water():
    xy, t = grid(3, 3)
    laws = [Gardner(1, 0.05, 0.3), VanGenuchten(0.7, 2, 0.05, 0.35)]
    tags = np.arange(len(t)) % 2
    m = RichardsMesh(xy, t, 0.1, laws, material=tags, storage=0.002)
    prev = np.full(len(xy), -0.1)
    src = np.zeros(len(xy))
    src[-1] = 0.001
    r = m.solve({i: -0.1 for i in range(4)}, previous=prev, dt=0.5, source=src)
    change = 0.002 * np.mean((r["head"] - prev)[m.cells])
    for i, cell in enumerate(m.cells):
        law = laws[tags[i]]
        change += m.area[i] * np.mean(
            law(r["pressure_head"][cell])[1] - law(prev[cell] - xy[cell, 1])[1]
        )
    assert change > 0
    assert change == pytest.approx(0.5 * (src.sum() + r["reactions"].sum()), abs=2e-10)
    assert change == pytest.approx(0.5 * r["storage_rate"])
    assert np.all(prev == -0.1)


def test_section_steps_and_missing_retention():
    xy, t = grid(2, 2)
    mesh = {"nodes": xy, "triangles": t, "kx": 0.01}
    steps = [
        {"heads": [[0, 0], [1, 0], [2, 0]]},
        {"heads": [[0, 0.1], [1, 0.1], [2, 0.1]], "dt": 0.3},
    ]
    m, r = solve_section(
        mesh,
        [{"kind": "vg", "alpha": 1, "n": 2, "theta_r": 0.1, "theta_s": 0.4}],
        steps,
    )
    assert abs(r[0]["head"]).max() < 1e-8
    assert r[1]["storage_rate"] > 0
    assert m.pressures(r[0]["head"], signed=True)([(0.5, 1)])[0] == pytest.approx(-9.81)
    with pytest.raises(ValueError, match="retention"):
        solve_section(
            mesh, [{"kind": "table", "suction": [0, 1], "relative_k": [1, 0.2]}], steps
        )


def test_dww_stress_path():
    # EM 1110-2-1902, Figure G-10b row 7, stresses in ksf
    r = dww_strength(4.57, 1.2, 0, 30, 1.2, 16)
    assert r["Kc"] == pytest.approx(1.71, abs=0.01)
    assert r["Kf"] == pytest.approx(3)
    assert r["su_iso"] == pytest.approx(2.88, abs=0.01)
    assert r["su"] == pytest.approx(2.80, abs=0.01)
    assert dww_strength(4.57, 0, 0, 30, 1.2, 16)["su"] == pytest.approx(r["su_iso"])
    assert dww_strength(4.57, 4.57 / math.sqrt(3), 0, 30, 1.2, 16)[
        "su"
    ] == pytest.approx(r["su_failure"])
    assert dww_strength(0.4, 0.5, 1.0, 20, 1.0, 16)["warning"]


def test_appendix_g_and_pressure_fields():
    m = Bishop(
        110,
        20,
        ground=[(0, 0), (222, 74), (312, 110), (400, 110)],
        gamma=135,
        phi=30,
        cohesion=0,
        num_slices=100,
    )
    args = m, (169.5, 210, 210), 103, 24
    r = rapid_drawdown(*args, r_envelope=(1200, 16))
    for k, f in zip(("initial", "second", "third"), (2.2, 1.52, 1.44)):
        assert r[k]["FS"] == pytest.approx(f, abs=0.01)
    assert {s["stress_path"]["governing"] for s in r["third"]["slices"]} == {
        "drained",
        "undrained",
    }

    def hydro(z):
        return lambda p: 62.4 * np.maximum(0, z - np.array(p)[:, 1])

    alt = rapid_drawdown(
        *args,
        r_envelope=(1200, 16),
        initial_pressure=hydro(103),
        final_pressure=hydro(24),
    )
    assert r["FS"] == pytest.approx(alt["FS"])
    assert m.pressure_field is None and not m.ponds


def test_polyline_modes():
    m = Spencer(20, 30, cohesion=300, num_slices=25)
    arc = m.analyze_circle(15, 45, 50)
    p = polyline_seed(m, arc)
    assert m.analyze_surface(p)["converged"]

    def search():
        return noncircular_multimodal(
            m,
            entry_range=(-15, 2),
            exit_range=(35, 65),
            floor=-14,
            samples=40,
            paths=[p],
            vertices=4,
            iterations=6,
            seed=2,
            separation=6,
            limit=2,
        )

    result = search()
    assert result["critical"]["path"] == search()["critical"]["path"]
    a, b = result["modes"]
    assert np.linalg.norm(a["mode_location"] - b["mode_location"]) >= 6
    assert result["n_valid"] + sum(result["rejected"].values()) == result["n_trials"]
    for r in (a, b):
        assert r["FS"] <= r["seed_FS"] and not r["warnings"]
        assert -15 <= r["x_entry"] <= 2 and 35 <= r["x_exit"] <= 65
        assert min(y for _, y in r["path"]) >= -14


def test_transient_gardner_exact_decay():
    # With constant boundary H0 and no flux at top/bottom, exp(alpha*H)
    # satisfies horizontal diffusion for an everywhere-unsaturated Gardner soil.
    xy, t = grid(20, 2, height=0.05)
    x = xy[:, 0]
    m = RichardsMesh(xy, t, 0.03, Gardner(1.0, 0.1, 0.4))
    fixed = {i: -1.0 for i in np.flatnonzero((x == 0) | (x == 1))}

    def exact(time):
        return -1.0 + np.log1p(
            0.25 * np.sin(np.pi * x) * np.exp(-0.1 * np.pi**2 * time)
        )

    h = exact(0)
    for _ in range(20):
        h = m.solve(fixed, previous=h, dt=0.01)["head"]
    assert max(abs(h - exact(0.2))) < 0.001


def test_saturated_storage_crossing():
    xy, t = grid(1, 1)
    mesh = RichardsMesh(
        xy, t, 1.0, Gardner(1.0, 0.0, 0.3), storage=0.01, saturated_storage_only=True
    )
    z = xy[:, 1]
    r = mesh.solve(dict(enumerate(z + 0.1)), previous=z - 0.1, dt=0.5)
    assert r["storage_rate"] == pytest.approx(
        (0.3 * (1 - math.exp(-0.1)) + 0.001) / 0.5
    )


def test_path_shape_and_invalid_controls():
    model = Spencer(20, 30, cohesion=100, num_slices=20)
    options = {
        "paths": [[(0, 0), (10, -2), (18, 2), (25, 3), (40, 20)]],
        "entry_range": (0, 0),
        "exit_range": (40, 40),
        "samples": 0,
        "convex": True,
    }
    assert noncircular_multimodal(model, **options)["rejected"] == {"shape": 1}
    with pytest.raises(ValueError):
        noncircular_multimodal(model, **options, max_angle=95)
