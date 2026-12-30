"""Additional manual problems. Blank references signify response-only diagnostics."""

import csv
import itertools
import sys

import numpy as np

from fem3d import Mesh, Solid
from fem3d_extensions import AxialPile, annulus
from fem3d_limit import limit3d, section, solve_cones
from fem3d_paths import continue_path


def cube():
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    return m, [
        m.traction((m.vertices[m.faces, j] == 1).all(1), -np.eye(3)[j])
        for j in range(3)
    ]


def mcc(add):
    m, (a, b, d) = cube()
    for p, pc in [(200, 200), (100, 200), (100, 500)]:
        spec = {
            "model": "mcc",
            "nu": 0.3,
            "compression": 0.066,
            "swelling": 0.0077,
            "critical": 1.2,
            "pc": pc,
            "void": 0.788 - 0.066 * np.log(pc) + 0.0077 * np.log(pc / p),
        }
        s = Solid(m, 20000, 0.3, strength=spec)
        f = p * (a + b + d)
        fixed = m.xyz == 0
        r = s.solve(f, fixed, initial=[-p] * 3 + [0] * 3)
        targets = (
            [
                (129.03, 0.01510, 0.01628),
                (258.06, 0.05379, 0.03513),
                (387.10, 0.20007, 0.05139),
            ]
            if p == 200
            else [(50, None, None), (100, None, None)]
        )
        for q, axial, volume in targets:
            r = s.solve(f + q * d, fixed, previous=r, steps=160)
            strain = -s.strain(r.displacement).mean(0)
            for j, measure, ref in [
                (strain[2], "axial", axial),
                (strain[:3].sum(), "volume", volume),
            ]:
                add(f"OCR={pc / p} q={q} {measure}", "strain", j, ref)


def duncan(add):
    m, (a, b, d) = cube()
    for name, K, kur, n, rf, phi in [
        ("dense", 2000, 2120, 0.54, 0.91, 36.5),
        ("loose", 295, 1090, 0.65, 0.90, 30.4),
    ]:
        s = Solid(
            m,
            10000,
            0.32,
            strength={
                "model": "duncan",
                "nu": 0.32,
                "p_ref": 101.325,
                "K": K,
                "Kur": kur,
                "n": n,
                "rf": rf,
                "phi": phi,
                "c": 0,
            },
        )
        p = 294.3
        f = p * (a + b + d)
        fixed = m.xyz == 0
        r = s.solve(f, fixed, initial=[-p] * 3 + [0] * 3)
        strength = 2 * p * np.sin(np.radians(phi)) / (1 - np.sin(np.radians(phi)))
        for i, q in enumerate([300, 100, 300]):
            r = s.solve(f + d * q, fixed, previous=r, steps=100)
            eps = q / (101.325 * K * (p / 101.325) ** n * (1 - rf * q / strength))
            add(
                f"{name} q={q} stage {i + 1}",
                "strain",
                -s.strain(r.displacement)[:, 2].mean(),
                eps if not i else None,
            )


def sand(add, *, rigid=False, arc=False, elastic_steps=0):
    m = Mesh.box(
        [0, 0.0508333, 0.1016667, 0.16, 0.25, 0.45, 0.8, 1.2, 1.77],
        [0, 0.1],
        [0, 1, 2, 2.5, 2.9, 3.1, 3.2, 3.28, 3.33],
        1,
    )
    x, _, z = m.xyz.T
    fixed = np.c_[(x == 0) | (x == x.max()), np.ones(len(x), bool), z == 0]
    spec = {
        "model": "duncan",
        "K": 300,
        "tension": 1e6,
        "nu": 0.35,
        "c": 0,
        "n": 0.55,
        "rf": 0.83,
        "p_ref": 2116.22,
        "phi": 35.5,
    }
    if elastic_steps:
        if arc or elastic_steps < 1 or not isinstance(elastic_steps, int):
            raise ValueError("Use positive integer elastic steps under load control")
        spec.update(plastic=False, Kur=3000)
    s = Solid(m, 20000, 0.35, gamma=91, strength=spec)
    f = s.gravity()
    mask = ((z[m.faces] == 3.33) & (x[m.faces] < 0.102)).all(1)
    unit = m.traction(mask, [0, 0, -144])
    initial = 91 * (m.points[:, 2, None] - 3.33) * np.array([0.54, 0.54, 1, 0, 0, 0])
    ties = []
    if rigid:
        footprint = (z == 3.33) & (x < 0.102)
        fixed[footprint, 0] = True
        ties.append(3 * np.flatnonzero(footprint) + 2)
    initial_state = s.solve(f, fixed, initial=initial, steps=12, ties=ties)
    if elastic_steps:
        from fem3d_paths import duncan_step

        state = initial_state
        for j in range(1, 12 * elastic_steps + 1):
            q = 2.5 * j / elastic_steps
            state = duncan_step(s, state, fixed, f + q * unit, ties=ties)
            if j % elastic_steps == 0:
                # Work-conjugate displacement relative to the gravity state.
                settlement = np.sum(
                    unit * (state.displacement - initial_state.displacement)
                ) / (-unit[:, 2].sum())
                add(q, "in", 12 * settlement, state.residual)
        return
    if arc:
        from fem3d_paths import arc_path

        for q, r in arc_path(
            s,
            fixed,
            unit,
            0.006,
            160,
            scale=0.02,
            previous=initial_state,
            dead=f,
            ties=ties,
            max_cuts=8,
        ):
            add(
                q,
                "in",
                -12 * r.displacement[(z == 3.33) & (x < 0.102), 2].mean(),
                r.residual,
            )
        return
    for q, r in continue_path(
        s,
        fixed,
        [0.1, 0.5, 1, 2.5, 5, 10, 15, 20, 25] + ([30] if rigid else []),
        lambda t: {"load": f + t * unit},
        initial=initial_state,
        ties=ties,
        steps=10,
        max_cuts=5,
        backtrack=True,
    ):
        add(
            f"average movement at {q} psi",
            "in",
            -12 * r.displacement[(z == 3.33) & (x < 0.102), 2].mean(),
            None,
        )


def opening(add):
    # Elastic intersection with peak HB envelope. Plastic residual annulus is not included.
    m = annulus(
        np.r_[np.linspace(1, 2, 81), np.geomspace(2, 40, 20)[1:]], [0, 1], 6, order=1
    )
    s = Solid(m, 10000, 0.25)
    fixed = np.isclose(m.xyz, 0)
    fixed[:, 2] = True
    fixed[np.isclose(np.linalg.norm(m.xyz[:, :2], axis=1), 40)] = True
    r = s.solve(np.zeros_like(m.xyz), fixed, initial=[-30] * 3 + [0] * 3)
    lo, _, hi = r.principal.T
    failed = hi - lo > np.sqrt(np.maximum(0, -251.5 * hi + 0.003865 * 10000))
    M = np.sqrt((2.515 / 8) ** 2 + (2.515 * 0.3 + 0.003865) / 4) - 2.515 / 8
    add(
        "first peak envelope crossing, elastic field",
        "m",
        np.linalg.norm(m.points[failed, :2], axis=1).max(),
        np.sqrt(0.3 / M),
    )


def planes(add, triaxial):
    m, (a, b, d) = cube()
    for j, v in enumerate((a, b, d)):
        v += m.traction((m.vertices[m.faces, j] == 0).all(1), np.eye(3)[j])
    # Remove only rigid body modes. Allow joint-induced lateral shear.
    fixed = np.zeros_like(m.xyz, bool)
    fixed[(m.xyz == 0).all(1)] = True
    fixed[(m.xyz == [1, 0, 0]).all(1), 1:] = True
    fixed[(m.xyz == [0, 1, 0]).all(1), 2] = True
    for p, c in [(35, 11.135), (70, 0.2749)] if triaxial else [(0, 40)]:
        for beta in [35, 40, 45, 50, 55, 60] if triaxial else [0, 30, 45, 60, 75, 90]:
            t = np.radians(beta)
            plane = ([np.sin(t), 0, np.cos(t)], c, 30)
            rock = 5000 if triaxial else 100
            s = limit3d(m, fixed, rock, 35, p * (a + b), d, planes=[plane])
            den = np.cos(t) * (np.sin(t) - np.cos(t) * np.tan(np.pi / 6))
            ref = (
                2 * rock * np.tan(np.radians(62.5)) + p * np.tan(np.radians(62.5)) ** 2
            )
            if den > 1e-10:
                ref = min(ref, p + (c + p * np.tan(np.pi / 6)) / den)
            add(
                f"p={p} inclination={beta}",
                "MPa" if triaxial else "kPa",
                s["multiplier"],
                ref,
            )


def direct(add, synthetic):
    from fem3d_paths import DirectShear

    if synthetic:
        for p in (35, 345):
            joint = DirectShear(48000, 143, 26.8, 76, 18.4, 0.1, True)
            for d in np.linspace(0, 0.12, 1201):
                val = joint.advance(p, d)
            add(
                f"residual at {p} kPa",
                "kPa",
                val,
                1 / (1 / 76 + 1 / (p * np.tan(np.radians(18.4)))),
            )
    else:
        joint = DirectShear(1e7, 10, 30, 1, 15, 0)
        for p, d in [(3000, 0.001), (9000, 0.002)]:
            add(
                f"residual at {p} kPa",
                "kPa",
                joint.advance(p, d),
                1 + p * np.tan(np.pi / 12),
            )


def bolts(add, cable):
    length = 0.25 if cable else 0.6
    m = Mesh.box(np.linspace(0, length, 121), [0, 0.1], [0, 0.1], 1)
    ids = np.flatnonzero((m.xyz[:, 1:] == 0).all(1))
    area = np.pi * 0.0095**2 if cable else 0.0002325
    pile = AxialPile(
        m, ids, 98600 * area, 100 if cable else 13882, 100.0, fixed_ground=True
    )
    u = m.xyz * 0
    u[ids[0], 0] = -1e-4
    h = pile.evaluate(u)[2]
    for F in [0.01, 0.05, 0.1, 0.12] if cable else [0.1]:
        if cable:
            add(
                f"elastic bond head {F} MN",
                "mm",
                1000 * u[ids[0], 0] * F / h["head"],
                None,
            )
        else:
            for j in (0, 4, 10, 20):
                x = (j + 0.5) * length / 120
                shear = (
                    abs(h["shaft"][j] / h["head"])
                    * F
                    * 120
                    / (length * 2 * np.pi * 0.008603)
                )
                add(
                    f"shaft at {x:.4f} m",
                    "MPa",
                    shear,
                    0.1 * F / area * np.exp(-0.2 * x / 0.008603),
                )


def tunnel(add):
    radii = np.r_[np.linspace(1, 2, 13), np.geomspace(2, 20, 11)[1:]]
    m = annulus(radii, [0, 0.1], 18, order=1)
    x, y, z = m.xyz.T
    fixed = np.isclose(m.xyz, 0)
    fixed[:, 2] = True
    r = np.hypot(x, y)
    fixed[np.isclose(r, 20)] = True
    f = 0 * m.xyz
    EA = 116667 * np.pi * 0.025**2 / 4
    for mode in ["end anchored", "bonded"]:
        bars = []
        for angle in np.linspace(0, np.pi / 2, 19):
            for h in [0, 0.1]:
                ix = np.flatnonzero(
                    np.isclose(np.arctan2(y, x), angle) & (r < 2.001) & np.isclose(z, h)
                )
                ix = ix[np.argsort(r[ix])]
                if mode == "end anchored":
                    ix = ix[[0, -1]]
                bars.extend(
                    (a, b, EA * (0.25 if angle in [0, np.pi / 2] else 0.5))
                    for a, b in itertools.pairwise(ix)
                )
        s = Solid(m, 250, 0.3, bars=bars)
        state = s.solve(f, fixed, initial=[-10] * 3 + [0] * 3)
        add(
            mode + " wall closure",
            "mm",
            np.linalg.norm(state.displacement[np.isclose(r, 1)], axis=1).mean() * 1000,
            None,
        )


def cylinder(add):
    # Plane-strain pressure multiplier on the inside of a thick hollow cylinder.
    x = np.linspace(2, 4, 33)
    p = np.array([(r, h) for r in x for h in [0, 0.125]])
    a = np.arange(0, len(p) - 2, 2)
    t = np.vstack([np.c_[a, a + 1, a + 2], np.c_[a + 1, a + 2, a + 3]])
    nodes, _, B, _, w = section(p, t, True)
    u = nodes[:, 0]
    live = np.where(
        u == 2, 2 * np.pi * 2 * 0.125 * np.where(nodes[:, 1] == 0.0625, 4, 1) / 6, 0
    )
    for label, c, phi, ref in [
        ("drained associated proxy", 1, 30, 1.02),
        ("undrained Tresca proxy", np.cos(np.pi / 6), 0, 1.2),
    ]:
        sol = solve_cones(B[:, ::2], w, c, phi, 0 * live, live)
        add(label, "kPa", sol["multiplier"], ref)


def strip(add, i, *, normalized=False, overload=False):
    big = i == 9
    length, height, width, half, pressure, E, nu, k = (
        (100, 100, 5, 5, 100, 40000, 0, 9.81e-6)
        if big
        else (
            (10, 5, 1, 1, 1, 200, 0, 0.0001)
            if i == 3
            else (16, 8, 1, 1, 1, 200, 0.3, 0.01)
        )
    )
    x = np.r_[np.linspace(0, half, 5), np.geomspace(half, length, 8)[1:]]
    z = -np.r_[0, np.geomspace(0.1 * half, height, 11)][::-1]
    m = Mesh.box(x, [0, width], z, 2)
    a, _, h = m.xyz.T
    fixed = np.c_[(a == 0) | (a == length), np.ones(len(h), bool), h == -height]
    mask = ((h[m.faces] == 0) & (a[m.faces] <= half)).all(1)
    load = m.traction(mask, [0, 0, -pressure])
    strength = (
        None
        if i in (3, 9)
        else {"tension": 1e6, "phi": 20, "c": 1, "dilation": 20 if i == 6 else 0}
    )
    s = Solid(m, E, nu, strength=strength)
    drain = m.vertices[:, 2] == 0
    if normalized:
        if i not in [3, 9]:
            raise ValueError("Only for the linear consolidation examples")
        # S9 d=2Gk/gamma_w and b=5 m. C3 project stages after the 1 s
        # preload are separated by 12261 s per unit Tv. Table 3.1 uses
        # H=1 m but the project and Figure 3-2 have a 5 m deep section.
        scale = 25 / 0.04 if big else 12261.0
        storage = 1 / 2200000 if big else 0.0
        point = (h == 0) & (a == (0 if big else half))
        initial = next(
            s.consolidate(
                fixed, drain & False, None, 9.81, [1.0], load, storage=storage
            )
        )
        w0 = -initial["displacement"][point, 2].mean()
        for top in [True, False] if big else [True]:
            refs = (
                (
                    {0.1: 0.335, 1: 0.88, 4: 1.28}
                    if top
                    else {0.1: 0.06, 1: 0.40, 10: 1.04}
                )
                if big
                else {0.001: 0.10, 0.01: 0.28, 0.1: 0.61, 0.5: 0.87, 1: 0.96, 10: 1.0}
            )
            times = sorted(set(np.geomspace(1.0e-5, 1000, 81).round(10)) | set(refs))
            settlements = {}
            for r, t in zip(
                s.consolidate(
                    fixed,
                    drain & top,
                    k,
                    9.81,
                    np.array(times) * scale,
                    load,
                    storage=storage,
                ),
                times,
            ):
                settlements[t] = -r["displacement"][point, 2].mean()
            for tv, ref in refs.items():
                value = (settlements[tv] - w0) * (
                    40000 / (100 * half) if big else 1 / (settlements[1000] - w0)
                )
                add(f"top drain={top} normalized time {tv}", "ratio", value, ref)
        return
    if i == 6:
        scale = half**2 / 0.196
        for q in (5, 10, 15):
            times = (
                scale
                * np.r_[
                    np.linspace(0.0005, 0.01, 20),
                    0.02,
                    0.04,
                    0.1,
                    0.2,
                    0.5,
                    1.0,
                    2.0,
                    5.0,
                    10.0,
                ]
            )

            def ramp(t, q=q):
                return load * q * min(t / (0.01 * scale), 1)

            for r in s.consolidate(fixed, drain, k, 9.81, times, ramp, storage=1e-7):
                tv = r["time"] / scale
                if tv >= 0.009999:
                    add(
                        f"q={q} kPa Tv={tv:.3g} edge",
                        "m",
                        -r["displacement"][(h == 0) & (a == half), 2].mean(),
                        None,
                    )
    elif i == 5:
        scale = half**2 / 0.196
        # The source ramp ends at q/c' = 4.83. Keep the old post-limit
        # sweep only as an explicit diagnostic, not a verification target.
        pressures = (
            np.arange(1, 81) / 4 if overload else np.r_[np.arange(1, 33) * 0.15, 4.83]
        )
        for r in s.consolidate(
            fixed,
            drain,
            k,
            9.81,
            pressures * scale / 150,
            lambda t: load * t * 150 / scale,
            max_cuts=3,
            storage=1e-7,
        ):
            value = r["time"] * 150 / scale
            if np.any(np.isclose(pressures, value)):
                add(
                    f"ramp {value:g} kPa edge",
                    "m",
                    -r["displacement"][(h == 0) & (a == half), 2].mean(),
                    None,
                )
    else:
        for top in [True, False] if big else [True]:
            for r in s.consolidate(
                fixed,
                drain & top,
                k,
                9.81,
                np.geomspace(0.1, 1e6, 21),
                load,
                storage=1 / 2200000 if big else 0,
            ):
                if round(np.log10(r["time"]), 5) in [-1, 2.5, 6]:
                    add(
                        f"top drain={top} time {r['time']:.3g}s center",
                        "m",
                        -r["displacement"][(h == 0) & (a == 0), 2].mean(),
                        None,
                    )


def run():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["case", "measurement", "unit", "geo_freeware", "reference", "difference_pct"]
    )
    for group, tasks in [
        (
            "Stress",
            {
                6: opening,
                7: mcc,
                8: lambda a: planes(a, False),
                9: lambda a: strip(a, 9),
                10: sand,
                11: duncan,
                12: tunnel,
                13: lambda a: bolts(a, False),
                14: lambda a: bolts(a, True),
            },
        ),
        (
            "Joint",
            {
                4: lambda a: planes(a, True),
                5: lambda a: direct(a, True),
                6: lambda a: direct(a, False),
            },
        ),
        (
            "Consolidation",
            {
                3: lambda a: strip(a, 3),
                4: cylinder,
                5: lambda a: strip(a, 5),
                6: lambda a: strip(a, 6),
            },
        ),
    ]:
        for i, task in tasks.items():
            case = f"RS3 {group} {i}"

            def add(measure, unit, value, ref, case=case):
                writer.writerow(
                    [
                        case,
                        measure,
                        unit,
                        value,
                        ref,
                        None if ref is None else 100 * (value - ref) / abs(ref),
                    ]
                )
                sys.stdout.flush()

            try:
                task(add)
            except (ArithmeticError, ValueError) as exc:
                print(case, type(exc).__name__, exc, file=sys.stderr, flush=True)


if __name__ == "__main__":
    run()
