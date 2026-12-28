"""Additional independent manual reproductions. Run with python -m examples.verify_fem3d_extended."""

import csv
import sys

import numpy as np

from fem3d import Mesh, Solid
from fem3d_extensions import AxialPile, annulus, diffusion
from slope_seepage import VanGenuchten


def joint(add):
    for order in (1, 2):
        for case in (1, 2, 3):
            m = Mesh.box([0, 0.5, 1], [0, 0.5, 1], np.linspace(0, 3, 13), order)
            m, c = m.split_plane(
                2, 1, kn=10000, kt=10000, mu=0, normal_bond=case == 3, integrated=True
            )
            _x, _y, _z = m.xyz.T
            fixed = m.xyz == 0
            fixed[:, :2] = True
            s = Solid(m, 2000, 0.01, contacts=c, gamma=10)
            top = m.plane(2, 3)
            if case == 1:
                f = m.traction((m.vertices[m.faces, 2] == 3).all(1), [0, 0, -1])
                ref = 1.6
            if case == 2:
                f = s.gravity()
                ref = 24.5
            if case == 3:
                fixed[top, 2] = True
                f = np.zeros_like(m.xyz)
                f = c.projection(f).T @ np.column_stack(
                    [
                        np.zeros((len(c.weights) * 2, 2)),
                        np.outer(c.weights, [-10, 10]).ravel(),
                    ]
                )
                ref = 1000 * 10 / (10000 + 2000 / 3)
            r = s.solve(f, fixed)
            value = (
                c.weights @ r.contact["gap"]
                if case == 3
                else -r.displacement[top, 2].mean()
            ) * 1000
            add(
                f"RS3 Joint {case}",
                f"T{m.cells.shape[1]} " + ("opening" if case == 3 else "top movement"),
                "mm",
                value,
                ref,
            )


def pile(add):
    m = Mesh.box([0, 1], [0, 1], np.linspace(0, 7, 29), 1)
    ids = np.flatnonzero((m.xyz[:, :2] == 0).all(1))[::-1]
    depth = 7 - m.xyz[ids, 2]
    cap = np.pi * 0.02 * np.tan(np.deg2rad(10)) * (depth[1:] + depth[:-1]) / 2
    for toe, ref in [(0, 282), (0.222, 502)]:
        p = AxialPile(m, ids, 80000 * np.pi / 4, 2812.5 * np.pi, cap, 28125, toe)
        u = np.zeros_like(m.xyz)
        u[ids[0], 2] = -0.001
        r = Solid(m, 2812.5, 0.40625, piles=[p]).solve(
            0 * u, np.ones_like(u, bool), prescribed=u, steps=10
        )
        add(
            "RS3 Stress 15",
            "fixed soil " + ("shaft + toe" if toe else "shaft"),
            "kN",
            1000 * r.pile_state[0]["head"],
            ref,
        )


def holes(add):
    for psi in (None, 0, 30):
        radius = np.r_[np.linspace(1, 2, 17), np.geomspace(2, 21, 14)[1:]]
        m = annulus(radius, [0, 1], 10, order=2 if psi is None else 1)
        fixed = np.isclose(m.xyz, 0)
        fixed[:, 2] = True
        rim = np.isclose(np.linalg.norm(m.vertices[:, :2], axis=1), 21)
        fixed[m.face_nodes(m.faces[rim[m.faces].all(1)])] = True
        s = (
            Solid(m, 10000, 0.2)
            if psi is None
            else Solid(m, 6778, 0.21, strength={"phi": 30, "c": 3.45, "dilation": psi})
        )
        r = s.solve(
            np.zeros_like(m.xyz),
            fixed,
            initial=[-30, -30, -30, 0, 0, 0],
            steps=1 if psi is None else 12,
        )
        if psi is None:
            for d in [1, 2]:
                node = np.flatnonzero(np.isclose(m.xyz, [d, 0, 0]).all(1))[0]
                add(
                    "RS3 Stress 2",
                    f"radial closure r={d}",
                    "m",
                    -r.displacement[node, 0],
                    0.0036 / d,
                )
        else:
            rr = np.linalg.norm(m.points[:, :2], axis=1)
            add(
                "RS3 Stress 3",
                f"outermost yielded point dilation {psi}",
                "m",
                rr[r.plastic > 0].max(),
                np.sqrt(0.5 * (30 + 3.45 * np.sqrt(3)) / (3.45 * np.sqrt(3))),
            )


def wells(add):
    m = Mesh.box([0, 0.5, 1], [0, 0.5, 1], [0, 0.95, 1.05, 2])
    q = np.zeros(len(m.vertices))
    q[(m.vertices[:, :2] == 0.5).all(1) & (abs(m.vertices[:, 2] - 1) < 0.1)] = 0.5
    _, _, r = Solid(m, 1, 0.2).flow(
        1, {i: 2 for i in np.flatnonzero(m.vertices[:, 2] == 2)}, q
    )
    add("PLAXIS Wells", "top outflow", "m3/day", -r.sum(), 1)
    for case, rw, R, H, K, Q in [
        ("RS3 Groundwater 15", 0.15, 40, 16, 0.002, 0.125),
        ("PLAXIS TheisThiem", 0.1, 1000, 15, 0.01, 0.1),
    ]:
        radii = np.unique(
            np.r_[np.geomspace(rw, R, 101), 1.0, 10.0, 100.0 if R > 100 else R]
        )
        m = annulus(radii, [0, 5], 20)
        rad = np.linalg.norm(m.xyz[:, :2], axis=1)
        bc = {i: H for i in np.flatnonzero(np.isclose(rad, R))}
        q = m.traction(np.isclose(rad[m.faces], rw).all(1), [0, 0, -1])[:, 2]
        q *= -Q / 4 / q.sum()
        h, _, _ = Solid(m, 1, 0.2).flow(K, bc, q)
        for d in [rw, 1.0, 10.0] if R == 40 else [10.0, 100.0]:
            ref = (
                H - Q * np.log(R / d) / (2 * np.pi * K * 5)
                if R == 40
                else (13.534 if d == 10 else 14.267)
            )
            add(case, f"steady head r={d}", "m", h[np.isclose(rad, d)].mean(), ref)


def columns(add):
    m = Mesh.box([0, 1], [0, 1], np.linspace(0, 1, 81), 1)
    s = Solid(m, 1, 0)
    z = m.vertices[:, 2]
    for case in (1, 2):
        bc = {i: 0 for i in np.flatnonzero((z == 1) | ((z == 0) & (case == 1)))}
        H = case / 2
        for t, h, _ in diffusion(s, 1e-5, 0.0981, 100, bc, np.arange(2, 2001, 2)):
            if t not in (100, 500, 1000, 2000):
                continue
            w = np.pi * (np.arange(100) + 0.5)
            ref = np.sum(2 / w * np.sin(w) * np.exp(-w * w * 1.02e-4 * t / H**2))
            add(
                "RS3 Groundwater 17",
                f"case {case} t={t}",
                "ratio",
                h[z == 1 - H].mean() / 100,
                ref,
            )
    # Equal diffusivity for both strata. Interface continuity yields
    # tan(lambda/2)^2=k_top/k_bottom. Compare at the impermeable base.
    for case, (a, b) in enumerate([(1, 1), (1, 10), (10, 1)], 1):
        k = np.where(m.points[:, 2] > 0.5, a, b)
        bc = {i: 0 for i in m.plane(2, 1)}
        angle = np.arctan(np.sqrt(a / b))
        beta = 2 * (
            np.arange(100) // 2 * np.pi
            + np.where(np.arange(100) % 2, np.pi - angle, angle)
        )
        amp = np.tan(beta / 2)
        coeff = (
            (a * (1 - np.cos(beta / 2)) + b * amp * np.sin(beta / 2))
            / beta
            / (
                a * (0.25 - np.sin(beta) / (4 * beta))
                + b * amp**2 * (0.25 + np.sin(beta) / (4 * beta))
            )
        )
        for t, h, _ in diffusion(s, k, k, 1000, bc, np.arange(1, 1001) / 1000):
            if t in (0.1, 0.25, 0.5, 1):
                add(
                    "RS3 Groundwater 18",
                    f"case {case} t={t}",
                    "ratio",
                    h[z == 0].mean() / 1000,
                    np.sum(coeff * amp * np.exp(-(beta**2) * t)),
                )


def bishop(add):
    m = Mesh.box([0, 1], [0, 1], np.linspace(0, 2, 9))
    z = m.vertices[:, 2]
    s = Solid(m, 10000, 0.2, gamma=20)
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 2] = m.xyz[:, 2] == 0
    h = {i: z[i] - 1 for i in np.flatnonzero((z == 0) | (z == 2))}
    r = next(
        s.richards(
            1,
            VanGenuchten(2.24, 2.286, 0.0072, 0.36, 0),
            z - 1,
            h,
            [1],
            steady=True,
            gamma_w=10,
            mechanics=(fixed, s.gravity(), None),
        )
    )
    for i, axis in [(2, "vertical"), (0, "horizontal")]:
        coef = np.polyfit(m.points[:, 2], r["mechanics"].effective[:, i], 1)
        for elevation in [0, 2]:
            add(
                "PLAXIS Bishop",
                f"{axis} z={elevation}",
                "kPa",
                np.polyval(coef, elevation),
                (-43.264 + 20 * elevation) * (1 if i == 2 else 0.25),
            )


def dam(add):
    # Triangular cross-section, swept by one metre.
    n = 12
    ix = {
        (i, j): k
        for k, (i, j) in enumerate(
            (i, j) for i in range(n + 1) for j in range(n + 1 - i)
        )
    }
    pts = [[(157.5 * i + 90 * j) / n, 45 * j / n] for i, j in ix]
    tri = []
    for (i, j), node in ix.items():
        if i + j < n:
            tri.append([node, ix[i + 1, j], ix[i, j + 1]])
        if i + j < n - 1:
            tri.append([ix[i + 1, j], ix[i + 1, j + 1], ix[i, j + 1]])
    m = Mesh.sweep(pts, tri, [0, 1])
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 0] = m.xyz[:, 2] == 0
    s = Solid(m, 245500 * 2.4, 0.2, gamma=18)
    f = np.zeros_like(m.xyz)
    crest = m.plane(2, 45)
    f[crest, 0] = 1000 * np.array([1, 1, 4]) / 6
    u = s.solve(f, fixed).displacement
    from scipy.signal import find_peaks

    history = np.array(
        [
            r[0, crest, 0].mean()
            for _, r in s.history(fixed, 9.81, 0.002, [0 * f] * 5000, initial=u)
        ]
    )
    spectrum = np.abs(np.fft.rfft(history))
    peaks = find_peaks(spectrum)[0]
    dominant = np.sort(peaks[np.argsort(spectrum[peaks])[-2:]]) / 10
    for j, ref in enumerate([2.9, 6.4]):
        add("PLAXIS Dam", f"crest spectrum peak {j + 1}", "Hz", dominant[j], ref)
    m = Mesh.box([0, 1], [0, 1], np.linspace(0, 50, 26))
    # constrain x translation to be identical on each horizontal plane via projection
    from scipy.linalg import eigh
    from scipy.sparse import csr_matrix

    s = Solid(m, 183500 * 2.66, 0.33, gamma=20)
    z = m.xyz[:, 2].astype(int)
    P = csr_matrix((np.ones(len(z)), (3 * np.arange(len(z)), z)), shape=(m.ndof, 51))[
        :, 1:
    ]
    w = eigh(
        (P.T @ s.stiffness() @ P).toarray(),
        (P.T @ s.mass(9.81) @ P).toarray(),
        eigvals_only=True,
    )
    add("PLAXIS Ground response", "fundamental", "Hz", np.sqrt(w[0]) / (2 * np.pi), 1.5)


def members(add):
    from scipy.linalg import eigh
    from scipy.sparse.linalg import spsolve

    from fem3d_structure import flexure

    n = 40
    for L, EI, mass, case in [
        (1, 300000 * 0.05 * 0.1**3 / 12, 0.005, 2),
        (1, 38329.2 * 0.1**4 / 12, 0.01, 3),
        (1, 38329.2 * 0.02 * 0.1**3 / 12, 0.002, 4),
        (10, 1000, 0.98 / 9.81, 0),
    ]:
        K, M, free = flexure(L, EI, mass, n, cantilever=case > 2)
        k = K[free][:, free]
        w2 = eigh(k.toarray(), M[free][:, free].toarray(), eigvals_only=True)
        if case:
            ref = (
                (np.pi**2 if case == 2 else 3.516)
                * np.sqrt(EI / mass)
                / L**2
                / (2 * np.pi)
            )
            add(
                f"RS3 Dynamics {case}",
                "first bending mode",
                "Hz",
                np.sqrt(w2[0]) / (2 * np.pi),
                ref,
            )
        else:
            add(
                "PLAXIS Beam",
                "first frequency",
                "Hz",
                np.sqrt(w2[0]) / (2 * np.pi),
                1.57,
            )
            add("PLAXIS Beam", "first period", "s", 2 * np.pi / np.sqrt(w2[0]), 0.637)
            f = np.zeros(K.shape[0])
            f[2:-2:2] = L / n
            add("PLAXIS Beam", "midspan", "m", spsolve(k, f[free])[n - 1], 0.1302)
    K, _, free = flexure(1, 1e6 * 0.1**3 / 12, 1, n, shear=5 / 6 * 5e5 * 0.1)
    for case, ref in [(1, 25.60), (2, 31.85)]:
        f = np.zeros(K.shape[0])
        if case == 1:
            f[n] = 100
        else:
            f[::2] = 200 / n
            f[[0, -2]] /= 2
            f[[1, -1]] = [200 / n**2 / 12, -200 / n**2 / 12]
        u = np.zeros_like(f)
        u[free] = spsolve(K[free][:, free], f[free])
        add("PLAXIS Plates", f"case {case} deflection", "mm", 1000 * u[n], ref)
        V = -(K @ u - f)[0]
        add(
            "PLAXIS Plates",
            f"case {case} support shear",
            "kN/m",
            V,
            51.49 if case == 1 else 101.34,
        )
        add(
            "PLAXIS Plates",
            f"case {case} moment",
            "kNm/m",
            V * 0.5 - (25 if case == 2 else 0),
            25 if case == 1 else 25.02,
        )


def rigid(add):
    # Mandel problem with incompressible constituents and plane strain.
    from scipy.optimize import brentq

    a = 1.25
    m = Mesh.box(np.linspace(0, a, 25), [0, 1], [0, 1])
    x, y, z = m.xyz.T
    fixed = np.column_stack([x == 0, y >= 0, z == 0])
    f = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, -1])
    tv = np.array([0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1])
    times = np.concatenate(
        [np.linspace(t0, t1, 201)[1:] for t0, t1 in zip(np.r_[0, tv[:-1]], tv)]
    )
    roots = np.array(
        [
            brentq(
                lambda x: np.tan(x) - 3.5 * x,
                j * np.pi + 1e-7,
                (j + 0.5) * np.pi - 1e-7,
            )
            for j in range(100)
        ]
    )
    co = np.sin(roots) / (roots - np.sin(roots) * np.cos(roots))
    for i, r in enumerate(
        Solid(m, 200, 0.3).consolidate(
            fixed,
            m.vertices[:, 0] == a,
            0.0001,
            9.81,
            times * 3 * a * a / 0.002744,
            f,
            ties=[3 * m.plane(2, 1) + 2],
        )
    ):
        if (i + 1) % 200:
            continue
        t = times[i]
        ref = np.sum(co * (1 - np.cos(roots)) * np.exp(-(roots**2) * 3 * t))
        add(
            "RS3 Consolidation 2",
            f"center pressure Tv={t:g}",
            "kPa",
            r["pressure"][m.vertices[:, 0] == 0].mean(),
            ref,
        )


def cylinder(add):
    # Half domain around a cylindrical impermeable inclusion. Square outer boundary.
    m = annulus(np.linspace(1, 5, 41), [0, 1], 80, angle=np.pi)
    r = np.linalg.norm(m.vertices[:, :2], axis=1)
    direction = m.vertices[:, :2] / r[:, None]
    coords = m.vertices.copy()
    coords[:, :2] = direction * (
        1 + (r - 1)[:, None] / 4 * (5 / np.abs(direction).max(1)[:, None] - 1)
    )
    m = Mesh(coords, m.corners, 1)
    bc = {i: float(x < 0) for i, x in enumerate(coords[:, 0]) if np.isclose(abs(x), 5)}
    h, _, _ = Solid(m, 1, 0).flow(1e-5, bc)
    for x in (-1, 1):
        add(
            "RS3 Groundwater 2",
            f"head x={x}",
            "m",
            h[np.isclose(coords[:, 0], x) & np.isclose(r, 1)].mean(),
            0.5 - 0.2 * x,
        )


def unconfined(add):
    # Dupuit squared-head potential, solved on the 3D mesh with vertically uniform head.
    m = Mesh.box(np.linspace(0, 10, 201), [0, 1], [0, 5], 1)
    x = m.vertices[:, 0]
    bc = {
        i: (3.75 if x[i] == 0 else 3.0) ** 2
        for i in np.flatnonzero(np.isin(x, [0, 10]))
    }
    q = np.bincount(m.corners.ravel(), np.repeat(m.volume * 2.5e-6 / 5 / 4, 4))
    h = np.sqrt(Solid(m, 1, 0).flow(1e-5 / 10, bc, q)[0].reshape(2, -1, 2).mean((0, 2)))
    add("RS3 Groundwater 1", "maximum head", "m", h.max(), 4.46)
    add("RS3 Groundwater 1", "location", "m", np.argmax(h) * 0.05, 4.25)
    m = annulus(np.geomspace(0.15, 40, 101), [0, 1], 24)
    r = np.linalg.norm(m.vertices[:, :2], axis=1)
    q = m.traction(np.isclose(r[m.faces], 0.15).all(1), [0, 0, 1])[:, 2]
    q *= -0.125 / 4 / q.sum()
    h = np.sqrt(
        Solid(m, 1, 0).flow(
            0.002 / 2, {i: 256 for i in np.flatnonzero(np.isclose(r, 40))}, q
        )[0]
    )
    add(
        "RS3 Groundwater 16",
        "well head",
        "m",
        h[np.isclose(r, 0.15)].mean(),
        np.sqrt(256 - 0.125 / (0.002 * np.pi) * np.log(40 / 0.15)),
    )


def undrained(add):
    m = Mesh.box([0, 1], [0, 1], [0, 1, 2], 2)
    s = Solid(m, 1000, 0)
    f = m.traction((m.vertices[m.faces, 2] == 2).all(1), [0, 0, -10])
    fixed = np.ones_like(f, bool)
    fixed[:, 2] = m.xyz[:, 2] == 0
    for case, (M, ref) in enumerate(
        [(49500, -0.000198), (57.4, -0.009569), (317.8, -0.007799)], 1
    ):
        # Constant local tangent at the top, from the published undrained oedometric modulus less E.
        r = s.solve(f, fixed, undrained=M)
        add(
            "PLAXIS Undrained",
            f"case {case} local volumetric strain",
            "strain",
            s.strain(r.displacement)[:, 2].mean(),
            ref,
        )


def wave(add):
    # RS3 Dynamics 6, exact plane-wave kinematics through a horizontal master DOF per elevation.
    from scipy.sparse import csr_matrix

    from fem3d import factor

    m = Mesh.box([0, 2], [0, 5], np.linspace(0, 20, 81), 1)
    s = Solid(m, 20000, 0.25, gamma=20)
    k = (m.xyz[:, 2] * 4).astype(int)
    P = csr_matrix((np.ones(len(k)), (3 * np.arange(len(k)), k)), shape=(m.ndof, 81))
    M = P.T @ s.mass(9.81) @ P
    K = P.T @ s.stiffness() @ P
    for damp in (False, True):
        ids = np.arange(1, 81 if damp else 80)
        C = (
            P.T @ s.absorbing((m.xyz[m.faces, 2] == 20).all(1), 9.81) @ P
            if damp
            else K * 0
        )
        A, B, D = [mat[ids][:, ids] for mat in (M, K, C)]
        f = -0.01 * K[ids, 0].toarray().ravel()
        dt = 0.0005
        solve = factor(A + dt / 2 * D + dt**2 / 4 * B)
        u = v = np.zeros(len(ids))
        a = factor(A)(f)
        for j in range(1, 1301):
            up = u + dt * v + dt**2 / 4 * a
            vp = v + 0.5 * dt * a
            a = solve(f - B @ up - D @ vp)
            u = up + dt**2 / 4 * a
            v = vp + 0.5 * dt * a
            if u[39] >= 0.005:
                add(
                    "RS3 Dynamics 6",
                    "mid-height half-step arrival " + ("viscous" if damp else "fixed"),
                    "s",
                    j * dt,
                    0.16,
                )
                break


def anchors(add):
    m = Mesh.box([8, 9], [8, 9], np.linspace(-8, -4, 17), 1)
    ids = np.flatnonzero((m.xyz[:, :2] == 8).all(1))[::-1]
    for name, E, limit, ref in [("loose", 5.7e6, 50, 200), ("dense", 2e7, 188, 752)]:
        for law in ("uniform", "linear"):
            max_t = (
                limit if law == "uniform" else 2 * limit * (np.arange(16) + 0.5) / 16
            )
            pile = AxialPile(m, ids, E * np.pi * 0.125**2 / 4, 1e5, max_t)
            u = np.zeros_like(m.xyz)
            u[ids[0], 2] = 0.1
            r = Solid(m, E, 0.3, piles=[pile]).solve(
                0 * u, np.ones_like(u, bool), prescribed=u, steps=20
            )
            add("PLAXIS Anchor", name + " " + law, "kN", -r.pile_state[0]["head"], ref)


def borehole(add):
    m = annulus(
        np.r_[np.geomspace(0.1, 0.5, 16), np.geomspace(0.5, 5, 16)[1:]],
        [0, 0.01],
        12,
        2,
    )
    fixed = np.isclose(m.xyz, 0)
    fixed[:, 2] = True
    rad = np.linalg.norm(m.vertices[:, :2], axis=1)
    fixed[m.face_nodes(m.faces[np.isclose(rad[m.faces], 5).all(1)])] = True
    solid = Solid(m, 2.4e6, 0.2, biot=0.893)
    p = np.full(len(m.vertices), 40000.0)
    prior = solid.solve(
        np.zeros_like(m.xyz),
        np.ones_like(fixed),
        initial=[-34280] * 3 + [0] * 3,
        pressure=p,
    )
    add(
        "PLAXIS Biot",
        "active fluid stress",
        "kPa",
        np.mean(prior.pressure) * 0.893,
        35720,
    )
    # Incremental traction release for a dry-equivalent Kirsch check of the published dimensionless solution.
    r = solid.solve(np.zeros_like(m.xyz), fixed, previous=prior)
    for R in [0.1, 0.5]:
        i = np.flatnonzero(np.isclose(m.xyz, [R, 0, 0]).all(1))[0]
        add(
            "PLAXIS Biot",
            f"normalized closure r={R}",
            "ratio",
            -r.displacement[i, 0] * 1e6 / (0.1 * 70000),
            0.05 / R,
        )


def earthdam(add):
    from scipy.spatial import Delaunay

    # Trapezoidal dam and high conductivity toe from Figure 2. Interpolate a coarse retention law.
    corners = np.array(
        [[0, 0], [19.87, 12.79], [24.38, 12.79], [38.53, 3.61], [43.95, 0], [34.62, 0]]
    )
    pts = []
    tri = []
    for poly in [[0, 1, 2, 3, 5], [5, 3, 4]]:
        v = corners[poly]
        edges = [
            np.linspace(a, b, 1 + int(np.ceil(np.linalg.norm(b - a) / 0.7)))
            for a, b in zip(v, np.roll(v, -1, axis=0))
        ]
        grid = np.array(
            [[x, z] for x in np.arange(0, 44, 0.7) for z in np.arange(0.7, 13, 0.7)]
        )
        grid = grid[Delaunay(v).find_simplex(grid) >= 0]
        p = np.unique(np.vstack([*edges, grid]).round(7), axis=0)
        t = Delaunay(p).simplices
        a, b, c = p[t].transpose(1, 0, 2)
        tri.extend(
            t[np.abs(np.linalg.det(np.stack((b - a, c - a), 1))) > 1e-6] + len(pts)
        )
        pts.extend(p)
    pts, indices = np.unique(pts, axis=0, return_inverse=True)
    m = Mesh.sweep(pts, indices[np.array(tri)], [0, 1], 1)
    x, _, z = m.xyz.T
    left = np.isclose(z, 12.79 * x / 19.87) & (z <= 12.19)
    bc = dict.fromkeys(np.flatnonzero(left), 12.19)
    bc.update(dict.fromkeys(np.flatnonzero(x == 43.95), 0.0))
    a, _, b = m.points.T
    k = np.where(a >= 34.62 + b * 3.91 / 3.61, 1.0, 1.52e-4)
    h = np.interp(x, [0, 19, 43.95], [12.19, 12.19, 0])
    state = next(
        Solid(m, 1, 0.2).richards(
            k,
            VanGenuchten(2.24, 2.286, 0.02, 0.4),
            h,
            bc,
            [1],
            steady=True,
            tol=1e-10,
            relaxation=0.35,
            max_iter=400,
        )
    )
    add(
        "PLAXIS Earth dam",
        "upstream discharge",
        "m3/s",
        state["reaction"][left].sum(),
        0.000546,
    )


def lamb(add):
    from scipy.optimize import brentq

    # Explicit coarse quarter-space. Resolve the pulse in time, compare arrival only.
    grid = np.r_[0, 2.5, np.arange(5, 61, 5), 70, 85, 100]
    m = Mesh.box(grid, grid, [-30, -20, -12, -7, -3, 0], 1)
    x, y, z = m.xyz.T
    fixed = np.column_stack((x == 0, y == 0, z > 0))
    outer = (
        (x[m.faces] == 100).all(1)
        | (y[m.faces] == 100).all(1)
        | (z[m.faces] == -30).all(1)
    )
    idx = (x == 50) & (y == 0) & (z == 0)
    for rs in (False, True):
        f = np.zeros_like(m.xyz)
        if rs:
            mask = (z[m.faces] == 0).all(1) & (
                np.linalg.norm(m.xyz[m.faces, :2].mean(1), axis=1) < 2.5
            )
            f = m.traction(mask, [0, 0, -1])
            f *= 12.5 / abs(f.sum())
        else:
            f[(x == 0) & (y == 0) & (z == 0), 2] = -50 * np.pi / 2
        dt = 0.0025
        loads = (f * max(0, 1 - abs(j * dt - 0.0625) / 0.0125) for j in range(401))
        s = Solid(m, 50000, 0.25, gamma=20)
        u = np.array(
            [
                sol[0, idx, 2].item()
                for _, sol in s.history(
                    fixed,
                    9.81,
                    dt,
                    loads,
                    rayleigh=(0, 0) if rs else (0.001, 0.002),
                    absorbing=outer,
                )
            ]
        )
        speed = np.sqrt(20000 * 9.81 / 20) * brentq(
            lambda r: r**6 - 8 * r**4 + (24 - 16 / 3) * r * r - 16 * (1 - 1 / 3), 0.5, 1
        )
        add(
            "RS3 Dynamics 7" if rs else "PLAXIS Lamb",
            "peak absolute vertical displacement time",
            "s",
            np.argmax(abs(u)) * dt,
            0.62 if rs else 0.0625 + 50 / speed,
        )


def oscillator(add):
    """RS3 §5 per metre values scaled uniformly to the actual 0.1 m width."""
    m = Mesh.box([0, 0.5], [0, 0.1], [0, 0.5])
    s = Solid(m, 1e8, 0.0, gamma=9.81)
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 2] = False
    base = m.xyz[:, 2] == 0
    k = np.zeros_like(m.xyz)
    k[base, 2] = 20 / base.sum()
    dt = 0.0001
    t = np.arange(10001) * dt
    w, wn = 20 * np.pi, np.sqrt(800.0)
    for alpha in [0.0, 5.657]:
        loads = (k * 0.1 * f for f in np.sin(w * t))
        response = np.array(
            [
                state[0, base, 2].mean()
                for _, state in s.history(
                    fixed, 9.81, dt, loads, (alpha, 0.0), springs=k
                )
            ]
        )
        a = alpha / 2
        wd = np.sqrt(wn**2 - a * a)
        # Exact forced harmonic response with homogeneous terms for zero initial u and v.
        h = 80 / (wn**2 - w**2 + 1j * w * alpha)
        ref = (h * np.exp(1j * w * t)).imag - np.exp(-a * t) * (
            h.imag * np.cos(wd * t) + (w * h.real + a * h.imag) * np.sin(wd * t) / wd
        )
        add(
            "RS3 Dynamics 5",
            f"peak magnitude 1 s alpha={alpha}",
            "m",
            max(abs(response)),
            max(abs(ref)),
        )
        add(
            "RS3 Dynamics 5",
            f"RMS 1 s alpha={alpha}",
            "m",
            np.sqrt(np.mean(response**2)),
            np.sqrt(np.mean(ref**2)),
        )


def compare():
    rows = []

    def add(case, measure, unit, val, ref):
        rows.append(
            [
                case,
                measure,
                unit,
                float(val),
                float(ref),
                100 * (float(val) - ref) / abs(ref),
            ]
        )

    for task in [
        oscillator,
        lamb,
        anchors,
        borehole,
        earthdam,
        undrained,
        wave,
        members,
        rigid,
        cylinder,
        unconfined,
        pile,
        joint,
        bishop,
        dam,
        wells,
        columns,
        holes,
    ]:
        task(add)
    return rows


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["case", "measurement", "unit", "geo_freeware", "reference", "difference_pct"]
    )
    writer.writerows(compare())
