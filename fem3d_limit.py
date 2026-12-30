"""Associated Mohr-Coulomb finite element limit analysis. Tension positive.
The dual equilibrium multipliers give a collapse velocity, not a displacement.
Quadrature and spatial approximation preclude claiming rigorous bounds.
"""

import clarabel as cl
import numpy as np
from scipy import sparse as sp


class UnboundedLoad(ArithmeticError):
    pass


def solve_cones(
    B,
    weight,
    c,
    phi,
    dead,
    live,
    pressure=0.0,
    *,
    planes=(),
    reserve=False,
    tension=None,
    rock=None,
    rock_mask=None,
    elastic=None,
    tangents=(),
    interaction=None,
    interface_margin=None,
    retry_scaling=False,
):
    """Maximize live load with effective stresses in equilibrium. B maps free motion
    to engineering strains. Components xx,zz,xz[,hoop] or xx,yy,zz,xy,yz,zx.
    Optional ubiquitous planes are (unit normal, cohesion, friction angle).
    """
    if interface_margin is not None and (not reserve or interaction is None):
        raise ValueError("Interface margin requires strength reserve and member forces")
    n = len(weight)
    d = B.shape[0] // n
    if d not in (3, 4, 6) or B.shape != (d * n, len(live)) or not np.linalg.norm(live):
        raise ValueError("Check strain matrix and load pattern")
    if (elastic is not None or tangents) and (d != 3 or rock is not None):
        raise ValueError("Elastic zones and tangent cuts require plane strain MC")
    if elastic is not None:
        elastic = np.broadcast_to(np.asarray(elastic, bool), (n,))
        if elastic.all():
            raise ValueError("At least one yielding point is required")
    if rock_mask is not None and (d != 6 or rock is None):
        raise ValueError("Rock zoning requires a 3D rock law")
    if rock is not None and (
        d not in (3, 6) or len(rock) != 5 or not all(np.isfinite(a).all() for a in rock)
    ):
        raise ValueError("Rock cone requires finite section or solid parameters")
    c, phi, p, _ = np.broadcast_arrays(c, phi, pressure, np.zeros(n))
    if (
        np.any(c < 0)
        or np.any((phi < 0) | (phi >= 90))
        or np.any(weight <= 0)
        or not np.isfinite([c, phi, p, weight]).all()
    ):
        raise ValueError("Invalid strength, pressure or quadrature")
    s = np.sin(np.radians(phi))
    k = 2 * c * np.cos(np.radians(phi))
    # Last variable in each block is the spectral radius (section) or minimum principal stress (3D).
    h = d + 1
    double = d == 6 and rock is not None
    h += int(double)
    # Auxiliary interaction forces J enter equilibrium through G and obey C J <= b.
    count = 0
    if interaction is not None:
        G, C, bounds = interaction
        count = G.shape[1]
        if (
            G.shape[0] != len(live)
            or C.shape != (len(bounds), count)
            or not all(np.isfinite(x).all() for x in (G.data, C.data, bounds))
        ):
            raise ValueError("Check interface force maps and yield limits")
    nv = n * h + count + 1
    idx = np.arange(n) * h

    def field(j):
        return sp.csr_matrix((np.ones(n), (np.arange(n), idx + j)), shape=(n, nv))

    X = [field(j) for j in range(h)]
    T = sp.vstack(X[:d], format="csr")[np.arange(n * d).reshape(d, n).T.ravel()]
    E = B.T @ sp.diags(np.repeat(weight, d))
    A = E @ T - sp.csr_matrix(
        (live, (np.arange(len(live)), np.full(len(live), nv - 1))),
        shape=(len(live), nv),
    )
    normal = np.ones(d)
    normal[3 if d == 6 else 2 :] = 0
    if d == 4:
        normal[-1] = 1
    matrices = [A]
    rhs = [np.asarray(dead) + E @ np.outer(p, normal).ravel()]
    if reserve:
        if d not in (3, 6):
            raise ValueError(
                "Reserve method requires plane strain or 3D without imposed joint sets"
            )
        matrices[0] = E @ T
        rhs[0] = rhs[0] + live
    cones = [cl.ZeroConeT(len(live))]

    if interaction is not None:
        selector = sp.eye(count, nv, k=n * h, format="csr")
        matrices[0] = matrices[0] + G @ selector
        Y = C @ selector
        if interface_margin is not None:
            # A traction margin on the soil yield surface must also relax
            # joint inequalities when a whole block can slide as a unit.
            scale = np.asarray(interface_margin, float)
            if (
                scale.shape != (len(bounds),)
                or not np.isfinite(scale).all()
                or np.any(scale <= 0)
            ):
                raise ValueError("Require positive tributary weights")
            Y = Y + sp.csr_matrix(
                (scale, (np.arange(len(scale)), np.full(len(scale), nv - 1))),
                shape=Y.shape,
            )
        matrices.append(Y)
        rhs.append(np.asarray(bounds))
        cones.append(cl.NonnegativeConeT(len(bounds)))

    def positive(M, b):
        use = slice(None) if elastic is None else ~elastic
        matrices.append(M[use])
        rhs.append(np.broadcast_to(b, (n,))[use])
        cones.append(cl.NonnegativeConeT(len(rhs[-1])))

    def block(mats, kind):
        size = len(mats)
        matrices.append(
            -sp.vstack(mats, format="csr")[
                np.arange(n * size).reshape(size, n).T.ravel()
            ]
        )
        rhs.append(np.zeros(n * size))
        cones.extend(kind(3) for _ in range(n))

    plus, minus = sp.diags(1 + s), sp.diags(1 - s)
    r = X[d]
    if d <= 4:
        avg = (X[0] + X[1]) * 0.5
        block([r, (X[0] - X[1]) * 0.5, X[2]], cl.SecondOrderConeT)
        margin = (
            sp.csr_matrix(
                (np.ones(n) * 2, (np.arange(n), np.full(n, nv - 1))), shape=(n, nv)
            )
            if reserve
            else 0
        )
        if rock is None:
            positive(2 * r + sp.diags(2 * s) @ avg + margin, k)
            for intercept, slope in tangents:
                if (
                    min(intercept, slope) < 0
                    or not np.isfinite([intercept, slope]).all()
                ):
                    raise ValueError("Check tangent intercept and slope")
                cos = 1 / np.hypot(1, slope)
                positive(2 * r + 2 * slope * cos * avg + margin, 2 * intercept * cos)
        else:
            # F*(sigma1-sigma3)/UCS <= (s+mb*sigma3/UCS)^a, compression positive.
            ucs, mb, hb_s, exponent, F = rock
            if d != 3 or reserve or min(ucs, mb, hb_s, F) <= 0 or not 0 < exponent < 1:
                raise ValueError("Invalid plane strain rock parameters")
            block(
                [-mb / ucs * (avg + r), 0 * r, 2 * F / ucs * r],
                lambda _: cl.PowerConeT(exponent),
            )
            rhs[-1] = np.tile([hb_s, 1.0, 0.0], n)
        if d == 4:
            positive(plus @ (avg + r) - minus @ X[3], k)
            positive(plus @ X[3] - minus @ (avg - r), k)
    else:
        # r I <= stress <= ((1-s)r+k)/(1+s) I, in packed upper triangular order.
        root = np.sqrt(2.0)
        slack = (
            sp.csr_matrix(
                (np.ones(n), (np.arange(n), np.full(n, nv - 1))), shape=(n, nv)
            )
            if reserve
            else 0
        )
        if double:
            mask = (
                np.ones(n, bool)
                if rock_mask is None
                else np.broadcast_to(np.asarray(rock_mask, bool), (n,))
            )
            ucs, mb, hb_s, exponent, F = [np.broadcast_to(q, (n,))[mask] for q in rock]
            if np.any(np.minimum.reduce([ucs, mb, hb_s, F]) <= 0) or np.any(
                (exponent <= 0) | (exponent >= 1)
            ):
                raise ValueError("Check 3D Hoek-Brown parameters.")
            # Independent upper principal stress bound at every point.
            # Rock zones use power cones. Elsewhere use the linear MC envelope.
            upper = X[d + 1]
            count_hb = int(mask.sum())
            if count_hb:
                triplet = sp.vstack(
                    [
                        -sp.diags(mb / ucs) @ upper[mask],
                        0 * r[mask],
                        sp.diags(F / ucs) @ (upper - r)[mask],
                    ],
                    format="csr",
                )
                matrices.append(
                    -triplet[np.arange(count_hb * 3).reshape(3, -1).T.ravel()]
                )
                rhs.append(
                    np.column_stack(
                        [hb_s, np.ones(count_hb), np.zeros(count_hb)]
                    ).ravel()
                )
                cones.extend(cl.PowerConeT(a) for a in exponent)
            if not mask.all():
                matrices.append((plus @ upper - minus @ r)[~mask])
                rhs.append(k[~mask])
                cones.append(cl.NonnegativeConeT(n - count_hb))
        for sign in (1, -1):
            a = r if sign == 1 else sp.diags((1 - s) / (1 + s)) @ r
            if sign < 0 and double:
                # Shift the upper admissible bound for a signed margin.
                # At zero margin this is the unmodified rock cone.
                a = upper
                if reserve:
                    a = upper - sp.diags(np.where(mask, 2.0, 2 / (1 + s))) @ slack
            elif sign < 0 and reserve:
                a = a - sp.diags(2 / (1 + s)) @ slack
            block(
                [
                    sign * (X[j] - a) if j < 3 else sign * root * X[j]
                    for j in [0, 3, 1, 5, 4, 2]
                ],
                cl.PSDTriangleConeT,
            )
            if sign < 0 and not double:
                rhs[-1] = np.outer(k / (1 + s), [1, 0, 1, 0, 0, 1]).ravel()
    if tension is not None:
        cap = np.broadcast_to(tension, (n,))
        if np.any(cap < 0) or not np.isfinite(cap).all():
            raise ValueError("Invalid tensile strength")
        if d == 6:
            block(
                [-X[j] - slack if j < 3 else -root * X[j] for j in [0, 3, 1, 5, 4, 2]],
                cl.PSDTriangleConeT,
            )
            rhs[-1] = np.outer(cap, [1, 0, 1, 0, 0, 1]).ravel()
        else:
            positive(avg + r + margin * 0.5, cap)
            if d == 4:
                positive(X[3], cap)
    for normal, cj, pj in planes:
        normal = np.broadcast_to(np.asarray(normal, float), (n, 3))
        cj, pj, _ = np.broadcast_arrays(cj, pj, np.zeros(n))
        if (
            d != 6
            or not np.allclose(np.linalg.norm(normal, axis=1), 1)
            or not np.isfinite([cj, pj]).all()
            or np.any(cj < 0)
            or np.any((pj < 0) | (pj >= 90))
        ):
            raise ValueError("Specify unit 3D normals and valid plane strengths")
        a, b, g = [sp.diags(x) for x in normal.T]
        traction = [
            a @ X[0] + b @ X[3] + g @ X[5],
            a @ X[3] + b @ X[1] + g @ X[4],
            a @ X[5] + b @ X[4] + g @ X[2],
        ]
        unit = np.eye(3)[np.argmin(abs(normal), axis=1)]
        e = np.cross(unit, normal)
        e /= np.linalg.norm(e, axis=1)[:, None]

        def project(vec, traction=traction):
            return sum(sp.diags(v) @ t for v, t in zip(vec.T, traction))

        block(
            [
                -sp.diags(np.tan(np.radians(pj))) @ project(normal)
                - (slack if reserve else 0),
                project(e),
                project(np.cross(normal, e)),
            ],
            cl.SecondOrderConeT,
        )
        rhs[-1][::3] = cj
    options = cl.DefaultSettings()
    options.verbose = False
    options.max_threads = 1
    q = np.zeros(nv)
    q[-1] = -1
    problem = (
        sp.csc_matrix((nv, nv)),
        q,
        sp.vstack(matrices, format="csc"),
        np.concatenate(rhs),
        cones,
    )
    result = cl.DefaultSolver(*problem, options).solve()
    if retry_scaling and str(result.status) in (
        "NumericalError",
        "InsufficientProgress",
        "MaxIterations",
    ):
        # Refined face constraints can be almost dependent. Change only
        # linear-system regularization and scaling, not feasibility tolerances.
        options.equilibrate_max_iter = 30
        options.static_regularization_constant = 1.0e-6
        options.iterative_refinement_max_iter = 20
        result = cl.DefaultSolver(*problem, options).solve()
    if str(result.status) == "DualInfeasible":
        raise UnboundedLoad("Unbounded static load multiplier")
    if (
        str(result.status) not in ("Solved", "AlmostSolved")
        or max(result.r_prim, result.r_dual) > 1e-5
    ):
        raise ArithmeticError(f"Limit equilibrium: {result.status}")
    v = np.array(result.z[: len(live)])
    if not reserve:
        v /= live @ v
    return {
        "multiplier": result.x[-1],
        "velocity": v,
        "interaction": np.asarray(result.x[n * h : -1]),
        "stress": (T @ result.x).reshape(n, d),
        "strain": (B @ v).reshape(n, d),
        "residual": max(result.r_prim, result.r_dual),
    }


def limit3d(
    mesh,
    fixed,
    c,
    phi,
    dead,
    live,
    pressure=0.0,
    planes=(),
    frames=None,
    tension=None,
    margin=False,
    rock=None,
    rock_mask=None,
    cables=(),
    retry_scaling=False,
):
    """Full tetrahedral limit analysis with joint sets.

    rock=(ucs,mb,s,a,F) accepts scalars or cell arrays. An optional Boolean
    rock_mask selects rock cells. Other cells retain the specified MC strength.
    """
    free = np.flatnonzero(~np.asarray(fixed, bool).ravel())
    nq = len(mesh.L)
    ids = np.repeat(mesh.dofs, 6 * nq, axis=0)
    B = sp.csr_matrix(
        (mesh.B.ravel(), ids.ravel(), np.arange(len(ids) + 1) * ids.shape[1]),
        shape=(len(ids), mesh.ndof),
    )

    if frames is not None:
        # The columns are local support axes in global coordinates.
        frames = np.asarray(frames, float)
        if frames.shape != (len(mesh.xyz), 3, 3) or not np.allclose(
            frames.transpose(0, 2, 1) @ frames, np.eye(3)
        ):
            raise ValueError("Supply an orthonormal frame at each node")
        T = sp.block_diag(list(frames), format="csr")
        B = B @ T
        dead = T.T @ dead.ravel()
        live = T.T @ live.ravel()

    def expand(x):
        return np.repeat(np.broadcast_to(x, mesh.volume.shape), nq)

    L = np.cbrt(mesh.volume.mean()) if margin else 1.0
    S = (
        max(float(np.max(c)), float(np.max(np.abs(live))) / L**2, 1.0e-12)
        if margin
        else 1.0
    )
    interaction = None
    if len(cables):
        from fem3d_capacity import cables_map

        G, C, bounds = cables_map(mesh.xyz, cables)
        if frames is not None:
            G = T.T @ G
        interaction = (G[free], C, bounds / (S * L**2))
    result = solve_cones(
        B[:, free] * L,
        expand(mesh.volume / nq) / L**3,
        expand(c) / S,
        expand(phi),
        dead.ravel()[free] / (S * L**2),
        live.ravel()[free] / (S * L**2),
        expand(pressure) / S,
        planes=[
            (
                np.repeat(np.broadcast_to(normal, (len(mesh.volume), 3)), nq, axis=0),
                expand(cj) / S,
                expand(pj),
            )
            for normal, cj, pj in planes
        ],
        tension=expand(tension) / S if tension is not None else None,
        reserve=margin,
        interaction=interaction,
        retry_scaling=retry_scaling,
        rock=None
        if rock is None
        else (expand(rock[0]) / S, *(expand(x) for x in rock[1:])),
        rock_mask=None if rock_mask is None else expand(rock_mask),
    )
    if margin:
        result["reserve"] = result.pop("multiplier") * S
        result["stress"] *= S
        result["interaction"] *= S * L**2
        result["velocity"] *= L
    v = np.zeros(mesh.ndof)
    v[free] = result["velocity"]
    if frames is not None:
        v = T @ v
    result["velocity"] = v.reshape(-1, 3)
    return result


def section(vertices, triangles, axis=False, *, connectivity=None):
    """Quadratic section with planar or axisymmetric kinematics and three stress points."""
    p = np.asarray(vertices, float)
    t = np.asarray(triangles, int)
    edges, idx = np.unique(
        np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)),
        axis=0,
        return_inverse=True,
    )
    nodes = np.vstack((p, p[edges].mean(1)))
    cells = np.column_stack((t, len(p) + idx.reshape(-1, 3)))
    if connectivity is not None:
        cells = np.asarray(connectivity)
        if (
            cells.shape != (len(t), 6)
            or cells.dtype.kind not in "iu"
            or cells.min() < 0
            or cells.max() >= len(p)
            or not np.array_equal(cells[:, :3], t)
            or not np.allclose(p[cells[:, 3:]], p[edges].mean(1)[idx.reshape(-1, 3)])
        ):
            raise ValueError("Check straight-sided six-node connectivity")
        nodes = p
    J = p[t[:, 1:]] - p[t[:, :1]]
    g = np.linalg.inv(J).transpose(0, 2, 1)
    g = np.concatenate([-g.sum(1, keepdims=True), g], 1)
    L = np.eye(3) / 2 + 1 / 6
    a, b = np.array([0, 1, 2]), np.array([1, 2, 0])
    N = np.column_stack((L * (2 * L - 1), 4 * L[:, a] * L[:, b]))
    G = np.concatenate(
        (
            (4 * L - 1)[None, :, :, None] * g[:, None],
            4 * (L[:, a, None] * g[:, None, b] + L[:, b, None] * g[:, None, a]),
        ),
        2,
    )
    pts = L @ p[t]
    d = 4 if axis else 3
    B = np.zeros((len(t), 3, d, 12))
    B[:, :, 0, ::2] = B[:, :, 2, 1::2] = G[:, :, :, 0]
    B[:, :, 1, 1::2] = B[:, :, 2, ::2] = G[:, :, :, 1]
    w = np.repeat(abs(np.linalg.det(J)) / 6, 3)
    if axis:
        if np.min(p[:, 0]) < 0:
            raise ValueError("Negative radius")
        B[:, :, 3, ::2] = N / pts[:, :, 0, None]
        w *= 2 * np.pi * pts[:, :, 0].ravel()
    ids = np.repeat(
        (2 * cells[:, :, None] + np.arange(2)).reshape(-1, 12), 3 * d, axis=0
    )
    M = sp.csr_matrix(
        (B.ravel(), ids.ravel(), np.arange(len(ids) + 1) * 12),
        shape=(len(ids), nodes.size),
    )
    H = sp.csr_matrix(
        (
            np.tile(N.ravel(), len(t)),
            np.repeat(cells, 3, axis=0).ravel(),
            np.arange(3 * len(t) + 1) * 6,
        ),
        shape=(3 * len(t), len(nodes)),
    )
    return nodes, pts.reshape(-1, 2), M, H, w


def footing(a, R, D, c, phi, gamma=0.0, axis=True, divisions=8, rough=False):
    """Smooth or rough rigid footing, half strip or disk, unit pressure multiplier."""

    def grade(end):
        return np.geomspace(0.1, end + 0.1, divisions + 1) - 0.1

    x = np.r_[a - grade(1)[::-1] * a, a + a * grade(R / a - 1)[1:]]
    z = -a * grade(D / a)
    p = np.array([(i, j) for i in x for j in z])
    i = np.arange(len(p)).reshape(len(x), len(z))[:-1, :-1].ravel()
    j = i + len(z)
    t = np.vstack([np.c_[i, i + 1, j], np.c_[j, i + 1, j + 1]])
    nodes, _, B, H, w = section(p, t, axis)
    x, z = nodes.T
    foot = np.isclose(z, 0) & (x <= a + 1e-8)
    fixed = np.isclose(z, -D) | np.isclose(x, R)
    free = np.column_stack(
        (~(fixed | np.isclose(x, 0) | (rough & foot)), ~(fixed | foot))
    ).ravel()
    P = sp.hstack(
        [
            sp.eye(nodes.size, format="csr")[:, free],
            sp.csr_matrix(np.c_[np.zeros(len(x)), -foot.astype(float)].reshape(-1, 1)),
        ],
        format="csr",
    )
    live = np.zeros(P.shape[1])
    live[-1] = np.pi * a * a if axis else a
    dead = P.T @ np.c_[np.zeros(len(x)), -gamma * (H.T @ w)].ravel()
    sol = solve_cones(B @ P, w, c, phi, dead, live)
    sol["velocity"] = (P @ sol["velocity"]).reshape(-1, 2)
    return sol


def reduction(check, tol=0.006, *, expand=False):
    """Bracket unity collapse load. Never classify numerical failure as collapse."""
    lo, hi = 0.4, 5.0
    if not 0 < tol < 0.1:
        raise ValueError("Invalid tolerance")

    def capacity(F):
        try:
            result = check(F)
            if "reserve" in result:
                return dict(result, multiplier=1 + result["reserve"])
            return result
        except UnboundedLoad:
            return {"multiplier": np.inf}

    if expand:
        # Start at design strength and expand only on the side containing the transition.
        lo = hi = 1.0
        a = b = capacity(lo)
        for _ in range(8):
            if a["multiplier"] < 1:
                hi, b = lo, a
                lo /= 1.5
                a = capacity(lo)
            elif b["multiplier"] >= 1:
                lo, a = hi, b
                hi *= 1.5
                b = capacity(hi)
            else:
                break
    else:
        a, b = capacity(lo), capacity(hi)
    if not expand and a["multiplier"] < 1:
        lo = 0.1
        a = capacity(lo)
    if not a["multiplier"] >= 1 > b["multiplier"]:
        raise ArithmeticError(
            f"Load multipliers {a['multiplier']} {b['multiplier']} do not bracket unity"
        )
    while hi - lo > tol:
        mid = (lo + hi) / 2
        sol = capacity(mid)
        if sol["multiplier"] >= 1:
            lo, a = mid, sol
        else:
            hi, b = mid, sol
    return {"lower": lo, "upper": hi, "stable": a, "unstable": b}


def section_ssr(
    surface,
    materials,
    base=0.0,
    layers=(),
    water=None,
    gw=9.81,
    kh=0,
    kv=0,
    load=None,
    density=12,
    cycles=1,
    axis=False,
    inclusion=None,
    plate=None,
    rock=None,
    ru=0.0,
    seam_divisions=1,
    retry_scaling=False,
):
    """Associated collapse of a plane or radial section, drainage via a piezometric line.
    Input boundaries run left to right, layers top down. Each material is (c,phi,gamma).
    Water above grade applies external hydrostatic pressure. Vertical step faces supported.
    inclusion=(polygon, material) overrides the background. plate=(x, length)
    imposes a bonded rigid vertical member. rock=(UCS, mb, s, a) replaces the
    Mohr-Coulomb strength for a homogeneous plane-strain section.
    """
    import triangle as tr

    surface = np.asarray(surface, float)
    if not 0 <= ru <= 1 or (ru and water is not None):
        raise ValueError("Specify either a piezometric line or ru in [0,1]")
    if len(materials) != 1 + len(layers) or np.any(np.diff(surface[:, 0]) < 0):
        raise ValueError("Check section layers")
    if rock is not None and (axis or len(materials) != 1 or inclusion is not None):
        raise ValueError("Rock requires a homogeneous plane strain section")
    left, right = surface[[0, -1], 0]
    polygon = np.vstack(([left, base], surface, [right, base]))
    polygon = np.unique(polygon, axis=0, return_index=True)[1]
    polygon = np.vstack(([left, base], surface, [right, base]))[sorted(polygon)]
    lines = [np.vstack([polygon, polygon[0]])]

    def interp(line, x):
        return np.interp(x, *np.array(line).T)

    if (
        not isinstance(seam_divisions, int)
        or seam_divisions < 1
        or (seam_divisions > 1 and inclusion is None)
    ):
        raise ValueError("Subdivide a paired inclusion using a positive integer")
    if inclusion is not None:
        from matplotlib.path import Path

        boundary, props = inclusion
        boundary = np.asarray(boundary, float)
        zone = Path(boundary)
        if seam_divisions > 1:
            # Matched banks run out on one side and back on the other.
            bank = (
                boundary[:-1] if np.array_equal(boundary[0], boundary[-1]) else boundary
            )
            if len(bank) < 4 or len(bank) % 2:
                raise ValueError(
                    "Supply equal station counts along opposing seam banks"
                )
            upper, lower = np.split(bank, 2)
            lower = lower[::-1]
            if np.any(np.linalg.norm(upper - lower, axis=1) == 0):
                raise ValueError("Zero seam thickness")
            for k in range(1, seam_divisions):
                guide = upper + (lower - upper) * (k / seam_divisions)
                if not zone.contains_points((guide[1:] + guide[:-1]) / 2).all():
                    raise ValueError("Crossing seam guide")
                lines.append(guide)
        lines.append(
            boundary
            if np.array_equal(boundary[0], boundary[-1])
            else np.vstack([boundary, boundary[0]])
        )
    if plate is not None:
        station, length = plate
        top = interp(surface, station)
        if axis or not left < station < right or not 0 < length < top - base:
            raise ValueError("Check embedded rigid plate dimensions")
        lines.append(np.array([[station, top], [station, top - length]]))
    for layer in layers:
        a = np.asarray(layer, float)
        if np.any(a[:, 1] < base - 1e-8) or np.any(
            a[:, 1] > interp(surface, a[:, 0]) + 1e-6
        ):
            raise ValueError("Layer outside section")
        lines.append(a)
    verts = np.vstack(lines)
    seg = []
    off = 0
    for line in lines:
        seg.extend((off + i, off + i + 1) for i in range(len(line) - 1))
        off += len(line)
    verts, ix = np.unique(verts, axis=0, return_inverse=True)
    seg = ix.ravel()[seg]
    area = ((right - left) / density) ** 2 / 2
    for level in range(cycles + 1):
        geom = tr.triangulate(
            {"vertices": verts, "segments": seg}, f"pq24a{area:.10f}Q"
        )
        v, t = geom["vertices"], geom["triangles"]
        nodes, pts, B, H, w = section(v, t, axis)
        x, z = pts.T
        tags = (
            sum((z < interp(line, x)).astype(int) for line in layers)
            if layers
            else np.zeros(len(x), int)
        )
        c, phi, gamma = np.asarray(materials, float)[tags].T
        if inclusion is not None:
            inside = zone.contains_points(pts)
            c[inside], phi[inside], gamma[inside] = props
        X, Z = nodes.T
        bottom = np.isclose(Z, base)
        free = np.c_[
            ~(bottom | np.isclose(X, left) | np.isclose(X, right)), ~bottom
        ].ravel()
        wt = gamma * w
        force = np.c_[kh * (H.T @ wt), -(1 + kv) * (H.T @ wt)]
        if water is not None:
            pore = gw * np.maximum(interp(water, x) - z, 0)
            force += (
                B.T
                @ ((pore * w)[:, None] * np.array([1, 1, 0] + [1] * int(axis))).ravel()
            ).reshape(-1, 2)
        if ru:
            if len(materials) != 1 or inclusion is not None:
                raise ValueError("ru requires a homogeneous section")
            pore = ru * gamma * np.maximum(interp(surface, x) - z, 0)
            force += (
                B.T
                @ ((pore * w)[:, None] * np.array([1, 1, 0] + [1] * int(axis))).ravel()
            ).reshape(-1, 2)
        if water is not None or load is not None:
            from fem_tractions import SectionBoundary

            boundary = SectionBoundary(v, t, axis)
            if water is not None:
                force += boundary.hydrostatic(water, gw)
            if load is not None:
                force += boundary.surcharge(*load)
        if plate is None:
            G = B[:, free]
            pattern = force.ravel()[free]
        else:
            tied = np.isclose(X, station, rtol=0, atol=1e-7) & (
                Z >= top - length - 1e-7
            )
            if tied.sum() < 3:
                raise ArithmeticError("Missing plate stations")
            # Bonded rigid translation and rotation. Plate forces have no prescribed cap.
            free[np.repeat(tied, 2)] = False
            modes = np.zeros((len(nodes), 2, 3))
            modes[tied, 0, 0] = 1
            modes[tied, 1, 1] = 1
            modes[tied, 0, 2] = Z[tied] - top
            P = sp.hstack(
                [
                    sp.eye(len(free), format="csr")[:, free],
                    sp.csr_matrix(modes.reshape(-1, 3)),
                ],
                format="csr",
            )
            G = B @ P
            pattern = P.T @ force.ravel()

        def trial(F, G=G, w=w, c=c, phi=phi, pattern=pattern, gamma=gamma, Z=Z):
            scale = max(gamma) * (max(Z) - base)
            L = right - left
            result = solve_cones(
                G,
                w / L,
                c / (F * scale),
                np.degrees(np.arctan(np.tan(np.radians(phi)) / F)),
                np.zeros_like(pattern),
                pattern / (scale * L),
                reserve=not axis and rock is None,
                retry_scaling=retry_scaling,
                rock=None if rock is None else (rock[0] / scale, *rock[1:], F),
            )
            if not axis and rock is None:
                result["reserve"] = result.pop("multiplier") * scale
                result["multiplier"] = 1 + result["reserve"] / scale
            result["stress"] *= scale
            return result

        res = reduction(trial)
        norm = np.linalg.norm(res["unstable"]["strain"], axis=1).reshape(-1, 3).mean(1)
        yield res, nodes, t, norm
        if level < cycles:
            ids = np.argsort(norm * np.sqrt(w.reshape(-1, 3).sum(1)))[
                -max(1, len(t) // 5) :
            ]
            verts = np.vstack([v, v[t[ids]].mean(1)])
            seg = geom["segments"]


def strength_reduction(
    mesh,
    fixed,
    c,
    phi,
    load,
    pressure=0.0,
    planes=(),
    tol=0.006,
    frames=None,
    tension=None,
    margin=False,
    rock=None,
    rock_mask=None,
    cables=(),
    *,
    nodal_pressure=None,
    point_pressure=None,
    dilation=None,
    retry_scaling=False,
):
    """Reduce matrix and plane strengths together. Scale pore and applied forces
    proportionally in each capacity solve so that unity tests the specified state.
    Optional dilation applies the Davis approximation to the MC matrix at each trial.
    Supply either constant pressure per cell or a continuous nodal_pressure
    field at mesh corners. The latter integrates pressure against the strain
    matrix at each Gauss point. Alternatively supply point_pressure in mesh.points order. Apply external reservoir tractions separately.
    """
    if (
        np.any(np.asarray(phi) < 0)
        or np.any(np.asarray(phi) >= 90)
        or any(
            np.any((np.asarray(p) < 0) | (np.asarray(p) >= 90)) for _, _, p in planes
        )
    ):
        raise ValueError("Invalid friction")
    if point_pressure is not None:
        p = np.asarray(point_pressure, float)
        if (
            nodal_pressure is not None
            or np.any(pressure)
            or p.shape != (len(mesh.points),)
            or not np.isfinite(p).all()
        ):
            raise ValueError(
                "Supply one finite pore pressure per integration point only"
            )
        p = p.reshape(-1, len(mesh.L))
    elif nodal_pressure is not None:
        h = np.asarray(nodal_pressure, float)
        if (
            np.any(pressure)
            or h.shape != (len(mesh.vertices),)
            or not np.isfinite(h).all()
        ):
            raise ValueError(
                "Use either cell pressures or a finite corner pressure field"
            )
        p = h[mesh.corners] @ mesh.L.T
    else:
        p = np.broadcast_to(pressure, mesh.volume.shape)
    forces = np.array(load, dtype=float, order="C")
    local = np.einsum(
        "eqij,e->ej" if p.ndim == 1 else "eqij,eq->ej",
        mesh.B.reshape(len(p), len(mesh.L), 6, -1)[:, :, :3, :],
        p * mesh.volume / len(mesh.L)
        if p.ndim == 1
        else p * mesh.volume[:, None] / len(mesh.L),
    )
    np.add.at(forces.reshape(-1), mesh.dofs, local)

    def check(F):
        def angle(a):
            return np.degrees(np.arctan(np.tan(np.radians(a)) / F))

        strength, friction = np.asarray(c) / F, angle(phi)
        if dilation is not None:
            if rock is not None:
                raise ValueError("Davis approximation requires Mohr-Coulomb matrix")
            strength, friction = equivalent_associated(c, phi, dilation, F)
        joints = [(n, np.asarray(s) / F, angle(a)) for n, s, a in planes]
        return limit3d(
            mesh,
            fixed,
            strength,
            friction,
            np.zeros_like(forces),
            forces,
            planes=joints,
            cables=cables,
            rock=None if rock is None else (*rock, F),
            rock_mask=rock_mask,
            frames=frames,
            margin=margin,
            retry_scaling=retry_scaling,
            tension=None if tension is None else np.asarray(tension) / F,
        )

    bracket = reduction(check, tol, expand=rock is not None)
    if margin:
        for key in ("stable", "unstable"):
            bracket[key].pop("multiplier")
    return bracket


def refine_tetrahedra(mesh, indicator, fraction=0.15):
    """Bisect marked longest edges across their entire incident star.
    Returns a conforming mesh and parent cell IDs. Rebuild BCs on the new mesh.
    """
    from fem3d_mesh import Mesh

    score = np.asarray(indicator, float)
    if (
        score.shape != mesh.volume.shape
        or not np.isfinite(score).all()
        or not 0 < fraction <= 1
    ):
        raise ValueError(
            "Supply one finite indicator per element and fraction in (0,1]"
        )
    marked = np.argsort(-score)[: int(np.ceil(len(score) * fraction))]
    i, j = np.triu_indices(4, 1)
    cells = mesh.corners[marked]
    length = np.linalg.norm(
        mesh.vertices[cells[:, i]] - mesh.vertices[cells[:, j]], axis=-1
    )
    h = length.argmax(1)
    edges = np.unique(
        np.sort(
            np.c_[cells[np.arange(len(h)), i[h]], cells[np.arange(len(h)), j[h]]],
            axis=1,
        ),
        axis=0,
    )
    xyz = list(mesh.vertices)
    children = mesh.corners.tolist()
    parent = list(range(len(children)))
    stars = [set() for _ in xyz]
    for k, row in enumerate(children):
        for node in row:
            stars[node].add(k)
    for a, b in edges:
        mid = len(xyz)
        xyz.append((xyz[a] + xyz[b]) / 2)
        stars.append(set())
        for k in sorted(stars[a] & stars[b]):
            row = children[k]
            other = row.copy()
            row[row.index(a)] = mid
            other[other.index(b)] = mid
            stars[a].remove(k)
            stars[mid].add(k)
            for node in other:
                stars[node].add(len(children))
            children.append(other)
            parent.append(parent[k])
    return Mesh(xyz, children, mesh.order), np.asarray(parent)


def equivalent_associated(cohesion, friction, dilation, factor=1.0):
    """Davis equivalent associated parameters at the trial strength.

    Reduce c and tan(phi) first. Limit psi to the mobilized friction.
    The transformation matches dissipation on a single shear plane.
    This is a sensitivity estimate, not a nonassociated return map or
    a bound on collapse for a general stress path. Angles in degrees.
    """
    c, phi, psi, f = np.broadcast_arrays(cohesion, friction, dilation, factor)
    if not np.isfinite([c, phi, psi, f]).all() or np.any(
        (c < 0) | (psi < 0) | (psi > phi) | (phi >= 90) | (f <= 0)
    ):
        raise ValueError("Check cohesion, friction, dilation and strength factor")
    reduced = np.arctan(np.tan(np.deg2rad(phi)) / f)
    flow = np.minimum(np.deg2rad(psi), reduced)
    beta = np.cos(reduced) * np.cos(flow) / (1 - np.sin(reduced) * np.sin(flow))
    return beta * c / f, np.rad2deg(np.arctan(beta * np.tan(reduced)))


def localized_reduction(mesh, build, *, levels=2, fraction=0.12):
    """Refine zones of high integrated deviatoric strain rate in a collapse mode.

    build(mesh, original_cell_ids) must rebuild loads and supports on each mesh.
    Participation is effective shearing volume divided by domain volume.
    """
    if not isinstance(levels, int) or levels < 1 or not 0 < fraction <= 1:
        raise ValueError("Check refinement levels and marked fraction")
    parent = np.arange(len(mesh.volume))
    for level in range(levels):
        result = strength_reduction(mesh, **build(mesh, parent))
        e = result["unstable"]["strain"].reshape(len(parent), -1, 6).copy()
        e[:, :, :3] -= e[:, :, :3].mean(2, keepdims=True)
        rate = np.sqrt(
            (e[:, :, :3] ** 2).sum(2) + 0.5 * (e[:, :, 3:] ** 2).sum(2)
        ).mean(1)
        indicator = mesh.volume * rate
        if not np.isfinite(indicator).all() or indicator.sum() <= 0:
            raise ArithmeticError("No finite shear mechanism")
        result.update(
            cells=len(parent),
            participation=indicator.sum() ** 2
            / (mesh.volume.sum() * (indicator @ rate)),
            centroid=indicator @ mesh.vertices[mesh.corners].mean(1) / indicator.sum(),
        )
        yield result
        if level + 1 < levels:
            mesh, ids = refine_tetrahedra(mesh, indicator, fraction)
            parent = parent[ids]
