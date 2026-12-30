"""Incremental constitutive laws, continuation and discontinuous tetrahedral meshes."""

import numpy as np
from scipy import sparse as sp

from fem3d_mesh import Mesh


class DuncanChang:
    """Hyperbolic tangent. Optional midpoint integration for nonlinear elastic paths."""

    def __init__(self, stress, spec, history):
        if spec.get("integration", "start") not in (
            "start",
            "midpoint",
            "predictor",
        ) or (
            spec.get("integration") in ("midpoint", "predictor")
            and (
                spec.get("plastic", True)
                or not 0 < spec.get("reversal_band", 0.05) <= 1
                or not spec.get("pressure_floor", 0.01) > 0
            )
        ):
            raise ValueError(
                "Midpoint requires nonlinear elasticity, a positive pressure floor and reversal band"
            )
        self.spec = spec
        self.history = np.zeros((len(stress), 1)) if history is None else history.copy()
        self.refresh(stress)
        if spec.get("integration") == "predictor":
            if "_predicted" not in spec:
                raise ValueError("Use duncan_step to calculate predicted stresses")
            trial = spec["_predicted"]
            de = np.linalg.solve(self.D, (trial - stress)[..., None])[..., 0]
            self.D = self._midpoint(stress, de, frozen=True)

    def refresh(self, stress):
        from fem3d import tensor
        from mohr_coulomb import MohrCoulomb

        p = self.spec
        a = p["p_ref"]
        nu = p["nu"]
        if (
            min(p["K"], a, p.get("Kur", p["K"])) <= 0
            or not 0 < p["rf"] <= 1
            or not 0 <= nu < 0.5
        ):
            raise ValueError("Invalid Duncan-Chang parameters")
        x = np.linalg.eigvalsh(tensor(stress))
        q = x[:, 2] - x[:, 0]
        minor = np.maximum(-x[:, 2], a * p.get("pressure_floor", 0.01))
        phi = np.radians(p["phi"])
        strength = 2 * (p["c"] * np.cos(phi) + minor * np.sin(phi)) / (1 - np.sin(phi))
        if min(strength) <= 0:
            raise ValueError("Positive shear strength required")
        level = np.minimum(1, q / strength)
        # Stress-state parameter for unloading/reloading. At equal mobilization
        # rising confinement is primary loading. Zero preserves ratio-only history.
        exponent = p.get("state_exponent", 0.0)
        if not 0 <= exponent <= 1:
            raise ValueError("Confinement exponent must be between zero and one")
        # Apply the stiffness floor to E independently from the path index.
        # Beyond peak, clipping the latter too could misidentify continuing
        # shearing at falling confinement as unloading.
        path = q / strength if p.get("full_path", False) else level
        state = path * (minor / a) ** exponent
        K = np.where(
            state + 1e-8 < self.history[:, 0],
            p.get("Kur", p["K"]),
            p["K"] * (1 - p["rf"] * level) ** 2,
        )
        E = K * a * (minor / a) ** p["n"]
        self.history[:, 0] = np.maximum(self.history[:, 0], state)
        self.D = (
            E[:, None, None]
            / (1 + nu)
            * (
                np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
                + nu / (1 - 2 * nu) * np.outer([1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0])
            )
        )
        # Optional linear inclusions in an otherwise nonlinear elastic specimen.
        # A zero modulus selects the sand tangent. All zones share nu here.
        if not p.get("plastic", True):
            inclusion = np.broadcast_to(p.get("elastic_E", 0.0), E.shape)
            if np.any(inclusion < 0) or not np.isfinite(inclusion).all():
                raise ValueError("Invalid inclusion modulus")
            mask = inclusion > 0
            self.D[mask] *= (inclusion[mask] / E[mask])[:, None, None]
            self.law = None
            return
        if "elastic_E" in p:
            raise ValueError("Linear inclusions require nonlinear elastic mode")
        self.law = MohrCoulomb(
            E,
            np.full_like(E, nu),
            p["phi"],
            p["c"],
            dilation=p.get("dilation", 0),
            tension=p.get("tension", 0),
        )

    def _midpoint(self, stress, de, *, frozen=False):
        """Explicit RK2 with spectral derivative and a smooth reversal band.

        Use a secant approximation across the unloading transition. Within
        reversal_band of the committed peak, blend in the stiffer branch.
        The predictor uses the frozen startup tangent. Trial evaluations
        must not ratchet the committed maximum during Newton iterations.
        """
        from fem3d import A, B, tensor

        p = self.spec
        inc = np.einsum("nij,nj->ni", self.D, de)
        x, V = np.linalg.eigh(tensor(stress + 0.5 * inc))

        def projector(j):
            v = V[:, :, j]
            return v[:, A] * v[:, B] * [1, 1, 1, 2, 2, 2]

        a = p["p_ref"]
        floor = a * p.get("pressure_floor", 0.01)
        minor = np.maximum(-x[:, 2], floor)
        dminor = -projector(2) * (-x[:, 2] > floor)[:, None]
        theta = np.radians(p["phi"])
        k = 2 * np.sin(theta) / (1 - np.sin(theta))
        strength = 2 * p["c"] * np.cos(theta) / (1 - np.sin(theta)) + k * minor
        raw = (x[:, 2] - x[:, 0]) / strength
        level = np.minimum(1, raw)
        dl = (projector(2) - projector(0) - dminor * (raw * k)[:, None]) * (
            (raw < 1) / strength
        )[:, None]
        width = p.get("reversal_band", 0.05)
        exponent = p.get("state_exponent", 0.0)
        factor = (minor / a) ** exponent
        path = level
        dpath = dl
        if p.get("full_path", False):
            path = raw
            dpath = (
                projector(2) - projector(0) - dminor * (raw * k)[:, None]
            ) / strength[:, None]
        dstate = factor[:, None] * (dpath + dminor * (path * exponent / minor)[:, None])
        t = np.clip((self.history[:, 0] - path * factor) / width, 0, 1)
        unload = t * t * (3 - 2 * t)
        load = p["K"] * (1 - p["rf"] * level) ** 2
        reload = p.get("Kur", p["K"])
        K = load + (reload - load) * unload
        dK = (
            dl * (-2 * p["rf"] * p["K"] * (1 - p["rf"] * level) * (1 - unload))[:, None]
            - dstate * ((reload - load) * 6 * t * (1 - t) / width)[:, None]
        )
        base = a * (minor / a) ** p["n"]
        dE = base[:, None] * (dK + dminor * (K * p["n"] / minor)[:, None])
        E = base * K
        inclusion = np.broadcast_to(p.get("elastic_E", 0), E.shape)
        E = np.where(inclusion > 0, inclusion, E)
        dE[inclusion > 0] = 0
        nu = p["nu"]
        unit = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
        unit[:3, :3] += nu / (1 - 2 * nu)
        unit /= 1 + nu
        if frozen:
            return E[:, None, None] * unit
        direction = de @ unit.T
        gradient = 0.5 * np.einsum("ni,nij->nj", dE, self.D)
        tangent = E[:, None, None] * unit + direction[:, :, None] * gradient[:, None, :]
        return stress + E[:, None] * direction, tangent, np.zeros(len(stress))

    def update(self, stress, de):
        from fem3d import constitutive

        if self.spec.get("integration") == "midpoint":
            return self._midpoint(stress, de)

        trial = stress + np.einsum("nij,nj->ni", self.D, de)
        if self.law is None:
            return trial, self.D, np.zeros(len(trial))
        return constitutive(trial, self.D, self.law)

    def commit(self, stress, de):
        self.refresh(self.update(stress, de)[0])


def continue_path(solid, fixed, targets, loading, *, initial=None, max_cuts=8, **opts):
    """loading(t) returns solve keywords including load. Bisect failed steps, commit only accepted ones."""
    last = 0.0
    state = initial
    for end in targets:
        if not last < end < np.inf:
            raise ValueError("Use increasing positive path parameters")
        stack = [(end, 0)]
        while stack:
            t, depth = stack.pop()
            try:
                r = solid.solve(fixed=fixed, previous=state, **loading(t), **opts)
            except ArithmeticError:
                if depth >= max_cuts:
                    raise
                stack.extend([(t, depth + 1), (0.5 * (last + t), depth + 1)])
                continue
            state = r
            last = t
            yield t, state


def split_network(mesh, faces):
    """Separate tetrahedral node stars across an arbitrary set of interior triangular facets.
    Keep crack tips continuous where a path of uncut faces still connects the cells.
    """
    f = np.sort(np.asarray(faces, int), axis=1)
    if mesh.order != 1 or f.shape[1] != 3:
        raise ValueError("Use T4 and triangular faces")
    cells = mesh.corners
    all_faces = np.sort(
        cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1
    )
    unique, ids, counts = np.unique(
        np.vstack([all_faces, f]), axis=0, return_inverse=True, return_counts=True
    )
    ids = ids.ravel()
    selected = ids[len(all_faces) :]
    if np.any(counts[selected] != 3) or len(np.unique(selected)) != len(f):
        raise ValueError("Require unique interior faces")
    ids = ids[: len(all_faces)]
    order = np.argsort(ids)
    i = np.flatnonzero(np.diff(ids[order]) == 0)

    def local(index):
        owner = order[index] // 4
        verts = unique[ids[order[index]]]
        return 4 * owner[:, None] + (cells[owner, None, :] == verts[:, :, None]).argmax(
            2
        )

    a, b = local(i), local(i + 1)
    cut = np.isin(ids[order[i]], selected)
    graph = sp.csr_matrix(
        (np.ones(a[~cut].size), (a[~cut].ravel(), b[~cut].ravel())),
        shape=(cells.size, cells.size),
    )
    _, labels = sp.csgraph.connected_components(graph, directed=False)
    xyz = np.empty((labels.max() + 1, 3))
    xyz[labels] = mesh.vertices[cells.ravel()]
    return Mesh(xyz, labels.reshape(-1, 4), 1), labels[a[cut]], labels[b[cut]]


def joint_stiffness(mesh, left, right, kn, kt):
    """Bonded initial tangent and mean traction operator, linear triangular interfaces."""
    if min(kn, kt) <= 0:
        raise ValueError("Positive interface stiffness required")
    a, b, c = mesh.xyz[left].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    n /= 2 * area[:, None]
    D = kt * np.eye(3) + (kn - kt) * n[:, :, None] * n[:, None, :]
    pairs = np.stack((left, right), axis=-1).reshape(-1, 2)
    W = sp.csr_matrix(
        (
            np.tile([-1.0, 1.0], len(pairs)),
            pairs.ravel(),
            2 * np.arange(len(pairs) + 1),
        ),
        shape=(len(pairs), len(mesh.xyz)),
    )
    P = sp.kron(W, sp.eye(3), format="csr")
    mass = (np.eye(3) + 1) / 12
    weights = sp.kron(sp.diags(area), mass, format="csr")

    def tractions(u):
        jump = (P @ u.ravel()).reshape(-1, 3, 3).mean(1)
        r = np.einsum("nij,nj->ni", D, jump)
        normal = (r * n).sum(1)
        return normal, np.linalg.norm(r - normal[:, None] * n, axis=1)

    return P.T @ sp.kron(weights, sp.eye(3)) @ sp.bsr_matrix(
        (np.repeat(D, 3, axis=0), np.arange(len(pairs)), np.arange(len(pairs) + 1)),
        shape=(P.shape[0],) * 2,
    ) @ P, tractions


class Link:
    """Capped 3-axis spring pair for a pile station, nail or prestressed tie.
    Local directions are orthonormal rows. Gap and plastic slips are in length units.
    Positive relative motion extends a spring. Use zero lower bound for a cable.
    """

    def __init__(
        self, mesh, nodes, axes, stiffness, lower, upper, prestress=0.0, gap=0.0
    ):
        self.mesh = mesh
        self.nodes = np.asarray(nodes)
        self.axes = np.atleast_2d(np.asarray(axes, float))
        n = len(self.axes)
        if (
            self.nodes.shape != (2,)
            or self.nodes.dtype.kind not in "iu"
            or min(nodes) < 0
            or max(nodes) >= len(mesh.xyz)
            or nodes[0] == nodes[1]
            or self.axes.shape != (n, 3)
            or not np.allclose(self.axes @ self.axes.T, np.eye(n))
        ):
            raise ValueError("Check link connectivity and axes")
        self.k, self.lo, self.hi, self.pre, self.gap = [
            np.broadcast_to(x, (n,)).astype(float)
            for x in (stiffness, lower, upper, prestress, gap)
        ]
        if (
            not np.isfinite([self.k, self.lo, self.hi, self.pre, self.gap]).all()
            or min(self.k) <= 0
            or np.any(self.lo > self.pre)
            or np.any(self.hi < self.pre)
            or min(self.gap) < 0
        ):
            raise ValueError("Invalid link properties")
        self.A = sp.csr_matrix(
            (
                np.c_[-self.axes, self.axes].ravel(),
                np.tile((3 * self.nodes[:, None] + np.arange(3)).ravel(), n),
                6 * np.arange(n + 1),
            ),
            shape=(n, mesh.ndof),
        )

    def evaluate(self, u, old=None):
        slip = np.zeros(len(self.axes)) if old is None else old["slip"].copy()
        d = self.A @ u.ravel() - slip
        motion = np.sign(d) * np.maximum(abs(d) - self.gap, 0)
        trial = self.k * motion + self.pre
        f = np.clip(trial, self.lo, self.hi)
        # A unilateral gap opens reversibly. Only yielding in a resisted direction accumulates slip.
        yielding = ((trial > self.hi) & (self.hi > 0)) | (
            (trial < self.lo) & (self.lo < 0)
        )
        slip[yielding] += (trial - f)[yielding] / self.k[yielding]
        tangent = self.k * (
            (trial >= self.lo) & (trial <= self.hi) & (abs(d) >= self.gap)
        )
        return (
            self.A.T @ f,
            self.A.T @ sp.diags(tangent) @ self.A,
            {"slip": slip, "force": f},
        )


def free_field(solid, faces, g, dt, acceleration):
    """Horizontally layered, undamped SH column, rigid base. Input acceleration along x.
    Return relative velocities and side tractions consistent with earthquake's free_field callback.
    """
    from fem3d import factor

    m = solid.mesh
    faces = np.asarray(faces, bool)
    acc = np.asarray(acceleration, float)
    h = np.unique(m.vertices[:, 2])
    if (
        faces.shape != (len(m.faces),)
        or not faces.any()
        or dt <= 0
        or g <= 0
        or acc.ndim != 1
        or not len(acc)
        or acc[0] != 0
        or not np.isfinite(acc).all()
    ):
        raise ValueError("Check free field input")
    a, b, c = m.vertices[m.faces[faces]].transpose(1, 0, 2)
    N = np.cross(b - a, c - a) / 2
    owner = m.owner[faces]
    N *= np.sign((N * (a - m.vertices[m.corners[owner]].mean(1))).sum(1))[:, None]
    if not np.allclose(N[:, 2], 0):
        raise ValueError("Vertical sides required")
    ids = m.face_nodes(m.faces[faces])[:, -3:]
    ind = np.searchsorted(h, m.vertices[m.corners, 2].min(1))
    if not np.allclose(h[ind + 1], m.vertices[m.corners, 2].max(1)):
        raise ValueError("Use aligned horizontal layers")
    dz = np.diff(h)

    def layer(x):
        vals = np.bincount(ind, x * m.volume) / np.bincount(ind, m.volume)
        if not np.allclose(x, vals[ind]):
            raise ValueError("Free field requires horizontal uniformity")
        return vals

    G = layer(solid.E / (2 + 2 * solid.nu))
    rho = layer(solid.gamma / g)
    if min(rho) <= 0:
        raise ValueError("Positive mass required")
    mass = rho * dz / 2
    M = np.r_[mass, 0] + np.r_[0, mass]
    K = sp.diags(
        [-(G / dz), np.r_[G / dz, 0] + np.r_[0, G / dz], -(G / dz)],
        [-1, 0, 1],
        format="csr",
    )
    solve = factor((sp.diags(M) + dt**2 / 4 * K).tocsr()[1:, 1:])
    u = np.zeros((len(acc), len(h)))
    v = np.zeros_like(u)
    aa = np.zeros(len(h))
    for i in range(1, len(acc)):
        trial = u[i - 1] + dt * v[i - 1] + dt * dt / 4 * aa
        next_a = np.r_[0, solve((-M * acc[i] - K @ trial)[1:])]
        v[i] = v[i - 1] + dt / 2 * (aa + next_a)
        u[i] = trial + dt * dt / 4 * next_a
        aa = next_a

    def sample(t):
        j = round(t / dt)
        if not 0 <= j < len(acc) or not np.isclose(j * dt, t):
            raise ValueError("Free field sampled outside history")
        vel = np.zeros_like(m.xyz)
        vel[:, 0] = np.interp(m.xyz[:, 2], h, v[j])
        f = np.zeros_like(vel)
        shear = (G * np.diff(u[j]) / dz)[ind[owner]]
        np.add.at(f[:, 2], ids, (N[:, 0] * shear / 3)[:, None])
        return vel, f

    return sample


class DirectShear:
    """Displacement-softening direct shear point with accumulated slip memory."""

    def __init__(
        self, k, c, phi, residual_c, residual_phi, slip_limit, hyperbolic=False
    ):
        if (
            k <= 0
            or min(c, residual_c, slip_limit, phi, residual_phi) < 0
            or max(phi, residual_phi) >= 90
            or residual_c > c
            or residual_phi > phi
        ):
            raise ValueError("Check shear data")
        self.k = k
        self.c = np.array([c, residual_c])
        self.mu = np.tan(np.radians([phi, residual_phi]))
        self.limit = slip_limit
        self.hyperbolic = hyperbolic
        self.slip = self.total = 0.0

    def advance(self, pressure, u):
        if pressure < 0 or not np.isfinite([u, pressure]).all():
            raise ValueError("Use nonnegative normal pressure")
        f = pressure * self.mu
        caps = (
            np.divide(f * self.c, f + self.c, out=np.zeros(2), where=f + self.c > 0)
            if self.hyperbolic
            else f + self.c
        )
        trial = self.k * (u - self.slip)
        strength = (
            np.interp(self.total, [0, self.limit], caps)
            if self.limit
            else caps[int(self.total > 0)]
        )
        if abs(trial) <= strength:
            return trial
        soft = (caps[0] - caps[1]) / self.limit if self.limit else np.inf
        amount = (abs(trial) - caps[1]) / self.k
        if self.total < self.limit and soft < self.k:
            amount = min(amount, (abs(trial) - strength) / (self.k - soft))
        self.total += amount
        self.slip += np.sign(trial) * amount
        return trial - np.sign(trial) * self.k * amount


def miter_sweep(section, triangles, path, origin=0.0, order=1, spans=1):
    """Sweep XZ stations along a horizontal polyline with mitered corners.
    Positive section offsets point right along the path. Reject locally folded cells.
    The caller must check for intersections between distant segments.
    """
    from fem3d_mesh import Mesh

    p = np.asarray(path, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Supply a finite XY alignment")
    delta = np.diff(p, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if min(length) <= 0:
        raise ValueError("Duplicate path stations")
    direction = delta / length[:, None]
    n = direction[:, ::-1] * [1, -1]
    v = np.vstack((n[0], n[:-1] + n[1:], n[-1]))
    divisor = np.sum(v[1:] * n, axis=1)
    if min(divisor) < 1e-8:
        raise ValueError("Cannot reverse direction")
    v[1:] /= divisor[:, None]
    if not isinstance(spans, int) or spans < 1:
        raise ValueError("Specify positive spans per segment")
    stations = np.r_[0, np.cumsum(length)]
    samples = np.interp(
        np.linspace(0, len(length), len(length) * spans + 1),
        np.arange(len(p)),
        stations,
    )

    def interpolate(a):
        return np.column_stack([np.interp(samples, stations, col) for col in a.T])

    p, v = interpolate(p), interpolate(v)
    m = Mesh.sweep(section, triangles, samples, 1)
    x, y, z = m.vertices.T
    idx = np.searchsorted(np.unique(y), y)
    xy = p[idx] + (x - origin)[:, None] * v[idx]
    xyz = np.c_[xy, z]

    def det(points):
        a = points[m.corners]
        return np.linalg.det(a[:, 1:] - a[:, :1])

    if np.any(det(xyz) * det(m.vertices) <= 0):
        raise ValueError("Sweep folds at an inside corner")
    return Mesh(xyz, m.corners, order)


def arc_path(
    solid,
    fixed,
    pattern,
    step,
    count,
    *,
    scale=1.0,
    ties=(),
    previous=None,
    dead=None,
    max_cuts=6,
    max_iter=30,
    tol=1.0e-8,
):
    """Static updated-normal-plane continuation along dead + lambda * pattern.

    Arc coordinates are free displacements and scale times load multiplier. The
    augmented tangent permits falling loads. History starts at lambda zero and
    is advanced only at equilibrium. Constant pore pressure, active full mesh.
    """
    from fem3d import I, Result, constitutive, factor, material, tie_projection

    m = solid.mesh
    fixed = np.asarray(fixed, bool)
    pattern = np.asarray(pattern, float)
    dead = np.zeros_like(pattern) if dead is None else np.asarray(dead, float)
    if (
        fixed.shape != m.xyz.shape
        or pattern.shape != fixed.shape
        or dead.shape != fixed.shape
        or not np.isfinite([pattern, dead]).all()
        or not np.linalg.norm(pattern[~fixed])
        or not 0 < step < np.inf
        or not 0 < scale < np.inf
        or not 0 < tol < 1
        or count < 1
        or max_cuts < 0
        or max_iter < 1
    ):
        raise ValueError("Check path controls, load and restraints")
    duncan = solid.advanced is not None
    if (
        duncan
        and (
            solid.advanced["model"] != "duncan"
            or solid.advanced.get("integration") == "predictor"
        )
    ) or solid.contacts is not None:
        raise ValueError(
            "Use elastic, Mohr-Coulomb, Duncan-Chang or rock matrix and discrete members"
        )
    ties = tuple(ties)
    state = previous if previous is not None else solid.solve(dead, fixed, ties=ties)
    if (
        state.mesh is not m
        or not state.active.all()
        or len(state.pile_state) != len(solid.piles)
        or len(state.member_reference) != len(solid.piles)
        or not all(state.member_active)
    ):
        raise ValueError("Require matching full mesh and member history")
    projection = tie_projection(fixed, ties)
    direction = (projection.T @ pattern.ravel()) / scale
    if not np.linalg.norm(direction):
        raise ValueError("No work on independent degrees of freedom")
    law = (
        material(solid.advanced, state.effective, state.history, 0.0)
        if duncan
        else None
    )
    lam = 0.0
    alpha = np.repeat(solid.biot, solid.q)[:, None] * I

    def trial(state, delta, lam):
        du = (projection @ delta).reshape(pattern.shape)
        u = state.displacement + du
        stress = state.effective + np.einsum("nij,nj->ni", solid.D, solid.strain(du))
        D = solid.D
        dl = 0
        if duncan:
            stress, D, dl = law.update(state.effective, solid.strain(du))
        elif solid.law is not None:
            stress, D, dl = constitutive(stress, D, solid.law)
        residual = (
            solid._total_force(stress, state.pressure, alpha)
            + solid.barK @ u.ravel()
            - (dead + lam * pattern).ravel()
        )
        K = solid.stiffness(D)
        histories = []
        for member, old, ref in zip(
            solid.piles, state.pile_state, state.member_reference
        ):
            force, tangent, hist = member.evaluate(u - ref, old)
            residual += force
            K += tangent
            histories.append(hist)
        return projection.T @ K @ projection, residual, u, stress, dl, tuple(histories)

    K, r, *_ = trial(state, np.zeros(len(direction)), 0.0)
    if np.linalg.norm(projection.T @ r) > tol * max(1, np.linalg.norm(dead)):
        raise ValueError("Start must equilibrate dead load")
    secant = np.r_[factor(K)(direction), 1.0]
    radius = step
    for _ in range(count):
        normal = secant / np.linalg.norm(secant)
        for cut in range(max_cuts + 1):
            inc = radius * normal
            try:
                for it in range(max_iter + 1):
                    target = lam + inc[-1] / scale
                    K, r, u, stress, dl, hist = trial(state, inc[:-1], target)
                    error = np.linalg.norm(projection.T @ r) / max(
                        1.0, np.linalg.norm(dead + target * pattern)
                    )
                    gap = normal @ inc - radius
                    if (
                        error < tol
                        and abs(gap) < tol * radius
                        and np.linalg.norm(inc) <= 2 * radius
                    ):
                        break
                    if it == max_iter or not np.isfinite(error):
                        raise ArithmeticError("Arc correction failed")
                    J = sp.bmat(
                        [
                            [K, sp.csr_matrix(-direction[:, None])],
                            [
                                sp.csr_matrix(normal[None, :-1]),
                                sp.csr_matrix([[normal[-1]]]),
                            ],
                        ],
                        format="csc",
                    )
                    inc -= factor(J)(np.r_[projection.T @ r, gap])
                break
            except ArithmeticError:
                if cut == max_cuts:
                    raise
                radius /= 2
        # All rejected correctors used committed moduli. Update history
        # once, after both equilibrium and the arc constraint are satisfied.
        if duncan:
            law.commit(state.effective, solid.strain(u - state.displacement))
        state = Result(
            m,
            u,
            stress,
            state.pressure.copy(),
            r.reshape(u.shape),
            state.plastic + dl,
            state.active.copy(),
            error,
            it,
            history=law.history.copy() if duncan else None,
            pile_state=hist,
            member_active=state.member_active,
            member_reference=state.member_reference,
        )
        lam = target
        secant = inc
        yield lam, state
        radius = min(step, radius * 1.25)


class SofteningMC:
    """Mohr-Coulomb with a linear decay in equivalent plastic shear displacement.

    The increment is band width times sqrt(2 dev(ep):dev(ep)). A simple shear
    increment therefore contributes width times absolute engineering shear.
    Cohesion and tan(phi) soften together. Specify the band width normal to the
    expected localization plane for elongated elements.
    """

    def __init__(self, stress, spec, history):
        self.p = spec
        n = len(stress)
        self.history = np.zeros((n, 1)) if history is None else history.copy()
        if self.history.shape != (n, 1) or np.any(self.history < 0):
            raise ValueError("Invalid accumulated slip")
        self.E, self.nu, self.D, self.width = [
            spec[k] for k in ("_E", "_nu", "_D", "band_width")
        ]
        self.G = self.E / (2 * (1 + self.nu))
        self.end = spec["critical_slip"]
        if (
            not 0 < self.end < np.inf
            or not np.all(np.isfinite(self.width))
            or np.min(self.width) <= 0
            or not 0 <= spec["residual_c"] <= spec["c"] < np.inf
            or not 0 <= spec["residual_phi"] <= spec["phi"] < 90
        ):
            raise ValueError("Check peak and residual strengths, slip and band width")

    def response(self, trial, slip):
        from fem3d import constitutive
        from mohr_coulomb import MohrCoulomb

        p = self.p
        t = np.clip(slip / self.end, 0, 1)
        c = p["c"] * (1 - t) + t * p["residual_c"]
        a, b = np.tan(np.radians([p["phi"], p["residual_phi"]]))
        phi = np.degrees(np.arctan((1 - t) * a + t * b))
        law = MohrCoulomb(
            self.E, self.nu, phi, c, np.minimum(p["dilation"], phi), p["tension"]
        )
        return constitutive(trial.copy(), self.D, law)

    def integrate(self, stress, de, tangent):
        trial = stress + np.einsum("nij,nj->ni", self.D, de)
        old = self.history[:, 0]
        slip = old.copy()
        for _ in range(50):
            s, D, dl = self.response(trial, slip)
            dev = trial - s
            dev[:, :3] -= dev[:, :3].mean(1, keepdims=True)
            metric = dev * np.array([1, 1, 1, 2, 2, 2])
            norm = np.sqrt((metric * dev).sum(1))
            coeff = self.width / (np.sqrt(2) * self.G)
            current = old + coeff * norm
            if np.max(abs(current - slip)) < 1e-9 * self.end:
                break
            slip = current
        else:
            raise ArithmeticError(
                "Local softening iteration failed. Check band width and slip scale."
            )
        if tangent and np.any((norm > 0) & (slip < self.end)):
            # Implicit derivative of slip = old + coeff * norm(trial-s(slip)).
            h = self.end * 1.0e-6
            ds = (self.response(trial, slip + h)[0] - s) / h
            v = metric * (coeff / np.maximum(norm, 1e-30))[:, None]
            den = 1 + (v * ds).sum(1)
            if np.any(den <= 1.0e-8):
                raise ArithmeticError("Local snap-back exceeds slip resolution")
            dw = np.einsum("ni,nij->nj", v, self.D - D) / den[:, None]
            D = D + ds[:, :, None] * dw[:, None, :]
        return s, D, dl, current

    def update(self, stress, de):
        return self.integrate(stress, de, True)[:3]

    def commit(self, stress, de):
        self.history[:, 0] = self.integrate(stress, de, False)[3]


def adaptive_path(
    solid,
    fixed,
    targets,
    loading,
    *,
    initial=None,
    monitor=None,
    rtol=0.01,
    atol=1e-7,
    max_cuts=8,
    **options,
):
    """Equilibrium step doubling for rate-independent staged loads.

    Compare a full step with two half steps starting at the same converged
    state. Commit the two-half-step solution only. Errors are measured in
    the monitored response relative to the starting state. This controls
    local integration error, not global error or strength uncertainty.
    loading(t) must specify absolute phase inputs, continuous in t.
    """
    if not (
        0 < rtol < 1
        and 0 < atol < np.inf
        and isinstance(max_cuts, int)
        and max_cuts >= 0
    ):
        raise ValueError("Invalid path tolerance or subdivision limit")
    if monitor is None:
        monitor = lambda s: s.displacement

    def value(s):
        if s is None:
            return 0.0
        x = np.asarray(monitor(s), float).ravel()
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Nonfinite or empty monitor")
        return x

    def step(prev, t):
        kw = loading(t)
        if {"days", "steps", "previous", "initial", "_extra"} & (
            kw.keys() | options.keys()
        ):
            raise ValueError(
                "Provide rate-independent phase loads without integration controls"
            )
        return solid.solve(fixed=fixed, previous=prev, **kw, **options)

    last = 0.0
    origin = value(initial)
    state = initial
    for end in targets:
        if not last < end < np.inf:
            raise ValueError("Require increasing positive path parameters")
        pending = [(end, 0, None)]
        rejected = steps = 0
        worst = 0.0
        while pending:
            t, depth, coarse = pending.pop()
            mid = (t + last) * 0.5
            if not last < mid < t:
                raise ArithmeticError("Step length underflow")
            half = None
            try:
                if coarse is None:
                    coarse = step(state, t)
                half = step(state, mid)
                fine = step(half, t)
                a, b = value(coarse), value(fine)
                if a.shape != b.shape:
                    raise ValueError("Variable monitor size")
                norm = np.linalg.norm(a - b) / (
                    np.sqrt(len(a)) * atol + rtol * np.linalg.norm(b - origin)
                )
                if not norm <= 1:
                    raise ArithmeticError(
                        f"Step doubling ratio {norm:.4g} exceeds 1 at {t}"
                    )
            except ArithmeticError:
                if depth >= max_cuts:
                    raise
                # The first half step may be reused as the next coarse predictor.
                pending.extend([(t, depth + 1, None), (mid, depth + 1, half)])
                rejected += 1
                continue
            state = fine
            last = t
            steps += 2
            worst = max(worst, float(norm))
        yield {
            "t": end,
            "state": state,
            "substeps": steps,
            "rejected": rejected,
            "max_ratio": worst,
        }


def duncan_step(
    solid, previous, fixed, load, *, corrections=1, relaxation=1.0, **options
):
    """Globally equilibrated midpoint step for a nonlinear elastic solid.

    Use a frozen-modulus prediction to evaluate confined stiffness at
    mid-increment, then re-equilibrate the full load from the original
    state. Neither prediction nor midpoint commits material history.
    """
    from copy import copy

    if (
        not solid.advanced
        or solid.advanced.get("model") != "duncan"
        or solid.advanced.get("plastic", True)
        or options.get("steps", 1) != 1
    ):
        raise ValueError("Requires a single nonlinear elastic Duncan-Chang increment")
    work = copy(solid)
    work.advanced = dict(solid.advanced, integration="start")
    pred = work.solve(load, fixed, previous=previous, **options)
    if not isinstance(corrections, int) or corrections < 1 or not 0 < relaxation <= 1:
        raise ValueError("Require positive correction count and relaxation in (0,1]")
    estimate = pred.effective
    # Fixed iteration budget. Check step and correction sensitivity separately.
    for _ in range(corrections):
        work.advanced.update(integration="predictor", _predicted=estimate)
        result = work.solve(load, fixed, previous=previous, **options)
        estimate = (1 - relaxation) * estimate + relaxation * result.effective
    return result


def duncan_controlled(
    solid,
    previous,
    fixed,
    start_load,
    end_load,
    *,
    rtol=0.01,
    atol=1e-9,
    depth=5,
    **options,
):
    """Step doubling with a full-field displacement increment error budget.

    Keep the two-half-step history. Both trials restart at the same
    committed stress. Fail explicitly if the tolerance cannot be met.
    """
    if (
        not 0 < rtol < 1
        or not np.isfinite(atol)
        or atol <= 0
        or not isinstance(depth, int)
        or depth < 0
    ):
        raise ValueError("Invalid local error controls")

    def advance(state, a, b, level, coarse=None):
        mid = (a + b) / 2
        if coarse is None:
            coarse = duncan_step(solid, state, fixed, b, **options)
        half = duncan_step(solid, state, fixed, mid, **options)
        fine = duncan_step(solid, half, fixed, b, **options)
        err = np.linalg.norm(fine.displacement - coarse.displacement)
        scale = np.linalg.norm(fine.displacement - state.displacement)
        if err <= atol + rtol * scale:
            return fine, 2
        if not level:
            raise ArithmeticError("Duncan step doubling exhausted refinement")
        left, n = advance(state, a, mid, level - 1, half)
        right, k = advance(left, mid, b, level - 1)
        return right, n + k

    return advance(
        previous, np.asarray(start_load, float), np.asarray(end_load, float), depth
    )
