"""Incremental constitutive laws, continuation and discontinuous tetrahedral meshes."""

import numpy as np
from scipy import sparse as sp

from fem3d_mesh import Mesh


class DuncanChang:
    """Stress-dependent hyperbolic tangent using start-of-increment stresses."""

    def __init__(self, stress, spec, history):
        self.spec = spec
        self.history = np.zeros((len(stress), 1)) if history is None else history.copy()
        self.refresh(stress)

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
        K = np.where(
            level + 1e-8 < self.history[:, 0],
            p.get("Kur", p["K"]),
            p["K"] * (1 - p["rf"] * level) ** 2,
        )
        E = K * a * (minor / a) ** p["n"]
        self.history[:, 0] = np.maximum(self.history[:, 0], level)
        self.D = (
            E[:, None, None]
            / (1 + nu)
            * (
                np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
                + nu / (1 - 2 * nu) * np.outer([1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0])
            )
        )
        self.law = MohrCoulomb(
            E,
            np.full_like(E, nu),
            p["phi"],
            p["c"],
            dilation=p.get("dilation", 0),
            tension=p.get("tension", 0),
        )

    def update(self, stress, de):
        from fem3d import constitutive

        return constitutive(
            stress + np.einsum("nij,nj->ni", self.D, de), self.D, self.law
        )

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
