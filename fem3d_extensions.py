"""Domain generation, staged structural interaction and finite-strain material updates."""

import numpy as np
from scipy.sparse import coo_matrix, diags

from fem3d_mesh import Mesh


def annulus(radius, height, divisions=24, order=1, angle=np.pi / 2):
    """Quarter-cylinder by default. First coordinate is radius, second is angle."""
    if not 0 < angle < 2 * np.pi or divisions < 2 or min(radius) <= 0:
        raise ValueError("Check annular sector geometry.")
    m = Mesh.box(radius, np.linspace(0, angle, divisions + 1), height, 1)
    r, a, z = m.vertices.T
    x, y = r * np.cos(a), r * np.sin(a)
    x[np.abs(np.cos(a)) < 1e-14] = 0
    return Mesh(np.column_stack([x, y, z]), m.corners, order)


def loft(xz, triangles, sections, order=2):
    """Piecewise linear loft. Each section is (y, array of corresponding x,z vertices)."""
    m = Mesh.sweep(xz, triangles, [y for y, _ in sections], 1)
    xyz = m.vertices.copy()
    for row, (_, profile) in zip(xyz.reshape(len(sections), -1, 3), sections):
        if np.shape(profile) != np.shape(xz):
            raise ValueError("Profiles require matching vertex counts.")
        row[:, [0, 2]] = profile
    out = Mesh(xyz, m.corners, order)
    if np.any(np.linalg.det(out.grad[:, 1:]) * np.linalg.det(m.grad[:, 1:]) <= 0):
        raise ValueError("Inverted loft. Add intermediate sections.")
    out.parent = m.parent
    return out


def diffusion(solid, k, storage, initial, heads, times, source=None):
    """Transient saturated flow in total or excess head, lumped storage, backward Euler."""
    from fem3d import factor

    m = solid.mesh
    H, _ = solid.hydraulic(k)
    n = len(m.vertices)
    ss = solid.field(storage)
    if np.any(ss <= 0):
        raise ValueError("Positive specific storage required.")
    mass = np.bincount(m.corners.ravel(), np.repeat(m.volume * ss / 4, 4))
    h = np.broadcast_to(np.asarray(initial, float), (n,)).copy()
    last = 0
    key = None
    for t in times:
        dt = t - last
        bc = heads(t) if callable(heads) else heads
        q = source(t) if callable(source) else source
        q = np.zeros(n) if q is None else np.asarray(q, float)
        idx = np.array(sorted(bc), int)
        if (
            not 0 < dt < np.inf
            or q.shape != (n,)
            or np.any((idx < 0) | (idx >= n))
            or not np.isfinite(q).all()
        ):
            raise ValueError("Check hydraulic boundary data.")
        free = np.setdiff1d(np.arange(n), idx)
        old = h.copy()
        h[idx] = [bc[i] for i in idx]
        if not np.isfinite(h).all():
            raise ValueError("Invalid head.")
        if len(free):
            if key != (dt, tuple(idx)):
                J = H + diags(mass / dt)
                solve = factor(J[free][:, free])
                key = (dt, tuple(idx))
            h[free] += solve((q - H @ h)[free])
        yield t, h.copy(), H @ h + mass * (h - old) / dt - q
        last = t


class AxialPile:
    """Condensed axial bar chain. Nonlinear t-z and compression-only q-z springs.
    Soil nodes follow the pile from head to toe. EA in force, shaft stiffness and
    resistance per unit length. Toe stiffness and capacity are resultants.
    """

    def __init__(
        self, mesh, nodes, EA, shaft, limit, tip=0, capacity=0, *, fixed_ground=False
    ):
        self.fixed_ground = fixed_ground
        self.nodes = np.asarray(nodes)
        if (
            len(nodes) < 2
            or self.nodes.dtype.kind not in "iu"
            or np.min(nodes) < 0
            or np.max(nodes) >= len(mesh.xyz)
        ):
            raise ValueError("Specify ordered pile nodes.")
        x = mesh.xyz[self.nodes]
        d = np.diff(x, axis=0)
        L = np.linalg.norm(d, axis=1)
        if np.any(L <= 0) or not np.allclose(d / L[:, None], d[0] / L[0]):
            raise ValueError("Use a straight pile.")
        self.axis = d[0] / L[0]
        n = len(x)
        self.mesh = mesh
        self.map = np.kron(np.eye(n), self.axis)
        self.ids = (self.nodes[:, None] * 3 + np.arange(3)).ravel()
        B = np.diff(np.eye(n), axis=0)
        self.K = B.T @ ((EA / L)[:, None] * B)
        self.shape = (np.eye(n)[:-1] + np.eye(n)[1:]) / 2
        self.k = L * shaft
        self.limit = L * limit
        self.tip, self.capacity = tip, capacity
        if (
            EA <= 0
            or min(tip, capacity) < 0
            or np.any(self.k <= 0)
            or np.any(self.limit < 0)
            or not np.isfinite(np.r_[self.k, self.limit, tip, capacity, EA]).all()
        ):
            raise ValueError("Check pile properties.")

    def evaluate(self, u, old=None):
        # Mid-segment transfer and a shared head DOF. Trial slips are committed only at global equilibrium.
        U = self.map @ u.ravel()[self.ids]
        v = np.full_like(U, U[0])
        ground = np.zeros_like(self.K) if self.fixed_ground else np.eye(len(U))
        U = ground @ U
        slip = 0 if old is None else old["slip"]
        toe = 0 if old is None else old["toe_set"]
        S = self.shape
        for _ in range(50):
            trial = self.k * (S @ (v - U) - slip)
            t = np.clip(trial, -self.limit, self.limit)
            q = self.tip * (v[-1] - U[-1] - toe)
            end = np.clip(q, 0, self.capacity)
            g = S.T @ t
            g[-1] += end
            D = S.T @ ((self.k * (np.abs(trial) <= self.limit))[:, None] * S)
            D[-1, -1] += self.tip * (0 <= q <= self.capacity)
            r = self.K @ v + g
            if np.linalg.norm(r[1:]) <= 1e-10 * max(1, np.linalg.norm(g)):
                break
            direction = -np.linalg.solve((self.K + D)[1:, 1:], r[1:])

            # Along a search line the internal work derivative is monotone,
            # even if several shaft springs change slip direction together.
            def slope(alpha, direction=direction):
                w = v.copy()
                w[1:] += alpha * direction
                resist = self.K @ w + S.T @ np.clip(
                    self.k * (S @ (w - U) - slip), -self.limit, self.limit
                )
                resist[-1] += np.clip(
                    self.tip * (w[-1] - U[-1] - toe), 0, self.capacity
                )
                return resist[1:] @ direction

            from scipy.optimize import brentq

            step = brentq(slope, 0, 1) if slope(1) > 0 and slope(0) < 0 else 1
            v[1:] += step * direction
        else:
            raise ArithmeticError("Pile transfer failed to converge.")
        A = np.zeros_like(D)
        A[0, 0] = 1
        A[1:] = np.linalg.solve(
            (self.K + D)[1:, 1:], (D @ ground - (self.K + D) @ A)[1:]
        )
        H = A.T @ self.K @ A + (A - ground).T @ D @ (A - ground)
        R = -ground.T @ g
        R[0] += r[0]
        out = np.zeros(u.size)
        out[self.ids] = self.map.T @ R
        i, j = np.meshgrid(self.ids, self.ids, indexing="ij")
        K = coo_matrix(
            ((self.map.T @ H @ self.map).ravel(), (i.ravel(), j.ravel())),
            shape=(u.size, u.size),
        ).tocsr()
        return (
            out,
            K,
            {
                "slip": S @ (v - U) - t / self.k,
                "toe_set": toe + (max(0, q - end) / self.tip if self.tip else 0),
                "shaft": t,
                "tip": end,
                "head": r[0],
                "displacement": v,
            },
        )


def hencky_return(solid, F, metric):
    """Multiplicative logarithmic elastic strain, principal return in Kirchhoff stress."""
    from fem3d import constitutive, tensor

    val, V = np.linalg.eigh(F @ metric @ F.transpose(0, 2, 1))
    if np.any(val <= 0):
        raise ArithmeticError("Invalid elastic stretch.")
    strain = (V * (0.5 * np.log(val))[:, None, :]) @ V.transpose(0, 2, 1)
    e = strain[:, [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
    e[:, 3:] *= 2
    tau, _, mult = constitutive(np.einsum("nij,nj->ni", solid.D, e), solid.D, solid.law)
    inv = np.linalg.inv(F)
    e = np.linalg.solve(solid.D, tau[..., None])[..., 0]
    e[:, 3:] *= 0.5
    v, Q = np.linalg.eigh(tensor(e))
    R = inv @ Q
    return (
        tensor(tau) @ inv.transpose(0, 2, 1),
        (R * np.exp(2 * v)[:, None, :]) @ R.transpose(0, 2, 1),
        mult,
    )


class SurfaceJoint:
    """Integrate contact over triangular faces, optionally updating planar sliding projections."""

    def __init__(self, m, left, right, axis, area, kn, kt, mu, sliding=False, **kwargs):
        from fem3d_analysis import Contacts

        self.m = m
        self.left, self.right = left, right
        self.sliding = sliding
        self.axis = axis
        self.pairs = np.column_stack([left.ravel(), right.ravel()])
        # Symmetric degree-four Dunavant quadrature.
        L = np.vstack(
            [
                np.eye(3) * (1 - 3 * a) + a
                for a in (0.445948490915965, 0.091576213509771)
            ]
        )
        self.weights = (
            area[:, None] * np.repeat([0.223381589678011, 0.109951743655322], 3)
        ).ravel()
        n = len(self.weights)
        self.N = np.broadcast_to(np.eye(3)[axis], (n, 3))
        self.law = Contacts(
            np.arange(2 * n).reshape(n, 2), self.N, self.weights, kn, kt, mu, **kwargs
        )
        self.shape = np.tile(self.basis(L), (len(left), 1))
        self.lower = np.repeat(left, 6, axis=0)
        self.upper = np.repeat(right, 6, axis=0)

    def basis(self, L):
        if self.m.order == 1:
            return L
        return np.column_stack(
            [
                L * (2 * L - 1),
                4 * L[:, 0] * L[:, 1],
                4 * L[:, 0] * L[:, 2],
                4 * L[:, 1] * L[:, 2],
            ]
        )

    def projection(self, u):
        from scipy.sparse import csr_matrix

        active = np.ones(len(self.weights), bool)
        W = self.shape
        lower = self.lower
        if self.sliding:
            xy = np.delete(self.m.xyz + u, self.axis, axis=1)
            pts = np.einsum("ij,ijk->ik", W, xy[self.upper])
            a, b, c = xy[self.left[:, :3]].transpose(1, 0, 2)
            inv = np.linalg.inv(np.stack([b - a, c - a], axis=2))
            lower = lower.copy()
            W = np.zeros_like(W)
            active[:] = False
            for i in range(len(a)):
                uv = (pts - a[i]) @ inv[i].T
                L = np.column_stack([1 - uv.sum(1), uv])
                mask = (L >= -1e-10).all(1) & ~active
                W[mask] = self.basis(L[mask])
                lower[mask] = self.left[i]
                active[mask] = True
        n = len(W)
        rows = np.repeat(np.arange(2 * n), W.shape[1])
        ids = np.stack([lower, self.upper], axis=1).ravel()
        v = np.stack([W, self.shape], axis=1) * active[:, None, None]
        return csr_matrix((v.ravel(), (rows, ids)), shape=(2 * n, len(u)))

    def evaluate(self, u, slip):
        from scipy.sparse import eye, kron

        P = self.projection(u)
        r, K, state = self.law.evaluate(P @ u, slip)
        B = kron(P, eye(3), format="csr")
        return B.T @ r, B.T @ K @ B, state


class RetentionField:
    """Independent retention curves at hydraulic vertices (one curve per node)."""

    def __init__(self, tags, curves):
        self.tags = np.asarray(tags)
        self.curves = curves
        if (
            self.tags.ndim != 1
            or self.tags.dtype.kind not in "iu"
            or np.any((self.tags < 0) | (self.tags >= len(curves)))
        ):
            raise ValueError("Invalid retention assignments.")
        self.theta_s = np.array([c.theta_s for c in curves])[self.tags]
        self.theta_r = np.array([c.theta_r for c in curves])[self.tags]

    def __call__(self, psi):
        if psi.shape != self.tags.shape:
            raise ValueError("Specify one retention tag per corner.")
        out = np.empty((3, len(psi)))
        for i, c in enumerate(self.curves):
            mask = self.tags == i
            out[:, mask] = c(psi[mask])
        return out
