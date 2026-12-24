"""Small-strain plane strain. Tension-positive effective stress, psf, ft, days."""

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import spsolve


def assemble(matrices, rows, cols, shape):
    return coo_matrix(
        (
            matrices.ravel(),
            (
                rows.repeat(cols.shape[1], axis=1).ravel(),
                np.tile(cols, (1, rows.shape[1])).ravel(),
            ),
        ),
        shape=shape,
    ).tocsr()


def strain_matrix(grad):
    # [xx, vertical, out of plane, engineering shear]
    B = np.zeros((len(grad), 4, 6))
    B[:, 0, ::2] = B[:, 3, 1::2] = grad[:, 0]
    B[:, 1, 1::2] = B[:, 3, ::2] = grad[:, 1]
    return B


class SoilLaw:
    """Associated, compression-meridian Drucker-Prager. Closed form local return."""

    def __init__(self, E, nu, phi, c, plastic):
        self.G = E / (2 * (1 + nu))
        self.K = E / (3 * (1 - 2 * nu))
        self.plastic = plastic
        angle = np.radians(phi)
        self.a = 6 * np.sin(angle) / (3 - np.sin(angle))
        self.b = 6 * c * np.cos(angle) / (3 - np.sin(angle))
        self.I = np.array([1.0, 1.0, 1.0, 0.0])
        self.vol = self.K[:, None, None] * np.outer(self.I, self.I)
        self.dev = self.G[:, None, None] * (
            np.diag([2.0, 2.0, 2.0, 1.0]) - 2 / 3 * np.outer(self.I, self.I)
        )
        self.D = self.vol + self.dev

    def update(self, stress, de):
        trial = stress + np.einsum("eij,ej->ei", self.D, de)
        dlam = np.zeros(len(stress))
        if not self.plastic:
            return trial, self.D, dlam
        p = trial[:, :3].mean(axis=1)
        dev = trial - p[:, None] * self.I
        q = np.sqrt(1.5 * ((dev * dev).sum(axis=1) + dev[:, 3] ** 2))
        f = q + self.a * p - self.b
        yielded = f > 1e-8
        if not yielded.any():
            return trial, self.D, dlam
        den = 3 * self.G + self.K * self.a**2
        dlam[yielded] = f[yielded] / den[yielded]
        apex = yielded & (q <= 3 * self.G * dlam) & (self.a > 0)
        reg = yielded & ~apex
        tangent = self.D.copy()
        if reg.any():
            scale = 1 - 3 * self.G[reg] * dlam[reg] / q[reg]
            direction = dev[reg] / q[reg, None]
            normal = (
                3 * self.G[reg, None] * direction
                + (self.a * self.K)[reg, None] * self.I
            )
            outer = lambda v: v[:, :, None] * v[:, None, :]
            # Exact derivative of the radial return in engineering shear coordinates.
            tangent[reg] = (
                self.vol[reg]
                + scale[:, None, None] * self.dev[reg]
                + ((1 - scale) * 3 * self.G[reg])[:, None, None] * outer(direction)
                - outer(normal) / den[reg, None, None]
            )
            trial[reg] -= dlam[reg, None] * normal
        if apex.any():
            limit = self.b[apex] / self.a[apex]
            trial[apex] = limit[:, None] * self.I
            dlam[apex] = (p[apex] - limit) / (self.a[apex] * self.K[apex])
            tangent[apex] = 0
        return trial, tangent, dlam


def interpolation(mesh, points):
    """Barycentric coupling operators for embedded structural translations."""
    points = np.asarray(points, float)
    tri = mesh.mesh.get_trifinder()(*points.T)
    if (tri < 0).any():
        i = np.flatnonzero(tri < 0)[0]
        raise ValueError(
            f"Structure outside soil at X {points[i, 0]:.2f}, EL {points[i, 1]:.2f} ft. Extend the section or adjust the object."
        )
    cells = mesh.cells[tri]
    weights = 1 / 3 + np.einsum(
        "eij,ei->ej", mesh.B[tri], points - mesh.xy[cells].mean(axis=1)
    )
    return coo_matrix(
        (weights.ravel(), (np.arange(len(points)).repeat(3), cells.ravel())),
        shape=(len(points), len(mesh.xy)),
    ).tocsr()


def frame(points, ea, ei):
    """Planar Euler-Bernoulli beam with free end rotations condensed to translations."""
    n = len(points)
    K = np.zeros((3 * n, 3 * n))
    for j, d in enumerate(np.diff(points, axis=0)):
        L = np.linalg.norm(d)
        x, y = d / L
        rot = np.array([[x, y, 0], [-y, x, 0], [0, 0, 1]])
        T = np.kron(np.eye(2), rot)
        axial = np.array([-1.0, 0, 0, 1, 0, 0])
        k = ea / L * np.outer(axial, axial)
        ix = [1, 2, 4, 5]
        k[np.ix_(ix, ix)] += (
            ei
            / L**3
            * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L**2, -6 * L, 2 * L**2],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L**2, -6 * L, 4 * L**2],
                ]
            )
        )
        sl = slice(3 * j, 3 * j + 6)
        K[sl, sl] += T.T @ k @ T
    r = np.arange(2, 3 * n, 3)
    t = np.delete(np.arange(3 * n), r)
    A = K[np.ix_(t, t)]
    if ei:
        C = K[np.ix_(r, t)]
        A -= C.T @ np.linalg.solve(K[np.ix_(r, r)], C)
    return A


class Body:
    """Linear triangles with implicit excess-pressure diffusion and elastic members."""

    def __init__(self, mesh, law, fixed, drains, storage, wet):
        self.mesh = mesh
        self.law = law
        self.n = len(mesh.xy)
        self.free = np.flatnonzero(~fixed.ravel())
        self.open = np.flatnonzero(~drains)
        self.dofs = (mesh.cells[:, :, None] * 2 + np.arange(2)).reshape(-1, 6)
        self.B = strain_matrix(mesh.B)
        self.Bt = self.B.transpose(0, 2, 1) * mesh.area[:, None, None]
        self.members = csr_matrix((2 * self.n, 2 * self.n))
        # Q maps positive pressure to equivalent expansive forces.
        self.Q = assemble(
            np.repeat(self.Bt[:, :, :2].sum(axis=2, keepdims=True) / 3, 3, axis=2),
            self.dofs,
            mesh.cells,
            (2 * self.n, self.n),
        )
        self.Qp = self.Q[:, self.open]
        self.M = diags(
            np.bincount(
                mesh.cells.ravel(), np.repeat(mesh.area * storage / 62.4 / 3, 3)
            ),
            format="csr",
        )
        # Stabilize equal-order u/p by penalizing the nonconstant part of each
        # pressure increment. Lumped nodal mass minus its element-mean projection
        # has zero row sums and leaves constant pressure changes untouched.
        fluctuation = np.eye(3) / 3 - np.ones((3, 3)) / 9
        compressibility = 1 / (law.K + 4 * law.G / 3)
        stabilizer = (mesh.area * compressibility * wet)[:, None, None] * fluctuation
        self.M += assemble(stabilizer, mesh.cells, mesh.cells, (self.n, self.n))
        # Diffusion is restricted to cells below the prescribed phreatic surface.
        local = np.einsum(
            "eai,ea,eaj,e->eij", mesh.B, mesh.k, mesh.B, mesh.area * wet / 62.4
        )
        self.diff = assemble(local, mesh.cells, mesh.cells, (self.n, self.n))

    def internal(self, stress):
        return np.bincount(
            self.dofs.ravel(),
            np.einsum("eij,ej->ei", self.Bt, stress).ravel(),
            minlength=2 * self.n,
        )

    def increment(self, stress, force, old_p, dt):
        """Solve equilibrium and incremental fluid balance together. Top is drained."""
        u = np.zeros(2 * self.n)
        rows = self.free
        ids = self.open if dt is not None else np.array([], int)
        Q = self.Qp if dt is not None else self.Q[:, :0]
        p = old_p[ids].copy()
        if len(ids):
            C = (self.M + dt * self.diff)[ids][:, ids]
            rhs = (self.M @ old_p)[ids]
        scale = max(1.0, np.max(abs(force)))
        water_scale = max(1e-12, np.max(self.mesh.area) / scale)

        def residual(u, p):
            de = np.einsum("eij,ej->ei", self.B, u[self.dofs])
            sig, D, mult = self.law.update(stress, de)
            r = force + Q @ p - self.members @ u - self.internal(sig)
            error = np.max(abs(r[rows])) / scale
            res = r[rows]
            if len(ids):
                w = rhs - Q.T @ u - C @ p
                res = np.r_[res, w]
                error = max(error, np.max(abs(w)) / (water_scale * scale))
            return error, res, sig, D, mult

        state = residual(u, p)
        for iteration in range(51):
            error, res, sig, D, mult = state
            if error < 1e-8:
                pressure = np.zeros(self.n)
                pressure[ids] = p
                return u, sig, pressure, mult, iteration, error
            tangent = (
                assemble(self.Bt @ D @ self.B, self.dofs, self.dofs, self.members.shape)
                + self.members
            )
            J = tangent[rows][:, rows]
            if len(ids):
                q = Q[rows]
                J = bmat([[J, -q], [q.T, C]], format="csr")
            delta = spsolve(J, res)
            if not np.isfinite(delta).all():
                raise ArithmeticError(
                    "Singular tangent. Check restraints, soil strength and loading."
                )
            for fac in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
                trial = u.copy()
                trial[rows] += fac * delta[: len(rows)]
                pp = p + fac * delta[len(rows) :]
                candidate = residual(trial, pp)
                if candidate[0] < error or np.linalg.norm(
                    candidate[1]
                ) < np.linalg.norm(res):
                    state = candidate
                    u, p = trial, pp
                    break
            else:
                break
        raise ArithmeticError(
            f"Equilibrium did not converge (relative residual {error:.3g}). Check load, strength, mesh and increment size."
        )
