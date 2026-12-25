"""Total Lagrangian compressible neo-Hookean soil under reference (dead) loads."""

import numpy as np
from scipy.sparse.linalg import spsolve

from section_fem import assemble


class FiniteElastic:
    """Exact material and geometric tangent, including circumferential stretch."""

    def __init__(self, body):
        self.body = body
        self.mu = body.law.G
        self.lam = body.law.K - 2 * self.mu / 3
        mesh = body.mesh
        grad = getattr(mesh, "grad", mesh.B)
        # Flatten the five independent entries of F (11,12,21,22,33).
        self.i = np.array([0, 0, 1, 1, 2])
        self.j = np.array([0, 1, 0, 1, 2])
        B = np.zeros((len(grad), 5, body.B.shape[2]))
        B[:, :2, ::2] = grad
        B[:, 2:4, 1::2] = grad
        B[:, 4] = body.B[:, 2]
        self.B = B
        self.Bt = B.transpose(0, 2, 1) * body.weights[:, None, None]

    def evaluate(self, u, tangent=False):
        body = self.body
        i, j = self.i, self.j
        F = np.tile(np.eye(3), (len(self.mu), 1, 1))
        F[:, i, j] += np.einsum("eij,ej->ei", self.B, u[body.dofs])
        J = np.linalg.det(F)
        if np.any(J <= 0) or not np.isfinite(J).all():
            raise ArithmeticError(
                "Inverted finite-strain element. Reduce the step size."
            )
        inverse_t = np.linalg.inv(F).transpose(0, 2, 1)
        c = self.lam * np.log(J) - self.mu
        P = self.mu[:, None, None] * F + c[:, None, None] * inverse_t
        sig = (P @ F.transpose(0, 2, 1)) / J[:, None, None]
        stress = sig[:, [0, 1, 2, 0], [0, 1, 2, 1]]
        internal = np.bincount(
            body.dofs.ravel(),
            np.einsum("eij,ej->ei", self.Bt, P[:, i, j]).ravel(),
            minlength=2 * body.n,
        )
        K = None
        if tangent:
            # dP_iJ / dF_kL = mu I + lambda invT_iJ invT_kL - c invT_iL invT_kJ.
            direct = inverse_t[:, i, j]
            cross = inverse_t[:, i[:, None], j[None, :]]
            D = (
                self.mu[:, None, None] * np.eye(5)
                + self.lam[:, None, None] * direct[:, :, None] * direct[:, None, :]
                - c[:, None, None] * cross * cross.transpose(0, 2, 1)
            )
            count = body.mesh.order**2
            dofs = body.dofs[::count]
            block = np.zeros((len(dofs), dofs.shape[1], dofs.shape[1]))
            for q in range(count):
                sl = slice(q, None, count)
                block += self.Bt[sl] @ D[sl] @ self.B[sl]
            K = assemble(block, dofs, dofs, body.members.shape)
        return internal, stress, J, K

    def solve(self, previous, force, imposed):
        free = self.body.free
        u = previous.copy()
        if imposed is not None:
            u += imposed
            mesh = self.body.mesh
            x, y = mesh.xy.T
            low = np.interp(x, x[mesh.base], y[mesh.base])
            high = np.interp(x, x[mesh.top], y[mesh.top])
            guess = np.zeros_like(u)
            guess[1::2] = imposed[2 * mesh.top[0] + 1] * (y - low) / (high - low)
            u[free] += guess[free]
        scale = max(1.0, np.max(abs(force)))
        for iteration in range(40):
            internal, stress, J, K = self.evaluate(u, True)
            residual = (force - internal)[free]
            error = np.max(abs(residual)) / scale
            if error < 1e-8:
                return u - previous, stress, J, error
            step = spsolve(K[free][:, free], residual)
            for f in 0.5 ** np.arange(12):
                candidate = u.copy()
                candidate[free] += f * step
                try:
                    check = self.evaluate(candidate)[0]
                except ArithmeticError:
                    continue
                if np.linalg.norm((force - check)[free]) < np.linalg.norm(residual):
                    u = candidate
                    break
            else:
                break
        raise ArithmeticError(
            "Finite-strain equilibrium failed. Check restraints and step size."
        )


class FiniteIncremental(FiniteElastic):
    """Corotational logarithmic strain increments with a Cauchy stress update.

    At each step F = (R U) F0. Integrate the material in the frame at the
    start of the increment. Rotate the result and transform to nominal stress
    for equilibrium on the reference mesh. All Newton trials use the same F0.
    """

    def __init__(self, body, stress, u):
        super().__init__(body)
        self.reset(stress, u)

    def gradient(self, u):
        F = np.tile(np.eye(3), (len(self.mu), 1, 1))
        F[:, self.i, self.j] += np.einsum("eij,ej->ei", self.B, u[self.body.dofs])
        return F

    def reset(self, stress, u):
        self.old = stress.copy()
        self.inverse = np.linalg.inv(self.gradient(u))

    def carried_force(self):
        """Nominal force at the start of the step, without any time advance."""
        S = np.zeros_like(self.inverse)
        S[:, range(3), range(3)] = self.old[:, :3]
        S[:, 0, 1] = S[:, 1, 0] = self.old[:, 3]
        P = (S @ self.inverse.transpose(0, 2, 1)) / np.linalg.det(self.inverse)[
            :, None, None
        ]
        return np.bincount(
            self.body.dofs.ravel(),
            np.einsum("eij,ej->ei", self.Bt, P[:, self.i, self.j]).ravel(),
            minlength=2 * self.body.n,
        )

    def accept(self, u):
        from fem_concrete import Concrete
        from fem_hardening import MEMORY, HardeningSoil
        from fem_materials import DelayedElastic

        F = self.gradient(u)
        _, stress, _, strain, self.mult = self.local(F)
        law = self.body.law
        if hasattr(law, "commit"):
            law.commit(self.old, strain)
            # Rotate the directional history into the new spatial frame.
            U, _, Vt = np.linalg.svd(F @ self.inverse)
            R = U @ Vt
            for ids, group in getattr(law, "groups", []):
                if isinstance(group, DelayedElastic):
                    memory = group.history
                elif isinstance(group, (HardeningSoil, Concrete)):
                    memory = group.history[:, MEMORY]
                else:
                    continue
                shear = 1 if isinstance(group, Concrete) else 2
                T = np.zeros_like(R[ids])
                T[:, range(3), range(3)] = memory[:, :3]
                T[:, 0, 1] = T[:, 1, 0] = memory[:, 3] / shear
                result = R[ids] @ T @ R[ids].transpose(0, 2, 1)
                memory[:, :3] = result.diagonal(axis1=1, axis2=2)
                memory[:, 3] = result[:, 0, 1] * shear
        self.reset(stress, u)

    def local(self, F):
        J = np.linalg.det(F)
        if np.any(J <= 0) or not np.isfinite(J).all():
            raise ArithmeticError("Inverted element in finite plasticity.")
        U, stretch, Vt = np.linalg.svd(F @ self.inverse)
        R = U @ Vt
        logU = (Vt.transpose(0, 2, 1) * np.log(stretch)[:, None, :]) @ Vt
        strain = logU[:, [0, 1, 2, 0], [0, 1, 2, 1]] * np.array([1, 1, 1, 2])
        law = self.body.law
        if hasattr(law, "groups"):
            stress = np.empty_like(self.old)
            mult = np.empty(len(stress))
            for ids, group in law.groups:
                if hasattr(group, "integrate") and hasattr(group, "history"):
                    stress[ids], _, mult[ids] = group.integrate(
                        self.old[ids], strain[ids]
                    )
                else:
                    stress[ids], _, mult[ids] = group.update(self.old[ids], strain[ids])
        else:
            stress, _, mult = law.update(self.old, strain)
        S = np.zeros_like(F)
        S[:, range(3), range(3)] = stress[:, :3]
        S[:, 0, 1] = S[:, 1, 0] = stress[:, 3]
        sig = R @ S @ R.transpose(0, 2, 1)
        P = J[:, None, None] * (sig @ np.linalg.inv(F).transpose(0, 2, 1))
        return P[:, self.i, self.j], sig[:, [0, 1, 2, 0], [0, 1, 2, 1]], J, strain, mult

    def evaluate(self, u, tangent=False):
        F = self.gradient(u)
        P, stress, J, _, _ = self.local(F)
        internal = np.bincount(
            self.body.dofs.ravel(),
            np.einsum("eij,ej->ei", self.Bt, P).ravel(),
            minlength=2 * self.body.n,
        )
        K = None
        if tangent:
            D = np.empty((len(F), 5, 5))
            for k, (i, j) in enumerate(zip(self.i, self.j)):
                d = np.zeros((3, 3))
                d[i, j] = 1e-7
                D[:, :, k] = (self.local(F + d)[0] - self.local(F - d)[0]) / 2e-7
            K = assemble(
                self.Bt @ D @ self.B,
                self.body.dofs,
                self.body.dofs,
                self.body.members.shape,
            )
        return internal, stress, J, K

    def solve(self, previous, force, imposed):
        du, stress, J, error = super().solve(previous, force, imposed)
        self.accept(previous + du)
        return du, stress, J, error
