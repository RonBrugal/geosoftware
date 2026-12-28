"""History-dependent material point updates. Only commit converged steps."""

import numpy as np

from section_fem import SoilLaw


class CamClay(SoilLaw):
    """Modified Cam-Clay. Compression-positive p and engineering shear strain.

    Tangent elastic moduli use start-of-increment confinement and specific
    volume. Backward Euler associated flow with exponential cap evolution.
    """

    def __init__(self, stress, nu, compression, swelling, critical, void, pc):
        self.pc, self.void, M, lam, kappa, nu = [
            np.asarray(v, float).copy()
            for v in np.broadcast_arrays(
                pc, void, critical, compression, swelling, nu, np.zeros(len(stress))
            )[:-1]
        ]
        if not np.all(np.isfinite([self.pc, self.void, M, lam, kappa, nu])) or np.any(
            (self.pc <= 0)
            | (self.void < 0)
            | (M <= 0)
            | (lam <= kappa)
            | (kappa <= 0)
            | (nu < 0)
            | (nu >= 0.5)
        ):
            raise ValueError(
                "Cam-Clay requires positive p′c and M, λ > κ > 0 and valid void ratio and ν."
            )
        self.M = M
        self.lam = lam
        self.kappa = kappa
        self.nu = nu
        self.refresh(stress)

    def refresh(self, stress):
        p = -stress[:, :3].mean(1)
        K = (1 + self.void) * np.maximum(p, 1.0) / self.kappa
        E = 3 * K * (1 - 2 * self.nu)
        super().__init__(E, self.nu, 0.0, 0.0, False)
        if stress.shape[1] == 6:
            self.I = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            self.vol = self.K[:, None, None] * np.outer(self.I, self.I)
            self.dev = self.G[:, None, None] * (
                np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
                - 2 / 3 * np.outer(self.I, self.I)
            )
            self.D = self.vol + self.dev
        self.history = np.column_stack((self.pc, self.void))

    def integrate(self, stress, de, tangent):
        trial = stress + np.einsum("eij,ej->ei", self.D, de)
        p = -trial[:, :3].mean(1)
        s = trial + p[:, None] * self.I
        q2 = 1.5 * ((s * s).sum(1) + (s[:, 3:] ** 2).sum(1))
        active = q2 / self.M**2 + p * (p - self.pc) > 1e-11 * self.pc**2
        D = self.D.copy()
        mult = np.zeros(len(p))
        caps = self.pc.copy()
        if not active.any():
            return trial, D, mult, caps
        pc, K, G, M, lam, kappa, e = [
            v[active]
            for v in (self.pc, self.K, self.G, self.M, self.lam, self.kappa, self.void)
        ]
        pt = p[active] / pc
        b = q2[active] / (pc * M) ** 2
        c = 6 * G / (K * M**2)
        H = pc * (1 + e) / (K * (lam - kappa))
        # Unknowns p/pc0, K*plastic multiplier, log(pc/pc0).
        x = pt.copy()
        t = np.zeros_like(x)
        z = np.zeros_like(x)
        for _ in range(45):
            h = np.exp(z)
            r = 1 / (1 + c * t)
            f = np.column_stack(
                (x - pt + t * (2 * x - h), z + H * (x - pt), x * (x - h) + b * r**2)
            )
            J = np.empty((len(t), 3, 3))
            J[:, 0] = np.column_stack((1 + 2 * t, 2 * x - h, -t * h))
            J[:, 1] = np.column_stack((H, 0 * t, 1 + 0 * t))
            J[:, 2] = np.column_stack((2 * x - h, -2 * b * c * r**3, -x * h))
            if np.max(abs(f)) < 1e-11:
                break
            try:
                change = np.linalg.solve(J, f[..., None])[..., 0]
            except np.linalg.LinAlgError as exc:
                raise ArithmeticError(
                    "Cam-Clay singular return. Reduce the load increment."
                ) from exc
            fac = 1 / np.maximum(1, abs(change[:, 2]))
            x, t, z = (np.column_stack((x, t, z)) - fac[:, None] * change).T
        else:
            raise ArithmeticError(
                "Cam-Clay return failed. Check confinement and increase steps."
            )
        if (t < -1e-10).any() or (x < -1e-9).any() or not np.isfinite(f).all():
            raise ArithmeticError("Invalid Cam-Clay return. Reduce the load increment.")
        caps[active] = pc * h
        trial[active] = r[:, None] * s[active] - (x * pc)[:, None] * self.I
        mult[active] = t / K
        if tangent:
            dpt = -(K / pc)[:, None] * self.I
            db = (6 * G / (M * pc) ** 2)[:, None] * s[active]
            rhs = np.stack((dpt, H[:, None] * dpt, -(r[:, None] ** 2) * db), axis=1)
            dx, dt, _ = np.linalg.solve(J, rhs).transpose(1, 0, 2)
            D[active] = (
                r[:, None, None] * self.dev[active]
                - np.einsum("e,i,ej->eij", pc, self.I, dx)
                - np.einsum("e,ei,ej->eij", c * r * r, s[active], dt)
            )
        return trial, D, mult, caps

    def update(self, stress, de):
        return self.integrate(stress, de, True)[:3]

    def commit(self, stress, de):
        sig, _, _, pc = self.integrate(stress, de, False)
        void = (1 + self.void) * np.exp(de[:, :3].sum(1)) - 1
        if np.any(void < 0):
            raise ArithmeticError("Cam-Clay void ratio below zero. Check strains.")
        self.pc, self.void = pc, void
        self.refresh(sig)


class DelayedElastic(SoilLaw):
    """Spring in series with a Kelvin unit. Exact held-stress time integration."""

    def __init__(self, E, nu, ratio, days, history):
        super().__init__(E, nu, 0, 0, False)
        self.ratio = ratio
        self.days = days
        self.history = history.copy()
        self.dt = 0.0

    def evaluate(self, stress, de):
        frac = -np.expm1(-self.dt / self.days)
        scale = 1 / (1 + frac * self.ratio)
        D = self.D * scale[:, None, None]
        sig = stress * scale[:, None] + np.einsum(
            "eij,ej->ei", D, de + frac[:, None] * self.history
        )
        return sig, D, frac

    def update(self, stress, de):
        sig, D, _ = self.evaluate(stress, de)
        return sig, D, np.zeros(len(sig))

    def commit(self, stress, de):
        sig, _, frac = self.evaluate(stress, de)
        elastic = np.linalg.solve(self.D, sig[:, :, None])[:, :, 0]
        self.history += frac[:, None] * (self.ratio[:, None] * elastic - self.history)


class JointedRock(SoilLaw):
    """Transversely isotropic elasticity and up to three in-plane joint sets.
    A joint set is (dip, friction, cohesion, dilation, tension), angles in degrees.
    """

    def __init__(self, E, nu, En, Gnt, dip, joints):
        from itertools import combinations

        E, nu, En, Gnt, dip = [
            x.ravel() for x in np.broadcast_arrays(E, nu, En, Gnt, dip)
        ]
        super().__init__(E, nu, 0.0, 0.0, False)
        if not 1 <= len(joints) <= 3 or np.any((E <= 0) | (En <= 0) | (Gnt <= 0)):
            raise ValueError(
                "Provide positive joint stiffness and one to three joint sets."
            )

        def transform(theta):
            c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))
            z = np.zeros_like(E)
            return np.stack(
                [
                    np.column_stack(x)
                    for x in (
                        (c * c, s * s, z, 2 * c * s),
                        (s * s, c * c, z, -2 * c * s),
                        (z, z, z + 1, z),
                        (-s * c, c * s, z, c * c - s * s),
                    )
                ],
                axis=1,
            )

        # nu is the in-plane ratio. Cross-coupling compliance uses geometric
        # mean stiffness, preserving reciprocity and the isotropic limit.
        T = transform(dip)
        v = np.column_stack((E, En, E))
        S = np.zeros_like(self.D)
        S[:, :3, :3] = -nu[:, None, None] / np.sqrt(v[:, :, None] * v[:, None, :])
        S[:, range(3), range(3)] = 1 / v
        S[:, 3, 3] = 1 / Gnt
        if np.min(np.linalg.eigvalsh(S)) <= 0:
            raise ValueError("Unstable anisotropic compliance.")
        self.D = np.linalg.inv(T.transpose(0, 2, 1) @ S @ T)
        normals = []
        flows = []
        limits = []
        for joint in joints:
            angle, phi, cohesion, psi, cap = [
                np.broadcast_to(x, E.shape) for x in joint
            ]
            if np.any(
                (psi < 0) | (phi < psi) | (phi >= 90) | (cohesion < 0) | (cap < 0)
            ):
                raise ValueError("Invalid joint shear strength or dilation.")
            R = transform(angle)
            n, t = R[:, 1], R[:, 3]
            for sign in (-1, 1):
                normals.append(sign * t + np.tan(np.radians(phi))[:, None] * n)
                flows.append(sign * t + np.tan(np.radians(psi))[:, None] * n)
                limits.append(cohesion)
            normals.append(n)
            flows.append(n)
            limits.append(cap)
        self.N = np.stack(normals, axis=1)
        self.A = self.D @ np.stack(flows, axis=2)
        self.c = np.stack(limits, axis=1)
        self.sets = [list(combinations(range(len(normals)), n)) for n in (1, 2, 3)]

    def update(self, stress, de):
        sig = stress + np.einsum("eij,ej->ei", self.D, de)
        f = np.einsum("eij,ej->ei", self.N, sig) - self.c
        todo = np.flatnonzero(f.max(1) > 1e-8)
        D = self.D.copy()
        mult = np.zeros(len(sig))
        for group in self.sets:
            for cols in group:
                if not len(todo):
                    return sig, D, mult
                N = self.N[todo][:, cols, :]
                A = self.A[todo][:, :, cols]
                mat = N @ A
                ok = np.linalg.cond(mat) < 1e10
                i = todo[ok]
                if not len(i):
                    continue
                inv = np.linalg.inv(mat[ok])
                lam = inv @ f[i][:, cols, None]
                delta = (A[ok] @ lam)[:, :, 0]
                accept = (lam.min(axis=(1, 2)) >= -1e-12) & (
                    (f[i] - np.einsum("eij,ej->ei", self.N[i], delta)).max(1) <= 1e-7
                )
                active = i[accept]
                sig[active] -= delta[accept]
                mult[active] = lam[accept].sum(axis=(1, 2))
                D[active] -= A[ok][accept] @ inv[accept] @ N[ok][accept] @ D[active]
                todo = todo[~np.isin(todo, active)]
        if len(todo):
            raise ArithmeticError(
                "No admissible joint return. Check the joint sets and loading."
            )
        return sig, D, mult


class Composite:
    """Dispatch stress integration by material, with independent history arrays."""

    def __init__(self, groups, count):
        self.groups = groups
        self.K = np.empty(count)
        self.G = np.empty(count)
        self.D = np.empty((count, 4, 4))
        self.refresh()

    def refresh(self):
        for ids, law in self.groups:
            self.K[ids], self.G[ids], self.D[ids] = law.K, law.G, law.D

    def update(self, stress, de):
        sig = np.empty_like(stress)
        D = np.empty_like(self.D)
        mult = np.empty_like(self.K)
        for ids, law in self.groups:
            sig[ids], D[ids], mult[ids] = law.update(stress[ids], de[ids])
        return sig, D, mult

    def commit(self, stress, de):
        for ids, law in self.groups:
            if hasattr(law, "commit"):
                law.commit(stress[ids], de[ids])
        self.refresh()
