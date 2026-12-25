"""Structural inertia, embedded pile transfer and elastoplastic bending."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags, eye, kron

from fem_dynamics import G


def member_mass(points, weight):
    """Consistent translational mass. Weight in lb/ft per unit section width."""
    length = np.linalg.norm(np.diff(points, axis=0), axis=1)
    side = weight / (6 * G) * length
    main = 2 * (np.r_[0.0, side] + np.r_[side, 0.0])
    return kron(diags((side, main, side), (-1, 0, 1)), eye(2), format="csr")


def transfer_pile(m, relative, tr, D, slip):
    """Uniform or linearly varying shaft limit, compression-only foot.

    The reference area for horizontal contact is the projected area. Integrate
    the vertical law over the circumference, then add the discrete foot force.
    """
    o = m["object"]
    t = relative[:, 0]
    if o["skin_top"] or o["skin_base"]:
        strength = np.linspace(o["skin_top"], o["skin_base"], len(t))
        trial = o["kt"] * (t - m["slip"])
        tr[:, 0] = np.clip(trial, -strength, strength)
        slip[:] = t - tr[:, 0] / o["kt"]
        D[:, 0, 0] = np.where(abs(trial) < strength, o["kt"], 0.0)
        D[:, 0, 1] = 0.0
        # Keep traction output in physical units, integrate shear over πD.
        factor = np.pi
    else:
        factor = 1.0
    area = np.pi * o["diameter"] ** 2 / 4 / o["spacing"]
    trial = o["kn"] * (t[-1] - m["toe_set"])
    limit = o["toe_limit"]
    pressure = np.clip(trial, 0, limit)
    tangent = area * o["kn"] if 0 <= trial < limit else 0.0
    permanent = max(m["toe_set"], t[-1] - pressure / o["kn"]) if limit else 0.0
    return factor, area * pressure, tangent, permanent


class PlasticBeam:
    """Condensed Euler–Bernoulli beam with perfectly plastic moment hinges.

    For a straight uniform member the slope jump at each interior node is
    the sum of the elastic flexibility times the nodal moments and the
    plastic rotations. Return in the elastic energy metric subject to |M|≤Mp.
    """

    def __init__(self, m):
        d = np.subtract(*m["ends"][::-1])
        n = len(m["local"]) // 2
        length = np.linalg.norm(d)
        t = d / length
        step = length / (n - 1)
        ea, ei = m["stiffness"]
        S = np.kron(np.diff(np.eye(n), n=2, axis=0) / step, [-t[1], t[0]])
        A = np.kron(np.diff(np.eye(n), axis=0), t)
        self.axial = ea / step * (A.T @ A)
        self.S = S
        self.F = (
            step
            / (6 * ei)
            * (4 * np.eye(n - 2) + np.eye(n - 2, k=1) + np.eye(n - 2, k=-1))
        )
        self.limit = m["object"]["moment_limit"] / m["object"].get("spacing", 1.0)
        self.rotation = m["rotation"].copy()

    def evaluate(self, u, commit=False):
        angle = self.S @ u - self.rotation
        moment = np.linalg.solve(self.F, angle)
        free = np.ones(len(angle), bool)
        if np.any(abs(moment) > self.limit):
            # Solve the bound-constrained complementary energy, then polish
            # free ordinates before differentiating the active set.
            B = self.F / self.F[0, 0]
            target = angle / (self.limit * self.F[0, 0])

            def energy(x):
                a = B @ x
                return x @ (0.5 * a - target), a - target

            sol = minimize(
                energy,
                np.clip(moment / self.limit, -1.0, 1.0),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-1.0, 1.0)] * len(moment),
                options=dict(ftol=1e-15, gtol=1e-11),
            )
            moment = self.limit * sol.x
            free = abs(sol.x) < 1 - 1e-9
            moment[~free] = self.limit * np.sign(moment[~free])
            moment[free] = np.linalg.solve(
                self.F[free][:, free],
                angle[free] - self.F[free][:, ~free] @ moment[~free],
            )
            residual = angle - self.F @ moment
            if np.max(abs(moment)) > self.limit * (1 + 1e-7) or np.any(
                residual[~free] * np.sign(moment[~free]) < -1e-9
            ):
                raise ArithmeticError("Moment return failed. Reduce load increments.")
            if commit:
                self.rotation += residual
        K = self.axial + self.S[free].T @ np.linalg.solve(
            self.F[free][:, free], self.S[free]
        )
        self.moment = moment
        return self.axial @ u + self.S.T @ moment, csr_matrix(K)
