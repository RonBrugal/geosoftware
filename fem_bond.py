"""Static condensation of axial bar displacement and distributed interface slip."""

import numpy as np
from scipy.sparse import csc_matrix, diags, eye, vstack
from scipy.sparse.linalg import splu


class Bond:
    """Straight, embedded, tension-only bar. All forces are per unit out-of-plane width.

    Internal unknowns are segment tensions. At a station, the difference of
    the adjacent tensions equals the shear transferred through its tributary
    length. Dual multipliers of the two shear limits are irreversible slips.
    """

    def __init__(self, item, lengths, directions, previous):
        n = len(lengths)
        if not np.allclose(directions, directions[0], atol=1e-7):
            raise ValueError(
                "Slip requires straight reinforcement with ordered stations"
            )
        tributary = (np.r_[lengths, 0] + np.r_[0, lengths]) / 2
        self.k = item["EA"] / lengths
        self.capacity = item["capacity"]
        self.shear = item["bond_strength"] * tributary
        # Zero development length from the start allows tension to rise
        # without a transfer cap in that direction. Tension remains bounded.
        self.reverse = (
            np.full(n + 1, self.capacity)
            if item.get("free_development_start")
            else self.shear
        )
        self.spring = item["bond_stiffness"] * tributary
        if (
            not np.isfinite(np.r_[self.shear, self.spring, self.k, self.capacity]).all()
            or min(self.shear.min(), self.spring.min(), self.capacity, self.k.min())
            <= 0
        ):
            raise ValueError("Use finite positive bar and interface properties")
        self.slip = np.asarray(previous.get("slip", np.zeros(n + 1)), float)
        if self.slip.shape != (n + 1,) or not np.isfinite(self.slip).all():
            raise ValueError("Check interface slip history")
        self.D = diags(
            [-np.ones(n), np.ones(n)], [0, 1], shape=(n, n + 1), format="csr"
        )
        self.flex = (
            diags(1 / self.k) + self.D @ diags(1 / self.spring) @ self.D.T
        ).tocsc()
        self.B = vstack([eye(n), -eye(n), self.D.T, -self.D.T], format="csc")
        self.bounds = np.r_[
            np.full(n, self.capacity), np.zeros(n), self.shear, self.reverse
        ]
        self.elastic = splu(self.flex)

    def _active_set(self, rhs):
        """Recover a compatible primal/dual solution if cone tolerances lose accuracy.

        Start from zero tension, a feasible point. The stiffness scaling
        keeps both the tensile and slip equations dimensionless.
        """
        n = len(rhs)
        scale = self.capacity
        length = scale * max(1 / self.k)
        hessian = self.flex.toarray() * (scale / length)
        load = rhs / length
        limits = self.bounds / scale
        A = self.B.toarray()
        x = np.zeros(n)
        active = []
        for _ in range(12 * n + 30):
            constraints = A[active]
            m = len(active)
            K = np.block([[hessian, constraints.T], [constraints, np.zeros((m, m))]])
            sol = np.linalg.solve(K, np.r_[load, limits[active]])
            target, dual = sol[:n], sol[n:]
            step = target - x
            change = A @ step
            blocked = change > 1e-12
            blocked[active] = False
            alpha = np.divide(
                limits - A @ x, change, out=np.full_like(change, np.inf), where=blocked
            )
            i = int(np.argmin(alpha))
            if alpha[i] < 1 - 1e-11:
                x += max(alpha[i], 0.0) * step
                active.append(i)
                continue
            x = target
            if m and dual.min() < -1e-11:
                active.pop(int(dual.argmin()))
                continue
            multipliers = np.zeros_like(limits)
            multipliers[active] = dual * length
            z = multipliers[2 * n :]
            return x.clip(0, 1) * scale, z[: n + 1] - z[n + 1 :]
        raise ArithmeticError("Reinforcement active set did not stabilize")

    def solve(self, trial, old, tangent):
        """Minimize complementary energy subject to tensile and bond limits."""
        n = len(trial)
        q0 = self.D.T @ np.clip(old, 0, self.capacity)
        rhs = trial / self.k + self.D @ (q0 / self.spring)
        f = self.elastic.solve(rhs)
        sliding = np.zeros(n + 1)
        if np.any(self.B @ f > self.bounds):
            # Use the same force and energy scales for the dual and primal
            # variables. Tighten the solve before accepting a slipping station.
            import clarabel

            scale = self.capacity
            length = np.max(1 / self.k) * scale
            settings = clarabel.DefaultSettings()
            settings.verbose = False
            settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
            result = clarabel.DefaultSolver(
                self.flex * (scale / length),
                -rhs / length,
                self.B,
                self.bounds / scale,
                [clarabel.NonnegativeConeT(len(self.bounds))],
                settings,
            ).solve()
            if result.status not in (
                clarabel.SolverStatus.Solved,
                clarabel.SolverStatus.AlmostSolved,
            ):
                raise ArithmeticError("Reinforcement bond equilibrium unresolved")
            f = np.clip(np.asarray(result.x) * scale, 0, self.capacity)
            dual = np.asarray(result.z)[2 * n :] * length
            sliding = dual[: n + 1] - dual[n + 1 :]
        for attempt in range(2):
            q = self.D.T @ f
            ds = (q - q0) / self.spring + sliding
            actual = trial - self.k * (self.D @ ds)
            err = max(
                np.max(abs(f - np.clip(actual, 0, self.capacity))),
                np.max(q - self.shear),
                np.max(-q - self.reverse),
            )
            if err <= 2e-5 * self.capacity:
                break
            if attempt:
                raise ArithmeticError(
                    "Incompatible axial tension and interface transfer"
                )
            f, sliding = self._active_set(rhs)
        K = None
        if tangent:
            # Saturated interior stations tie adjacent tension increments.
            # A slack/yielding segment or saturated end fixes its whole group.
            locked = (q >= self.shear * (1 - 1e-6)) | (-q >= self.reverse * (1 - 1e-6))
            ids = np.r_[0, np.cumsum(~locked[1:-1])]
            fixed = (f <= 1e-7 * self.capacity) | (f >= (1 - 1e-7) * self.capacity)
            fixed[0] |= locked[0]
            fixed[-1] |= locked[-1]
            group = np.unique(ids[~np.isin(ids, ids[fixed])])
            free = np.flatnonzero(np.isin(ids, group))
            T = csc_matrix(
                (np.ones(len(free)), (free, np.searchsorted(group, ids[free]))),
                shape=(n, len(group)),
            )
            K = T @ csc_matrix(np.linalg.inv((T.T @ self.flex @ T).toarray())) @ T.T
        return f, actual, ds, K
