"""Mixed displacement–pressure consolidation on quadratic tetrahedra.

Consolidation owns the fixed spatial operators and last accepted state. A
_Step owns a single trial, including all Newton iterations. Failed trials
are discarded before retrying the two halves of the interval.
"""

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu

from fem3d_kernels import constitutive, constraint_projection, factor, substep_return
from fem3d_mesh import assemble, mass_shape


def _preconditioner(A):
    """Balance pressure and displacement units before sparse ordering."""
    diagonal = abs(A.diagonal())
    scale = 1 / np.sqrt(np.where(diagonal > 0, diagonal, 1.0))
    D = diags(scale)
    try:
        lu = splu(
            (D @ A @ D).tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.001,
            options={"SymmetricMode": True},
        )
    except RuntimeError as exc:
        raise ArithmeticError("Singular coupled system") from exc
    return LinearOperator(
        A.shape, matvec=lambda b: scale * lu.solve(b * scale), dtype=A.dtype
    )


class _ReusedLU:
    """Reuse the last direct factorization only to precondition the current tangent."""

    def __init__(self):
        self.preconditioner = None

    def __call__(self, A):
        if self.preconditioner is None:
            self.preconditioner = _preconditioner(A)

        def apply(rhs):
            x, info = gmres(
                A, rhs, M=self.preconditioner, rtol=1e-9, atol=0, restart=20, maxiter=2
            )
            if info == 0 and np.isfinite(x).all():
                return x
            self.preconditioner = _preconditioner(A)
            x = self.preconditioner @ rhs
            if not np.isfinite(x).all() or np.linalg.norm(A @ x - rhs) > 1.0e-7 * max(
                1.0e-12, np.linalg.norm(rhs)
            ):
                raise ArithmeticError("Inaccurate mixed system solve")
            return x

        return apply


def _snapshot(data, t, n):
    value = data(t) if callable(data) else data
    x = np.zeros(n) if value is None else np.broadcast_to(value, (n,)).astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite hydraulic input")
    return x


class Consolidation:
    """One phase, with time in the same units as the supplied hydraulic properties."""

    def __init__(self, solid, fixed, drains, times, storage, gamma_w):
        self.solid = solid
        self.gamma_w = gamma_w
        m = solid.mesh
        t = np.asarray(times, float)
        n = len(m.vertices)
        store = solid.field(storage)
        fixed = np.asarray(fixed, bool)
        drained = np.asarray(drains, bool)
        if (
            m.order != 2
            or solid.advanced is not None
            or solid.piles
            or solid.contacts is not None
            or not 0 < gamma_w < np.inf
            or np.any(store < 0)
        ):
            raise ValueError(
                "Use quadratic elastic, MC or HB solids, nonnegative storage and positive fluid weight."
            )
        if (
            fixed.shape != m.xyz.shape
            or drained.shape != (n,)
            or t.ndim != 1
            or not len(t)
            or not np.all(np.isfinite(t))
            or np.any(np.diff(np.r_[0.0, t]) <= 0)
        ):
            raise ValueError(
                "Check restraints, corner drains and increasing times after zero."
            )
        self.mesh = m
        self.fixed, self.drained = fixed, drained
        self.times, self.storage = t, store
        self.pids = np.flatnonzero(~drained)

    def assemble(self, k, ties, pressure_ties, boundary_pressure):
        """Assemble full operators for reactions and reduced blocks for the solve."""
        solid, m = self.solid, self.mesh
        n, drained, store, pids = len(m.vertices), self.drained, self.storage, self.pids
        if k is None:
            if drained.any() or boundary_pressure is not None:
                raise ValueError("Direct undrained loading requires a closed boundary")
            H = csr_matrix((n, n))
        else:
            H = solid.hydraulic(k)[0] / self.gamma_w
        S = assemble(
            mass_shape(1)[None] * (store * m.volume)[:, None, None],
            m.corners,
            m.corners,
            (n, n),
        )
        div = m.B[:, :3, :].sum(1).reshape(solid.n, solid.q, -1)
        Q = assemble(
            (div.transpose(0, 2, 1) @ m.L)
            * (m.volume * solid.biot / solid.q)[:, None, None],
            m.dofs,
            m.corners,
            (m.ndof, n),
        )
        K = solid.stiffness()
        P, _ = constraint_projection(
            self.fixed, ties, "Invalid consolidation constraint."
        )
        Ku = P.T @ K @ P
        C = (P.T @ Q)[:, pids]
        M = S[pids][:, pids]
        D = H[pids][:, pids]
        pressure_ties = tuple(pressure_ties)
        R = None
        if pressure_ties:
            R, self.pressure_map = constraint_projection(
                drained, pressure_ties, "Invalid corner pressure tie", reduced=True
            )
            C = C @ R
            M = R.T @ M @ R
            D = R.T @ D @ R
        self.K, self.Q, self.S, self.H = K, Q, S, H
        self.P, self.R = P, R
        self.Ku, self.C, self.M, self.D = Ku, C, M, D

    def initialize(
        self,
        *,
        initial,
        prescribed,
        acceleration,
        gravity,
        viscosity,
        control,
        loads,
        return_steps,
        cyclic,
        implicit_pressure,
    ):
        solid = self.solid
        if (
            not isinstance(return_steps, int)
            or return_steps < 1
            or (return_steps > 1 and (solid.law is None or cyclic is not None))
        ):
            raise ValueError(
                "Substeps require a plastic skeleton without cyclic overrides"
            )
        compliance = np.linalg.inv(solid.D) if return_steps > 1 else None
        if not 0 <= viscosity < np.inf or (cyclic is not None and acceleration is None):
            raise ValueError("Check retardation time and dynamic excitation")
        self.return_steps, self.compliance = return_steps, compliance
        self.viscosity, self.acceleration = viscosity, acceleration
        self._restore(initial, prescribed)
        self._set_control(control, loads)
        self.mass = solid.mass(gravity) if acceleration is not None else None
        self.velocity = np.zeros_like(self.u)
        self.accel = np.zeros_like(self.u)
        if self.R is not None and not np.allclose(self.p[self.pressure_map], self.p):
            raise ValueError("Restart pressures differ on tied nodes")
        self.origin = self.u.copy()
        self.history = None
        self._set_cyclic(cyclic, implicit_pressure)

    def _restore(self, initial, prescribed):
        m, fixed, solid = self.mesh, self.fixed, self.solid
        u = np.zeros(m.ndof)
        p = np.zeros(len(m.vertices))
        sigma = np.zeros((solid.n * solid.q, 6))
        plastic = np.zeros(len(sigma))
        if isinstance(initial, dict):
            if initial.get("_restart") is not solid or self.acceleration is not None:
                raise ValueError("Require a static continuation on the same solid")
            for key, dst in (
                ("pressure", p),
                ("effective", sigma),
                ("plastic", plastic),
                ("displacement", u.reshape(-1, 3)),
            ):
                a = np.asarray(initial[key], float)
                if dst.shape != a.shape or not np.isfinite(a).all():
                    raise ValueError("Inconsistent coupled restart data")
                dst[:] = a
            if np.any(u[fixed.ravel()]) and prescribed is None:
                raise ValueError("Restate nonzero prescribed displacements")
        elif initial is not None:
            if (
                not initial.active.all()
                or np.any(initial.pressure)
                or initial.displacement.shape != m.xyz.shape
                or np.any(initial.displacement[fixed])
            ):
                raise ValueError(
                    "Use an equilibrated full mesh with zero initial pressure and compatible supports"
                )
            u = initial.displacement.ravel().copy()
            sigma = initial.effective.copy()
            plastic = initial.plastic.copy()
        self.u, self.p, self.sigma, self.plastic = u, p, sigma, plastic

    def _set_control(self, control, loads):
        self.control = None
        self.multiplier = 1.0
        if control is not None:
            weights, target = control
            weights = np.asarray(weights, float).ravel()
            if (
                callable(loads)
                or not callable(target)
                or weights.shape != (self.mesh.ndof,)
                or not np.isfinite(weights).all()
                or not np.linalg.norm(self.P.T @ weights)
            ):
                raise ValueError(
                    "Use a constant pattern, free control weights and callable target"
                )
            self.control = weights, target
            self.multiplier = 0.0

    def _set_cyclic(self, cyclic, implicit_pressure):
        self.cyclic, self.implicit_pressure = cyclic, implicit_pressure
        m, solid, sigma = self.mesh, self.solid, self.sigma
        mobility = cyclic is not None and hasattr(cyclic, "response")
        if implicit_pressure and not mobility:
            raise ValueError("Implicit confinement requires a cyclic mobility law")
        if mobility and (
            solid.law is not None
            or np.any(sigma[:, cyclic.component])
            or not np.allclose(self.storage, cyclic.storage, atol=0)
        ):
            raise ValueError(
                "Cyclic mobility requires elastic matrix, matched storage and zero initial shear"
            )
        self.mobility = mobility
        if cyclic is None:
            return
        # Integrate contraction against linear pressure test functions.
        row = np.broadcast_to(m.corners[:, None, :], (solid.n, solid.q, 4))
        cols = np.broadcast_to(
            np.arange(len(sigma)).reshape(solid.n, solid.q, 1), row.shape
        )
        integration_weights = m.volume[:, None, None] * m.L[None, :, :] / solid.q
        W = csr_matrix(
            (integration_weights.ravel(), (row.ravel(), cols.ravel())),
            shape=(len(m.vertices), len(sigma)),
        )
        self.W = W
        if not mobility:
            return
        kshear = cyclic.component
        biaxial = np.ndim(kshear) == 1
        shape = m.B[:, kshear, :]
        count = 2 if biaxial else 1
        shape = shape.reshape(-1, m.dofs.shape[1])
        shear_map = csr_matrix(
            (
                shape.ravel(),
                np.repeat(m.dofs, solid.q * count, axis=0).ravel(),
                np.arange(len(shape) + 1) * shape.shape[1],
            ),
            shape=(len(shape), m.ndof),
        )
        self.biaxial, self.shear_map = biaxial, shear_map
        self.free_shear = shear_map @ self.P
        free = W[self.pids]
        self.Wfree = free if self.R is None else self.R.T @ free
        if implicit_pressure:
            self.pshape = diags(1 / m.weights) @ self.Wfree.T

    def strain_response(self, displacement):
        """Return stress, tangent and plastic multiplier from the accepted state."""
        solid = self.solid
        de = solid.strain((displacement - self.u).reshape(-1, 3))
        if self.return_steps > 1:
            return substep_return(
                self.sigma, de, solid.D, solid.law, self.return_steps, self.compliance
            )
        trial = self.sigma + np.einsum("nij,nj->ni", solid.D, de)
        if solid.law is not None:
            return constitutive(trial, solid.D, solid.law)
        return trial, solid.D, np.zeros(len(trial))

    def integrate(
        self,
        loads,
        sources,
        boundary_pressure,
        prescribed,
        *,
        max_iter,
        tol,
        plastic_limit,
        max_cuts,
        reuse_lu,
    ):
        if plastic_limit is not None and (
            self.solid.law is None or not 0 < plastic_limit < np.inf
        ):
            raise ValueError("A positive increment cap requires a plastic material")
        if max_iter < 1 or tol <= 0:
            raise ValueError("Check nonlinear iteration controls")
        if not isinstance(max_cuts, int) or max_cuts < 0:
            raise ValueError("Invalid cutback depth")
        self.last_dt = None
        self.factorize = _ReusedLU() if reuse_lu else factor
        pending = [(time, 0) for time in reversed(self.times)]
        accepted = 0.0
        while pending:
            time, depth = pending.pop()
            dt = time - accepted
            step = _Step(self, time, dt, loads, sources, boundary_pressure, prescribed)
            try:
                step.solve(max_iter, tol, max_cuts, plastic_limit)
            except ArithmeticError:
                mid = (time + accepted) * 0.5
                if depth >= max_cuts or not accepted < mid < time:
                    raise
                pending.extend([(time, depth + 1), (mid, depth + 1)])
                self.last_dt = None
                continue
            accepted = time
            yield step.accept(depth)


class _Step:
    """Newton trial. Only accept() advances the phase state and material history."""

    def __init__(self, phase, time, dt, loads, sources, boundary_pressure, prescribed):
        self.phase, self.time, self.dt = phase, time, dt
        m, fixed, drained = phase.mesh, phase.fixed, phase.drained
        f = np.asarray(loads(time) if callable(loads) else loads, float)
        if f.shape != m.xyz.shape or not np.isfinite(f).all():
            raise ValueError("Invalid load history.")
        self.trial_factor = phase.multiplier
        if phase.control is not None:
            self.control_weights, target = phase.control
            self.goal = float(target(time))
            if not np.isfinite(self.goal):
                raise ValueError("Invalid control target")
            self.pattern = f
            f = self.trial_factor * self.pattern
        self.force = f
        self._inertia()
        n = len(m.vertices)
        self.rate = _snapshot(sources, time, n)
        self.pn = phase.p.copy()
        self.pn[drained] = _snapshot(boundary_pressure, time, n)[drained]
        self.un = phase.u.copy()
        if prescribed is not None:
            values = np.asarray(prescribed(time), float)
            if (
                values.shape != fixed.shape
                or not np.isfinite(values).all()
                or np.any(values[~fixed])
            ):
                raise ValueError("Specify finite movements only on fixed components")
            self.un[fixed.ravel()] = values[fixed]

    def _inertia(self):
        phase = self.phase
        K, u, dt = phase.K, phase.u, self.dt
        extra = csr_matrix(K.shape)
        offset = np.zeros_like(u)
        if phase.viscosity:
            extra = K * (phase.viscosity / dt)
            offset = extra @ u
        if phase.acceleration is not None:
            ag = np.asarray(phase.acceleration(self.time), float)
            if ag.shape != (3,) or not np.isfinite(ag).all():
                raise ValueError("Supply a finite xyz ground acceleration")
            self.pred = u + dt * phase.velocity + dt**2 * phase.accel / 4
            extra = extra + phase.mass * (4 / dt**2)
            offset += phase.mass @ (
                4 * self.pred / dt**2 - np.tile(ag, len(phase.mesh.xyz))
            )
        self.extra, self.offset = extra, offset

    def _mobility(self, trial):
        phase = self.phase
        cyclic, m = phase.cyclic, phase.mesh
        kshear = cyclic.component
        g = phase.shear_map @ (self.un - phase.origin)
        confinement = self.pn if phase.implicit_pressure else phase.p
        self.pq = (confinement[m.corners] @ m.L.T).ravel()
        self.shear = g.reshape(-1, 2) if phase.biaxial else g
        D = phase.solid.D
        self.modulus = D[:, 5, 5] if phase.biaxial else D[:, kshear, kshear]
        tau, kt, self.source, self.ds, self.candidate_history = cyclic.response(
            self.shear, self.pq, self.modulus, phase.history
        )
        trial[:, kshear] = tau
        tangent = D.copy()
        if phase.biaxial:
            tangent[:, kshear[:, None], kshear] = kt
        else:
            tangent[:, kshear, kshear] = kt
        self.injection = phase.W @ self.source
        return tangent

    def _residuals(self, iteration):
        phase, solid = self.phase, self.phase.solid
        un, pn = self.un, self.pn
        self.trial, tangent, self.mult = phase.strain_response(un)
        if phase.mobility:
            tangent = self._mobility(self.trial)
        elif phase.cyclic is not None:
            # Freeze reversal events at the first coupled predictor. Re-evaluating
            # their sign at every Newton iteration can switch them on and off.
            if iteration == 0:
                self.injection = np.zeros_like(pn)
            elif iteration == 1:
                shear = solid.strain((un - phase.origin).reshape(-1, 3))[
                    :, phase.cyclic.component
                ]
                _, self.candidate_history = phase.cyclic.advance(shear, phase.history)
                previous = 0 if phase.history is None else phase.history[-1]
                self.injection = phase.W @ (self.candidate_history[-1] - previous)

        self.reaction = (
            solid.internal(self.trial)
            + solid.barK @ un
            - phase.Q @ pn
            - self.force.ravel()
            + self.extra @ un
            - self.offset
        )
        self.balance = (
            phase.Q.T @ (un - phase.u)
            + phase.S @ (pn - phase.p)
            + self.dt * (phase.H @ pn - self.rate)
        )
        if phase.cyclic is not None:
            self.balance -= self.injection
        self.fluid_error = self.balance[phase.pids]
        if phase.R is not None:
            self.fluid_error = phase.R.T @ self.fluid_error
        self.mech = phase.P.T @ self.reaction
        return tangent

    def _converged(self, tol):
        return (
            (
                self.phase.control is None
                or abs(self.control_weights @ self.un - self.goal)
                <= tol * max(1, abs(self.goal))
            )
            and np.linalg.norm(self.mech) <= tol * max(1, np.linalg.norm(self.force))
            and np.linalg.norm(self.fluid_error)
            <= tol * max(1, np.linalg.norm(self.dt * self.rate))
        )

    def _pressure_derivatives(self):
        """Perturb confinement at fixed committed history, pointwise in parallel."""
        phase = self.phase
        pq, cyclic = self.pq, phase.cyclic
        dpq = 1e-6 * cyclic.sigma
        plus = cyclic.response(self.shear, pq + dpq, self.modulus, phase.history)
        minus = cyclic.response(self.shear, pq - dpq, self.modulus, phase.history)
        dtau = (plus[0] - minus[0]) / (2 * dpq)
        dsource = (plus[2] - minus[2]) / (2 * dpq)
        count = 2 if phase.biaxial else 1
        stiff = csr_matrix(
            (
                dtau.ravel(),
                np.arange(dtau.size),
                count * np.arange(len(pq) + 1),
            ),
            shape=(len(pq), dtau.size),
        )
        return (phase.Wfree @ stiff @ phase.free_shear).T, phase.Wfree @ diags(
            dsource
        ) @ phase.pshape

    def _linear_solver(self, tangent, max_cuts):
        """Build the constrained tangent. Linear steps of equal duration share a solve."""
        phase, dt = self.phase, self.dt
        nonlinear = phase.solid.law is not None or phase.mobility
        if (
            not nonlinear
            and phase.last_dt is not None
            and np.isclose(phase.last_dt, dt, rtol=1e-12, atol=0)
        ):
            return phase.cached_solver

        P, C = phase.P, phase.C
        K = phase.solid.stiffness(tangent) if nonlinear else phase.K
        if phase.acceleration is not None or phase.viscosity:
            Ku = P.T @ (K + self.extra) @ P
        else:
            Ku = P.T @ K @ P if nonlinear else phase.Ku
        continuity, coupling = C.T, -C
        diffusion = phase.M + dt * phase.D
        if phase.mobility:
            ds = self.ds
            gradient = (
                csr_matrix(
                    (
                        ds.ravel(),
                        np.arange(ds.size),
                        2 * np.arange(len(ds) + 1),
                    ),
                    shape=(len(ds), ds.size),
                )
                if phase.biaxial
                else diags(ds)
            )
            continuity = continuity - phase.Wfree @ gradient @ phase.free_shear
            if phase.implicit_pressure:
                stress_deriv, source_deriv = self._pressure_derivatives()
                coupling = coupling + stress_deriv
                diffusion = diffusion - source_deriv
        try:
            phase.cached_solver = phase.factorize(
                bmat([[Ku, coupling], [continuity, diffusion]], format="csc")
            )
        except ArithmeticError:
            if phase.solid.law is None or not max_cuts:
                raise
            phase.cached_solver = factor(
                bmat(
                    [[Ku + 1e-3 * phase.Ku, -C], [C.T, phase.M + dt * phase.D]],
                    format="csc",
                )
            )
        phase.last_dt = dt
        return phase.cached_solver

    def _correction(self, solve):
        """Enforce displacement control along the load-pattern response, if requested."""
        P, C = self.phase.P, self.phase.C
        size = P.shape[1]
        x = solve(-np.r_[self.mech, self.fluid_error])
        self.change = 0.0
        if self.phase.control is not None:
            direction = solve(np.r_[P.T @ self.pattern.ravel(), np.zeros(C.shape[1])])
            projected = P.T @ self.control_weights
            sensitivity = projected @ direction[:size]
            if abs(sensitivity) < 1e-15:
                raise ArithmeticError("Control orthogonal to load response")
            self.change = (
                self.goal - self.control_weights @ self.un - projected @ x[:size]
            ) / sensitivity
            x += self.change * direction
        return x

    def _line_search(self, du, dp, reduced_u):
        phase = self.phase
        solid, P, C = phase.solid, phase.P, phase.C
        scale = max(1, np.linalg.norm(self.force))
        fluid = max(1, np.linalg.norm(self.dt * self.rate))
        norm = np.hypot(
            np.linalg.norm(self.mech) / scale, np.linalg.norm(self.fluid_error) / fluid
        )
        alpha = 1.0
        for _ in range(12):
            candidate = self.un + alpha * du
            sig = phase.strain_response(candidate)[0]
            if phase.implicit_pressure:
                shear = phase.shear_map @ (candidate - phase.origin)
                tau, _, volume, _, _ = phase.cyclic.response(
                    shear.reshape(-1, 2) if phase.biaxial else shear,
                    self.pq + alpha * (phase.pshape @ dp),
                    self.modulus,
                    phase.history,
                )
                sig[:, phase.cyclic.component] = tau
                flow = (
                    self.fluid_error
                    + alpha * (C.T @ reduced_u + (phase.M + self.dt * phase.D) @ dp)
                    - phase.Wfree @ (volume - self.source)
                )
            else:
                flow = (1 - alpha) * self.fluid_error
            test = P.T @ (
                solid.internal(sig)
                + solid.barK @ candidate
                - phase.Q @ self.pn
                - self.force.ravel()
            ) - alpha * (C @ dp)
            test += P.T @ (self.extra @ candidate - self.offset)
            if phase.control is not None:
                test -= alpha * self.change * (P.T @ self.pattern.ravel())
            if (
                np.hypot(np.linalg.norm(test) / scale, np.linalg.norm(flow) / fluid)
                < norm
            ):
                break
            alpha *= 0.5
        return alpha

    def solve(self, max_iter, tol, max_cuts, plastic_limit):
        phase = self.phase
        size = phase.P.shape[1]
        for it in range(max_iter + 1):
            tangent = self._residuals(it)
            if it and self._converged(tol):
                break
            if it == max_iter:
                raise ArithmeticError(
                    "Coupled equilibrium failed. Refine time increments."
                )
            x = self._correction(self._linear_solver(tangent, max_cuts))
            du, dp = phase.P @ x[:size], x[size:]
            alpha = 1.0
            if phase.implicit_pressure or (
                max_cuts and phase.solid.law is not None and it
            ):
                alpha = self._line_search(du, dp, x[:size])
            self.un += alpha * du
            self.pn[phase.pids] += alpha * (dp if phase.R is None else phase.R @ dp)
            if phase.control is not None:
                self.trial_factor += alpha * self.change
                self.force = self.trial_factor * self.pattern
        if plastic_limit is not None and np.max(abs(self.mult)) > plastic_limit:
            raise ArithmeticError(
                "Plastic increment limit exceeded. Increase max_cuts."
            )
        self.iterations = it
        self.correction = x

    def accept(self, depth):
        phase = self.phase
        if not np.isfinite(self.correction).all():
            raise ArithmeticError("Nonfinite consolidation result")
        phase.multiplier = self.trial_factor
        phase.sigma = self.trial
        phase.plastic += self.mult
        if phase.acceleration is not None:
            next_accel = 4 * (self.un - self.pred) / self.dt**2
            phase.velocity = phase.velocity + self.dt * (phase.accel + next_accel) / 2
            phase.accel = next_accel
        if phase.mobility:
            phase.history = self.candidate_history
        elif phase.cyclic is not None:
            accepted_shear = phase.solid.strain(
                (self.un - phase.origin).reshape(-1, 3)
            )[:, phase.cyclic.component]
            phase.history = (accepted_shear, *self.candidate_history[1:])
        phase.u, phase.p = self.un, self.pn
        return self._result(depth)

    def _result(self, depth):
        phase = self.phase
        plastic = phase.plastic
        weights_plastic = np.repeat(phase.mesh.volume / phase.solid.q, phase.solid.q)
        integral = weights_plastic @ abs(plastic)
        squared = weights_plastic @ (plastic**2)
        return {
            "peak_plastic_increment": np.max(abs(self.mult)),
            "plastic_volume_fraction": integral**2 / (weights_plastic.sum() * squared)
            if squared
            else 0.0,
            "time": self.time,
            "displacement": phase.u.reshape(-1, 3).copy(),
            "pressure": phase.p.copy(),
            "effective": phase.sigma.copy(),
            "plastic": plastic.copy(),
            "iterations": self.iterations,
            "reaction": self.reaction.reshape(-1, 3),
            "balance": self.balance,
            "drained_volume": -self.balance[phase.drained].sum(),
            "fluid_residual": np.linalg.norm(self.fluid_error),
            "mechanical_residual": np.linalg.norm(self.mech)
            / max(1, np.linalg.norm(self.force)),
            "_restart": None if phase.acceleration is not None else phase.solid,
            "load_factor": phase.multiplier,
            "cut_depth": depth,
            "velocity": phase.velocity.reshape(-1, 3).copy(),
            "acceleration": phase.accel.reshape(-1, 3).copy(),
            "generated_volume": self.injection.sum()
            if phase.cyclic is not None
            else 0.0,
        }
