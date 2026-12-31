"""Independent displacement strength trials, with an optional consistent-tangent corrector."""

import numpy as np
from scipy.sparse.linalg import splu


def peak(vector):
    return np.linalg.norm(vector.reshape(-1, 2), axis=1).max()


def yield_error(law, stress):
    """Maximum relative overstress, including the tension cutoff and boundary cells."""
    mid = (stress[:, 0] + stress[:, 1]) / 2
    rad = np.hypot((stress[:, 0] - stress[:, 1]) / 2, stress[:, 3])
    hi = np.maximum(stress[:, 2], mid + rad)
    lo = np.minimum(stress[:, 2], mid - rad)
    a, b, limit = law.envelope(hi, slice(None))
    violation = np.maximum(a * hi - b * lo - limit, hi - law.cut)
    scale = 1 + np.maximum(abs(hi), abs(lo)) + abs(limit)
    return float(
        np.max(
            np.where(getattr(law, "elastic_mask", False), 0, violation / scale),
            initial=0,
        )
    )


def localization(plastic, weights):
    """Fraction of weighted domain participating in irreversible strain (inverse concentration)."""
    w = abs(weights)
    total = w @ plastic
    if total <= 0:
        return 0.0
    return float(total**2 / ((w @ (plastic**2)) * w.sum()))


class TrialSolver:
    def __init__(self, body, stress, force, law, options, check):
        self.body, self.seed, self.law = body, stress, law
        self.rows = rows = body.free
        self.force = force
        self.check = check
        self.height = np.ptp(body.mesh.xy[:, 1])
        self.ties = getattr(body, "ties", None)
        self.K = body.stiffness(law.D) + body.members
        self.base_tie = 0
        if self.ties:
            self.base_tie, bars = self.ties.evaluate(np.zeros_like(force))
            self.K += bars
        self.solve = splu(self.K[rows][:, rows].tocsc()).solve
        self.scale = max(
            np.linalg.norm(force[rows]),
            np.linalg.norm(body.internal(stress)[rows]),
            1.0,
        )
        self.limit = options["iterations"]
        self.initial = options.get("initial_iterations") or min(250, self.limit)
        if not isinstance(self.initial, int) or not 16 <= self.initial <= self.limit:
            raise ValueError(
                "Initial trial budget must be between 16 and the iteration ceiling"
            )
        self.newton = options.get("newton", True)
        self.confirm = options.get("confirm_flow", False)

    def strain(self, u):
        return np.einsum("eij,ej->ei", self.body.B, u[self.body.dofs])

    def residual(self, sig, u):
        r = self.force - self.body.internal(sig) - self.body.members @ u
        if self.ties:
            r -= self.ties.evaluate(u, tangent=False)[0] - self.base_tie
        r = r[self.rows]
        norm = np.linalg.norm(r) / self.scale
        if not np.isfinite(norm):
            raise ArithmeticError("Non-finite reduction trial.")
        return r, norm

    def correct(self, law, anchor, u, de):
        """Newton with backtracking at a fixed stress history. Never commit a refused step."""
        rows = self.rows
        start = u
        for step in range(9):
            if self.check:
                self.check()
            sig, D, lam = law.update(anchor, de, tangent=True)
            r, norm = self.residual(sig, u)
            if norm <= 1e-5:
                if yield_error(law, sig) <= 1e-7:
                    return sig, u, lam, norm, step
                return None
            if step == 8:
                break
            tangent = self.body.stiffness(D) + self.body.members
            if self.ties:
                tangent += self.ties.evaluate(u)[1]
            # A small elastic regularization permits pivots at a plastic corner.
            tangent += 1e-6 * self.K
            correction = np.zeros_like(u)
            try:
                correction[rows] = splu(tangent[rows][:, rows].tocsc()).solve(r)
            except RuntimeError:
                return None
            if not np.isfinite(correction).all():
                return None
            dstrain = self.strain(correction)
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = u + alpha * correction
                if peak(candidate - start) > 0.02 * self.height:
                    continue
                strain = de + alpha * dstrain
                projected = law.update(anchor, strain, tangent=False)[0]
                if self.residual(projected, candidate)[1] < norm * (1 - 1e-4 * alpha):
                    u, de = candidate, strain
                    break
            else:
                break
        return None

    def run(self, factor):
        law = self.law.reduced(factor)
        u = np.zeros_like(self.force)
        sig = self.seed
        de = np.zeros_like(sig)
        plastic = np.zeros(len(sig))
        budget = self.initial
        attempts = steps = extensions = 0
        rates, errors = [], []
        ratio = acceleration = participation = 0.0
        tail = np.zeros_like(u)
        final = np.zeros_like(u)
        final_plastic = np.zeros_like(plastic)
        status = "uncertain"
        reason = "iteration ceiling"
        # Judge continuing movement over successive windows, never a single bad step.
        window = max(4, min(50, budget // 4))
        for j in range(1, self.limit + 1):
            if self.check and (j == 1 or j % 20 == 0):
                self.check()
            anchor = sig
            sig, _, lam = law.update(anchor, de, tangent=False)
            r, err = self.residual(sig, u)
            if err <= 1e-4 or (
                err <= 1e-3 and len(rates) > 10 and max(rates[-5:]) < 1e-6
            ):
                plastic += lam
                if yield_error(law, sig) <= 1e-7:
                    status, reason = "equilibrium", "force and yield"
                else:
                    reason = "yield violation"
                break

            if (
                self.newton
                and (j in (5, 32) or j == budget)
                and (
                    j == 5
                    or err < 0.005
                    and err < errors[max(0, j - 1 - window)] * 0.98
                )
            ):
                attempts += 1
                try:
                    result = self.correct(law, anchor, u, de)
                except (ArithmeticError, np.linalg.LinAlgError):
                    result = None
                if result is not None:
                    sig, u, lam, err, steps = result
                    plastic += lam
                    status, reason = "equilibrium", "Newton correction"
                    break
            plastic += lam
            du = np.zeros_like(u)
            du[self.rows] = self.solve(r)
            rates.append(peak(du) / self.height)
            errors.append(err)
            if (j - 1) % window == 0:
                tail[:] = 0
                recent = np.zeros_like(lam)
            tail += du
            recent += lam
            if j > 3 * self.limit // 4:
                final += du
                final_plastic += lam
            if j >= 3 * window and (j % window == 0 or j == budget):
                prior, middle, last = np.mean(
                    np.reshape(rates[-3 * window :], (3, window)), axis=1
                )
                ratio = last / max(prior, 1e-30)
                acceleration = (last - middle) / window
                participation = localization(recent, self.body.weights)
                stagnant = err >= 0.985 * errors[-2 * window]
                moving = peak(tail) / self.height > 1e-4
                # Near failure a temporary acceleration during redistribution can
                # reverse many iterations later. Reserve early exits for a
                # developed mechanism with substantial total displacement.
                if (
                    not self.confirm
                    and peak(u) > 0.01 * self.height
                    and moving
                    and participation > 0
                    and ratio >= 0.99
                    and stagnant
                    and last >= 0.99 * middle
                ):
                    status, reason = "flow", "persistent plastic movement"
                    break
            if j == budget:
                if j == self.limit:
                    # Use the entire tail for slow mechanisms. Require both a
                    # persistent imbalance and plastic movement at the cap.
                    w = self.limit // 8
                    prior, middle, last = np.mean(
                        np.reshape(rates[-3 * w :], (3, w)), axis=1
                    )
                    ratio = last / max(prior, 1e-30)
                    acceleration = (last - middle) / w
                    participation = localization(final_plastic, self.body.weights)
                    minimum = 0.90 if peak(u) > 0.01 * self.height else 0.99
                    if (
                        ratio >= minimum
                        and last >= minimum * middle
                        and err >= minimum * errors[-2 * w]
                        and participation > 0
                        and peak(final) / self.height > 1e-4
                    ):
                        status, reason, tail = "flow", "sustained tail movement", final
                    break
                # Spend a longer budget when residuals are falling. Probe short
                # windows for stalled or oscillatory trials, up to the same cap.
                improving = err < 0.95 * errors[-window]
                budget = min(
                    self.limit, budget * 2 if improving else budget + 4 * window
                )
                extensions += 1
            u += du
            de = self.strain(du)

        info = {
            "factor": factor,
            "status": status,
            "iterations": j,
            "residual": float(err),
            "movement": float(peak(u) / self.height),
            "rate_ratio": float(ratio),
            "acceleration": float(acceleration),
            "plastic_area": localization(plastic, self.body.weights),
            "active_area": participation,
            "yield_error": yield_error(law, sig),
            "newton_attempts": attempts,
            "newton_steps": steps,
            "extensions": extensions,
            "reason": reason,
        }
        if self.ties:
            info["reinforcement"] = self.ties.response(u)
        field = tail if status == "flow" else u
        strain = self.strain(field)
        shear = np.hypot(strain[:, 0] - strain[:, 1], strain[:, 3])
        return info, shear, np.linalg.norm(field.reshape(-1, 2), axis=1) * 12
