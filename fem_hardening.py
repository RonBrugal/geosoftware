"""History-dependent stress returns for sections and 3D solids.

Principal values internally use compression-positive, descending order. Public
vectors use the same tension-positive convention as section_fem. All stresses
are in psf. Arguments for each group share a common material definition.
"""

import numpy as np

from mohr_coulomb import MohrCoulomb
from section_fem import SoilLaw

I = np.array([1.0, 1.0, 1.0, 0.0])
# Columns for the staged integration-point state. A family change resets history.
FAMILY, PC, SHEAR, BULK, BRANCH, START, REVERSALS = range(7)
MEMORY = slice(7, 11)
SIZE = 11


def principal(stress):
    tensor = np.zeros((len(stress), 3, 3))
    tensor[:, range(3), range(3)] = stress[:, :3]
    tensor[:, 0, 1] = tensor[:, 1, 0] = stress[:, 3]
    if stress.shape[1] == 6:
        tensor[:, 1, 2] = tensor[:, 2, 1] = stress[:, 4]
        tensor[:, 2, 0] = tensor[:, 0, 2] = stress[:, 5]
    eig, V = np.linalg.eigh(tensor)
    return -eig, V


def packed(x, V, width=4):
    T = -(V * x[:, None, :]) @ V.transpose(0, 2, 1)
    if width == 6:
        return T[:, [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
    return T[:, [0, 1, 2, 0], [0, 1, 2, 1]]


def project_order(x):
    """Orthogonal projection onto ordered triples. Pool crossed eigenvalues."""
    a, b, c = x.T
    mean = (a + b + c) / 3
    ab, bc = (a + b) / 2, (b + c) / 2
    hi = np.maximum(np.maximum(a, ab), mean)
    lo = np.minimum(np.minimum(c, bc), mean)
    return np.column_stack((hi, a + b + c - hi - lo, lo))


def cap_direction(x, alpha, fac):
    """Implicit return of q_tilde along the normal of its quadratic.

    Solve y = x - fac * q(y) * grad(q(y)), including both triaxial
    corners. On a corner, the derivative in the tied group is averaged.
    """
    w = np.array([1.0, alpha - 1.0, -alpha])
    result = x - (fac * (x @ w) / (1 + fac * (w @ w)))[:, None] * w
    top = result[:, 0] < result[:, 1]
    low = result[:, 1] < result[:, 2]
    for mask, normal in (
        (top, np.array([0.5, 0.5, -1.0]) * alpha),
        (low, np.array([1.0, -0.5, -0.5])),
    ):
        if mask.any():
            q = (x[mask] @ normal) / (1 + fac[mask] * (normal @ normal))
            result[mask] = x[mask].mean(1)[:, None] + q[:, None] * normal / (
                normal @ normal
            )
    return result


def slope(k, nu, ratio):
    """Material Models Manual §10, eq. 10-13."""
    t = (1 + 2 * k) * (1 - 2 * nu) * ratio - (1 - k) * (1 + nu)
    if not 0 < k < 1 or ratio <= 1 or t <= 0:
        raise ValueError("Check K₀nc, unloading ν and compression to swelling ratio.")
    return 3 * np.sqrt(
        ((1 - k) / (1 + 2 * k)) ** 2 + (1 - k) * (1 - 2 * nu) * (ratio - 1) / t
    )


class HistoryLaw(SoilLaw):
    def __init__(self, stress, nu, params, state, tag):
        self.v = nu
        self.params = params
        self.width = stress.shape[1]
        self.history = (
            np.zeros((len(stress), SIZE + self.width - 4))
            if state is None
            else state.copy()
        )
        self.new = self.history[:, FAMILY] != tag
        self.history[self.new] = 0.0
        self.history[:, FAMILY] = tag

    def update(self, stress, de):
        sig, _h, mult = self.integrate(stress, de)
        # Differentiate the complete discrete update, including the rotation
        # of principal directions and all active surfaces. Never commit trials.
        D = np.empty_like(self.D)
        for j in range(self.width):
            step = np.zeros_like(de)
            step[:, j] = 1e-8
            D[:, :, j] = (
                self.integrate(stress, de + step)[0]
                - self.integrate(stress, de - step)[0]
            ) / 2e-8
        if not np.isfinite(D).all() or not np.isfinite(sig).all():
            raise ArithmeticError("Non-finite material return. Reduce the increment.")
        return sig, D, mult

    def commit(self, stress, de):
        sig, self.history, _ = self.integrate(stress, de)
        self.refresh(sig)

    def elasticity(self, E):
        SoilLaw.__init__(self, E, self.v, 0.0, 0.0, False)
        if self.width == 6:
            self.I = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            dyad = np.outer(self.I, self.I)
            self.vol = self.K[:, None, None] * dyad
            self.dev = self.G[:, None, None] * (
                np.diag([2, 2, 2, 1, 1, 1]) - 2 / 3 * dyad
            )
            self.D = self.dev + self.vol


class CapLaw(HistoryLaw):
    def __init__(self, stress, nu, params, state, tag, c):
        super().__init__(stress, nu, params, state, tag)
        phi = params["phi"]
        if phi <= 0:
            raise ValueError(
                "Pressure-dependent cap models require positive effective friction."
            )
        self.sin = np.sin(np.radians(phi))
        self.shift = c / np.tan(np.radians(phi))
        self.alpha = (3 + self.sin) / (3 - self.sin)
        self.k = params["k_nc"] or (1 - self.sin)
        self.failure = MohrCoulomb(
            np.ones(len(stress)), nu, phi, c, params["dilation"], params["tension"]
        )
        self.history[self.new, PC] = params["pc"]

    def q(self, x):
        return x[:, 0] + (self.alpha - 1) * x[:, 1] - self.alpha * x[:, 2]

    def initial(self, stress):
        """Use explicit isotropic pc or calculate it from the K0nc reference path."""
        x = principal(stress)[0]
        m = self.params
        if m["ocr"] or m["pop"]:
            vertical = (
                np.maximum(-stress[:, 2 if self.width == 6 else 1], 0.0)
                * max(m["ocr"], 1.0)
                + m["pop"]
            )
            ref = vertical[:, None] * np.array([1.0, self.k, self.k])
            self.history[self.new, PC] = np.maximum(1.0, self.equiv(ref)[self.new])
        self.history[self.new, PC] = np.maximum(
            self.history[self.new, PC], self.equiv(x)[self.new]
        )

    def limit(self, sig, fraction=None):
        failure = self.failure
        if fraction is not None and np.any(fraction < 1):
            # Restrict final perfect-plastic flow as well as pre-failure shear.
            # A line search must leave the base material definition untouched.
            from copy import copy

            failure = copy(failure)
            failure.flow = self.failure.flow * fraction
        if self.width == 6:
            x, V = principal(sig)
            vals = -x[:, ::-1]
            a, b, k = failure.envelope(vals[:, 0], slice(None))
            ids = np.flatnonzero(
                (a * vals[:, 0] - b * vals[:, 2] > k + 1e-8)
                | (vals[:, 0] > failure.cut + 1e-8)
            )
            mult = np.zeros(len(sig))
            if len(ids):
                y, _, mult[ids] = failure._principal(vals[ids], ids, True)
                sig[ids] = packed(-y[:, ::-1], V[ids], 6)
            return sig, mult
        result, _, mult = failure.update(sig, np.zeros_like(sig), False)
        return result, mult


class HardeningSoil(CapLaw):
    """Shear and compression hardening. See Material Models §§6 and 7."""

    def __init__(self, stress, params, state=None, small=False, cohesion=None):
        m = params
        super().__init__(
            stress, m["nu"], m, state, 1, m["c"] if cohesion is None else cohesion
        )
        self.small = small
        # START is unused by the HS family. Store accumulated logarithmic
        # volume change so that cap compaction can reactivate dilatancy.
        self.dilation_limit = None
        emax = m.get("hs_emax", 0.0)
        if emax != 0:
            if not np.isfinite(emax) or not 0 <= m["e0"] <= emax:
                raise ValueError("HS dilatancy cutoff requires 0 ≤ e₀ ≤ emax.")
            self.dilation_limit = np.log((1 + emax) / (1 + m["e0"]))
        self.ref = m["p_ref"]
        self.ur = m["E_ur"] * 1000
        self.ei = 2000 * m["E_50"] / (2 - m["rf"])
        self.power = m["m_power"]
        self.rf = m["rf"]
        self.g_ratio = m["G_0"] * 1000 * 2 * (1 + self.v) / self.ur
        self.g07 = m["gamma07"]
        if self.ur <= self.ei or (small and self.g_ratio < 1):
            raise ValueError(
                "Require Eur > 2 E50 / (2 − Rf) and G₀ ≥ Gur for small strains."
            )
        self.ratio = (
            self.ur
            / (1000 * m["E_oed"])
            * self.k
            / ((1 + 2 * self.k) * (1 - 2 * self.v))
        )
        # Estimate the ellipse aspect from the manual's approximate ratio
        # (§6.5). Reconcile the cap modulus with the specified constrained
        # modulus. On the normally consolidated K0 ray, σv = p_ref,
        # p = v σv and pc = r σv. With zero shear dilatancy along that ray,
        # dεv/dσv = v / Kur + (Ks/Kc - 1) r / Kcap = 1 / Eoed.
        self.M = slope(self.k, self.v, max(self.ratio, 1.0001))
        self.Kref = self.ur / (3 * (1 - 2 * self.v))
        v = (1 + 2 * self.k) / 3
        r = np.hypot(v, (1 - self.k) / self.M)
        shift = self.shift / self.ref
        elastic = ((self.k + shift) / (1 + shift)) ** self.power
        cap = ((r + shift) / (1 + shift)) ** self.power
        self.ratio = 1 + (self.Kref / (1000 * m["E_oed"]) - v / elastic) * cap / r
        if np.any(self.ratio <= 1):
            raise ValueError(
                "Eoed exceeds elastic constrained stiffness along the K₀ path. Review Eur, ν and pressure exponent."
            )
        sinpsi = np.sin(np.radians(m["dilation"]))
        self.cv = (self.sin - sinpsi) / (1 - self.sin * sinpsi)
        self.initial(stress)
        x = principal(stress)[0]
        self.history[self.new, SHEAR] = self.demand(x)[self.new]
        self.refresh(stress)

    def equiv(self, x):
        return np.hypot(x.mean(1), self.q(x) / self.M)

    def scale(self, x):
        return (
            np.maximum(1.0, x[:, 2] + self.shift) / (self.ref + self.shift)
        ) ** self.power

    def refresh(self, stress):
        self.elasticity(self.ur * self.scale(principal(stress)[0]))

    def demand(self, x):
        q = x[:, 0] - x[:, 2]
        qf = 2 * self.sin / (1 - self.sin) * np.maximum(1.0, x[:, 2] + self.shift)
        fraction = np.clip(q / qf, 0.0, 1.0)
        return (
            2
            * q
            * (1 / (self.ei * (1 - self.rf * fraction)) - 1 / self.ur)
            / self.scale(x)
        )

    def overlay(self, de, h):
        """Integrated Hardin–Drnevich branch, bounded below by Gur."""
        if not self.small:
            return np.ones(len(de))
        dev = de - de[:, :3].mean(1)[:, None] * self.I

        # Engineering shear component carries half the tensor norm weight.
        def dot(a, b):
            return (a * b).sum(1) - 0.5 * (a[:, 3:] * b[:, 3:]).sum(1)

        hist = h[:, MEMORY.start : MEMORY.start + self.width]
        reverse = dot(dev, hist) < -1e-24
        hist[reverse] = 0.0
        h[reverse, BRANCH] = 1.0
        h[reverse, REVERSALS] += 1
        b = 0.385 / self.g07 / (1 + h[:, BRANCH])
        g = np.sqrt(1.5 * dot(hist, hist))
        hist += dev
        end = np.sqrt(1.5 * dot(hist, hist))
        cut = (np.sqrt(self.g_ratio) - 1) / b
        lower, upper = np.minimum(g, end), np.maximum(g, end)
        width = upper - lower
        stop = np.minimum(upper, cut)
        ratio = self.g_ratio / ((1 + b * lower) * (1 + b * stop))
        portion = np.divide(
            np.maximum(stop - lower, 0),
            width,
            out=(lower < cut).astype(float),
            where=width > 1e-16,
        )
        return 1 + portion * (ratio - 1)

    def shear_flow(self, scale, old, fraction):
        # In 3D HSsmall, only mobilise the primary plastic shear branch as
        # the overlay degrades. Otherwise infinitesimal virgin shear is
        # immediately limited by E50, even at zero deviatoric stress.
        weight = 1.0
        if self.small and self.width == 6 and self.g_ratio > 1:
            weight = np.clip((self.g_ratio - scale) / (self.g_ratio - 1), 0.0, 1.0)
        mobilized = np.clip(
            (old[:, 0] - old[:, 2])
            / np.maximum(1e-9, old[:, 0] + old[:, 2] + 2 * self.shift),
            0.0,
            self.sin,
        )
        dilation = np.where(
            mobilized < 0.75 * self.sin,
            0.0,
            np.maximum(0.0, (mobilized - self.cv) / (1 - mobilized * self.cv)),
        )
        dilation *= fraction
        # Plastic compression positive, sum(n) = -sin(psi_m).
        n = np.column_stack(
            ((1 - dilation) * 0.5, np.zeros(len(old)), -0.5 * (1 + dilation))
        )
        direction = scale[:, None] * (
            2 * self.G[:, None] * n - ((self.K - 2 * self.G / 3) * dilation)[:, None]
        )
        return direction, weight

    def shear_return(self, x, h, scale, direction, weight):
        start = h[:, SHEAR]
        active = weight * (self.demand(x) - start) > 1e-13
        if not active.any():
            return x
        q = x[:, 0] - x[:, 2]
        lo = np.zeros(len(x))
        hi = np.where(active, 2 * q / (self.G * scale), 0.0)
        for _ in range(38):
            d = (lo + hi) / 2
            y = project_order(x - d[:, None] * direction)
            more = weight * (self.demand(y) - start) > d
            lo, hi = np.where(more, d, lo), np.where(more, hi, d)
        h[:, SHEAR] += hi
        return project_order(x - hi[:, None] * direction)

    def harden(self, pc, t):
        ref = self.ref + self.shift
        base = (pc + self.shift) / ref
        power = 1 - self.power
        z = t * self.Kref / (self.ratio - 1) / ref
        return (
            ref
            * (
                base * np.exp(z)
                if abs(power) < 1e-9
                else (base**power + power * z) ** (1 / power)
            )
            - self.shift
        )

    def intersection(self, trial, h, scale, direction, weight, active):
        """Simultaneous return when cap projection changes shear demand.

        Complementarity in plastic shear and plastic volume. The two equations
        are scaled in strain units. A vanishing multiplier releases that surface.
        Flow direction is frozen at the beginning of the increment, as for
        shear alone. Never write trial history back to the committed state.
        """
        pc = self.history[:, PC]
        start = self.history[:, SHEAR]
        bulk = self.history[:, BULK]
        K, G = self.K * scale, self.G * scale

        def residual(d, t):
            z = project_order(trial - d[:, None] * direction)
            p = z.mean(1) - K * t
            fac = 2 * G * t / (self.M**2 * np.maximum(p, 1e-9))
            y = cap_direction(z, self.alpha, fac) - (K * t)[:, None]
            shear = weight * (self.demand(y) - start)
            cap = (self.equiv(y) - self.harden(pc, t)) / K
            return np.c_[d - np.maximum(0.0, shear), np.minimum(t, -cap)], y

        amounts = np.c_[h[:, SHEAR] - start, h[:, BULK] - bulk]
        for _ in range(18):
            r, y = residual(*amounts.T)
            norm = np.max(abs(r), axis=1)
            pending = active & (norm > 2e-11)
            if not pending.any():
                if not np.isfinite(r[active]).all():
                    raise ArithmeticError("Invalid shear/cap return")
                d, t = amounts.T
                h[active, SHEAR] = (start + d)[active]
                h[active, BULK] = (bulk + t)[active]
                h[active, PC] = self.harden(pc, t)[active]
                return y[active]
            # Independent 2 by 2 Newton systems at the active points.
            jac = np.empty((len(r), 2, 2))
            for k in range(2):
                shifted = amounts.copy()
                dx = 1e-9 + 1e-6 * shifted[:, k]
                shifted[:, k] += dx
                jac[:, :, k] = (residual(*shifted.T)[0] - r) / dx[:, None]
            step = np.zeros_like(amounts)
            try:
                step[pending] = np.linalg.solve(jac[pending], r[pending, :, None])[
                    :, :, 0
                ]
            except np.linalg.LinAlgError as exc:
                raise ArithmeticError(
                    "Singular shear/cap return. Reduce the increment."
                ) from exc
            for _ in range(12):
                candidate = np.maximum(amounts - step, 0.0)
                err, _ = residual(*candidate.T)
                improved = pending & (np.max(abs(err), axis=1) < norm)
                amounts[improved] = candidate[improved]
                pending &= ~improved
                if not pending.any():
                    break
                step[pending] *= 0.5
            if pending.any():
                break
        raise ArithmeticError(
            "Shear/cap return did not converge. Reduce the increment."
        )

    def cap(self, x, h, scale):
        p = x.mean(1)
        pc = h[:, PC]
        active = self.equiv(x) > pc * (1 + 1e-11)
        if not active.any():
            return x

        def normal(t):
            mean = p - self.K * scale * t
            fac = 2 * self.G * scale * t / (self.M**2 * np.maximum(mean, 1e-9))
            return cap_direction(x, self.alpha, fac) + (mean - p)[:, None]

        lo = np.zeros(len(x))
        hi = np.where(active, np.maximum(p, 0) / (self.K * scale), 0.0)
        for _ in range(38):
            mid = (lo + hi) / 2
            more = self.equiv(normal(mid)) > self.harden(pc, mid)
            lo, hi = np.where(more, mid, lo), np.where(more, hi, mid)
        y = normal(hi)
        h[:, PC] = self.harden(pc, hi)
        h[:, BULK] += hi
        return y

    def integrate(self, stress, de):
        h = self.history.copy()
        scale = self.overlay(de, h)
        trial = stress + scale[:, None] * np.einsum("eij,ej->ei", self.D, de)
        x, V = principal(trial)
        change = de[:, :3].sum(1)
        fraction = 1.0
        if self.dilation_limit is not None:
            remaining = self.dilation_limit - h[:, START]
            # Fraction of a linear strain step spent below the limiting void ratio.
            cross = np.divide(
                remaining, change, out=np.zeros_like(change), where=change != 0
            )
            fraction = np.where(
                change == 0, remaining > 0, np.where(change > 0, cross, 1 - cross)
            )
            fraction = np.clip(fraction, 0.0, 1.0)
        h[:, START] += change
        direction, weight = self.shear_flow(scale, principal(stress)[0], fraction)
        predictor = x
        x = self.shear_return(x, h, scale, direction, weight)
        x = self.cap(x, h, scale)
        if self.params.get("hs_coupled", True):
            active = (h[:, BULK] > self.history[:, BULK]) & (
                (h[:, SHEAR] > self.history[:, SHEAR])
                | (self.demand(x) > h[:, SHEAR] + 1e-12)
            )
            if active.any():
                x[active] = self.intersection(
                    predictor, h, scale, direction, weight, active
                )
        sig, mult = self.limit(packed(x, V, self.width), fraction)
        mult += (
            h[:, SHEAR] - self.history[:, SHEAR] + h[:, BULK] - self.history[:, BULK]
        )
        return sig, h, mult


class SoftSoil(CapLaw):
    """Logarithmic elasticity with cap plasticity or time-dependent hardening.

    Solve for the *end* equivalent pressure. Integrate the creep rate at this
    pressure with continuous exponential hardening over dt. Time in days.
    """

    def __init__(self, stress, params, state=None, creep=False, dt=1.0, cohesion=None):
        m = params
        super().__init__(
            stress, m["nu"], m, state, 2, m["c"] if cohesion is None else cohesion
        )
        self.kappa = m["kappa_star"]
        self.delta = m["lambda_star"] - self.kappa
        self.mu = m["mu_star"] if creep else 0.0
        self.dt = dt
        if self.delta <= 0 or self.mu >= self.delta or dt < 0:
            raise ValueError("Require λ* > κ* + μ* and nonnegative duration.")
        self.M = slope(self.k, self.v, 1 + self.delta / self.kappa)
        self.initial(stress)
        self.refresh(stress)

    def equiv(self, x):
        p = x.mean(1)
        return p + self.q(x) ** 2 / (self.M**2 * np.maximum(p + self.shift, 1.0))

    def refresh(self, stress):
        K = np.maximum(1.0, -stress[:, :3].mean(1) + self.shift) / self.kappa
        self.elasticity(3 * K * (1 - 2 * self.v))

    def integrate(self, stress, de):
        h = self.history.copy()
        pc = h[:, PC]
        old = -stress[:, :3].mean(1)
        vol = -de[:, :3].sum(1)
        scale = np.maximum(old + self.shift, 1.0)

        def pressure(amount):
            return old + scale * np.expm1(np.clip((vol - amount) / self.kappa, -45, 45))

        pt = pressure(0.0)
        dev = stress + old[:, None] * self.I + np.einsum("eij,ej->ei", self.dev, de)
        x, V = principal(dev)
        trial = x + pt[:, None]
        target = self.equiv(trial)
        creep = self.mu > 0
        active = (target > 0 if creep else target > pc) & (pt + self.shift > 0.0)
        if not active.any() or (creep and self.dt == 0.0):
            sig, mult = self.limit(packed(trial, V, self.width))
            return sig, h, mult

        def amount(eq):
            z = self.delta * np.log(np.maximum(eq, 1e-100) / pc)
            if creep:
                return self.mu * np.logaddexp(0.0, np.log(self.dt) + z / self.mu)
            return np.maximum(z, 0.0)

        def surface(eq):
            t = amount(eq)
            p = pressure(t)
            # Associated normal of q²/M² + (p - peq)(p + c cot φ).
            z = 2 * p + self.shift - eq
            fac = 4 * self.G * t / (self.M**2 * np.maximum(1e-12, z))
            y = cap_direction(x, self.alpha, fac) + p[:, None]
            return y, z

        lo = np.zeros_like(pc) if creep else pc.copy()
        hi = np.maximum(target, lo)
        for _ in range(44):
            eq = (lo + hi) / 2
            y, z = surface(eq)
            more = (self.equiv(y) > eq) & (z > 0)
            lo, hi = np.where(more, eq, lo), np.where(more, hi, eq)
        y, z = surface(hi)
        t = np.where(active, amount(hi), 0.0)
        # The compressive cap is valid on its wet side. At high stress ratios
        # the separate frictional surface must take over before the cap.
        dry = active & (z <= 1e-8)
        if dry.any():
            bounded, _ = self.limit(packed(trial, V, self.width))
            if np.any(dry & (self.equiv(principal(bounded)[0]) > pc * (1 + 1e-6))):
                raise ArithmeticError(
                    "Soft clay trial crossed the compression cap on its dry side. Reduce the step or check the initial confinement."
                )
            t[dry] = 0.0
        sig, mult = self.limit(
            packed(np.where((active & ~dry)[:, None], y, trial), V, self.width)
        )
        h[:, PC] = pc * np.exp(t / self.delta)
        h[:, BULK] += t
        return sig, h, mult + t


class AnisotropicClay(HistoryLaw):
    """Plane-strain active/direct-simple-shear/passive hardening ellipse."""

    def __init__(self, stress, params, state=None, depth=0.0):
        super().__init__(stress, params["nu"], params, state, 3)
        m = params
        active = m["su"] + m["su_grad"] * np.broadcast_to(depth, len(stress))
        self.elasticity(m["E"] * 1000.0 * active / m["su"])
        passive = active * m["passive_ratio"]
        self.ax = (active + passive) / 2
        self.offset = (active - passive) / 2
        self.ay = active * m["dss_ratio"]
        self.peak = m["peak_strain"]
        self.history[self.new, START] = np.clip(
            0.5 * (stress[self.new, 0] - stress[self.new, 1]), -passive, active
        )

    def peak_strain(self, cosine):
        # Positive root of the polar equation of an offset ellipse passing
        # through the active, extension and direct-shear failure strains.
        C, E, D = self.peak, self.params["extension_strain"], self.params["dss_strain"]
        a = (C + E) / 2
        b = D * a / np.sqrt(C * E)
        offset = (C - E) / 2
        u = cosine * offset / a**2
        v = (cosine / a) ** 2 + (1 - cosine**2) / b**2
        return (u + np.sqrt(u * u + v * (1 - (offset / a) ** 2))) / v

    def refresh(self, stress):
        pass

    def integrate(self, stress, de):
        h = self.history.copy()
        tr = stress + np.einsum("eij,ej->ei", self.D, de)
        u = 0.5 * (tr[:, 0] - tr[:, 1])
        v = tr[:, 3]
        peak = self.peak_strain(
            (u - h[:, START]) / np.maximum(1e-12, np.hypot(u - h[:, START], v))
        )

        def evaluate(gamma):
            r = np.minimum(1.0, (h[:, SHEAR] + gamma) / peak)
            mobilization = 2 * np.sqrt(r) / (1 + r)
            center = h[:, START] * (1 - mobilization) + self.offset * mobilization
            return center, mobilization

        center, k = evaluate(0.0)
        active = np.hypot((u - center) / self.ax, v / self.ay) > k + 1e-12
        if not active.any():
            return tr, h, np.zeros(len(tr))
        # Deviatoric radial flow about the moving centre. Enforce the
        # shear hardening law with the actual returned plastic strain.
        low = np.zeros(len(tr))
        high = np.where(active, 2 * (np.hypot(u, v) + self.ax) / self.G, 0.0)
        for _ in range(45):
            gamma = (high + low) / 2
            center, k = evaluate(gamma)
            norm = np.hypot((u - center) / self.ax, v / self.ay)
            fraction = np.maximum(0.0, 1 - k / np.maximum(norm, 1e-30))
            dx = (u - center) * fraction
            dy = v * fraction
            more = np.hypot(dx, dy) > gamma * self.G
            high, low = np.where(more, high, gamma), np.where(more, gamma, low)
        tr[:, 0] -= dx
        tr[:, 1] += dx
        tr[:, 3] -= dy
        h[:, SHEAR] += gamma
        return tr, h, gamma


class CyclicSand(HistoryLaw):
    """Effective stress sand model with hyperbolic primary and reloading branches.

    Uses the mobilised friction and densification rules in Material Models
    §15. Reversal is based on the stress ratio minimum, without a translating
    yield centre. No empirical post-liquefaction residual-strength correction.
    """

    def __init__(self, stress, params, state=None, cohesion=None):
        m = params
        super().__init__(stress, m["nu"], params, state, 4)
        if not 0 < m["phi_cv"] <= m["phi"]:
            raise ValueError("Cyclic sand requires 0 < φcv ≤ φpeak.")
        self.peak = np.sin(np.radians(m["phi"]))
        self.cv = np.sin(np.radians(m["phi_cv"]))
        self.shift = (m["c"] if cohesion is None else cohesion) / np.tan(
            np.radians(m["phi"])
        )
        self.ref = m["p_ref"]
        self.a_rf = m["rf"] / self.peak
        self.factor = m["densification"] * np.clip(m["n160"] / 10.0, 0.5, 1.0)
        x = principal(stress)[0]
        r = np.clip(
            (x[:, 0] - x[:, 2]) / np.maximum(x[:, 0] + x[:, 2] + 2 * self.shift, 1.0),
            0.0,
            self.peak,
        )
        self.history[self.new, START] = r[self.new]
        self.history[self.new, BRANCH] = r[self.new]
        self.refresh(stress)

    def refresh(self, stress):
        m = self.params
        self.p0 = np.maximum(1.0, -stress[:, :3].mean(1))
        G = m["kg_e"] * self.ref * (self.p0 / self.ref) ** m["m_power"]
        K = m["kb_e"] * self.ref * (self.p0 / self.ref) ** m["bulk_power"]
        self.v = (3 * K - 2 * G) / (6 * K + 2 * G)
        self.elasticity(9 * K * G / (3 * K + G))
        damage = np.maximum(
            m["post_factor"], np.exp(-110 * self.history[:, MEMORY.start + 1])
        )
        self.hardening = (
            1.5
            * damage
            * m["kg_p"]
            * (self.p0 / self.ref) ** (m["plastic_power"] - 1.0)
        )

    def integrate(self, stress, de):
        h = self.history.copy()
        trial = stress + np.einsum("eij,ej->ei", self.D, de)
        x, V = principal(trial)
        pt = x.mean(1)
        dev = x - pt[:, None]
        q = np.sqrt(1.5 * (dev**2).sum(1))
        previous = h[:, BRANCH].copy()
        # Handle a step that crosses zero shear without sampling the minimum.
        crossed = (
            ((stress[:, 3:] * trial[:, 3:]).sum(1) < 0)
            & (np.linalg.norm(stress[:, 3:], axis=1) > 1e-7 * self.p0)
            & (np.linalg.norm(trial[:, 3:], axis=1) > 1e-7 * self.p0)
        )
        # Deviatoric loading may reverse shear without reaching hydrostatic
        # stress, e.g. a specimen at K0. Keep the normal stress difference.
        normal = stress.copy()
        normal[:, 3:] = 0.0
        base = principal(normal)[0]
        lower = (base[:, 0] - base[:, 2]) / np.maximum(
            1.0, base[:, 0] + base[:, 2] + 2 * self.shift
        )
        r0 = np.where(crossed, np.minimum(previous, lower), previous)

        def hard(r):
            return r / (1 - self.a_rf * r)

        start = hard(r0)
        max_old = hard(h[:, START])
        diff = x[:, 0] - x[:, 2]

        def ratio(scale, p):
            return (
                scale
                * diff
                / np.maximum(
                    1.0, 2 * (p + self.shift) + scale * (dev[:, 0] + dev[:, 2])
                )
            )

        trial_ratio = ratio(1.0, pt)
        load = trial_ratio > r0 + 1e-11
        direction = np.sign(trial_ratio - previous)
        last = h[:, MEMORY.start]
        changes = (direction * last < 0) | (crossed & load)
        h[:, REVERSALS] += changes
        h[:, MEMORY.start] = np.where(
            abs(trial_ratio - previous) > 1e-10, direction, last
        )
        secondary = np.maximum(1.0, (4 + h[:, REVERSALS] / 2) * self.factor)
        to_primary = np.maximum(0.0, max_old - start) / secondary

        def evaluate(dl):
            ds = dl * self.hardening
            value = start + ds + (secondary - 1) * np.minimum(to_primary, ds)
            mob = np.minimum(self.peak, value / (1 + self.a_rf * value))
            contraction = 1.5 * dl * (self.cv - mob)
            p = pt - self.K * contraction
            scale = np.maximum(0.0, 1 - 3 * self.G * dl / np.maximum(q, 1e-15))
            return ratio(scale, p) - mob, scale, p, contraction

        hi = np.where(load, q / (3 * self.G), 0.0)
        lo = np.zeros_like(q)
        if load.any():
            for _ in range(38):
                mid = (lo + hi) / 2
                more = evaluate(mid)[0] > 0
                lo, hi = np.where(more, mid, lo), np.where(more, hi, mid)
        _, r, p, t = evaluate(hi)
        y = r[:, None] * dev + p[:, None]
        # Zero tensile strength. Do not create pore pressure from tensile stress.
        y = np.maximum(y, 0.0)
        h[:, BRANCH] = np.clip(
            (y[:, 0] - y[:, 2]) / np.maximum(1.0, y[:, 0] + y[:, 2] + 2 * self.shift),
            0.0,
            self.peak,
        )
        h[:, START] = np.maximum(h[:, START], h[:, BRANCH])
        h[:, MEMORY.start + 1] += np.where(t < 0, hi, 0.0)
        h[:, SHEAR] += 1.5 * hi
        h[:, BULK] += t
        return packed(y, V, self.width), h, 1.5 * hi


class SekiguchiOhta(HistoryLaw):
    """Anisotropic logarithmic clay, compression branch of §12.

    Integrate the associated relative-stress yield surface in the reference
    K0 axes. The optional time law uses the current equivalent pressure as
    constant over each increment with continuous exponential hardening.
    """

    def __init__(self, stress, params, state=None, viscous=False, dt=1.0):
        m = params
        super().__init__(stress, m["nu"], params, state, 5)
        self.kappa = m["kappa_star"]
        self.delta = m["lambda_star"] - self.kappa
        self.mu = m["mu_star"] if viscous else 0.0
        self.dt = dt
        self.rate = m["rate0"]
        self.M = m["critical"]
        k = m["k_nc"] or (1 - np.sin(np.radians(m["phi"])))
        self.eta = np.array([-1.0, 2.0, -1.0, 0.0]) * (1 - k) / (1 + 2 * k)
        if self.delta <= self.mu or dt < 0 or np.any(stress[:, :3].mean(1) >= 0):
            raise ValueError(
                "Sekiguchi–Ohta needs initial compression, λ* > κ* + μ* and nonnegative duration."
            )
        p = -stress[:, :3].mean(1)
        q = self.norm(-stress - p[:, None] * (I + self.eta))
        ref = m["pc"]
        if m["ocr"] or m["pop"]:
            ref = (1 + 2 * k) / 3 * (-stress[:, 1] * max(1.0, m["ocr"]) + m["pop"])
        self.history[self.new, PC] = np.maximum(ref, p * np.exp(q / (self.M * p)))[
            self.new
        ]
        self.refresh(stress)

    def norm(self, x):
        return np.sqrt(1.5 * (np.sum(x * x, axis=1) + x[:, 3] ** 2))

    def refresh(self, stress):
        K = -stress[:, :3].mean(1) / self.kappa
        self.elasticity(3 * K * (1 - 2 * self.v))

    def integrate(self, stress, de):
        h = self.history.copy()
        pc = h[:, PC]
        p0 = -stress[:, :3].mean(1)
        vol = -de[:, :3].sum(1)
        dev = -stress - p0[:, None] * I - np.einsum("eij,ej->ei", self.dev, de)

        def pressure(t):
            return p0 * np.exp(np.clip((vol - t) / self.kappa, -30, 30))

        pt = pressure(0.0)
        q0 = self.norm(dev - pt[:, None] * self.eta)
        target = np.log(pt / pc) + q0 / (self.M * pt)
        active = (target > 1e-12) if not self.mu else np.full(len(pt), self.dt > 0.0)
        if not active.any():
            return -dev - pt[:, None] * I, h, np.zeros(len(pt))

        def solve(z):
            # z = log(p/pc) + qbar / (M p) at the returned state
            t = self.delta * z
            if self.mu:
                t = self.mu * np.logaddexp(
                    0.0, np.log(self.dt * self.rate / self.mu) + t / self.mu
                )
            p = pressure(t)
            trial = dev - p[:, None] * self.eta
            qt = self.norm(trial)
            q = self.M * p * (z - np.log(p / pc))
            factor = np.maximum(0.0, q) / np.maximum(1e-16, qt)
            n_eta = 1.5 * (trial @ self.eta) / np.maximum(1e-16, qt)
            dl = self.M * (qt - q) / (3 * self.G)
            residual = t - dl * (1 - (q / p + n_eta) / self.M)
            # At the singular point qbar=0 choose the subgradient that
            # brings the relative deviator exactly to zero.
            more = (q < 0.0) | ((residual < 0.0) & (q < qt))
            return more, p, t, factor[:, None] * trial + p[:, None] * self.eta, dl

        lo = np.minimum(-3.0, target - 3.0) if self.mu else np.zeros_like(pt)
        hi = np.maximum(target, 0.0) + 1
        for _ in range(49):
            mid = 0.5 * (hi + lo)
            more = solve(mid)[0]
            lo, hi = np.where(more, mid, lo), np.where(more, hi, mid)
        more, p, t, s, dl = solve(hi)
        if np.any(active & (more | (dl < -1e-8) | (p < 1e-6))):
            raise ArithmeticError(
                "Unsupported anisotropic clay stress path. Check confinement and step size."
            )
        t = np.where(active, t, 0.0)
        dl = np.where(active, np.maximum(0.0, dl), 0.0)
        h[:, BULK] += t
        h[:, PC] *= np.exp(t / self.delta)
        h[:, SHEAR] += dl / self.M
        sig = np.where(active[:, None], -s - p[:, None] * I, -dev - pt[:, None] * I)
        return sig, h, dl


def degraded_clay(material, cycles, measurements):
    """Calibrate a plane-strain ADP layer from constant-amplitude laboratory data.

    Each row is N, Gmax, active, passive, DSS, and three plastic peak strains
    (compression, extension, DSS). Stresses in psf. Use one component (cyclic,
    average or total) at a time. No extrapolation or cycle counting.
    """
    table = np.asarray(measurements, float)
    if (
        table.ndim != 2
        or table.shape[1] != 8
        or len(table) < 2
        or not np.all(np.isfinite(table))
        or np.any(table <= 0)
        or np.any(np.diff(table[:, 0]) <= 0)
        or not table[0, 0] <= cycles <= table[-1, 0]
    ):
        raise ValueError(
            "Provide positive test results spanning the requested cycle count."
        )
    G, A, P, D, C, E, S = [
        np.interp(np.log(cycles), np.log(table[:, 0]), column) for column in table.T[1:]
    ]
    return dict(
        material,
        law="adp",
        E=2 * G * (1 + material["nu"]) / 1000,
        su=A,
        passive_ratio=P / A,
        dss_ratio=D / A,
        peak_strain=C,
        extension_strain=E,
        dss_strain=S,
    )
