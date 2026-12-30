"""Principal-stress return for perfect Mohr-Coulomb plasticity in plane strain and axisymmetry."""

import numpy as np

from section_fem import SoilLaw


class MohrCoulomb(SoilLaw):
    """Tension positive. Inputs in degrees and consistent stress units.

    The three principal directions include the out-of-plane stress. On an edge,
    average the trial stresses in each repeated group and solve for the SUM
    of the multipliers. Require nonnegative multipliers on every active face.
    """

    def __init__(
        self, E, nu, phi, c, dilation=0.0, tension=0.0, *, reduce_tension=True
    ):
        self.reduce_tension = reduce_tension
        E, nu, phi, c, psi, cap = [
            x.ravel() for x in np.broadcast_arrays(E, nu, phi, c, dilation, tension)
        ]
        if not (
            np.all((psi >= 0) & (psi <= phi) & (phi < 90))
            and np.all((c >= 0) & (cap >= 0))
        ):
            raise ValueError(
                "Require 0 ≤ dilation ≤ friction < 90° and nonnegative strengths."
            )
        super().__init__(E, nu, phi, c, True)
        self.phi, self.c, self.psi, self.cap = phi, c, psi, cap
        self.sin = np.sin(np.radians(phi))
        self.flow = np.sin(np.radians(psi))
        self.limit = 2 * c * np.cos(np.radians(phi))
        # Hydrostatic apex is an upper bound on the Rankine cutoff.
        self.cut = np.minimum(
            cap,
            np.divide(
                self.limit,
                2 * self.sin,
                where=self.sin > 0,
                out=np.full_like(self.sin, np.inf),
            ),
        )

    def reduced(self, F):
        angle = np.degrees(np.arctan(np.tan(np.radians(self.phi)) / F))
        law = MohrCoulomb(
            9 * self.K * self.G / (3 * self.K + self.G),
            (3 * self.K - 2 * self.G) / (6 * self.K + 2 * self.G),
            angle,
            self.c / F,
            np.minimum(self.psi, angle),
            self.cap / F if self.reduce_tension else self.cap,
            reduce_tension=self.reduce_tension,
        )
        law.elastic_mask = getattr(self, "elastic_mask", None)
        return law

    def envelope(self, hi, ids):
        return 1 + self.sin[ids], 1 - self.sin[ids], self.limit[ids]

    def shear_return(self, H, L, dH, dL, ids):
        a, b, limit = self.envelope(H, ids)
        den = a * dH + b * dL
        return (a * H - b * L - limit) / den, a / den, -b / den

    def _principal(self, x, ids, tangent):
        y = x.copy()
        jac = np.zeros((len(x), 3, 3)) if tangent else None
        dl = np.zeros(len(x))
        todo = np.arange(len(x))
        # Number of coincident largest/smallest stresses and active cutoff.
        for r, s, cap in (
            (1, 1, False),
            (2, 1, False),
            (1, 2, False),
            (1, 0, True),
            (2, 0, True),
            (3, 0, True),
            (1, 1, True),
            (2, 1, True),
            (1, 2, True),
        ):
            if not len(todo):
                break
            i = ids[todo]
            t = x[todo]
            a, b, limit = self.envelope(self.cut[i], i)
            g = 2 * self.G[i]
            lam = self.K[i] - g / 3
            H = t[:, :r].mean(1)
            L = t[:, 3 - s :].mean(1) if s else np.zeros(len(i))
            # h,l are the total principal plastic strains in each group
            # (l is the magnitude of the negative strain). Jacobians wrt H,L.
            if s and cap:
                u, v = lam + g / r, lam + g / s
                det = u * v - lam**2
                dh, dlow = H - self.cut[i], (a * self.cut[i] - limit) / b - L
                h, l = (v * dh + lam * dlow) / det, (lam * dh + u * dlow) / det
                hH, hL, lH, lL = v / det, -lam / det, lam / det, -u / det
                shear = l / (1 - self.flow[i])
                tension = h - (1 + self.flow[i]) * shear
            elif s:
                p, q = 1 + self.flow[i], 1 - self.flow[i]
                shear, dsH, dsL = self.shear_return(
                    H, L, g * p / r + lam * (p - q), g * q / s - lam * (p - q), i
                )
                tension = 0.0
                h, l = p * shear, q * shear
                hH, hL, lH, lL = p * dsH, p * dsL, q * dsH, q * dsL
            else:
                hH = 1 / (lam + g / r)
                tension = h = (H - self.cut[i]) * hH
                l = shear = hL = lH = lL = 0.0
            offset = lam * (h - l)
            z = t - offset[:, None]
            z[:, :r] = (H - offset - g * h / r)[:, None]
            if s:
                z[:, 3 - s :] = (L - offset + g * l / s)[:, None]
            a, b, limit = self.envelope(z[:, 0], i)
            tol = 1e-9 * (1 + np.max(abs(t), axis=1) + self.limit[i])
            good = (
                (shear * g >= -tol)
                & (tension * g >= -tol)
                & (t[:, r - 1] - offset >= z[:, 0] - tol)
                & (np.min(z[:, :-1] - z[:, 1:], axis=1) >= -tol)
                & (z[:, 0] <= self.cut[i] + tol)
                & (a * z[:, 0] - b * z[:, 2] <= limit + tol)
            )
            if s:
                good &= t[:, 3 - s] - offset <= z[:, 2] + tol
            if good.any():
                m = todo[good]
                y[m] = z[good]
                dl[m] = (shear + tension)[good]
                if not tangent:
                    todo = todo[~good]
                    continue
                top = (np.arange(3) < r) / r
                bot = (np.arange(3) >= 3 - s) / max(1, s)
                mid = (top + bot) == 0
                J = (
                    np.outer(top * r, top)
                    + np.outer(bot * s, bot)
                    + np.diag(mid.astype(float))
                )

                def outer(v, w):
                    return v[:, :, None] * w[:, None, :]

                dH = np.outer(hH, top) + np.outer(hL, bot)
                dL = np.outer(lH, top) + np.outer(lL, bot)
                mapping = (
                    J
                    - outer(lam[:, None] + np.outer(g, top), dH)
                    + outer(lam[:, None] + np.outer(g, bot), dL)
                )
                jac[m] = mapping[good]
            todo = todo[~good]
        if len(todo):
            raise ArithmeticError(
                "No admissible Mohr–Coulomb return. Reduce the load increment."
            )
        return y, jac, dl

    def update(self, stress, de, tangent=True):
        tr = stress + np.einsum("eij,ej->ei", self.D, de)
        mid = 0.5 * (tr[:, 0] + tr[:, 1])
        rad = np.hypot(0.5 * (tr[:, 0] - tr[:, 1]), tr[:, 3])
        hi, lo = np.maximum(mid + rad, tr[:, 2]), np.minimum(mid - rad, tr[:, 2])
        a, b, limit = self.envelope(hi, slice(None))
        yielding = (a * hi - b * lo - limit > 1e-8) | (hi > self.cut + 1e-8)
        if getattr(self, "elastic_mask", None) is not None:
            yielding &= ~self.elastic_mask
        ids = np.flatnonzero(yielding)
        mult = np.zeros(len(tr))
        if not len(ids):
            return tr, self.D, mult
        if not tangent:
            # The third axis is principal in a section. Reuse the two in-plane
            # eigenvalues and restore the tensor without a batched 3x3 eigensolve
            # at every strength-reduction iteration. Keep the same corner return.
            p, q = mid[ids] + rad[ids], mid[ids] - rad[ids]
            out = tr[ids, 2]
            middle = np.clip(out, q, p)
            x = np.column_stack((hi[ids], middle, lo[ids]))
            y, _, mult[ids] = self._principal(x, ids, False)
            high = np.where(out > p, y[:, 1], y[:, 0])
            low = np.where(out < q, y[:, 1], y[:, 2])
            mean = 0.5 * (high + low)
            ratio = np.divide(
                high - low, 2 * rad[ids], out=np.zeros_like(mean), where=rad[ids] > 0
            )
            dev = 0.5 * (tr[ids, 0] - tr[ids, 1]) * ratio
            tr[ids, 0], tr[ids, 1] = mean + dev, mean - dev
            tr[ids, 2] = np.where(out > p, y[:, 0], np.where(out < q, y[:, 2], y[:, 1]))
            tr[ids, 3] *= ratio
            return tr, None, mult
        T = np.zeros((len(ids), 3, 3))
        T[:, range(3), range(3)] = tr[ids, :3]
        T[:, 0, 1] = T[:, 1, 0] = tr[ids, 3]
        eig, U = np.linalg.eigh(T)
        x, V = eig[:, ::-1], U[:, :, ::-1]
        y, J, mult[ids] = self._principal(x, ids, tangent)

        def pack(A):
            return A[:, [0, 1, 2, 0], [0, 1, 2, 1]]

        VT = V.transpose(0, 2, 1)
        tr[ids] = pack((V * y[:, None, :]) @ VT)
        # Spectral derivative, including rotation of principal axes.
        dx = x[:, :, None] - x[:, None, :]
        dy = y[:, :, None] - y[:, None, :]
        repeated = np.abs(dx) < 1e-10 * (1 + np.max(abs(x), axis=1)[:, None, None])
        ratios = np.divide(
            dy, dx, out=J.diagonal(axis1=1, axis2=2)[:, :, None] - J, where=~repeated
        )
        D = self.D.copy()
        for k in range(4):
            T[:, range(3), range(3)] = self.D[ids, :3, k]
            T[:, 0, 1] = T[:, 1, 0] = self.D[ids, 3, k]
            a = VT @ T @ V
            b = a * ratios
            b[:, range(3), range(3)] = np.einsum(
                "eij,ej->ei", J, a.diagonal(axis1=1, axis2=2)
            )
            D[ids, :, k] = pack(V @ b @ VT)
        return tr, D, mult


class HoekBrown(MohrCoulomb):
    """Generalized Hoek–Brown (2002) with constant dilation and Rankine cap."""

    def __init__(self, E, nu, ucs, mi, gsi, disturbance, dilation=0.0, tension=0.0):
        E, nu, ucs, mi, gsi, d, psi, cap = [
            v.ravel()
            for v in np.broadcast_arrays(
                E, nu, ucs, mi, gsi, disturbance, dilation, tension
            )
        ]
        if np.any(
            (mi <= 0)
            | (ucs <= 0)
            | (gsi < 0)
            | (gsi > 100)
            | (d < 0)
            | (d > 1)
            | (psi < 0)
            | (psi >= 90)
            | (cap < 0)
        ):
            raise ValueError("Invalid Hoek–Brown inputs.")
        super().__init__(E, nu, 0.0, 0.0)
        self.flow = np.sin(np.deg2rad(psi))
        self.ucs = ucs
        self.mb = mi * np.exp((gsi - 100) / (28 - 14 * d))
        self.s = np.exp((gsi - 100) / (9 - 3 * d))
        self.a = 0.5 + (np.exp(-gsi / 15) - np.exp(-20 / 3)) / 6
        self.limit = ucs * self.s**self.a
        self.cut = np.minimum(cap, ucs * self.s / self.mb * (1 - 1e-8))

    @classmethod
    def rock_mass(cls, E, nu, ucs, mb, s, a, dilation=0.0, tension=0.0):
        """Use measured generalized coefficients directly, without inverse GSI fitting."""
        E, nu, ucs, mb, s, a, psi, cap = [
            x.ravel()
            for x in np.broadcast_arrays(E, nu, ucs, mb, s, a, dilation, tension)
        ]
        if not np.isfinite([E, nu, ucs, mb, s, a, psi, cap]).all() or np.any(
            (ucs <= 0)
            | (mb <= 0)
            | (s <= 0)
            | (a <= 0)
            | (a > 1)
            | (psi < 0)
            | (psi >= 90)
            | (cap < 0)
        ):
            raise ValueError("Invalid generalized Hoek-Brown coefficients")
        law = cls.__new__(cls)
        MohrCoulomb.__init__(law, E, nu, 0.0, 0.0)
        law.ucs, law.mb, law.s, law.a = ucs, mb, s, a
        law.flow = np.sin(np.deg2rad(psi))
        law.limit = ucs * s**a
        law.cut = np.minimum(cap, ucs * s / mb * (1 - 1e-8))
        return law

    def reduced(self, F):
        """Divide compressive principal stress difference at fixed σ3 by F."""
        from copy import copy

        if not F > 0:
            raise ValueError("Positive reduction factor required.")
        law = copy(self)
        law.strength_scale = 1 / F
        law.cut = np.minimum(self.cut / F, self.ucs * self.s / self.mb * (1 - 1e-8))
        return law

    def envelope(self, hi, ids):
        # Tangent at the current minor compressive stress. Continue linearly
        # beyond the cap for trial states only.
        x = np.minimum(hi, self.cut[ids])
        t = self.s[ids] - self.mb[ids] * x / self.ucs[ids]
        slope = self.mb[ids] * self.a[ids] * t ** (self.a[ids] - 1)
        factor = getattr(self, "strength_scale", 1.0)
        return (
            1 + factor * slope,
            1.0,
            factor * (self.ucs[ids] * t ** self.a[ids] + slope * x),
        )

    def shear_return(self, H, L, dH, dL, ids):
        # As the multiplier increases the principal stress difference falls
        # and the compressive confinement increases. Bracket by zero shear.
        lo = np.zeros_like(H)
        hi = np.maximum(0.0, (H - L) / (dH + dL))
        for _ in range(44):
            t = (lo + hi) * 0.5
            x = H - t * dH
            a, _, c = self.envelope(x, ids)
            above = a * x - (L + t * dL) > c
            lo = np.where(above, t, lo)
            hi = np.where(above, hi, t)
        a, _, c = self.envelope(H - hi * dH, ids)
        den = a * dH + dL
        return (a * H - L - c) / den, a / den, -1 / den


class PowerEnvelope(MohrCoulomb):
    """Undilated plane-strain return for tau = A * normal_compression ** b.

    For each contact pressure p the tangent Mohr circle has compression
    center p + tau*tau' and radius tau*hypot(1,tau'). Tabulate chords in
    (least, greatest) compressive principal stress, including the origin.
    Rebuild the circles after shear-strength reduction, not by scaling the
    principal stress difference. The zero-dilation flow direction is constant
    on each face or edge. It intersects the polygon by a single sorted lookup.
    """

    def __init__(self, E, nu, A, b, *, divisions=4096):
        if not (
            0 < A < np.inf
            and 0.5 < b <= 1
            and isinstance(divisions, int)
            and divisions >= 64
        ):
            raise ValueError(
                "Require positive A, 0.5 < exponent <= 1 and at least 64 divisions"
            )
        super().__init__(E, nu, 0.0, 0.0)
        self.A, self.b, self.divisions = A, b, divisions
        self._build(1.0)

    def _build(self, F):
        if not 0 < F < np.inf:
            raise ValueError("Invalid strength reduction")
        p = np.geomspace(1e-14, 1e14, self.divisions)
        tau = (self.A / F) * p**self.b
        m = self.b * tau / p
        plus = np.hypot(1, m) + m
        x = np.r_[0.0, p - tau / plus]
        y = np.r_[0.0, p + tau * plus]
        if (
            not np.isfinite([x, y]).all()
            or np.min(np.diff(x)) <= 0
            or np.min(np.diff(y)) <= 0
        ):
            raise ValueError("Nonmonotone principal stress envelope")
        self.abscissa = x
        self.slope = np.diff(y) / np.diff(x)
        self.intercept = y[:-1] - x[:-1] * self.slope
        self.axes = {r: y + r * x for r in (0.5, 1.0, 2.0)}

    def reduced(self, F):
        from copy import copy

        law = copy(self)
        law._build(F)
        return law

    def _line(self, axis, value):
        if np.any(value > axis[-1]):
            raise ArithmeticError("Pressure exceeds tabulated power curve")
        j = np.maximum(0, np.searchsorted(axis, value) - 1)
        return self.slope[j], 1.0, self.intercept[j]

    def envelope(self, hi, ids):
        # Unit scale at the tensile tip. Without normalization a steep
        # chord multiplies roundoff in the returned stress by its slope.
        a, _, k = self._line(self.abscissa, -hi)
        return np.ones_like(a), 1 / a, k / a

    def shear_return(self, H, L, dH, dL, ids):
        # The return preserves L + (dL/dH)*H. The ratio equals the
        # multiplicity of the upper group divided by that of the lower.
        q = float(dL[0] / dH[0])
        a, _, k = self._line(self.axes[q], -L - q * H)
        den = a * dH + dL
        return (a * H - L - k) / den, a / den, -1 / den
