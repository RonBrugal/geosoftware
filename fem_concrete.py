"""Ageing concrete with fracture-energy regularized compression and tension."""

import numpy as np

from fem_hardening import BRANCH, MEMORY, START, HistoryLaw, I, packed, principal
from mohr_coulomb import MohrCoulomb

AGE = START
CRUSH = BRANCH
CRACK = 6
ELAPSED = 1


class Concrete(HistoryLaw):
    """Sequential Rankine and Mohr–Coulomb return, using compression-positive
    principal coordinates. Age and loading time in days. No stress relaxation
    due solely to changes in the elastic modulus.
    """

    def __init__(self, stress, params, length, state=None, dt=1.0):
        m = params
        super().__init__(stress, m["nu"], m, state, 6)
        if not 0 < m["fc_res"] < m["fc_break"] < 1.0 or m["ft28"] >= m["fc28"]:
            raise ValueError("Check concrete residual, break and tensile strengths.")
        self.length = np.broadcast_to(length, (len(stress),))
        if np.any(self.length <= 0):
            raise ValueError("Positive characteristic length required.")
        self.history[self.new, AGE] = m["age"]
        self.history[self.new, MEMORY] = stress[self.new]
        self.dt = dt
        self.refresh(stress)

    def refresh(self, stress):
        m = self.params
        t = np.clip(self.history[:, AGE] + self.dt, 1 / 24, 28)
        exponent = (np.sqrt(28 / t) - 1) / (np.sqrt(28) - 1)
        self.E = m["E"] * 1000.0 * m["day_E"] ** exponent
        ratio = np.maximum(0.005, m["day_fc"] ** exponent)
        self.fc = m["fc28"] * ratio
        self.ft = m["ft28"] * ratio
        self.elasticity(self.E)
        self.breakpoint = 2 * m["Gc"] / ((1 + m["fc_break"]) * self.fc * self.length)
        self.tail = 2 * self.fc * (m["fc_break"] - m["fc_res"]) / self.E
        self.ultimate = 2 * m["Gt"] / (self.ft * self.length)
        if np.any(self.ultimate <= self.ft / self.E):
            raise ValueError(
                "Concrete tensile snap-back. Enter cured E in ksf, check tensile fracture energy and refine the mesh."
            )

    def compression(self, ep):
        m = self.params
        peak = m["fc_strain"]
        r = np.minimum(1.0, ep / peak)
        y = m["fc_initial"] + (1 - m["fc_initial"]) * (2 * r - r * r)
        z = ep - peak
        y -= (1 - m["fc_break"]) * np.clip(z / self.breakpoint, 0.0, 1.0)
        y -= (m["fc_break"] - m["fc_res"]) * np.clip(
            (z - self.breakpoint) / self.tail, 0.0, 1.0
        )
        return self.fc * y

    def integrate(self, stress, de):
        m = self.params
        h = self.history.copy()
        t = h[:, AGE].copy()
        h[:, AGE] += self.dt
        ts = m["shrink_days"]
        ds = m["shrink"] * 1e-6 * (h[:, AGE] / (h[:, AGE] + ts) - t / (t + ts))
        age = h[:, ELAPSED].copy()
        h[:, ELAPSED] += self.dt
        tau = m["retardation"]
        increments = h[:, ELAPSED] / (h[:, ELAPSED] + tau) - age / (age + tau)
        # Incremental held-stress creep approximation, excluding activation stress.
        relative = stress - h[:, MEMORY]
        utilization = principal(relative)[0][:, 0] / self.fc
        creep = (
            m["creep"]
            * increments
            * np.exp(1.5 * np.clip(utilization - 0.45, 0.0, 0.55))
        )
        trial = (
            stress
            + np.einsum("eij,ej->ei", self.D, de + ds[:, None] * I)
            - creep[:, None] * relative
        )
        x, V = principal(trial)
        opening = h[:, CRACK]
        tensile = self.ft * np.maximum(0.0, 1 - opening / self.ultimate)
        if np.any(x[:, 2] < -tensile):
            # Solve the maximum principal plastic extension together with
            # the softening tensile cutoff. The other directions may also open.
            lo = np.zeros(len(x))
            hi = np.maximum(0.0, -x[:, 2]) / (2 * self.G)
            for _ in range(38):
                e = (lo + hi) / 2
                cap = self.ft * np.maximum(0.0, 1 - (opening + e) / self.ultimate)
                # A common volumetric elastic shift acts on all three axes.
                compression = np.maximum(0.0, -x - cap[:, None])
                shift = np.zeros(len(x))
                lame = self.K - 2 * self.G / 3
                for count in (1, 2, 3):
                    trial_shift = (
                        lame
                        * compression[:, -count:].sum(1)
                        / (2 * self.G + count * lame)
                    )
                    shift = np.where(compression[:, -count] > shift, trial_shift, shift)
                more = compression[:, 2] - shift > 2 * self.G * e
                lo, hi = np.where(more, e, lo), np.where(more, hi, e)
            opening += hi
            x = np.maximum(x + shift[:, None], -cap[:, None])
        sig = packed(x, V)
        phi = np.radians(m["phi"])
        a = (1 + np.sin(phi)) / (1 - np.sin(phi))
        crush = h[:, CRUSH]

        def returned(y):
            c = y * (1 - np.sin(phi)) / (2 * np.cos(phi))
            limit = MohrCoulomb(self.E, m["nu"], m["phi"], c, m["dilation"], self.ft)
            result = limit.update(sig, np.zeros_like(sig), False)[0]
            drop = x - principal(result)[0]
            plastic = ((1 + m["nu"]) * drop[:, 0] - m["nu"] * drop.sum(1)) / self.E
            return result, plastic

        if np.any(x[:, 0] - a * x[:, 2] > self.compression(crush)):
            low = np.zeros(len(x))
            high = 2 * np.max(abs(x), axis=1) / self.G
            for _ in range(35):
                inc = (low + high) / 2
                result, plastic = returned(self.compression(crush + inc))
                more = plastic > inc
                low, high = np.where(more, inc, low), np.where(more, high, inc)
            sig = result
            crush += np.maximum(0.0, plastic)
        measure = crush - self.history[:, CRUSH] + opening - self.history[:, CRACK]
        return sig, h, measure
