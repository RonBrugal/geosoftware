"""Simultaneous displacement and total-head balance for variably saturated soil."""

import numpy as np
from scipy.sparse import diags

from section_fem import assemble


def retention(mesh, head):
    """Return lumped Bishop chi, saturation and derivatives w.r.t. head."""
    psi = head - mesh.xy[:, 1]
    se = np.empty_like(mesh.lump)
    dse = np.empty_like(se)
    saturation = np.empty_like(se)
    ds = np.empty_like(se)
    for ids, law in mesh.groups:
        _, theta, derivative = law(psi[mesh.cells[ids]])
        se[ids] = (theta - law.theta_r) / (law.theta_s - law.theta_r)
        dse[ids] = derivative / (law.theta_s - law.theta_r)
        saturation[ids] = theta / law.theta_s
        ds[ids] = derivative / law.theta_s
    total = np.bincount(mesh.cells.ravel(), mesh.lump.ravel())
    return tuple(
        np.bincount(mesh.cells.ravel(), (v * mesh.lump).ravel()) / total
        for v in (se, dse, saturation, ds)
    )


class RichardsBalance:
    """Backward Euler fluid content with a modified Picard conductivity update."""

    def __init__(
        self,
        body,
        old_head,
        heads,
        source,
        dt,
        p_start,
        porosity,
        temperature=None,
        change_k=False,
        volumetric=0.0,
    ):
        m = body.mesh
        self.body = body
        self.initial = old_head.copy()
        self.free = np.ones(body.n, bool)
        for i, h in heads.items():
            self.initial[i] = h
            self.free[i] = False
        self.ids = np.flatnonzero(self.free)
        self.old = old_head
        self.z = m.xy[:, 1]
        self.initial_water = m._water(old_head - self.z)[0]
        self.source = dt * source
        self.dt = dt
        self.p_start = p_start
        self.porosity = porosity
        self.change_k = change_k
        self.volumetric = volumetric
        self.viscosity = 1.0
        if temperature is not None:
            self.set_temperature(temperature)
        fluctuation = np.eye(3) / 3 - np.ones((3, 3)) / 9
        coefficient = m.volume * 62.4 / (body.law.K + 4 * body.law.G / 3)
        self.stabilizer = assemble(
            coefficient[:, None, None] * fluctuation, m.cells, m.cells, (body.n, body.n)
        )

    def set_temperature(self, temperature, freezing=False):
        # Water viscosity (Vogel), reference k at 20 °C. Ice impedance uses
        # the unfrozen volume fraction with a small residual conductivity.
        cells = self.body.mesh.cells
        t = temperature[cells].mean(1)
        if (not freezing and (t < 0).any()) or (t > 100).any():
            raise ValueError(
                "Liquid viscosity correction requires 0 to 100 °C or freezing mode."
            )
        self.viscosity = 10 ** (
            247.8 * (1 / 153.15 - 1 / (np.maximum(0.0, t) + 133.15))
        )
        if freezing:
            self.viscosity *= (
                np.maximum(0.01, 1 - np.clip(-temperature[cells], 0.0, 1.0).mean(1))
                ** 3
            )

    def evaluate(self, h, u, fluid):
        body = self.body
        m = body.mesh
        psi = h - self.z
        water, capacity = m._water(psi)
        chi, dchi, S, dS = retention(m, h)
        pressure = 62.4 * psi * chi
        self.pressure = pressure
        kr = np.empty(len(m.cells))
        midpoint = psi[m.cells].mean(1)
        for ids, law in m.groups:
            kr[ids] = law(midpoint[ids])[0]
        factor = kr * self.viscosity
        volume = body.Q.T @ u
        if self.change_k:
            # Kozeny-Carman with incompressible grains, relative to initial volume.
            ev = self.volumetric + np.einsum(
                "ei,ei->e", body.B[:, :3].sum(1), u[body.dofs]
            )
            n = self.porosity
            if np.any(n + ev <= 0):
                raise ArithmeticError(
                    "Pore space exhausted. Check deformation and increments."
                )
            factor *= ((n + ev) / n) ** 3 / (1 + ev)
        self.factor = factor
        flow = assemble(
            m.local * (self.dt * factor)[:, None, None], m.cells, m.cells, (body.n,) * 2
        )
        compression = m.mass * (np.maximum(psi, 0) - np.maximum(self.old - self.z, 0))
        w = (
            water
            - self.initial_water
            + compression
            + S * volume
            + flow @ h
            - self.source
            - fluid
            + self.stabilizer @ (h - self.old)
        )
        self.balance = abs(w[self.free].sum()) / self.dt
        storage = capacity + m.mass * (psi >= 0) + dS * volume
        C = flow + self.stabilizer + diags(storage)
        up = body.Q @ diags(62.4 * (chi + psi * dchi))
        pu = diags(S) @ body.Q.T
        return (
            body.Q @ (pressure - self.p_start),
            -w[self.ids],
            up[:, self.ids],
            pu[self.ids],
            C[self.ids][:, self.ids],
        )
