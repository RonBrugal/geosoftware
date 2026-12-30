"""Additional 3D procedures. Fields use the mesh's original node numbers."""

import numpy as np
from scipy.sparse import diags

from fem3d_mesh import assemble


def material(spec, stress, history, days):
    from fem_hardening import CyclicSand, HardeningSoil, SoftSoil

    p = {
        "ocr": 0,
        "pop": 0,
        "k_nc": 0,
        "dilation": 0,
        "tension": 0,
        "rf": 0.9,
        "m_power": 0.5,
        "G_0": 0,
        "gamma07": 0.0001,
    }
    p.update(spec)
    if p["model"] == "mcc":
        from fem_materials import CamClay

        pc, void = (p["pc"], p["void"]) if history is None else history.T
        return CamClay(
            stress, p["nu"], p["compression"], p["swelling"], p["critical"], void, pc
        )
    if p["model"] == "softening_mc":
        from fem3d_paths import SofteningMC

        return SofteningMC(stress, p, history)
    if p["model"] == "duncan":
        from fem3d_paths import DuncanChang

        return DuncanChang(stress, p, history)
    if p["model"] == "cyclic":
        return CyclicSand(stress, p, history)
    if p["pc"] <= 0 or not 0 < p["phi"] < 90 or not 0 <= p["nu"] < 0.5:
        raise ValueError("Check preconsolidation, friction and Poisson ratio.")
    if p["model"] in ("hs", "hss"):
        # The shared section law stores reference stiffness in thousands.
        for k in ["E_50", "E_ur", "E_oed", "G_0"]:
            p[k] /= 1000
        if (
            min(p["E_50"], p["E_oed"], p["gamma07"], p["p_ref"]) <= 0
            or not 0 < p["rf"] < 1
        ):
            raise ValueError("Invalid hardening parameters.")
        return HardeningSoil(stress, p, history, small=p["model"] == "hss")
    if p["kappa_star"] <= 0 or (p["model"] == "ssc" and p["mu_star"] <= 0):
        raise ValueError("Check swelling and creep indices.")
    return SoftSoil(stress, p, history, creep=p["model"] == "ssc", dt=days)


class Contacts:
    """Paired surface nodes. Normal points from first to second. Stiffness per area."""

    def __init__(
        self, pairs, normal, area, kn, kt, mu, gap=0, *, normal_bond=False, cohesion=0
    ):
        self.normal_bond = normal_bond
        self.cohesion = np.broadcast_to(np.asarray(cohesion, float), (len(pairs),))
        if not np.isfinite(self.cohesion).all() or np.any(self.cohesion < 0):
            raise ValueError("Invalid interface cohesion.")
        self.pairs = np.asarray(pairs)
        n = len(self.pairs)
        self.N = np.broadcast_to(np.asarray(normal, float), (n, 3)).copy()
        length = np.linalg.norm(self.N, axis=1)
        self.area, self.kn, self.kt, self.mu, self.gap = [
            np.broadcast_to(np.asarray(v, float), (n,)) for v in (area, kn, kt, mu, gap)
        ]
        if (
            not n
            or self.pairs.shape != (n, 2)
            or self.pairs.dtype.kind not in "iu"
            or np.any(self.pairs < 0)
            or np.any(self.pairs[:, 0] == self.pairs[:, 1])
            or not np.isfinite(
                [length, self.area, self.kn, self.kt, self.mu, self.gap]
            ).all()
            or np.any(np.minimum.reduce([length, self.area, self.kn, self.kt]) <= 0)
            or np.any(self.mu < 0)
        ):
            raise ValueError("Invalid contact pairs or parameters.")
        self.N /= length[:, None]

    def evaluate(self, u, slip):
        a, b = self.pairs.T
        N = self.N
        P = np.eye(3) - N[:, :, None] * N[:, None, :]
        d = u[b] - u[a]
        gap = (d * N).sum(1) + self.gap
        pressure = -self.kn * gap if self.normal_bond else self.kn * np.maximum(-gap, 0)
        t = np.einsum("nij,nj->ni", P, d)
        trial = self.kt[:, None] * (t - slip)
        mag = np.linalg.norm(trial, axis=1)
        direction = trial / np.maximum(mag, 1e-30)[:, None]
        limit = self.mu * np.maximum(0, pressure) + self.cohesion
        if not self.normal_bond:
            limit[gap > 0] = 0
        shear = direction * np.minimum(limit, mag)[:, None]
        sliding = mag > limit
        D = self.kn[:, None, None] * (np.eye(3) - P) + self.kt[:, None, None] * P
        ix = sliding
        D[ix] = (-self.kn * self.mu * (gap <= 0))[ix, None, None] * direction[
            ix, :, None
        ] * N[ix, None, :] + (self.kt[ix] * limit[ix] / mag[ix])[:, None, None] * (
            P[ix] - direction[ix, :, None] * direction[ix, None, :]
        )
        if not self.normal_bond:
            D[gap > 0] = 0
        force = (shear - pressure[:, None] * N) * self.area[:, None]
        r = np.zeros_like(u)
        np.add.at(r, b, force)
        np.add.at(r, a, -force)
        H = D * self.area[:, None, None]
        ids = (3 * self.pairs[:, :, None] + np.arange(3)).reshape(-1, 6)
        K = assemble(np.block([[H, -H], [-H, H]]), ids, ids, (u.size, u.size))
        return (
            r.ravel(),
            K,
            {
                "slip": t - shear / self.kt[:, None],
                "gap": gap,
                "pressure": pressure,
                "shear": shear,
            },
        )


class Procedures:
    def absorbing(self, faces, g, *, consistent=False):
        """Normal and tangential Lysmer-Kuhlemeyer impedance on exterior faces.

        Choose tributary nodal weights or exact integration of N_i N_j for
        the boundary power of linear and quadratic velocity fields.
        """
        m = self.mesh
        mask = np.asarray(faces, bool)
        if (
            mask.shape != (len(m.faces),)
            or not mask.any()
            or g <= 0
            or np.any(self.gamma <= 0)
        ):
            raise ValueError("Specify exterior faces and positive mass density.")
        ix = m.owner[mask]
        a, b, c = m.vertices[m.faces[mask]].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1) / 2
        n /= 2 * area[:, None]
        rho = self.gamma[ix] / g
        G = self.E[ix] / (2 * (1 + self.nu[ix]))
        zs = np.sqrt(rho * G)
        zp = np.sqrt(rho * 2 * G * (1 - self.nu[ix]) / (1 - 2 * self.nu[ix]))
        Z = (
            zs[:, None, None] * np.eye(3)
            + (zp - zs)[:, None, None] * n[:, :, None] * n[:, None, :]
        )
        nodes = m.face_nodes(m.faces[mask])
        if consistent:
            # Symmetric six-point quadrature exact through degree four.
            H = np.zeros((nodes.shape[1],) * 2)
            for x, w in (
                (0.445948490915965, 0.22338158967801),
                (0.091576213509771, 0.109951743655322),
            ):
                L = np.eye(3) * (1 - 3 * x) + x
                N = (
                    L
                    if m.order == 1
                    else np.c_[L * (2 * L - 1), 4 * L[:, [0, 0, 1]] * L[:, [1, 2, 2]]]
                )
                H += w * (N.T @ N)
            ids = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(nodes), -1)
            local = np.einsum("ij,nab,n->niajb", H, Z, area).reshape(
                len(nodes), ids.shape[1], -1
            )
            return assemble(local, ids, ids, (m.ndof, m.ndof))
        ids = 3 * nodes.ravel()[:, None] + np.arange(3)
        return assemble(
            np.repeat(
                Z * (area / nodes.shape[1])[:, None, None], nodes.shape[1], axis=0
            ),
            ids,
            ids,
            (m.ndof, m.ndof),
        )

    def earthquake(
        self,
        fixed,
        g,
        dt,
        acceleration,
        *,
        absorbing=None,
        free_field=None,
        cyclic_pressure=None,
        rayleigh=(0.0, 0.0),
        previous=None,
        load=None,
        **opts,
    ):
        """Relative motion under spatially uniform base acceleration. Start from equilibrium at zero input."""
        m = self.mesh
        a, b = rayleigh
        if (
            not 0 < dt < np.inf
            or min(a, b) < 0
            or (previous is not None and not previous.active.all())
        ):
            raise ValueError("Check time step, damping and active volume.")
        M = self.mass(g)
        C = a * M + b * self.stiffness()
        if free_field is not None and absorbing is None:
            raise ValueError("Free field needs absorbing faces.")
        if absorbing is not None:
            impedance = self.absorbing(absorbing, g)
            C += impedance
        eff = 4 / dt**2 * M + 2 / dt * C
        v = acc = np.zeros(m.ndof)
        base = (
            np.zeros(m.ndof)
            if load is None
            else np.asarray(load, float).reshape(m.ndof)
        )
        u = np.zeros(m.ndof) if previous is None else previous.displacement.ravel()
        history = None
        initial_pressure = initial_shear = None
        if cyclic_pressure is not None and any(
            opts.get(key) is not None for key in ("pressure", "undrained")
        ):
            raise ValueError("Cyclic source needs exclusive pressure control")
        for i, ag in enumerate(acceleration):
            ag = np.asarray(ag, float)
            if ag.shape != (3,) or not np.isfinite(ag).all() or (not i and ag.any()):
                raise ValueError("Supply xyz accelerations starting at zero.")
            if i:
                pred = u + dt * v + dt**2 / 4 * acc
                vp = v + dt / 2 * acc
                rhs = base - M @ np.tile(ag, len(m.xyz)) + eff @ pred - C @ vp
                if free_field is not None:
                    velocity, forces = free_field(i * dt)
                    if any(np.shape(z) != m.xyz.shape for z in (velocity, forces)):
                        raise ValueError(
                            "Supply free field nodal velocities and equivalent forces."
                        )
                    rhs += impedance @ np.ravel(velocity) + np.ravel(forces)
                if cyclic_pressure is not None:
                    # Explicit source from last accepted strain. Preserve initial hydrostatic field.
                    excess, history = cyclic_pressure.advance(
                        self.strain(previous.displacement)[:, cyclic_pressure.component]
                        - initial_shear,
                        history,
                    )
                    opts["_gauss_pressure"] = initial_pressure + excess
                previous = self.solve(
                    rhs.reshape(-1, 3), fixed, previous=previous, _extra=eff, **opts
                )
                u = previous.displacement.ravel()
                acc = 4 / dt**2 * (u - pred)
                v = vp + dt / 2 * acc
            elif previous is None:
                previous = self.solve(base.reshape(-1, 3), fixed, **opts)
                u = previous.displacement.ravel()
            if i == 0 and cyclic_pressure is not None:
                initial_pressure = previous.pressure.copy()
                initial_shear = self.strain(previous.displacement)[
                    :, cyclic_pressure.component
                ]
            yield i * dt, previous, v.reshape(-1, 3), acc.reshape(-1, 3)

    def richards(
        self,
        k,
        law,
        head,
        heads,
        times,
        *,
        source=None,
        steady=False,
        relaxation=1.0,
        permeability_feedback=False,
        conductivity_tangent=False,
        storage=0.0,
        gamma_w=9.81,
        mechanics=None,
        tol=1e-9,
        max_iter=100,
    ):
        """Mixed Richards balance and optional iterated Bishop-effective stress coupling.
        mechanics=(fixed, absolute load or callable, previous equilibrated result).
        """
        from fem3d import factor

        m = self.mesh
        z = m.vertices[:, 2]
        if not 0 < relaxation <= 1:
            raise ValueError("Require 0 < relaxation ≤ 1.")
        h = np.broadcast_to(np.asarray(head, float), z.shape).copy()
        _, ks = self.hydraulic(k)
        lump = np.repeat(m.volume / 4, 4)
        ids = m.corners.ravel()

        def collect(x):
            return np.bincount(ids, weights=lump * np.repeat(x, 4))

        volume = collect(np.ones(self.n))
        state = None if mechanics is None else mechanics[2]
        if state is not None and not state.active.all():
            raise ValueError("Richards coupling requires the full active mesh.")
        if permeability_feedback and (
            mechanics is None or np.any((law.theta_s <= 0) | (law.theta_s >= 1))
        ):
            raise ValueError(
                "Permeability feedback needs mechanics and porosity between zero and one."
            )

        def dilation(r):
            if r is None:
                return np.zeros_like(z)
            dv = (
                self.strain(r.displacement)[:, :3]
                .sum(1)
                .reshape(self.n, self.q)
                .mean(1)
            )
            return collect(self.biot * dv)

        oldvol = dilation(state)
        last = 0.0
        for t in times:
            dt = t - last
            bc = heads(t) if callable(heads) else heads
            q = source(t) if callable(source) else source
            q = np.zeros_like(z) if q is None else np.asarray(q, float)
            if (
                not 0 < dt < np.inf
                or storage < 0
                or gamma_w <= 0
                or q.shape != z.shape
                or any(
                    not isinstance(j, (int, np.integer)) or not 0 <= j < len(h)
                    for j in bc
                )
            ):
                raise ValueError("Invalid Richards boundary data or time step.")
            if steady:
                dt = np.inf
            free = np.setdiff1d(np.arange(len(h)), list(bc))
            old = h.copy()
            theta0 = law(old - z)[1]
            if bc:
                h[list(bc)] = list(bc.values())
            for it in range(max_iter):
                kr, theta, cap = law(h - z)
                se = (theta - law.theta_r) / (law.theta_s - law.theta_r)
                conductivity = ks * kr[m.corners].mean(1)[:, None]
                pressure = gamma_w * (h - z) * se
                trial = None
                if mechanics is not None:
                    fixed, f, _ = mechanics
                    trial = self.solve(
                        f(t) if callable(f) else f,
                        fixed,
                        pressure=pressure,
                        previous=state,
                        days=0 if steady else dt,
                    )
                if permeability_feedback:
                    # Conserved grain volume, first-order volume ratio and
                    # Kozeny-Carman permeability relative to the initial state.
                    vol = (
                        self.strain(trial.displacement)[:, :3]
                        .sum(1)
                        .reshape(self.n, self.q)
                        .mean(1)
                    )
                    n0 = np.broadcast_to(law.theta_s, z.shape)[m.corners].mean(1)
                    if np.any(vol <= -n0):
                        raise ArithmeticError(
                            "Nonpositive porosity in seepage coupling."
                        )
                    conductivity *= (((n0 + vol) / n0) ** 3 / (1 + vol))[:, None]
                H, conduct = self.hydraulic(conductivity)
                dv = dilation(trial)
                content = volume * (theta - theta0 + storage * (h - old)) + se * (
                    dv - oldvol
                )
                r = content / dt + H @ h - q
                if (
                    np.isfinite(r).all()
                    and np.linalg.norm(r[free], np.inf if len(free) else 2) <= tol
                ):
                    break
                diag = volume * (cap + storage)
                if mechanics is not None:
                    diag += se**2 * gamma_w * collect(self.biot**2 / self.E)
                J = H + diags(diag / dt)
                if conductivity_tangent:
                    if mechanics is not None:
                        raise ValueError(
                            "Conductivity tangent requires uncoupled hydraulics"
                        )
                    # Differentiate the arithmetic nodal mean for pointwise retention laws.
                    eps = 1e-6
                    dk = (law(h - z + eps)[0] - law(h - z - eps)[0]) / (8 * eps)
                    grad = np.einsum("eij,ei->ej", m.grad, h[m.corners])
                    flux = (
                        np.einsum("eij,ej->ei", m.grad, ks * grad) * m.volume[:, None]
                    )
                    J = J + assemble(
                        flux[:, :, None] * dk[m.corners][:, None, :],
                        m.corners,
                        m.corners,
                        H.shape,
                    )
                    step = factor(J[free][:, free])(r[free])
                    alpha = relaxation
                    while alpha > 1e-5:
                        test = h.copy()
                        test[free] -= alpha * step
                        kr1, w1, _ = law(test - z)
                        H1, _ = self.hydraulic(ks * kr1[m.corners].mean(1)[:, None])
                        residual = (
                            volume * (w1 - theta0 + storage * (test - old)) / dt
                            + H1 @ test
                            - q
                        )
                        if np.linalg.norm(residual[free]) < np.linalg.norm(r[free]):
                            h = test
                            break
                        alpha *= 0.5
                    else:
                        h[free] -= 0.15 * factor(
                            H[free][:, free] + diags(diag[free] / dt)
                        )(r[free])
                else:
                    h[free] -= relaxation * factor(J[free][:, free])(r[free])
            else:
                raise ArithmeticError(
                    "Richards balance failed. Reduce the time increment."
                )
            state = trial
            oldvol = dv
            last = t
            yield {
                "time": t,
                "head": h.copy(),
                "water": theta,
                "pressure": pressure,
                "mechanics": state,
                "reaction": r,
                "content": content,
                "iterations": it,
                "conductivity": conduct,
                "flux": -conduct * np.einsum("eij,ei->ej", m.grad, h[m.corners]),
            }

    def finite(self, load, fixed, *, prescribed=None, steps=10, tol=1e-8, max_iter=35):
        """Total Lagrangian compressible neo-Hookean material, dead reference forces."""
        from fem3d import factor

        m = self.mesh
        f = np.asarray(load, float)
        bc = (
            np.zeros_like(m.xyz)
            if prescribed is None
            else np.asarray(prescribed, float)
        )
        if (
            self.piles
            or self.advanced
            or self.contacts
            or self.structure
            or self.bars
            or steps < 1
            or any(np.shape(t) != m.xyz.shape for t in (fixed, bc, f))
            or not np.isfinite([bc, f]).all()
        ):
            raise ValueError(
                "Finite strain requires a standalone continuum and nodal inputs."
            )
        free = np.flatnonzero(~np.asarray(fixed, bool).ravel())
        lock = np.asarray(fixed, bool)
        mu = np.repeat(self.E / (2 * (1 + self.nu)), self.q)
        lam = np.repeat(self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu)), self.q)
        grad = np.stack([m.B[:, i, i::3] for i in range(3)], axis=-1)
        from fem3d_extensions import hencky_return

        metric = np.broadcast_to(np.eye(3), (len(grad), 3, 3))
        plastic = np.zeros(len(grad))
        u = np.zeros_like(f)
        for step in range(1, steps + 1):
            u[lock] = bc[lock] * step / steps
            for it in range(max_iter + 1):
                F = (
                    np.eye(3)
                    + np.repeat(u[m.cells], self.q, axis=0).transpose(0, 2, 1) @ grad
                )
                J = np.linalg.det(F)
                if np.any(J <= 0):
                    raise ArithmeticError("Inverted element. Reduce load step.")
                inv = np.linalg.inv(F)
                b = mu - lam * np.log(J)
                P = mu[:, None, None] * F - b[:, None, None] * inv.transpose(0, 2, 1)
                if self.law is not None:
                    P, updated, dl = hencky_return(self, F, metric)
                fint = (grad @ P.transpose(0, 2, 1)) * m.weights[:, None, None]
                r = (
                    np.bincount(
                        m.dofs.ravel(),
                        fint.reshape(self.n, self.q, -1).sum(1).ravel(),
                        minlength=m.ndof,
                    )
                    - f.ravel() * step / steps
                )
                if np.linalg.norm(r[free]) <= tol * max(
                    1, np.linalg.norm(f), np.linalg.norm(r)
                ):
                    break
                if it == max_iter:
                    raise ArithmeticError("Finite strain equilibrium failed.")
                h = grad @ inv
                local = np.einsum(
                    "q,qab,ij->qaibj", mu, grad @ grad.transpose(0, 2, 1), np.eye(3)
                )
                local += np.einsum("q,qai,qbj->qaibj", lam, h, h) + np.einsum(
                    "q,qaj,qbi->qaibj", b, h, h
                )
                if self.law is not None:
                    # Differentiate P w.r.t. F at fixed committed plastic metric.
                    tangent = np.empty((len(F), 3, 3, 3, 3))
                    for i, j in np.ndindex(3, 3):
                        d = np.zeros((3, 3))
                        d[i, j] = 1e-7
                        tangent[:, :, :, i, j] = (
                            hencky_return(self, F + d, metric)[0]
                            - hencky_return(self, F - d, metric)[0]
                        ) / 2e-7
                    local = np.einsum(
                        "qak,qikjl,qbl->qaibj", grad, tangent, grad, optimize=True
                    )
                k = (
                    local.reshape(self.n * self.q, m.dofs.shape[1], -1)
                    * m.weights[:, None, None]
                )
                K = assemble(
                    k.reshape(self.n, self.q, *k.shape[1:]).sum(1),
                    m.dofs,
                    m.dofs,
                    (m.ndof, m.ndof),
                )
                u.ravel()[free] -= factor(K[free][:, free])(r[free])
            if self.law is not None:
                metric = updated
                plastic += dl
        return {
            "plastic": plastic,
            "displacement": u,
            "reaction": r.reshape(-1, 3),
            "jacobian": J,
            "cauchy": P @ F.transpose(0, 2, 1) / J[:, None, None],
        }
