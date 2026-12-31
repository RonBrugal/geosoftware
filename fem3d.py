"""Small-strain 3D solid FEM. Consistent units. Tension positive, pore pressure positive in compression."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, eye, kron

from fem3d_analysis import Procedures, material
from fem3d_consolidation import Consolidation
from fem3d_kernels import A as A
from fem3d_kernels import B as B
from fem3d_kernels import I as I
from fem3d_kernels import (
    constitutive,
    factor,
    tensor,
    tie_projection,
)
from fem3d_kernels import substep_return as substep_return
from fem3d_mesh import Mesh, assemble, mass_shape
from mohr_coulomb import HoekBrown, MohrCoulomb


@dataclass
class Result:
    mesh: Mesh
    displacement: np.ndarray
    effective: np.ndarray
    pressure: np.ndarray
    reaction: np.ndarray
    plastic: np.ndarray
    active: np.ndarray
    residual: float
    iterations: int
    history: np.ndarray | None = None
    contact: dict | None = None
    pile_state: tuple = ()
    member_active: tuple = ()
    member_reference: tuple = ()

    @property
    def principal(self):
        return np.linalg.eigvalsh(tensor(self.effective))


class Solid(Procedures):
    """One material value per tetrahedron or broadcast scalars. Engineering shear order xy,yz,zx."""

    def __init__(
        self,
        mesh,
        E,
        nu,
        *,
        gamma=0.0,
        biot=1.0,
        strength=None,
        bars=(),
        contacts=None,
        structure=None,
        piles=(),
        mean_dilatation=False,
    ):
        self.mesh = m = mesh
        self.n = len(m.cells)
        self.q = len(m.L)
        # Optional B-bar projection. Only the skeleton sees mean volumetric
        # strain. Retain the compatible divergence for both Biot terms so that
        # the P2/P1 inf-sup pair and its pressure work are unchanged.
        self.B = m.B
        if mean_dilatation:
            if m.order != 2:
                raise ValueError("Mean dilatation needs a quadratic solid")
            self.B = m.B.copy()
            div = m.B[:, :3].sum(1).reshape(self.n, self.q, -1)
            correction = (div.mean(1, keepdims=True) - div) / 3
            self.B[:, :3] += correction.reshape(len(m.B), 1, -1)
        self.E, self.nu, self.gamma, self.biot = map(self.field, (E, nu, gamma, biot))
        if np.any(
            (self.E <= 0)
            | (self.nu <= -1)
            | (self.nu >= 0.5)
            | (self.gamma < 0)
            | (self.biot < 0)
            | (self.biot > 1)
        ):
            raise ValueError(
                "Require E > 0, -1 < nu < 0.5, nonnegative weight and 0 ≤ Biot ≤ 1."
            )
        e, v = [np.repeat(x, self.q) for x in (self.E, self.nu)]
        shear = e / (2 * (1 + v))
        self.D = (shear * 2 * v / (1 - 2 * v))[:, None, None] * np.outer(I, I) + shear[
            :, None, None
        ] * np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
        self.piles = tuple(piles)
        self.contacts = contacts
        self.advanced = None
        if strength is not None and strength.get("model") in (
            "hs",
            "hss",
            "ss",
            "ssc",
            "cyclic",
            "duncan",
            "softening_mc",
            "mcc",
        ):
            self.advanced = dict(strength)
            if strength["model"] == "softening_mc":
                width = self.field(
                    strength.get("band_width", np.cbrt(self.mesh.volume))
                )
                self.advanced.update(
                    _E=e, _nu=v, _D=self.D, band_width=np.repeat(width, self.q)
                )
            strength = None
        self.law = None
        if strength is not None:
            props = strength.copy()
            kind = props.pop("model", "mc")
            if kind not in ("mc", "hb", "hb_mass"):
                raise ValueError("Choose mc, hb or hb_mass.")
            self.law = {
                "mc": MohrCoulomb,
                "hb": HoekBrown,
                "hb_mass": HoekBrown.rock_mass,
            }[kind](
                e, v, **{k: np.repeat(self.field(t), self.q) for k, t in props.items()}
            )
        self.bars = list(bars)
        self.barK = csr_matrix((m.ndof, m.ndof))
        self.structure = structure
        if structure is not None:
            self.barK += structure.condense(m)
        for a, b, ea in self.bars:
            if (
                not 0 <= a < len(m.xyz)
                or not 0 <= b < len(m.xyz)
                or a == b
                or not 0 < ea < np.inf
            ):
                raise ValueError("Invalid bonded axial bar.")
            d = m.xyz[b] - m.xyz[a]
            if not np.linalg.norm(d):
                raise ValueError("Coincident bar endpoints.")
            ix = (np.array([a, b])[:, None] * 3 + np.arange(3)).reshape(1, 6)
            v = np.r_[-d, d]
            self.barK += assemble(
                (ea * np.outer(v, v) / np.linalg.norm(d) ** 3)[None],
                ix,
                ix,
                self.barK.shape,
            )

    def field(self, x):
        v = np.broadcast_to(np.asarray(x, float), (self.n,)).copy()
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite material property.")
        return v

    def stiffness(self, D=None, active=None):
        m = self.mesh
        D = self.D if D is None else D
        dim = m.dofs.shape[1]
        K = self.barK.copy()
        for lo in range(0, self.n, 512):
            stop = min(lo + 512, self.n)
            i = slice(lo * self.q, stop * self.q)
            b = self.B[i]
            local = ((b.transpose(0, 2, 1) @ D[i]) @ b) * m.weights[i, None, None]
            k = local.reshape(-1, self.q, dim, dim).sum(1)
            if active is not None:
                k *= active[lo:stop, None, None]
            dofs = m.dofs[lo:stop]
            K += assemble(k, dofs, dofs, K.shape)
        return K

    def far_field(self, mask, origin):
        """Static elastic infinite elements on a star-shaped outer boundary.

        Return a stiffness to add to stiffness() for linear static solves.
        Interior faces and symmetry planes must be excluded. Continue each
        adjacent elastic material radially and assume u(r)=u(1)/r for r>=1,
        where r is the scale factor measured from origin. No body forces
        or prestress in the exterior. Rays must not overlap.
        """
        m = self.mesh
        mask = np.asarray(mask)
        origin = np.asarray(origin, float)
        if (
            mask.dtype.kind != "b"
            or mask.shape != (len(m.faces),)
            or not mask.any()
            or origin.shape != (3,)
            or not np.isfinite(origin).all()
        ):
            raise ValueError("Supply outer faces and a finite radial origin")
        faces = m.faces[mask]
        owners = m.owner[mask]
        nodes = m.face_nodes(faces)
        xyz = m.vertices[faces] - origin
        a, b, c = xyz.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        inward = m.vertices[m.corners[owners]].mean(1) - origin - a
        if np.any(np.sum(normal * a, 1) * np.sum(normal * inward, 1) >= 0):
            raise ValueError("Origin must lie strictly inside each boundary plane")
        dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(nodes), -1)
        D = self.D[owners * self.q]
        k = np.zeros((len(nodes), dofs.shape[1], dofs.shape[1]))
        dl = np.array([[-1.0, -1.0], [1, 0], [0, 1]])
        i, j = np.triu_indices(3, 1)
        # The r^-4 from the two displacement gradients cancels r^2
        # from the Jacobian leaving integral_1^infinity r^-2 dr = 1.
        # Six-point rule integrates degree-four angular terms exactly.
        for x, w in (
            (0.445948490915965, 0.111690794839005),
            (0.091576213509771, 0.054975871827661),
        ):
            for L in np.eye(3) * (1 - 3 * x) + x:
                N, dN = L, dl
                if m.order == 2:
                    N = np.r_[L * (2 * L - 1), 4 * L[i] * L[j]]
                    dN = np.vstack(
                        [
                            (4 * L[:, None] - 1) * dl,
                            4 * (L[i, None] * dl[j] + L[j, None] * dl[i]),
                        ]
                    )
                jac = np.stack([b - a, c - a, L @ xyz], axis=2)
                grad = np.c_[dN, -N] @ np.linalg.inv(jac)
                strain = np.zeros((len(nodes), 6, dofs.shape[1]))
                for row, (u, v) in enumerate(zip(A, B)):
                    strain[:, row, u::3] = grad[:, :, v]
                    if u != v:
                        strain[:, row, v::3] = grad[:, :, u]
                k += (
                    w
                    * abs(np.linalg.det(jac))[:, None, None]
                    * (strain.transpose(0, 2, 1) @ D @ strain)
                )
        return assemble(k, dofs, dofs, (m.ndof, m.ndof))

    def gravity(self, active=None):
        m = self.mesh
        w = mass_shape(m.order).sum(1)
        load = np.zeros_like(m.xyz)
        body = self.gamma * m.volume
        if active is not None:
            body = body * active
        np.add.at(load[:, 2], m.cells, -body[:, None] * w)
        return load

    def strain(self, u):
        m = self.mesh
        ue = np.repeat(np.asarray(u).ravel()[m.dofs], self.q, axis=0)
        return np.einsum("qij,qj->qi", self.B, ue)

    def internal(self, stress, *, compatible=False):
        m = self.mesh
        t = np.einsum(
            "qij,qi->qj", m.B if compatible else self.B, stress * m.weights[:, None]
        )
        return np.bincount(
            m.dofs.ravel(),
            weights=t.reshape(self.n, self.q, -1).sum(1).ravel(),
            minlength=m.ndof,
        )

    def _total_force(self, stress, pressure, alpha):
        if self.B is self.mesh.B:
            return self.internal(stress - pressure[:, None] * alpha)
        return self.internal(stress) - self.internal(
            pressure[:, None] * alpha, compatible=True
        )

    def solve(
        self,
        load,
        fixed,
        *,
        prescribed=None,
        pressure=None,
        previous=None,
        active=None,
        initial=None,
        ties=(),
        steps=1,
        tol=1e-8,
        max_iter=35,
        days=0.0,
        projection=None,
        backtrack=False,
        _extra=None,
        _gauss_pressure=None,
        member_active=None,
        undrained=None,
    ):
        """Solve a phase. Inputs are absolute forces, pressure and prescribed displacement.
        Newly activated elements start stress-free in the last converged configuration.
        member_active gives one Boolean per discrete member (piles). Inactive
        members have no force or history. Reinstallation resets their origins.
        """
        m = self.mesh
        f, lock = np.asarray(load, float), np.asarray(fixed, bool).copy()
        if (
            f.shape != m.xyz.shape
            or lock.shape != f.shape
            or not np.isfinite(f).all()
            or not isinstance(steps, int)
            or steps < 1
            or not 0 < tol < 1
            or max_iter < 1
        ):
            raise ValueError("Check load, restraint arrays and solver controls.")
        if previous is not None and active is None:
            active = previous.active
        on = (
            np.ones(self.n, bool) if active is None else np.asarray(active, bool).copy()
        )
        if on.shape != (self.n,) or not on.any():
            raise ValueError("Empty or invalid phase.")
        alive = np.zeros(len(f), bool)
        alive[m.cells[on]] = True
        was = previous.member_active if previous is not None else ()
        refs = previous.member_reference if previous is not None else ()
        if not was:
            was = (True,) * len(self.piles)
            refs = (0.0,) * len(self.piles)
        flags = np.asarray(was if member_active is None else member_active)
        if (
            flags.shape != (len(self.piles),)
            or len(was) != len(flags)
            or len(refs) != len(flags)
            or (flags.size and flags.dtype.kind != "b")
        ):
            raise ValueError("Specify one Boolean per discrete member")
        refs = tuple(
            (ref if old else previous.displacement.copy()) if flag else 0.0
            for ref, flag, old in zip(refs, flags, was)
        )
        for member, enabled in zip(self.piles, flags):
            if enabled and hasattr(member, "beam_ids"):
                alive[member.beam_ids] = True
        if f[~alive].any() or any(
            not alive[a] or not alive[b] for a, b, _ in self.bars
        ):
            raise ValueError("Load or bar on inactive soil.")
        if self.structure is not None and not alive[self.structure.nodes].all():
            raise ValueError("Structure on inactive node.")
        pile_state = previous.pile_state if previous is not None else ()
        if not pile_state:
            pile_state = (None,) * len(self.piles)
        if len(pile_state) != len(self.piles) or any(
            p.mesh is not m or (enabled and not alive[p.nodes].all())
            for p, enabled in zip(self.piles, flags)
        ):
            raise ValueError("Pile history and active mesh must match.")
        contact = self.contacts
        interface = None
        if contact is not None:
            if contact.pairs.max() >= len(f) or not alive[contact.pairs].all():
                raise ValueError("Contact requires active nodes.")
            slip = (
                np.zeros_like(contact.N)
                if previous is None or previous.contact is None
                else previous.contact["slip"]
            )
        lock[~alive] = True
        free = np.flatnonzero(~lock.ravel())
        # Equal increments on groups of free DOFs (e.g. installation of a
        # nonrotating rigid platen on an already deformed soil surface).
        P = tie_projection(lock, ties)
        if projection is not None:
            tied = P.shape[1] != len(free)
            P = csr_matrix(projection, dtype=float)
            P.eliminate_zeros()
            if (
                tied
                or P.shape[0] != m.ndof
                or not P.shape[1]
                or P[lock.ravel()].nnz
                or not np.isfinite(P.data).all()
            ):
                raise ValueError(
                    "Check projection against supported degrees of freedom."
                )
        if backtrack and (_extra is not None or undrained is not None):
            raise ValueError(
                "Residual backtracking requires static loading without a fluid penalty."
            )
        u = np.zeros_like(f)
        s = np.zeros((len(m.B), 6))
        plastic = np.zeros(len(s))
        p = np.zeros(len(s))
        if previous is not None:
            if previous.mesh is not m or initial is not None:
                raise ValueError("Phase must continue the same mesh.")
            u = previous.displacement.copy()
            s = previous.effective.copy()
            plastic = previous.plastic.copy()
            p = previous.pressure.copy()
        elif initial is not None:
            s[:] = initial
        live = np.repeat(on, self.q)
        s[~live] = 0
        p[~live] = 0
        plastic[~live] = 0
        target = p.copy()
        if _gauss_pressure is not None:
            if pressure is not None or undrained is not None:
                raise ValueError("Conflicting pressure histories")
            target[:] = _gauss_pressure
            target[~live] = 0
        if pressure is not None:
            h = np.asarray(pressure, float)
            if h.shape != (len(m.vertices),):
                raise ValueError("Use one pore pressure per corner node.")
            target = (h[m.corners] @ m.L.T).ravel()
            target[~live] = 0
        bc = (
            np.zeros_like(f)
            if prescribed is None
            else np.asarray(prescribed, float).copy()
        )
        if bc.shape != f.shape or not all(
            np.isfinite(t).all() for t in (target, s, bc)
        ):
            raise ValueError("Invalid initial or prescribed data.")
        bc[~alive] = u[~alive]
        start = u.copy()
        alpha = np.repeat(self.biot, self.q)[:, None] * I
        f0 = self._total_force(s, p, alpha) + self.barK @ u.ravel()
        for member, old, enabled, ref in zip(self.piles, pile_state, flags, refs):
            if enabled:
                f0 += member.evaluate(u - ref, old)[0]
        if contact is not None:
            f0 += contact.evaluate(u, slip)[0]
        if _extra is not None:
            if steps != 1:
                raise ValueError("Use one equilibrium step per dynamic increment.")
            f0 += _extra @ u.ravel()
        law = None
        if self.advanced is not None:
            history = None if previous is None else previous.history
            law = material(self.advanced, s, history, days / steps)
        if undrained is not None and self.B is not m.B:
            raise ValueError("Use mixed consolidation for mean dilatation")
        if undrained is not None:
            modulus = np.repeat(self.field(undrained), self.q)
            if pressure is not None or np.any(modulus <= 0):
                raise ValueError(
                    "Use a positive Biot modulus without a simultaneous pressure target."
                )
            scale = modulus * alpha[:, 0] * live
            fluid = scale[:, None, None] * alpha[:, :, None] * I[None, None, :]
        count = 0
        solver = None
        elastic_factor = False
        for step in range(1, steps + 1):
            fraction = step / steps
            forces = f0 + fraction * (f.ravel() - f0)
            pore = p + fraction * (target - p)
            du = np.zeros_like(f)
            du[lock] = (start + fraction * (bc - start) - u)[lock]
            for it in range(max_iter + 1):
                de = self.strain(du)
                stress = s + np.einsum("nij,nj->ni", self.D, de)
                stress[~live] = 0
                tangent = self.D
                dl = np.zeros(len(s))
                if self.law is not None:
                    stress, tangent, dl = constitutive(stress, self.D, self.law)
                if law is not None:
                    stress, tangent, dl = law.update(s, de)
                stress[~live] = 0
                dl[~live] = 0
                if undrained is not None:
                    pore = p - scale * de[:, :3].sum(1)
                    tangent = tangent + fluid
                r = (
                    self._total_force(stress, pore, alpha)
                    + self.barK @ (u + du).ravel()
                    - forces
                )
                if _extra is not None:
                    r += _extra @ (u + du).ravel()
                if contact is not None:
                    fc, Kc, interface = contact.evaluate(u + du, slip)
                    r += fc

                trial_piles = []
                addK = Kc if contact is not None else None
                for member, old, enabled, ref in zip(
                    self.piles, pile_state, flags, refs
                ):
                    if not enabled:
                        trial_piles.append(None)
                        continue
                    fp, kp, history = member.evaluate(u + du - ref, old)
                    r += fp
                    addK = kp if addK is None else addK + kp
                    trial_piles.append(history)

                def system(tangent=tangent, Kc=addK):
                    K = self.stiffness(tangent, on)
                    if Kc is not None:
                        K += Kc
                    if _extra is not None:
                        K += _extra
                    return P.T @ K @ P

                error = np.linalg.norm(P.T @ r) / max(
                    1.0, np.linalg.norm(forces), np.linalg.norm(r[lock.ravel()])
                )
                if np.isfinite(error) and error < tol:
                    if solver is None and len(free):
                        factor(system())
                    break
                if it == max_iter or not np.isfinite(error):
                    raise ArithmeticError(
                        f"Equilibrium failed at step {step}, residual {error:.3g}. Check load and strength."
                    )
                if solver is None or not elastic_factor or tangent is not self.D:
                    elastic_factor = tangent is self.D and addK is None
                    try:
                        solver = factor(system())
                    except ArithmeticError:
                        if not backtrack:
                            raise
                        # Change the search direction only. Keep the full residual convergence test.
                        solver = factor(system(tangent=tangent + 1e-3 * self.D))
                delta = np.asarray(P @ solver(P.T @ r)).reshape(f.shape)
                if backtrack:
                    # Merit function uses free equilibrium equations, leaving prescribed increments intact.
                    best = np.inf
                    for j in range(10):
                        candidate = du - delta * (0.5**j)
                        trial = s + np.einsum(
                            "nij,nj->ni", self.D, self.strain(candidate)
                        )
                        test = trial
                        if self.law is not None:
                            test = constitutive(trial, self.D, self.law)[0]
                        if law is not None:
                            test = law.update(s, self.strain(candidate))[0]
                        test[~live] = 0
                        res = (
                            self._total_force(test, pore, alpha)
                            + self.barK @ (u + candidate).ravel()
                            - forces
                        )
                        # Candidate states must use the same committed history
                        # as the Newton tangent. Discard their trial slip.
                        if contact is not None:
                            res += contact.evaluate(u + candidate, slip)[0]
                        for member, old, enabled, ref in zip(
                            self.piles, pile_state, flags, refs
                        ):
                            if enabled:
                                res += member.evaluate(u + candidate - ref, old)[0]
                        norm = np.linalg.norm(P.T @ res)
                        if norm < best:
                            choice, best = candidate, norm
                        if best < np.linalg.norm(P.T @ r):
                            break
                    if not np.isfinite(best):
                        raise ArithmeticError("No finite line search residual")
                    du = choice
                else:
                    du -= delta
                count += 1
            if law is not None:
                law.commit(s, de)
                law.history[~live] = 0
            if contact is not None:
                slip = interface["slip"]
            if undrained is not None:
                p = target = pore
            pile_state = tuple(trial_piles)
            u += du
            s = stress
            plastic += dl
        return Result(
            m,
            u,
            s,
            target,
            r.reshape(f.shape),
            plastic,
            on,
            error,
            count,
            None if law is None else law.history.copy(),
            interface,
            pile_state,
            tuple(flags),
            refs,
        )

    def reduce_strength(self, previous, load, fixed, factors, **options):
        """Independent strength-reduction trials from a converged phase.
        A failed equilibrium iteration alone does not prove physical collapse.
        """
        from copy import copy

        if self.law is None:
            raise ValueError("Strength reduction needs a plastic constitutive law.")
        for value in factors:
            if not 1 <= value < np.inf:
                raise ValueError("Specify a finite factor ≥ 1.")
            trial = copy(self)
            trial.law = self.law.reduced(value)
            try:
                result = trial.solve(
                    load, fixed, previous=previous, active=previous.active, **options
                )
            except ArithmeticError as error:
                yield {"factor": value, "converged": False, "reason": str(error)}
                continue
            movement = np.linalg.norm(
                result.displacement - previous.displacement, axis=1
            )
            yield {
                "factor": value,
                "converged": True,
                "increment": movement.max(),
                "result": result,
            }

    def hydraulic(self, k):
        """Saturated head stiffness. k is scalar, per cell, or (n,3) principal xyz conductivity."""
        m = self.mesh
        k = np.asarray(k, float)
        if k.ndim < 2:
            k = np.repeat(self.field(k)[:, None], 3, axis=1)
        if k.shape != (self.n, 3) or not np.isfinite(k).all() or np.any(k <= 0):
            raise ValueError("Specify positive conductivities.")
        h = ((m.grad * k[:, None, :]) @ m.grad.transpose(0, 2, 1)) * m.volume[
            :, None, None
        ]
        n = len(m.vertices)
        return assemble(h, m.corners, m.corners, (n, n)), k

    def flow(self, k, heads, source=None):
        """Prescribed total heads by corner index. Unspecified faces have zero flux."""
        m = self.mesh
        H, k = self.hydraulic(k)
        n = H.shape[0]
        q = np.zeros(n) if source is None else np.asarray(source, float)
        if (
            not heads
            or any(
                not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in heads
            )
            or q.shape != (n,)
            or not np.isfinite(q).all()
            or not np.isfinite(list(heads.values())).all()
        ):
            raise ValueError("Check specified heads and corner sources.")
        h = np.zeros(n)
        h[list(heads)] = list(heads.values())
        free = np.setdiff1d(np.arange(n), list(heads))
        if len(free):
            h[free] = factor(H[free][:, free])((q - H @ h)[free])
        return h, -k * np.einsum("ei,eij->ej", h[m.corners], m.grad), H @ h - q

    def incompressible(
        self,
        fixed,
        times,
        loads,
        *,
        ties=(),
        pressure_ties=(),
        max_cuts=0,
        plastic_limit=None,
        max_iter=35,
        tol=1.0e-8,
    ):
        """Sealed isochoric skeleton with pressure as a Lagrange multiplier.

        From zero stress, unit Biot coefficient and incompressible constituents.
        Project the skeleton onto deviatoric strain, leaving the compatible
        divergence in Q. This removes the bulk penalty on modes invisible to
        the corner pressure space. No drainage, pressure source or dilatancy.
        """
        from copy import copy

        law = self.law
        if (
            np.any(self.biot != 1)
            or self.B is not self.mesh.B
            or self.advanced is not None
            or (
                law is not None
                and (
                    type(law) is not MohrCoulomb
                    or np.any(law.psi != 0)
                    or np.any(law.cut < 2 * law.limit / (3 + law.sin))
                )
            )
        ):
            raise ValueError(
                "Use unit Biot coefficient and elastic or zero-dilation MC soil without tensile yielding"
            )
        trial = copy(self)
        trial.B = self.B.copy()
        trial.B[:, :3] -= self.B[:, :3].mean(1, keepdims=True)
        for result in trial.consolidate(
            fixed,
            np.zeros(len(self.mesh.vertices), bool),
            None,
            1.0,
            times,
            loads,
            ties=ties,
            pressure_ties=pressure_ties,
            max_cuts=max_cuts,
            plastic_limit=plastic_limit,
            max_iter=max_iter,
            tol=tol,
        ):
            result["_restart"] = None
            yield result

    def consolidate(
        self,
        fixed,
        drains,
        k,
        gamma_w,
        times,
        loads,
        storage=0.0,
        *,
        ties=(),
        pressure_ties=(),
        sources=None,
        boundary_pressure=None,
        acceleration=None,
        gravity=9.81,
        cyclic=None,
        implicit_pressure=False,
        viscosity=0.0,
        return_steps=1,
        control=None,
        reuse_lu=False,
        prescribed=None,
        initial=None,
        max_cuts=0,
        plastic_limit=None,
        max_iter=35,
        tol=1e-8,
    ):
        """Taylor-Hood u-p, backward Euler. Zero initial increments, excess pressure, prescribed drains.
        Set k=None for a direct undrained step (zero Darcy operator, no drains).
        Use initial=last_step for consecutive quasi-static phases on this solid,
        including opening drains after undrained loading. Each phase starts at t=0.
        storage in inverse stress. Supply absolute loads including the initial load.
        Optional xyz ground acceleration(t) uses average-acceleration Newmark.
        prescribed(time) sets absolute displacement on constrained DOFs.
        pressure_ties groups undrained (free) corner indices with identical
        excess pressure. Each group balances the summed fluid residual. This
        pairs with displacement ties in a plane-strain extrusion. Individual
        entries of balance include internal exchanges at tied nodes.
        plastic_limit optionally bounds each accepted local plastic multiplier
        increment. Violations retry with bisected time and load up to max_cuts.
        plastic_volume_fraction is the volume participation ratio of accumulated
        plastic multiplier, not a physical shear band thickness.
        reuse_lu uses a previous tangent as a GMRES preconditioner.
        cyclic is a contraction law at Gauss points. Its volumetric
        contraction enters fluid continuity as a source. Pressure is solved, not
        clipped to the material law's scalar estimate. Static Solid.solve states must have zero initial pressure.
        implicit_pressure evaluates cyclic mobility at the trial pore pressure,
        including its stress and source derivatives in the coupled tangent.
        viscosity is an optional stiffness-proportional retardation time.
        control=(weights, target(t)) adjusts the multiplier of a constant load
        pattern so weights.ravel() @ displacement.ravel() equals target(t).
        """
        phase = Consolidation(self, fixed, drains, times, storage, gamma_w)
        phase.assemble(k, ties, pressure_ties, boundary_pressure)
        phase.initialize(
            initial=initial,
            prescribed=prescribed,
            acceleration=acceleration,
            gravity=gravity,
            viscosity=viscosity,
            control=control,
            loads=loads,
            return_steps=return_steps,
            cyclic=cyclic,
            implicit_pressure=implicit_pressure,
        )
        yield from phase.integrate(
            loads,
            sources,
            boundary_pressure,
            prescribed,
            max_iter=max_iter,
            tol=tol,
            plastic_limit=plastic_limit,
            max_cuts=max_cuts,
            reuse_lu=reuse_lu,
        )

    def mass(self, g):
        m = self.mesh
        if not 0 < g < np.inf or np.any(self.gamma <= 0):
            raise ValueError("Require positive mass density.")
        n = len(m.xyz)
        M = assemble(
            (m.volume * self.gamma / g)[:, None, None] * mass_shape(m.order),
            m.cells,
            m.cells,
            (n, n),
        )
        return kron(M, eye(3), format="csr")

    def _dynamic(self, fixed, g, springs=None):
        m = self.mesh
        if (
            self.advanced is not None
            or self.piles
            or self.contacts is not None
            or self.law is not None
            or np.shape(fixed) != m.xyz.shape
        ):
            raise ValueError("Use elastic dynamics with one restraint per DOF.")
        free = np.flatnonzero(~np.asarray(fixed, bool).ravel())
        if not len(free):
            raise ValueError("No free degrees of freedom.")
        K = self.stiffness()[free][:, free]
        if springs is not None:
            from scipy.sparse import diags

            k = np.asarray(springs, float)
            if k.shape != m.xyz.shape or not np.isfinite(k).all() or (k < 0).any():
                raise ValueError(
                    "Specify a nonnegative spring stiffness per nodal DOF."
                )
            K = K + diags(k.ravel()[free])
        return free, K, self.mass(g)[free][:, free]

    def modes(self, fixed, g, count=3, *, springs=None):
        from scipy.sparse.linalg import eigsh

        free, K, M = self._dynamic(fixed, g, springs)
        if not 0 < count < len(free):
            raise ValueError("Request fewer modes than free DOFs.")
        factor(K)
        w, v = eigsh(K, k=count, M=M, sigma=0, which="LM")
        if np.any(w <= 0):
            raise ArithmeticError("Rigid motion or unstable vibration mode.")
        shapes = np.zeros((count, self.mesh.ndof))
        shapes[:, free] = v.T
        return np.sqrt(w) / (2 * np.pi), shapes.reshape(count, -1, 3)

    def history(
        self,
        fixed,
        g,
        dt,
        loads,
        rayleigh=(0.0, 0.0),
        *,
        initial=None,
        absorbing=None,
        springs=None,
        consistent_boundary=False,
        iterative_tol=None,
        projection=None,
    ):
        """Newmark average acceleration. Loads include time zero, initially at rest.

        Supply iterative_tol for diagonally preconditioned conjugate gradients
        on large elastic meshes. Each step requires a converged acceleration.
        Optional sparse projection maps reduced amplitudes to full nodal
        translations, with zero rows at supports. Start projected runs at rest.
        """
        free, K, M = self._dynamic(fixed, g, springs)
        a, b = rayleigh
        if not 0 < dt < np.inf or not (0 <= a < np.inf and 0 <= b < np.inf):
            raise ValueError("Invalid time step or damping.")
        C = a * M + b * K
        if absorbing is not None:
            C += self.absorbing(absorbing, g, consistent=consistent_boundary)[free][
                :, free
            ]

        if projection is not None:
            P = csr_matrix(projection, dtype=float)
            P.eliminate_zeros()
            if (
                P.shape[0] != self.mesh.ndof
                or not 0 < P.shape[1] <= len(free)
                or P[np.asarray(fixed, bool).ravel()].nnz
                or not np.isfinite(P.data).all()
                or initial is not None
            ):
                raise ValueError("Invalid dynamics projection or initial conditions")
            P = P[free]
            M, K, C = [(P.T @ v @ P).tocsr() for v in (M, K, C)]

        def linear_solver(matrix):
            if iterative_tol is None:
                return factor(matrix)
            from inspect import signature

            from scipy.sparse.linalg import LinearOperator, cg

            tolerances = {
                "rtol" if "rtol" in signature(cg).parameters else "tol": iterative_tol
            }
            if not 0 < iterative_tol < 1:
                raise ValueError("Invalid wave solver tolerance")
            matrix = matrix.tocsr()
            matrix.eliminate_zeros()
            inv = 1 / matrix.diagonal()
            pre = LinearOperator(matrix.shape, matvec=lambda x: inv * x, dtype=float)

            def apply(rhs):
                solution, info = cg(
                    matrix, rhs, M=pre, atol=0, maxiter=500, **tolerances
                )
                if info or not np.isfinite(solution).all():
                    raise ArithmeticError("Wave acceleration did not converge")
                return solution

            return apply

        solve = linear_solver(M + 0.5 * dt * C + 0.25 * dt**2 * K)
        u = v = np.zeros(M.shape[0])
        if initial is not None:
            initial = np.asarray(initial, float)
            if (
                initial.shape != self.mesh.xyz.shape
                or not np.isfinite(initial).all()
                or initial[np.asarray(fixed, bool)].any()
            ):
                raise ValueError("Initial displacement must satisfy supports.")
            u = initial.ravel()[free]
        for i, f in enumerate(loads):
            f = np.asarray(f, float)
            if f.shape != self.mesh.xyz.shape or not np.isfinite(f).all():
                raise ValueError("Invalid dynamic load.")
            q = f.ravel()[free]
            if projection is not None:
                q = P.T @ q
            if not i:
                acc = linear_solver(M)(q - K @ u)
            else:
                up = u + dt * v + 0.25 * dt**2 * acc
                vp = v + 0.5 * dt * acc
                acc = solve(q - K @ up - C @ vp)
                u = up + 0.25 * dt**2 * acc
                v = vp + 0.5 * dt * acc
            out = np.zeros((3, self.mesh.ndof))
            out[:, free] = (
                [u, v, acc]
                if projection is None
                else (P @ np.column_stack([u, v, acc])).T
            )
            yield i * dt, out.reshape(3, -1, 3)
