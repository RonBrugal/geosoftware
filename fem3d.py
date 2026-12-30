"""Small-strain 3D solid FEM. Consistent units. Tension positive, pore pressure positive in compression."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, eye, kron
from scipy.sparse.linalg import splu

from fem3d_analysis import Procedures, material
from fem3d_mesh import Mesh, assemble, mass_shape
from mohr_coulomb import HoekBrown, MohrCoulomb

I = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
A = [0, 1, 2, 0, 1, 2]
B = [0, 1, 2, 1, 2, 0]


def tie_projection(lock, ties):
    """Map independent increments to free DOFs, summing tied reactions by transpose."""
    free = np.flatnonzero(~lock.ravel())
    mapping = np.arange(lock.size)
    used = set()
    for group in ties:
        ids = np.asarray(group)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(ids) < 2
            or ids.min() < 0
            or ids.max() >= lock.size
            or lock.ravel()[ids].any()
            or len(set(ids)) != len(ids)
            or used.intersection(ids)
        ):
            raise ValueError("Ties need distinct, disjoint free degrees of freedom.")
        used.update(ids)
        mapping[ids] = ids[0]
    unknown, indices = np.unique(mapping[free], return_inverse=True)
    P = csr_matrix(
        (np.ones(len(free)), (free, indices)), shape=(lock.size, len(unknown))
    )
    return P


def tensor(stress):
    t = np.zeros((*stress.shape[:-1], 3, 3))
    t[..., A, B] = t[..., B, A] = stress
    return t


def constitutive(trial, D, law):
    """Spectral return using the existing three-principal-stress failure surfaces."""
    values, axes = np.linalg.eigh(tensor(trial))
    x, V = values[:, ::-1], axes[:, :, ::-1]
    a, b, k = law.envelope(x[:, 0], slice(None))
    ids = np.flatnonzero(
        (a * x[:, 0] - b * x[:, 2] > k + 1e-8) | (x[:, 0] > law.cut + 1e-8)
    )
    dl = np.zeros(len(x))
    if not len(ids):
        return trial, D, dl
    x, V = x[ids], V[ids]
    y, J, dl[ids] = law._principal(x, ids, True)
    VT = V.transpose(0, 2, 1)
    trial[ids] = ((V * y[:, None, :]) @ VT)[:, A, B]
    dx = x[:, :, None] - x[:, None, :]
    dy = y[:, :, None] - y[:, None, :]
    same = abs(dx) < 1e-10 * (1 + abs(x).max(1)[:, None, None])
    ratio = np.divide(
        dy, dx, out=J.diagonal(axis1=1, axis2=2)[:, :, None] - J, where=~same
    )
    tangent = D.copy()
    for col in range(6):
        t = VT @ tensor(D[ids, :, col]) @ V
        u = ratio * t
        u[:, range(3), range(3)] = np.einsum(
            "nij,nj->ni", J, t.diagonal(axis1=1, axis2=2)
        )
        tangent[ids, :, col] = (V @ u @ VT)[:, A, B]
    return trial, tangent, dl


def substep_return(stress, increment, D, law, count, compliance=None):
    """Integrate a straight strain path. Chain all local derivatives back to the global increment."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("Require at least one constitutive substep")
    elastic = np.einsum("nij,nj->ni", D, increment / count)
    if count == 1:
        return constitutive(stress + elastic, D, law)
    if compliance is None:
        compliance = np.linalg.inv(D)
    total = np.zeros(len(stress))
    derivative = np.zeros_like(D)
    for _ in range(count):
        stress, J, plastic = constitutive(stress + elastic, D, law)
        # J maps strain to stress, J @ compliance maps trial stress to returned stress.
        derivative = J / count + J @ (compliance @ derivative)
        total += plastic
    return stress, derivative, total


def factor(K, *, ordering="COLAMD"):
    try:
        lu = splu(K.tocsc(), permc_spec=ordering)
    except RuntimeError as exc:
        raise ArithmeticError(
            "Singular system. Check connectivity and restraints."
        ) from exc
    piv = abs(lu.U.diagonal())
    if len(piv) and piv.min() < 1.0e-14 * piv.max():
        raise ArithmeticError(
            "Ill-conditioned system. Check units, restraints and material stiffness."
        )
    return lu.solve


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
        from scipy.sparse import bmat, diags
        from scipy.sparse.linalg import LinearOperator, gmres

        # Reuse the last direct factorization as a preconditioner only. Every step
        # solves the current tangent and still checks both nonlinear residuals.
        preconditioner = None

        def linear_solver(A):
            nonlocal preconditioner
            if not reuse_lu:
                return factor(A)

            # Balance pressure and displacement units before ordering the mixed
            # matrix. Prefer diagonal pivots to preserve the sparse graph.
            def fresh():
                nonlocal preconditioner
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
                preconditioner = LinearOperator(
                    A.shape, matvec=lambda b: scale * lu.solve(b * scale), dtype=A.dtype
                )

            if preconditioner is None:
                fresh()

            def apply(rhs):
                x, info = gmres(
                    A, rhs, M=preconditioner, rtol=1e-9, atol=0, restart=20, maxiter=2
                )
                if info == 0 and np.isfinite(x).all():
                    return x
                fresh()
                x = preconditioner @ rhs
                if not np.isfinite(x).all() or np.linalg.norm(
                    A @ x - rhs
                ) > 1.0e-7 * max(1.0e-12, np.linalg.norm(rhs)):
                    raise ArithmeticError("Inaccurate mixed system solve")
                return x

            return apply

        m = self.mesh
        t = np.asarray(times, float)
        n = len(m.vertices)
        store = self.field(storage)
        fixed = np.asarray(fixed, bool)
        drained = np.asarray(drains, bool)
        if (
            m.order != 2
            or self.advanced is not None
            or self.piles
            or self.contacts is not None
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
        uids = np.flatnonzero(~fixed.ravel())
        pids = np.flatnonzero(~drained)
        if k is None:
            if drained.any() or boundary_pressure is not None:
                raise ValueError("Direct undrained loading requires a closed boundary")
            H = csr_matrix((n, n))
        else:
            H = self.hydraulic(k)[0] / gamma_w
        S = assemble(
            mass_shape(1)[None] * (store * m.volume)[:, None, None],
            m.corners,
            m.corners,
            (n, n),
        )
        div = m.B[:, :3, :].sum(1).reshape(self.n, self.q, -1)
        Q = assemble(
            (div.transpose(0, 2, 1) @ m.L)
            * (m.volume * self.biot / self.q)[:, None, None],
            m.dofs,
            m.corners,
            (m.ndof, n),
        )
        K = self.stiffness()
        ids = np.arange(m.ndof)
        used = set()
        for group in ties:
            group = np.asarray(group)
            if (
                group.ndim != 1
                or group.dtype.kind not in "iu"
                or len(group) < 2
                or len(set(group)) != len(group)
                or used.intersection(group)
                or not np.isin(group, uids).all()
            ):
                raise ValueError("Invalid consolidation constraint.")
            ids[group] = group[0]
            used.update(group)
        labels, index = np.unique(ids[uids], return_inverse=True)
        P = csr_matrix((np.ones(len(uids)), (uids, index)), shape=(m.ndof, len(labels)))
        Ku = P.T @ K @ P
        C = (P.T @ Q)[:, pids]
        M = S[pids][:, pids]
        D = H[pids][:, pids]
        pressure_ties = tuple(pressure_ties)
        R = None
        if pressure_ties:
            mapping = np.arange(n)
            used = set()
            for group in pressure_ties:
                group = np.asarray(group)
                if (
                    group.ndim != 1
                    or group.dtype.kind not in "iu"
                    or len(group) < 2
                    or len(set(group)) != len(group)
                    or used.intersection(group)
                    or not np.isin(group, pids).all()
                ):
                    raise ValueError("Invalid corner pressure tie")
                mapping[group] = group[0]
                used.update(group)
            _, index = np.unique(mapping[pids], return_inverse=True)
            R = csr_matrix(
                (np.ones(len(index)), (np.arange(len(index)), index)),
                shape=(len(index), int(index.max()) + 1),
            )
            C = C @ R
            M = R.T @ M @ R
            D = R.T @ D @ R
        u = np.zeros(m.ndof)
        p = np.zeros(n)
        last = None
        sigma = np.zeros((self.n * self.q, 6))
        plastic = np.zeros(len(sigma))
        if (
            not isinstance(return_steps, int)
            or return_steps < 1
            or (return_steps > 1 and (self.law is None or cyclic is not None))
        ):
            raise ValueError(
                "Substeps require a plastic skeleton without cyclic overrides"
            )
        compliance = np.linalg.inv(self.D) if return_steps > 1 else None
        if not 0 <= viscosity < np.inf or (cyclic is not None and acceleration is None):
            raise ValueError("Check retardation time and dynamic excitation")
        if isinstance(initial, dict):
            if initial.get("_restart") is not self or acceleration is not None:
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
        multiplier = 1.0
        if control is not None:
            weights, target = control
            weights = np.asarray(weights, float).ravel()
            if (
                callable(loads)
                or not callable(target)
                or weights.shape != (m.ndof,)
                or not np.isfinite(weights).all()
                or not np.linalg.norm(P.T @ weights)
            ):
                raise ValueError(
                    "Use a constant pattern, free control weights and callable target"
                )
            multiplier = 0.0
        dynamic = acceleration is not None
        mass = self.mass(gravity) if dynamic else None
        velocity = np.zeros_like(u)
        accel = np.zeros_like(u)
        if R is not None and not np.allclose(p[mapping], p):
            raise ValueError("Restart pressures differ on tied nodes")
        origin = u.copy()
        history = None
        mobility = cyclic is not None and hasattr(cyclic, "response")
        if implicit_pressure and not mobility:
            raise ValueError("Implicit confinement requires a cyclic mobility law")
        if mobility and (
            self.law is not None
            or np.any(sigma[:, cyclic.component])
            or not np.allclose(store, cyclic.storage, atol=0)
        ):
            raise ValueError(
                "Cyclic mobility requires elastic matrix, matched storage and zero initial shear"
            )
        if cyclic is not None:
            # Integrate contraction against linear pressure test functions.
            row = np.broadcast_to(m.corners[:, None, :], (self.n, self.q, 4))
            cols = np.broadcast_to(
                np.arange(len(sigma)).reshape(self.n, self.q, 1), row.shape
            )
            weights = m.volume[:, None, None] * m.L[None, :, :] / self.q
            W = csr_matrix(
                (weights.ravel(), (row.ravel(), cols.ravel())), shape=(n, len(sigma))
            )

            if mobility:
                kshear = cyclic.component
                biaxial = np.ndim(kshear) == 1
                shape = m.B[:, kshear, :]
                count = 2 if biaxial else 1
                shape = shape.reshape(-1, m.dofs.shape[1])
                shear_map = csr_matrix(
                    (
                        shape.ravel(),
                        np.repeat(m.dofs, self.q * count, axis=0).ravel(),
                        np.arange(len(shape) + 1) * shape.shape[1],
                    ),
                    shape=(len(shape), m.ndof),
                )
                free_shear = shear_map @ P

            def generated(candidate):
                shear = self.strain((candidate - origin).reshape(-1, 3))[
                    :, cyclic.component
                ]
                _, state = cyclic.advance(shear, history)
                return W @ (state[-1] - (0 if history is None else history[-1])), state

        if plastic_limit is not None and (
            self.law is None or not 0 < plastic_limit < np.inf
        ):
            raise ValueError("A positive increment cap requires a plastic material")
        if mobility:
            Wfree = W[pids] if R is None else R.T @ W[pids]
            if implicit_pressure:
                pshape = diags(1 / m.weights) @ Wfree.T
        if max_iter < 1 or tol <= 0:
            raise ValueError("Check nonlinear iteration controls")

        def snapshot(data, t):
            value = data(t) if callable(data) else data
            x = (
                np.zeros(n)
                if value is None
                else np.broadcast_to(value, (n,)).astype(float)
            )
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite hydraulic input")
            return x

        if not isinstance(max_cuts, int) or max_cuts < 0:
            raise ValueError("Invalid cutback depth")
        pending = [(time, 0) for time in reversed(t)]
        accepted = 0.0
        while pending:
            time, depth = pending.pop()
            dt = time - accepted
            f = np.asarray(loads(time) if callable(loads) else loads, float)
            if f.shape != m.xyz.shape or not np.isfinite(f).all():
                raise ValueError("Invalid load history.")
            trial_factor = multiplier
            if control is not None:
                goal = float(target(time))
                if not np.isfinite(goal):
                    raise ValueError("Invalid control target")
                pattern = f
                f = trial_factor * pattern
            extra = csr_matrix(K.shape)
            offset = np.zeros_like(u)
            if viscosity:
                extra = K * (viscosity / dt)
                offset = extra @ u
            if dynamic:
                ag = np.asarray(acceleration(time), float)
                if ag.shape != (3,) or not np.isfinite(ag).all():
                    raise ValueError("Supply a finite xyz ground acceleration")
                pred = u + dt * velocity + dt**2 * accel / 4
                extra = extra + mass * (4 / dt**2)
                offset += mass @ (4 * pred / dt**2 - np.tile(ag, len(m.xyz)))
            rate = snapshot(sources, time)
            pn = p.copy()
            pn[drained] = snapshot(boundary_pressure, time)[drained]
            un = u.copy()
            if prescribed is not None:
                values = np.asarray(prescribed(time), float)
                if (
                    values.shape != fixed.shape
                    or not np.isfinite(values).all()
                    or np.any(values[~fixed])
                ):
                    raise ValueError(
                        "Specify finite movements only on fixed components"
                    )
                un[fixed.ravel()] = values[fixed]
            try:
                for it in range(max_iter + 1):
                    de = self.strain((un - u).reshape(-1, 3))
                    trial = sigma + np.einsum("nij,nj->ni", self.D, de)
                    tangent = self.D
                    mult = np.zeros(len(trial))
                    if self.law is not None:
                        trial, tangent, mult = (
                            substep_return(
                                sigma, de, self.D, self.law, return_steps, compliance
                            )
                            if return_steps > 1
                            else constitutive(trial, self.D, self.law)
                        )
                    if mobility:
                        g = shear_map @ (un - origin)
                        confinement = pn if implicit_pressure else p
                        pq = (confinement[m.corners] @ m.L.T).ravel()
                        shear = g.reshape(-1, 2) if biaxial else g
                        modulus = (
                            self.D[:, 5, 5] if biaxial else self.D[:, kshear, kshear]
                        )
                        tau, kt, source, ds, candidate_history = cyclic.response(
                            shear, pq, modulus, history
                        )
                        trial[:, kshear] = tau
                        tangent = self.D.copy()
                        if biaxial:
                            tangent[:, kshear[:, None], kshear] = kt
                        else:
                            tangent[:, kshear, kshear] = kt
                        injection = W @ source
                    reaction = (
                        self.internal(trial)
                        + self.barK @ un
                        - Q @ pn
                        - f.ravel()
                        + extra @ un
                        - offset
                    )
                    balance = Q.T @ (un - u) + S @ (pn - p) + dt * (H @ pn - rate)
                    if mobility:
                        balance -= injection
                    elif cyclic is not None:
                        # Freeze discontinuous reversal events at the first coupled predictor.
                        # Re-evaluating the sign during Newton iteration can switch the event on/off.
                        if it == 0:
                            injection = np.zeros(n)
                        elif it == 1:
                            injection, candidate_history = generated(un)
                        balance -= injection
                    fluid_error = balance[pids]
                    if R is not None:
                        fluid_error = R.T @ fluid_error
                    mech = P.T @ reaction
                    if (
                        it
                        and (
                            control is None
                            or abs(weights @ un - goal) <= tol * max(1, abs(goal))
                        )
                        and np.linalg.norm(mech) <= tol * max(1, np.linalg.norm(f))
                        and np.linalg.norm(fluid_error)
                        <= tol * max(1, np.linalg.norm(dt * rate))
                    ):
                        break
                    if it == max_iter:
                        raise ArithmeticError(
                            "Coupled equilibrium failed. Refine time increments."
                        )
                    if (
                        self.law is not None
                        or mobility
                        or last is None
                        or not np.isclose(last, dt, rtol=1e-12, atol=0)
                    ):
                        if self.law is not None:
                            Ku = P.T @ self.stiffness(tangent) @ P
                        if dynamic or viscosity:
                            Ku = (
                                P.T
                                @ (
                                    (
                                        K
                                        if self.law is None and not mobility
                                        else self.stiffness(tangent)
                                    )
                                    + extra
                                )
                                @ P
                            )
                        continuity = C.T
                        coupling = -C
                        diffusion = M + dt * D
                        if mobility:
                            gradient = (
                                csr_matrix(
                                    (
                                        ds.ravel(),
                                        np.arange(ds.size),
                                        2 * np.arange(len(ds) + 1),
                                    ),
                                    shape=(len(ds), ds.size),
                                )
                                if biaxial
                                else diags(ds)
                            )
                            continuity = continuity - Wfree @ gradient @ free_shear
                            if implicit_pressure:
                                # The constitutive law is local. Perturb every
                                # point simultaneously at fixed committed history.
                                dpq = 1e-6 * cyclic.sigma
                                plus = cyclic.response(
                                    shear, pq + dpq, modulus, history
                                )
                                minus = cyclic.response(
                                    shear, pq - dpq, modulus, history
                                )
                                dtau = (plus[0] - minus[0]) / (2 * dpq)
                                dsource = (plus[2] - minus[2]) / (2 * dpq)
                                stiff = csr_matrix(
                                    (
                                        dtau.ravel(),
                                        np.arange(dtau.size),
                                        count * np.arange(len(pq) + 1),
                                    ),
                                    shape=(len(pq), dtau.size),
                                )
                                coupling = coupling + (Wfree @ stiff @ free_shear).T
                                diffusion = diffusion - Wfree @ diags(dsource) @ pshape
                        try:
                            solve = linear_solver(
                                bmat(
                                    [[Ku, coupling], [continuity, diffusion]],
                                    format="csc",
                                )
                            )
                        except ArithmeticError:
                            if self.law is None or not max_cuts:
                                raise
                            solve = factor(
                                bmat(
                                    [
                                        [Ku + 1e-3 * (P.T @ K @ P), -C],
                                        [C.T, M + dt * D],
                                    ],
                                    format="csc",
                                )
                            )
                        last = dt
                    x = solve(-np.r_[mech, fluid_error])
                    if control is not None:
                        direction = solve(
                            np.r_[P.T @ pattern.ravel(), np.zeros(C.shape[1])]
                        )
                        projected = P.T @ weights
                        sensitivity = projected @ direction[: len(labels)]
                        if abs(sensitivity) < 1e-15:
                            raise ArithmeticError("Control orthogonal to load response")
                        change = (
                            goal - weights @ un - projected @ x[: len(labels)]
                        ) / sensitivity
                        x += change * direction
                    du = P @ x[: len(labels)]
                    dp = x[len(labels) :]
                    alpha = 1.0
                    if implicit_pressure or (max_cuts and self.law is not None and it):
                        scale = max(1, np.linalg.norm(f))
                        fluid = max(1, np.linalg.norm(dt * rate))
                        norm = np.hypot(
                            np.linalg.norm(mech) / scale,
                            np.linalg.norm(fluid_error) / fluid,
                        )
                        for _ in range(12):
                            de = self.strain((un + alpha * du - u).reshape(-1, 3))
                            sig = sigma + np.einsum("nij,nj->ni", self.D, de)
                            if implicit_pressure:
                                candidate = shear_map @ (un + alpha * du - origin)
                                shear_test, _, vol_test, _, _ = cyclic.response(
                                    candidate.reshape(-1, 2) if biaxial else candidate,
                                    pq + alpha * (pshape @ dp),
                                    modulus,
                                    history,
                                )
                                sig[:, kshear] = shear_test
                                flow = (
                                    fluid_error
                                    + alpha
                                    * (C.T @ x[: len(labels)] + (M + dt * D) @ dp)
                                    - Wfree @ (vol_test - source)
                                )
                            else:
                                sig = (
                                    substep_return(
                                        sigma,
                                        de,
                                        self.D,
                                        self.law,
                                        return_steps,
                                        compliance,
                                    )[0]
                                    if return_steps > 1
                                    else constitutive(sig, self.D, self.law)[0]
                                )
                                flow = (1 - alpha) * fluid_error
                            test = P.T @ (
                                self.internal(sig)
                                + self.barK @ (un + alpha * du)
                                - Q @ pn
                                - f.ravel()
                            ) - alpha * (C @ dp)
                            test += P.T @ (extra @ (un + alpha * du) - offset)
                            if control is not None:
                                test -= alpha * change * (P.T @ pattern.ravel())
                            if (
                                np.hypot(
                                    np.linalg.norm(test) / scale,
                                    np.linalg.norm(flow) / fluid,
                                )
                                < norm
                            ):
                                break
                            alpha *= 0.5
                    un += alpha * du
                    pn[pids] += alpha * (dp if R is None else R @ dp)
                    if control is not None:
                        trial_factor += alpha * change
                        f = trial_factor * pattern
                if plastic_limit is not None and np.max(abs(mult)) > plastic_limit:
                    raise ArithmeticError(
                        "Plastic increment limit exceeded. Increase max_cuts."
                    )
            except ArithmeticError:
                mid = (time + accepted) * 0.5
                if depth >= max_cuts or not accepted < mid < time:
                    raise
                pending.extend([(time, depth + 1), (mid, depth + 1)])
                last = None
                continue
            multiplier = trial_factor
            accepted = time
            sigma = trial
            plastic += mult
            if not np.isfinite(x).all():
                raise ArithmeticError("Nonfinite consolidation result")
            if dynamic:
                next_accel = 4 * (un - pred) / dt**2
                velocity = velocity + dt * (accel + next_accel) / 2
                accel = next_accel
            if mobility:
                history = candidate_history
            elif cyclic is not None:
                accepted_shear = self.strain((un - origin).reshape(-1, 3))[
                    :, cyclic.component
                ]
                history = (accepted_shear, *candidate_history[1:])
            u, p = un, pn
            weights_plastic = np.repeat(m.volume / self.q, self.q)
            integral = weights_plastic @ abs(plastic)
            squared = weights_plastic @ (plastic**2)
            yield {
                "peak_plastic_increment": np.max(abs(mult)),
                "plastic_volume_fraction": integral**2
                / (weights_plastic.sum() * squared)
                if squared
                else 0.0,
                "time": time,
                "displacement": u.reshape(-1, 3).copy(),
                "pressure": p.copy(),
                "effective": sigma.copy(),
                "plastic": plastic.copy(),
                "iterations": it,
                "reaction": reaction.reshape(-1, 3),
                "balance": balance,
                "drained_volume": -balance[drained].sum(),
                "fluid_residual": np.linalg.norm(fluid_error),
                "mechanical_residual": np.linalg.norm(mech) / max(1, np.linalg.norm(f)),
                "_restart": None if dynamic else self,
                "load_factor": multiplier,
                "cut_depth": depth,
                "velocity": velocity.reshape(-1, 3).copy(),
                "acceleration": accel.reshape(-1, 3).copy(),
                "generated_volume": injection.sum() if cyclic is not None else 0.0,
            }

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
