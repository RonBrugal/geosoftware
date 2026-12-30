"""Small displacement interface elements for Solid(piles=...). Trial states are disposable."""

import numpy as np
from scipy import sparse as sp


def jump(mesh, pairs):
    pairs = np.asarray(pairs, int)
    N = len(pairs)
    if pairs.shape != (N, 2) or pairs.min() < 0 or pairs.max() >= len(mesh.xyz):
        raise ValueError("Invalid node pairs")
    mat = sp.csr_matrix(
        (np.tile([-1.0, 1.0], N), pairs.ravel(), 2 * np.arange(N + 1)),
        shape=(N, len(mesh.xyz)),
    )
    return sp.kron(mat, sp.eye(3), format="csr")


def blocks(data):
    n = len(data)
    return sp.bsr_matrix((data, np.arange(n), np.arange(n + 1)), shape=(3 * n, 3 * n))


def interface_limit(normal, cohesion, mu, reduction=1.0):
    """Coulomb shear limit at effective normal traction (tension positive)."""
    if (
        not 0 < reduction < np.inf
        or np.any(np.asarray(mu) < 0)
        or np.any(np.asarray(cohesion) < 0)
    ):
        raise ValueError("Check interface reduction and strength")
    return (cohesion + mu * np.maximum(-np.asarray(normal), 0)) / reduction


class JointNetwork:
    """Coincident triangular T4 faces. Vertex quadrature, brittle tensile separation,
    frictional reclosure and linear slip weakening with no dilation.
    """

    def __init__(
        self,
        mesh,
        left,
        right,
        kn,
        kt,
        cohesion,
        phi,
        *,
        tension=0.0,
        residual=None,
        distance=1.0,
    ):
        left, right = np.asarray(left), np.asarray(right)
        if (
            mesh.order != 1
            or left.ndim != 2
            or left.shape[1] != 3
            or left.shape != right.shape
            or not len(left)
            or not np.allclose(mesh.xyz[left], mesh.xyz[right])
        ):
            raise ValueError("Use matching split triangular faces")
        self.mesh = mesh
        self.nodes = np.unique([left, right])
        self.A = jump(mesh, np.c_[left.ravel(), right.ravel()])
        # Orient normals outward from left cell even if input vertex order is arbitrary.
        owners = {tuple(sorted(f)): i for i, f in enumerate(mesh.faces)}
        owner = [owners[tuple(sorted(f))] for f in left]
        a, b, c = mesh.xyz[left].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n, axis=1)
        n *= np.sign(
            (n * (a - mesh.xyz[mesh.corners[mesh.owner[owner]]].mean(1))).sum(1)
        )[:, None]
        self.n = np.repeat(n / size[:, None], 3, axis=0)
        self.area = np.repeat(size / 6, 3)
        self.kn, self.kt, self.c, self.mu, self.ft, self.cr, self.dc = [
            np.repeat(np.broadcast_to(v, len(left)), 3).astype(float)
            for v in (
                kn,
                kt,
                cohesion,
                phi,
                tension,
                cohesion if residual is None else residual,
                distance,
            )
        ]
        if not np.isfinite(
            [self.kn, self.kt, self.c, self.mu, self.ft, self.cr, self.dc]
        ).all() or np.any(
            (self.kn <= 0)
            | (self.kt <= 0)
            | (self.c < self.cr)
            | (self.cr < 0)
            | (self.ft < 0)
            | (self.dc <= 0)
            | (self.mu < 0)
            | (self.mu >= 90)
        ):
            raise ValueError("Invalid interface properties")
        self.mu = np.tan(np.radians(self.mu))
        self.soft = (self.c - self.cr) / self.dc
        if np.any(self.soft >= self.kt):
            raise ValueError("Softening slope must be less than shear stiffness")

    def evaluate(self, u, old=None):
        n = self.n
        d = (self.A @ u.ravel()).reshape(-1, 3)
        slip = np.zeros_like(n) if old is None else old["slip"]
        total = np.zeros(len(n)) if old is None else old["total"]
        gap = (n * d).sum(1)
        broken = (self.kn * gap > self.ft) | (False if old is None else old["broken"])
        detached = broken & (gap > 0)
        normal = np.where(detached, 0, self.kn * gap)
        shear = d - gap[:, None] * n
        t = self.kt[:, None] * (shear - slip)
        q = np.linalg.norm(t, axis=1)
        e = t / np.maximum(q[:, None], 1e-30)
        friction = interface_limit(normal, 0, self.mu)
        floor = friction + np.where(broken, 0, self.cr)
        cap = friction + np.where(
            broken, 0, np.maximum(self.c - self.soft * total, self.cr)
        )
        dl = np.maximum(
            0, np.minimum((q - floor) / self.kt, (q - cap) / (self.kt - self.soft))
        )
        mag = np.maximum(0, q - self.kt * dl)
        traction = n * normal[:, None] + e * mag[:, None]
        nn = n[:, :, None] * n[:, None, :]
        et = e[:, :, None] * e[:, None, :]
        P = np.eye(3) - nn
        tangent = self.kn[:, None, None] * nn + self.kt[:, None, None] * P
        h = np.where(broken | (total + dl >= self.dc), 0, self.soft)
        axial = self.kt / (self.kt - h)
        slide = (
            (self.kt * mag / np.maximum(q, 1e-30))[:, None, None] * (P - et)
            - (h * axial)[:, None, None] * et
            - (self.mu * self.kn * axial * (normal < 0))[:, None, None]
            * e[:, :, None]
            * n[:, None, :]
        )
        plastic = dl > 0
        tangent[plastic] = (self.kn[:, None, None] * nn + slide)[plastic]
        tangent[detached] = 0
        force = self.A.T @ (self.area[:, None] * traction).ravel()
        K = self.A.T @ blocks(self.area[:, None, None] * tangent) @ self.A
        return (
            force,
            K,
            {
                "slip": slip + e * dl[:, None],
                "total": total + np.where(detached, 0, dl),
                "broken": broken,
                "normal": normal,
                "shear": mag,
                "gap": gap,
            },
        )


class BondedBeam:
    """Straight line of independent beam nodes paired with soil stations.
    Axial segments, displacement-based bending via slope changes and
    elastoplastic axial bond with degradation. Supply tributary station properties.
    moment_capacity gives a circular biaxial hinge limit at interior stations.
    """

    def __init__(
        self,
        mesh,
        beam,
        soil,
        EA,
        EI,
        axial,
        lateral,
        peak,
        residual,
        distance,
        *,
        lateral_capacity=None,
        moment_capacity=None,
        envelope=None,
    ):
        self.mesh = mesh
        self.beam_ids = np.asarray(beam)
        self.nodes = np.r_[beam, soil]
        count = len(beam)
        if (
            count < 3
            or len(soil) != count
            or len(np.unique(self.nodes)) != 2 * count
            or not np.allclose(mesh.xyz[beam], mesh.xyz[soil])
        ):
            raise ValueError("Use separate coincident beam and soil stations")
        if (
            not np.isfinite([EA, EI, axial, lateral, peak, residual, distance]).all()
            or min(EA, EI, axial, lateral, distance) <= 0
            or not 0 <= residual <= peak
            or peak - residual >= distance * axial
        ):
            raise ValueError("Check beam, spring and softening parameters")
        self.envelope = envelope
        self.lateral_capacity = None
        if lateral_capacity is not None:
            cap = np.broadcast_to(lateral_capacity, (count,)).astype(float)
            if not np.isfinite(cap).all() or np.any(cap <= 0):
                raise ValueError("Positive lateral yield force required per station")
            self.lateral_capacity = cap
        self.A = jump(mesh, np.c_[soil, beam])
        d = np.diff(mesh.xyz[beam], axis=0)
        L = np.linalg.norm(d, axis=1)
        if L.min() <= 0 or not np.allclose(d / L[:, None], d[0] / L[0]):
            raise ValueError("Use a straight beam")
        self.axis = d[0] / L[0]
        self.P = np.outer(self.axis, self.axis)
        self.Q = np.eye(3) - self.P
        B = sp.csr_matrix(
            (np.ones(count), (np.arange(count), beam)), shape=(count, len(mesh.xyz))
        )
        diff = sp.diags([-1.0, 1.0], [0, 1], shape=(count - 1, count)) @ B
        slope = sp.diags(1 / L) @ diff
        curve = slope[1:] - slope[:-1]
        self.hinges = None
        if moment_capacity is not None:
            cap = np.broadcast_to(moment_capacity, (count - 2,)).astype(float)
            if not np.isfinite(cap).all() or np.any(cap <= 0):
                raise ValueError("Specify positive moment limits at interior stations")
            self.hinges = (curve, 2 * EI / (L[1:] + L[:-1]), cap)
        self.moment = sp.diags(2 * EI / (L[1:] + L[:-1])) @ curve
        self.K = sp.kron(diff.T @ sp.diags(EA / L) @ diff, self.P) + sp.kron(
            curve.T @ self.moment, self.Q
        )
        self.axial, self.lateral, self.peak, self.residual, self.dc = (
            axial,
            lateral,
            peak,
            residual,
            distance,
        )

    def evaluate(self, u, old=None):
        d = (self.A @ u.ravel()).reshape(-1, 3)
        slip = 0 if old is None else old["slip"]
        total = 0 if old is None else old["total"]
        if self.envelope is not None:
            f, tangent, new_slip, new_total = self.envelope.evaluate(
                d @ self.axis, slip, total
            )
        else:
            k = self.axial
            h = (self.peak - self.residual) / self.dc
            trial = k * (d @ self.axis - slip)
            cap = np.maximum(self.peak - h * total, self.residual)
            dl = np.maximum(
                0,
                np.minimum(
                    (abs(trial) - cap) / (k - h), (abs(trial) - self.residual) / k
                ),
            )
            f = trial - np.sign(trial) * k * dl
            tangent = np.where(
                dl == 0, k, np.where(total + dl < self.dc, -k * h / (k - h), 0)
            )
            new_slip = slip + np.sign(trial) * dl
            new_total = total + dl
        # Radial return in the transverse plane. The input capacity is a station force.
        transverse = np.zeros_like(d) if old is None else old["transverse_slip"]
        shear = self.lateral * (d @ self.Q - transverse)
        lateral_K = self.lateral * self.Q
        if self.lateral_capacity is not None:
            norm = np.linalg.norm(shear, axis=1)
            normal = shear / np.maximum(norm[:, None], 1.0e-30)
            scale = np.minimum(1.0, self.lateral_capacity / np.maximum(norm, 1.0e-30))
            shear = shear * scale[:, None]
            transverse = d @ self.Q - shear / self.lateral
            lateral_K = (
                self.lateral
                * scale[:, None, None]
                * (
                    self.Q
                    - (scale < 1)[:, None, None]
                    * normal[:, :, None]
                    * normal[:, None, :]
                )
            )
        K = (
            self.K
            + self.A.T @ blocks(tangent[:, None, None] * self.P + lateral_K) @ self.A
        )
        r = self.K @ u.ravel() + self.A.T @ (f[:, None] * self.axis + shear).ravel()
        moment = self.moment @ u @ self.Q
        rotation = np.zeros_like(moment)
        if self.hinges is not None:
            # Backward Euler return to the circle in the transverse plane.
            # Correct the elastic force and stiffness already assembled in K.
            curve, kb, cap = self.hinges
            prior = rotation if old is None else old["plastic_rotation"]
            predictor = moment - kb[:, None] * prior
            norm = np.linalg.norm(predictor, axis=1)
            direction = predictor / np.maximum(norm[:, None], 1.0e-30)
            scale = np.minimum(1.0, cap / np.maximum(norm, 1.0e-30))
            actual = scale[:, None] * predictor
            rotation = prior + (predictor - actual) / kb[:, None]
            correction = kb[:, None, None] * (
                (scale - 1)[:, None, None] * self.Q
                - (scale * (norm > cap))[:, None, None]
                * direction[:, :, None]
                * direction[:, None, :]
            )
            G = sp.kron(curve, sp.eye(3), format="csr")
            K += G.T @ blocks(correction) @ G
            r += G.T @ (actual - moment).ravel()
            moment = actual
        return (
            r,
            K,
            {
                "plastic_rotation": rotation,
                "slip": new_slip,
                "total": new_total,
                "shaft": f,
                "transverse_slip": transverse,
                "lateral_force": shear,
                "moment": moment,
            },
        )


def beam_nodes(mesh, soil):
    """Return a mesh copy with new massless translational DOFs for a BondedBeam."""
    from copy import copy

    m = copy(mesh)
    ids = np.arange(len(m.xyz), len(m.xyz) + len(soil))
    m.xyz = np.vstack([m.xyz, m.xyz[soil]])
    m.ndof = m.xyz.size
    return m, ids


class ByrnePressure:
    """Byrne (1991) strain-controlled contraction, half-cycle increments.
    Single engineering shear component. Constant constrained modulus and
    initial vertical effective compression, no dissipation. Start at zero strain.
    """

    def __init__(self, n160, modulus, sigma0, component=5, threshold=0.0):
        if component not in (3, 4, 5) or threshold < 0 or not np.isfinite(threshold):
            raise ValueError("Invalid shear measure")
        N, self.M, self.sigma = np.broadcast_arrays(n160, modulus, sigma0)
        if (
            min(np.min(v) for v in (N, self.M, self.sigma)) <= 0
            or not np.isfinite([N, self.M, self.sigma]).all()
        ):
            raise ValueError(
                "Require positive corrected blow count, constrained modulus and initial effective stress"
            )
        self.C = 8.7 * N ** (-1.25)
        self.component = component
        self.threshold = threshold

    def advance(self, gamma, state=None):
        g = np.asarray(gamma, float)
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite shear strain")
        if state is None:
            z = np.zeros_like(g)
            state = (z, z, z, z)
        prev, direction, peak, volume = state
        sign = np.sign(g - prev)
        turn = direction * sign < 0
        amplitude = np.maximum(0.0, 0.5 * abs(prev - peak) - self.threshold)
        active = turn & (amplitude > 0)
        ratio = np.divide(volume, amplitude, out=np.zeros_like(g), where=active)
        volume = volume + np.where(
            active, 0.5 * self.C * amplitude * np.exp(-0.4 * ratio / self.C), 0.0
        )
        return np.minimum(self.sigma, self.M * volume), (
            g.copy(),
            np.where(sign != 0, sign, direction),
            np.where(turn, prev, peak),
            volume,
        )


class CyclicPressureCurve:
    """Empirical strain-controlled ru backbone for symmetric cyclic shear.

    ru/(1-ru) = A (gamma/0.001)^b N^m under uniform cycles. For variable
    amplitudes, integrate absolute variation of the signed transformed strain
    to get equivalent cycles. No independent treatment of mean strain or fabric.
    Storage times sigma0 times ru is a volume source, not a pressure constraint.
    """

    def __init__(self, A, b, m, sigma0, storage, component=5):
        if (
            component not in (3, 4, 5)
            or min(A, b, m, sigma0, storage) <= 0
            or not np.isfinite([A, b, m, sigma0, storage]).all()
        ):
            raise ValueError("Use positive parameters, effective stress and storage")
        self.A, self.b, self.m, self.sigma, self.storage, self.component = (
            A,
            b,
            m,
            sigma0,
            storage,
            component,
        )

    @classmethod
    def fit(cls, amplitudes, cycles, ratios, **kwargs):
        """Fit in log odds, with amplitudes supplied as fractions."""
        g, n, r = np.asarray([amplitudes, cycles, ratios], float)
        if (
            g.ndim != 1
            or np.any(g <= 0)
            or np.any(n <= 0)
            or np.any((r <= 0) | (r >= 1))
            or not np.isfinite([g, n, r]).all()
        ):
            raise ValueError("Check cyclic observations")
        X = np.column_stack([np.ones_like(g), np.log(g / 0.001), np.log(n)])
        params, _, rank, _ = np.linalg.lstsq(X, np.log(r / (1 - r)), rcond=None)
        if rank < 3:
            raise ValueError("Vary both cycle count and amplitude")
        return cls(np.exp(params[0]), *params[1:], **kwargs)

    def fit_stages(self, amplitudes, cycle_ends, ratios):
        """Refit A,b for consecutive complete cycles with no drainage.

        Keep m fixed at the independently measured constant-amplitude value.
        Fit accumulated damage, not a reset at each strain change.
        """
        from scipy.optimize import least_squares

        g, n, r = np.asarray([amplitudes, cycle_ends, ratios], float)
        if (
            g.ndim != 1
            or len(g) < 2
            or not np.isfinite([g, n, r]).all()
            or np.any(g <= 0)
            or np.ptp(g) == 0
            or np.any(np.diff(np.r_[0, n]) <= 0)
            or np.any((r <= 0) | (r >= 1))
        ):
            raise ValueError(
                "Use distinct amplitudes, increasing stages and 0 < ru < 1"
            )
        cycles = np.diff(np.r_[0, n])

        def residual(x):
            damage = np.cumsum(cycles * (g / 0.001) ** (x[1] / self.m))
            return x[0] + self.m * np.log(damage) - np.log(r / (1 - r))

        result = least_squares(
            residual,
            [np.log(self.A), max(self.b, self.m)],
            bounds=([-np.inf, self.m], [np.inf, np.inf]),
        )
        if not result.success or np.linalg.matrix_rank(result.jac) < 2:
            raise ArithmeticError("Unresolved staged cyclic fit")
        return type(self)(
            np.exp(result.x[0]),
            result.x[1],
            self.m,
            self.sigma,
            self.storage,
            self.component,
        )

    def advance(self, gamma, state=None):
        g = np.asarray(gamma, float)
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite strain")
        old, damage = (0.0, 0.0) if state is None else state[:2]

        def transform(x):
            return np.sign(x) * (abs(x) / 0.001) ** (self.b / self.m)

        damage = damage + abs(transform(g) - transform(old)) / 4
        excess = self.sigma * (1 - 1 / (1 + self.A * damage**self.m))
        if not np.isfinite(damage).all():
            raise ArithmeticError("Cyclic increment overflow")
        return excess, (g.copy(), damage, self.storage * excess)


class CyclicMobility:
    """Single shear component Iwan model with contraction and cyclic dilation.

    Equal-modulus parallel sliders. The yield forces sum to effective normal
    stress times tan(phi). Use the previous converged pore pressure for
    confinement and an explicit lower stress floor. The shear and volume
    responses are both evaluated at the current trial shear strain.
    Initial static shear on this component must be zero. Not a general
    multiaxial or critical-state sand model.
    """

    def __init__(self, curve, phi, phase, dilation, *, floor=0.01, sliders=12):
        if (
            not isinstance(curve, CyclicPressureCurve)
            or not 0 < phase < phi < 90
            or not 0 <= dilation < phi
            or not 0 < floor < 1
            or not isinstance(sliders, int)
            or sliders < 2
            or curve.b < curve.m
        ):
            raise ValueError(
                "Check cyclic backbone, friction, phase transformation, dilation and sliders"
            )
        self.curve = curve
        self.sigma, self.storage, self.component = (
            curve.sigma,
            curve.storage,
            curve.component,
        )
        self.floor = floor
        self.friction, self.phase, self.dilation = np.tan(
            np.radians([phi, phase, dilation])
        )
        self.weights = np.geomspace(0.05, 1.0, sliders)
        self.weights /= self.weights.sum()

    def response(self, gamma, pressure, G, history=None):
        """Return shear, tangent, volumetric source, derivative and disposable history."""
        g, p, mod = np.broadcast_arrays(gamma, pressure, G)
        if np.any(mod <= 0) or not np.isfinite([g, p, mod]).all():
            raise ValueError("Invalid cyclic shear inputs")
        old, damage, previous, swell = (
            (0.0, 0.0, 0.0, 0.0) if history is None else history[:4]
        )
        effective = np.maximum(self.sigma * self.floor, self.sigma - p)
        k = mod * np.sqrt(effective / self.sigma) / len(self.weights)
        limits = (self.friction * effective)[..., None] * self.weights
        trial = previous + k[..., None] * (g - old)[..., None]
        branches = np.clip(trial, -limits, limits)
        tangent = k * (np.abs(trial) < limits).sum(axis=-1)
        tau = branches.sum(axis=-1)
        ratio = np.abs(tau) / effective
        # Dilation builds on outward plastic sliding above phase transformation.
        # Reversal recovers the previous dilation over the elastic unloading range.
        mob = np.clip((ratio - self.phase) / (self.friction - self.phase), 0.0, 1.0)
        dmob = np.where(
            (mob > 0) & (mob < 1),
            np.sign(tau) * tangent / effective / (self.friction - self.phase),
            0.0,
        )
        slip = np.mean(np.abs(trial - branches), axis=-1) / k
        dslip = np.mean(np.sign(trial - branches), axis=-1)
        dil = mob * (swell + self.dilation * slip)
        ddil = dmob * (swell + self.dilation * slip) + mob * self.dilation * dslip
        # The contraction source is integrated over absolute transformed shear.
        _, h = self.curve.advance(g, (old, damage))
        a, b, m = self.curve.A, self.curve.b, self.curve.m
        d = h[1]
        grad = np.sign(g - old) * (b / m) * 250 * (np.abs(g) / 0.001) ** (b / m - 1)
        deriv = (
            self.sigma
            * self.storage
            * a
            * m
            * np.maximum(d, 1.0e-30) ** (m - 1)
            * grad
            / (1 + a * d**m) ** 2
        )
        total = h[-1] - dil
        before = 0.0 if history is None else history[-1]
        return (
            tau,
            tangent,
            total - before,
            deriv - ddil,
            (g.copy(), d, branches, dil, total),
        )


class BondEnvelope:
    """Tabulated force per length versus monotonic displacement, symmetric unloading.

    Local elastic unloading follows the first segment. Plastic slip accumulates
    in either direction. The final segment continues at constant residual force.
    """

    def __init__(self, movement, force, lengths):
        x, y = np.asarray(movement, float), np.asarray(force, float)
        self.lengths = np.asarray(lengths, float)
        if (
            x.ndim != 1
            or len(x) < 2
            or x.shape != y.shape
            or x[0] != 0
            or y[0] != 0
            or np.any(y < 0)
            or y[1] <= 0
            or np.any(np.diff(x) <= 0)
            or self.lengths.ndim != 1
            or not np.isfinite([x, y]).all()
            or not np.isfinite(self.lengths).all()
            or np.any(self.lengths <= 0)
        ):
            raise ValueError("Check bond envelope and positive station lengths")
        self.k = y[1] / x[1]
        self.slopes = np.r_[np.diff(y) / np.diff(x), 0.0]
        if np.any(self.slopes[1:] >= self.k):
            raise ValueError(
                "All post-yield slopes must be below the unloading stiffness"
            )
        self.x, self.y = x, y
        self.plastic = x[1:] - y[1:] / self.k
        self.plastic[0] = 0.0

    def evaluate(self, displacement, slip, total):
        if np.shape(displacement) != self.lengths.shape:
            raise ValueError("One tributary length required per station")
        relative = displacement - slip
        onset = np.interp(total, self.plastic, self.y[1:])
        magnitude = np.abs(relative)
        yielding = self.k * magnitude > onset
        # At new cumulative slip h, f=k*(|relative|+total-h).
        # Thus |relative|+total is the monotonic displacement on the envelope.
        x = magnitude + total
        force = np.where(yielding, np.interp(x, self.x, self.y), self.k * magnitude)
        dl = np.where(yielding, np.maximum(magnitude - force / self.k, 0.0), 0.0)
        idx = np.searchsorted(self.x, x, side="right") - 1
        tangent = np.where(yielding, self.slopes[idx], self.k)
        return (
            np.sign(relative) * force * self.lengths,
            tangent * self.lengths,
            slip + np.sign(relative) * dl,
            total + dl,
        )


class GroutRock:
    """Cylindrical bond with decaying cohesion and restrained radial dilation.

    Contact pressure = initial effective confinement + radial stiffness times
    bounded dilation. Cohesion decays exponentially toward its residual value.
    Use stress units, lengths and stiffness per unit area per unit slip.
    Axial motion drives the interface. Initial confinement is prescribed per
    station and does not follow the surrounding solid's evolving stresses.
    """

    def __init__(
        self,
        lengths,
        diameter,
        stiffness,
        cohesion,
        residual,
        decay,
        phi,
        confinement,
        radial,
        dilation,
        saturation,
    ):
        self.lengths = np.asarray(lengths, float)
        self.initial = np.broadcast_to(confinement, self.lengths.shape).astype(float)
        if (
            self.lengths.ndim != 1
            or not len(self.lengths)
            or not np.isfinite([self.lengths, self.initial]).all()
            or np.any(self.lengths <= 0)
            or np.any(self.initial < 0)
            or not np.isfinite(
                [
                    diameter,
                    stiffness,
                    cohesion,
                    residual,
                    decay,
                    phi,
                    radial,
                    dilation,
                    saturation,
                ]
            ).all()
            or min(diameter, stiffness, decay, saturation) <= 0
            or not 0 <= residual <= cohesion
            or not 0 <= dilation <= phi < 90
            or radial < 0
            or stiffness <= (cohesion - residual) / decay
        ):
            raise ValueError("Invalid bond properties or nonunique softening return")
        self.area = np.pi * diameter * self.lengths
        self.k = stiffness
        self.c = cohesion
        self.residual = residual
        self.dc = decay
        self.mu = np.tan(np.radians(phi))
        self.growth = radial * np.tan(np.radians(dilation))
        self.scale = saturation

    def confinement(self, total):
        return self.initial - self.growth * self.scale * np.expm1(
            -np.asarray(total) / self.scale
        )

    def strength(self, total):
        return (
            self.residual
            + (self.c - self.residual) * np.exp(-total / self.dc)
            + self.mu * self.confinement(total)
        )

    def evaluate(self, displacement, slip, total):
        if np.shape(displacement) != self.area.shape:
            raise ValueError("One slip per station required")
        d = displacement - slip
        amplitude = abs(d)
        active = self.k * amplitude > self.strength(total)
        lo = np.zeros_like(d)
        hi = np.where(active, amplitude, 0.0)
        for _ in range(48):
            mid = (lo + hi) / 2
            below = self.k * (amplitude - mid) > self.strength(total + mid)
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        plastic = total + hi
        slope = (
            self.mu * self.growth * np.exp(-plastic / self.scale)
            - (self.c - self.residual) * np.exp(-plastic / self.dc) / self.dc
        )
        tangent = np.where(active, self.k * slope / (self.k + slope), self.k)
        return (
            self.area * self.k * np.sign(d) * (amplitude - hi),
            self.area * tangent,
            slip + np.sign(d) * hi,
            plastic,
        )


class BiaxialMobility(CyclicMobility):
    """Two horizontal shear components with shared circular slider surfaces.

    Order is xz, yz. Path length in radially transformed strain space
    generalizes the uniaxial contraction curve without counting orthogonal
    components as independent specimens. Confinement is lagged one step.
    """

    def __init__(self, *args, dilation_memory=False, degradation=0.0, **kwargs):
        if not 0 <= degradation < np.inf:
            raise ValueError("Degradation exponent must be finite and nonnegative")
        self.degradation = degradation
        self.dilation_memory = dilation_memory
        super().__init__(*args, **kwargs)
        self.component = np.array([5, 4])

    def stiffness_ratio(self, damage):
        """Lag irreversible stiffness loss using the contraction backbone.

        Exponent zero retains pressure-only confinement dependence.
        """
        return (1 + self.curve.A * damage**self.curve.m) ** (-self.degradation)

    def stress_record(self, time, shear, G, *, substeps=1, cutbacks=8):
        """Piecewise linear stress control with rollback at failed steps.

        Yield time, shear strain, pressure and maximum residual per input interval.
        Record starts at rest. A failed interval never advances the history.
        """
        t, q = np.asarray(time, float), np.asarray(shear, float)
        if (
            t.ndim != 1
            or q.shape != t.shape
            or len(t) < 2
            or not np.isfinite([t, q]).all()
            or np.any(np.diff(t) <= 0)
            or q[0] != 0
            or not isinstance(substeps, int)
            or substeps < 1
            or not isinstance(cutbacks, int)
            or not 0 <= cutbacks <= 20
            or not 0 < G < np.inf
        ):
            raise ValueError("Invalid stress record or stepping parameters")

        def advance(a, b, h, n):
            try:
                e, p, new, r, _ = self.undrained_stress(b, G, h)
                return e, p, new, r
            except ArithmeticError:
                if not n:
                    raise
            mid = (a + b) / 2
            _, _, half, r1 = advance(a, mid, h, n - 1)
            e, p, new, r2 = advance(mid, b, half, n - 1)
            return e, p, new, max(r1, r2)

        history = None
        yield t[0], 0.0, 0.0, 0.0
        for j in range(1, len(q)):
            error = 0.0
            for a, b in zip(
                *[np.linspace(q[j - 1], q[j], substeps + 1)[k:] for k in (0, 1)]
            ):
                e, p, history, r = advance(a, b, history, cutbacks)
                error = max(error, r)
            yield t[j], e, p, error

    def stress_cycles(
        self,
        amplitude,
        G,
        *,
        cycles=5,
        samples=32,
        limit=0.0375,
        cutbacks=10,
        ru_limit=None,
    ):
        """Yield accepted sinusoidal stress steps up to first absolute strain limit.

        Optional ru_limit stops at the first pore-pressure threshold, even
        if strain is below limit. Inspect both at the terminal step.
        Sample all reversals. Retry failed increments from committed history,
        bisect threshold crossings and subdivide jumps over a quarter limit.
        Time is measured in cycles. Failure to equilibrate is not triggering.
        """
        if (
            not all(isinstance(v, int) for v in (cycles, samples, cutbacks))
            or min(cycles, samples) < 1
            or (ru_limit is not None and not 0 < ru_limit <= 1)
            or samples % 4
            or not 0 <= cutbacks <= 20
            or not np.isfinite([amplitude, G, limit]).all()
            or min(amplitude, G, limit) <= 0
        ):
            raise ValueError(
                "Use positive inputs, full quarter cycles and 0 to 20 cutbacks"
            )
        state = None
        previous = 0.0
        stopped = False

        def advance(a, b, remaining):
            nonlocal state, previous, stopped
            try:
                eps, p, new, error, slide = self.undrained_stress(
                    amplitude * np.sin(2 * np.pi * b), G, state
                )
            except ArithmeticError:
                if not remaining:
                    raise
            else:
                hit = abs(eps) >= limit or (
                    ru_limit is not None and p >= ru_limit * self.sigma
                )
                if not remaining or (not hit and abs(eps - previous) <= limit / 4):
                    stopped = hit
                    state, previous = new, eps
                    yield b, eps, p, error, slide
                    return
            mid = (a + b) / 2
            yield from advance(a, mid, remaining - 1)
            if not stopped:
                yield from advance(mid, b, remaining - 1)

        for j in range(cycles * samples):
            yield from advance(j / samples, (j + 1) / samples, cutbacks)
            if stopped:
                return

    def undrained_stress(self, shear, G, history=None):
        """One uniaxial stress-controlled laboratory increment from rest.

        Solve the shear and zero-volume-change equations simultaneously.
        At full sliding, shear fixes confinement. The remaining displacement
        follows from the source equation including dilation. The plateau
        continuation assumes monotonic slip during the increment.
        """
        from scipy.optimize import brentq, root

        if not np.isfinite([shear, G]).all() or G <= 0:
            raise ValueError("Use finite shear stress and positive shear modulus")
        strain = pressure = 0.0
        prev = np.zeros(len(self.weights))
        if history is not None:
            if history[0].shape != (1, 2) or np.any(history[2][:, :, 1]):
                raise ValueError("Use a single uniaxial history")
            strain = history[0][0, 0]
            pressure = history[-1][0] / self.storage
            prev = history[2][0, :, 0]

        modulus = G if history is None else G * self.stiffness_ratio(history[1][0])

        def evaluate(v):
            return self.response([[v[0] * 0.001, 0]], v[1] * self.sigma, G, history)

        def residual(v):
            tau, _, source, *_ = evaluate(v)
            return (
                np.array(
                    [
                        tau[0, 0] - shear,
                        v[1] * self.sigma - pressure - source[0] / self.storage,
                    ]
                )
                / self.sigma
            )

        x = root(residual, [strain * 1000, pressure / self.sigma]).x
        sliding = False
        if self.dilation_memory and not np.linalg.norm(residual(x)) <= 1.0e-8:
            # When confinement is almost exhausted, Newton may stop at a
            # slider kink. Invert the piecewise-linear backbone at fixed
            # pressure, then solve the scalar fluid balance on this branch.
            bound = 1 - abs(shear) / (self.sigma * self.friction)
            upper = 1.0 if bound >= 1 - self.floor else bound

            def inverse(ratio):
                eff = self.sigma * max(self.floor, 1 - ratio)
                k = modulus * np.sqrt(eff / self.sigma) / len(prev)
                caps = self.friction * eff * self.weights
                lo = np.min((-caps - prev) / k)
                hi = np.max((caps - prev) / k)

                def mismatch(delta):
                    return np.clip(prev + k * delta, -caps, caps).sum() - shear

                if abs(shear) >= caps.sum() * (1 - 1e-13):
                    d = hi if shear >= 0 else lo
                else:
                    d = brentq(mismatch, lo, hi, xtol=1e-15)
                return [(strain + d) * 1000, ratio]

            def fluid(ratio):
                return residual(inverse(ratio))[1]

            low = min(-1.0, upper - 1, pressure / self.sigma - 1.0)
            if fluid(low) <= 0 <= fluid(upper):
                x = inverse(brentq(fluid, low, upper, xtol=1.0e-14))
        if np.linalg.norm(residual(x)) > 1.0e-8:
            eff = abs(shear) / self.friction
            if eff <= self.sigma * self.floor or self.dilation == 0:
                raise ArithmeticError("No resolved stress-controlled increment")
            sign = np.sign(shear)
            k = modulus * np.sqrt(eff / self.sigma) / len(prev)
            start = max((abs(shear) * self.weights - sign * prev) / k)

            def path(delta):
                return [(strain + sign * (start + delta)) * 1000, 1 - eff / self.sigma]

            def balance(delta):
                return residual(path(delta))[1]

            if balance(0) > 0 or balance(0.2) < 0:
                raise ArithmeticError("No admissible sliding solution")
            x = path(brentq(balance, 0, 0.2, xtol=1.0e-14))
            sliding = True
        error = np.linalg.norm(residual(x))
        if not error <= 1.0e-8:
            raise ArithmeticError("Cyclic stress or pressure residual")
        return x[0] * 0.001, x[1] * self.sigma, evaluate(x)[-1], error, sliding

    def response(self, gamma, pressure, G, history=None):
        g = np.asarray(gamma, float)
        if g.ndim != 2 or g.shape[1] != 2 or not np.isfinite(g).all():
            raise ValueError("Use two horizontal shear strains per point")
        p, mod = [np.broadcast_to(a, (len(g),)) for a in (pressure, G)]
        if not np.isfinite([p, mod]).all() or np.any(mod <= 0):
            raise ValueError("Invalid pressure or modulus")
        old, damage, prev, swell, before = (
            (np.zeros_like(g), 0, 0, 0, 0) if history is None else history
        )
        eff = np.maximum(self.sigma * self.floor, self.sigma - p)
        k = (
            mod
            * self.stiffness_ratio(damage)
            * np.sqrt(eff / self.sigma)
            / len(self.weights)
        )
        trial = prev + k[:, None, None] * (g - old)[:, None, :]
        length = np.linalg.norm(trial, axis=-1)
        limits = (self.friction * eff)[:, None] * self.weights
        scale = np.minimum(1.0, limits / np.maximum(length, 1.0e-30))
        active = length > limits
        unit = trial / np.maximum(length, 1.0e-30)[:, :, None]
        branches = trial * scale[:, :, None]
        tau = branches.sum(1)
        J = np.eye(2) * scale.sum(1)[:, None, None] - np.einsum(
            "ij,ijk,ijl->ikl", active * scale, unit, unit
        )
        J *= k[:, None, None]
        slip = np.maximum(length - limits, 0).mean(1) / k
        dslip = (unit * active[:, :, None]).mean(1)
        shear = np.linalg.norm(tau, axis=1)
        mob = np.clip(
            (shear / eff - self.phase) / (self.friction - self.phase), 0.0, 1.0
        )
        dmob = (
            np.einsum("ni,nij->nj", tau, J)
            * (
                ((mob > 0) & (mob < 1))
                / (np.maximum(shear, 1.0e-30) * eff * (self.friction - self.phase))
            )[:, None]
        )
        # Track potential dilation through the mobilized excursion. Storing
        # only its mobilized part would repeatedly attenuate it on a hold.
        potential = swell + self.dilation * slip
        dil = mob * potential
        memory = np.where(mob > 0, potential, 0.0) if self.dilation_memory else dil
        ddil = (
            dmob * (swell + self.dilation * slip)[:, None]
            + (mob * self.dilation)[:, None] * dslip
        )

        a, b, m = self.curve.A, self.curve.b, self.curve.m
        exponent = b / m - 1.0

        def radial(x):
            return 1000 * (np.linalg.norm(x, axis=1) * 1000) ** exponent

        factor = radial(g)
        delta = factor[:, None] * g - radial(old)[:, None] * old
        arc = np.linalg.norm(delta, axis=1)
        d = damage + arc * 0.25
        direction = delta / np.maximum(arc, 1.0e-30)[:, None]
        axis = g / np.maximum(np.linalg.norm(g, axis=1), 1.0e-30)[:, None]
        grad = (factor * 0.25)[:, None] * (
            direction + exponent * axis * np.sum(direction * axis, axis=1)[:, None]
        )
        value = self.sigma * self.storage
        total = value * (1 - 1 / (1 + a * d**m)) - dil
        derivative = (
            grad
            * (value * a * m * np.maximum(d, 1.0e-30) ** (m - 1) / (1 + a * d**m) ** 2)[
                :, None
            ]
            - ddil
        )
        return (
            tau,
            J,
            total - before,
            derivative,
            (g.copy(), d, branches, memory, total),
        )
