"""Spatial displacement transfer to an isolated elastic pile across a slip surface."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bsr_matrix, diags, kron
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class ShaftSoil:
    """Monotone, drained p-y and t-z approximation for an inclined pile.

    Widths are projected bearing widths for each local transverse axis.
    Dip direction is clockwise from +Y. gamma is effective unit weight.
    Spring inputs to slip_force are initial tangents at reference cover.
    The multiplier represents prescribed group reduction, not an interaction solve.
    """

    cohesion: float
    phi: float
    gamma: float
    widths: tuple
    perimeter: float
    dip: float = 0
    direction: float = 0
    adhesion: float = 1
    multiplier: float = 1
    reference_cover: float = 1
    lateral_interaction: bool = False
    motion_at_slip: float = 1.0  # fraction of head motion just above slip plane

    def properties(self, station, axis, shaft):
        if (
            np.shape(self.widths) != (2,)
            or not np.isfinite(
                [
                    self.cohesion,
                    self.phi,
                    self.gamma,
                    *self.widths,
                    self.perimeter,
                    self.dip,
                    self.direction,
                    self.adhesion,
                    self.multiplier,
                    self.reference_cover,
                ]
            ).all()
            or self.cohesion < 0
            or not 0 <= self.phi < 90
            or not 0 <= self.dip < 90
            or not 0 <= self.adhesion <= 1
            or not 0 <= self.motion_at_slip <= 1
            or not 0 < self.multiplier <= 1
            or min(self.gamma, *self.widths, self.perimeter, self.reference_cover) <= 0
            or self.phi == 0
            and self.cohesion * self.adhesion == 0
        ):
            raise ValueError("Check soil, section and slope properties")
        phi, dip, az = np.radians([self.phi, self.dip, self.direction])
        normal = np.r_[np.sin(dip) * np.sin(az), np.sin(dip) * np.cos(az), np.cos(dip)]
        cover = -(axis @ normal) * station
        if np.any(cover <= 0):
            raise ValueError("Shaft must penetrate the inclined surface")
        stress = self.gamma * cover * np.cos(dip)
        kp = (1 + np.sin(phi)) / (1 - np.sin(phi))
        passive = kp * stress + 2 * self.cohesion * np.sqrt(kp)
        friction = self.adhesion * self.cohesion + (1 - np.sin(phi)) * stress * np.tan(
            phi
        )
        cap = np.c_[passive[:, None] * self.widths, friction * self.perimeter]
        tangent = np.sqrt(cover[:, None] / self.reference_cover) * shaft
        return self.multiplier * tangent, self.multiplier * cap


def _reaction(displacement, k, cap, coupled):
    """Hyperbolic resistance and consistent local 3 by 3 derivative.

    In coupled mode both transverse components share one elliptical limit.
    Axial sliding retains its own independent cap.
    """
    trial = k * displacement
    ratio = cap / np.hypot(trial, cap)
    tangent = np.eye(3) * (k * ratio**3)[..., None]
    if coupled:
        t = trial[..., :2]
        a = k[..., :2]
        c = cap[..., :2]
        factor = (1 + np.sum((t / c) ** 2, axis=-1, keepdims=True)) ** (-0.5)
        ratio[..., :2] = factor
        tangent[..., :2, :2] = (
            np.eye(2) * (a * factor)[..., None]
            - (t * factor**3)[..., None] * (t * a / c**2)[..., None, :]
        )
    return trial * ratio, tangent


def _nonlinear(K, ground, edge, depth, soil, axis, shaft):
    # Two sets of springs at the slip station. Split before evaluating the
    # nonlinear reaction so opposing slip does not cancel before yielding.
    left, right = edge[:-1], edge[1:]
    split = np.clip(depth, left, right)
    moving = np.stack([split - left, right - split])
    station = np.stack([(left + split) / 2, (split + right) / 2])
    station[moving == 0] = depth
    k, cap = soil.properties(station.ravel(), axis, shaft)
    k, cap = [x.reshape(2, -1, 3) for x in (k, cap)]
    imposed = np.stack([ground, np.zeros_like(ground)])[:, None, :]

    imposed = imposed * (1 - (1 - soil.motion_at_slip) * station[..., None] / depth)

    def response(u):
        stress, jac = _reaction(imposed - u, k, cap, soil.lateral_interaction)
        force = stress * moving[..., None]
        tangent = (jac * moving[..., None, None]).sum(0)
        return force, tangent, K @ u.ravel() - force.sum(0).ravel()

    u = np.zeros((len(left), 3))
    for _ in range(60):
        force, tangent, r = response(u)
        error = np.linalg.norm(r)
        # Curvature differences involve large cancelling nodal forces.
        # Check the backward error, then remove residual rigid translation
        # using the distributed reaction tangents (K annihilates translations).
        floor = 10 * np.finfo(float).eps * np.linalg.norm(abs(K) @ abs(u.ravel()))
        if error <= 1e-9 * max(1, np.linalg.norm(force)) + floor:
            u += np.linalg.solve(tangent.sum(0), force.sum((0, 1)))
            force, _, r = response(u)
            if np.linalg.norm(r) <= 1e-8 * max(
                1, np.linalg.norm(force)
            ) + 2 * floor and np.linalg.norm(force.sum((0, 1))) < 1e-8 * max(
                1, np.linalg.norm(force)
            ):
                return u, force[0].sum(0), force.sum((0, 1))
        blocks = bsr_matrix(
            (tangent, np.arange(len(u)), np.arange(len(u) + 1)), shape=K.shape
        )
        delta = spsolve((K + blocks).tocsc(), r).reshape(u.shape)
        for j in range(20):
            trial = u - delta * 0.5**j
            if np.linalg.norm(response(trial)[2]) < error:
                u = trial
                break
        else:
            break
    raise ArithmeticError("Nonlinear pile reactions did not equilibrate")


def slip_force(
    length,
    depth,
    axis,
    transverse,
    displacement,
    EA,
    EI,
    shaft,
    *,
    divisions=100,
    soil=None,
):
    """Free-ended beam supported by three distributed Winkler springs.

    Coordinates and displacement are global. Depth is along the beam.
    EI gives stiffness for deflection in each transverse direction.
    shaft contains two transverse stiffnesses and one axial stiffness per
    length. Supply ShaftSoil for depth-dependent hyperbolic springs. Motion varies linearly from displacement at the head to motion_at_slip times displacement just above the slip plane.
    """
    axis = np.asarray(axis, float)
    transverse = np.asarray(transverse, float)
    d = np.asarray(displacement, float)
    if (
        axis.shape != (3,)
        or transverse.shape != (3,)
        or d.shape != (3,)
        or np.shape(EI) != (2,)
        or np.shape(shaft) != (3,)
        or not np.isfinite(
            np.r_[length, depth, axis, transverse, d, EA, EI, shaft]
        ).all()
        or min(EA, *EI, *shaft) <= 0
        or not 0 < depth < length
        or not isinstance(divisions, int)
        or divisions < 3
        or np.linalg.norm(axis) == 0
    ):
        raise ValueError("Check beam, slip surface and spring properties")
    z = axis / np.linalg.norm(axis)
    y = np.cross(z, transverse)
    if np.linalg.norm(y) < 1.0e-12:
        raise ValueError("Transverse direction parallel to beam")
    y /= np.linalg.norm(y)
    transform = np.array([np.cross(y, z), y, z])
    # Two-node axial elements, bending energy from differences of
    # segment rotations. Split tributaries exactly at the slip depth.
    n = divisions + 1
    dz = length / divisions
    edge = np.r_[0, (np.arange(divisions) + 0.5) * dz, length]
    weights = np.diff(edge)
    moving = np.diff(np.minimum(edge, depth))
    B = diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csr")
    curvature = (B[1:] - B[:-1]) / dz
    K = kron(B.T @ B, diags([0.0, 0.0, EA / dz])) + kron(
        curvature.T @ curvature, diags([*EI, 0], dtype=float) / dz
    )
    ground = transform @ d
    if soil is not None:
        u, section, balance = _nonlinear(K, ground, edge, depth, soil, z, shaft)
    else:
        springs = weights[:, None] * shaft
        force = moving[:, None] * (shaft * ground)
        u = spsolve((K + diags(springs.ravel())).tocsc(), force.ravel()).reshape(n, 3)
        section = (moving[:, None] * shaft * (ground - u)).sum(0)
        balance = (force - springs * u).sum(0)
    return {
        "local": section,
        "force": section @ transform,
        "balance": balance @ transform,
        "displacement": u @ transform,
    }


def elastic_shafts(stiffness, members):
    """Couple axial shafts to one restrained linear FE host, including group effects.

    Each member is (stations, EA, bond, projection, loads). Projection maps
    free host DOFs to axial wall motion at stations. Bond stiffness is force
    per unit shaft length per relative displacement. The load vector acts
    on the bar nodes, independently of the host. No tip springs or slip cap.
    """
    from scipy import sparse as sp

    K = sp.csr_matrix(stiffness)
    if K.shape[0] != K.shape[1] or not members or not np.isfinite(K.data).all():
        raise ValueError("Require a square host stiffness and at least one shaft")
    blocks = [K]
    rhs = [np.zeros(K.shape[0])]
    coupling = []
    for stations, EA, bond, projection, loads in members:
        P = sp.csr_matrix(projection)
        x = np.asarray(stations, float)
        n = len(x)
        if (
            x.shape != (n,)
            or n < 2
            or np.shape(loads) != (n,)
            or P.shape != (n, K.shape[0])
            or not np.isfinite(np.r_[x, EA, bond, P.data, loads]).all()
            or not (EA > 0 and bond > 0)
            or np.any(np.diff(x) <= 0)
        ):
            raise ValueError(
                "Check shaft stations, loads, properties and wall projection"
            )
        L = np.diff(x)
        B = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
        blocks.append(B.T @ sp.diags(EA / L) @ B)
        rhs.append(np.asarray(loads, float))
        # Consistent integral of linearly interpolated slip energy.
        C = sp.diags([L, 2 * (np.r_[0, L] + np.r_[L, 0]), L], [-1, 0, 1]) * (bond / 6)
        coupling.append((P, C, bond))
    total = sp.block_diag(blocks, format="csr")
    offset = K.shape[0]
    operators = []
    for P, C, bond in coupling:
        n = P.shape[0]
        S = sp.hstack(
            [
                -P,
                sp.csr_matrix((n, offset - K.shape[0])),
                sp.eye(n),
                sp.csr_matrix((n, total.shape[0] - offset - n)),
            ],
            format="csr",
        )
        total += S.T @ C @ S
        operators.append(S)
        offset += n
    f = np.concatenate(rhs)
    u = spsolve(total.tocsc(), f)
    residual = np.linalg.norm(total @ u - f)
    if not residual <= 1.0e-8 * max(np.linalg.norm(f), 1.0e-15):
        raise ArithmeticError("Host and shafts did not equilibrate")
    responses = []
    offset = K.shape[0]
    for S, (P, C, bond) in zip(operators, coupling):
        slip = S @ u
        responses.append(
            {
                "displacement": u[offset : offset + len(slip)],
                "transfer": C @ slip,
                "shear_per_length": bond * slip,
            }
        )
        offset += len(slip)
    return u[: K.shape[0]], responses, residual
