"""Spatial displacement transfer to an isolated elastic pile across a slip surface."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags, kron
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

    def response(u):
        trial = k * (imposed - u)
        norm = np.hypot(trial, cap)
        ratio = np.divide(cap, norm, out=np.zeros_like(norm), where=norm > 0)
        force = trial * ratio * moving[:, :, None]
        tangent = (k * ratio**3 * moving[:, :, None]).sum(0)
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
            u += force.sum((0, 1)) / tangent.sum(0)
            force, _, r = response(u)
            if np.linalg.norm(r) <= 1e-8 * max(
                1, np.linalg.norm(force)
            ) + 2 * floor and np.linalg.norm(force.sum((0, 1))) < 1e-8 * max(
                1, np.linalg.norm(force)
            ):
                return u, force[0].sum(0), force.sum((0, 1))
        delta = spsolve((K + diags(tangent.ravel())).tocsc(), r).reshape(u.shape)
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
    length. Supply ShaftSoil for depth-dependent hyperbolic springs. The moving mass translates uniformly from the head to depth.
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
