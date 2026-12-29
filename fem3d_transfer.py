"""Spatial displacement transfer to an isolated elastic pile across a slip surface."""

import numpy as np
from scipy.sparse import diags, kron
from scipy.sparse.linalg import spsolve


def slip_force(
    length, depth, axis, transverse, displacement, EA, EI, shaft, *, divisions=100
):
    """Free-ended beam supported by three distributed Winkler springs.

    Coordinates and displacement are global. Depth is along the beam.
    EI gives stiffness for deflection in each transverse direction.
    shaft contains two transverse stiffnesses and one axial stiffness per
    length. The moving mass translates uniformly from the head to depth.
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
        curvature.T @ curvature, diags([*EI, 0]) / dz
    )
    ground = transform @ d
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
