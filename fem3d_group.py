"""Monolithic beam and soil interaction with prescribed free-field ground jumps."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

from fem3d_mesh import EDGES
from fem3d_transfer import ShaftSoil, _reaction


@dataclass(frozen=True)
class GroupPile:
    head: tuple
    axis: tuple
    transverse: tuple
    length: float
    depth: float
    motion: tuple
    EA: float
    EI: tuple
    shaft: tuple
    soil: ShaftSoil
    divisions: int = 24


def interpolate(mesh, points):
    """Scalar FE shape functions on the actual supplied tetrahedra."""
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Require finite xyz stations")
    cells = mesh.vertices[mesh.corners]
    lower, upper = cells.min(1) - 1e-9, cells.max(1) + 1e-9
    rows = []
    nodes = []
    for pt in points:
        ids = np.flatnonzero(((lower <= pt) & (pt <= upper)).all(1))
        if not len(ids):
            raise ValueError("Shaft outside soil domain")
        weights = np.einsum("nij,nj->ni", mesh.grad[ids], pt - cells[ids, 0])
        weights[:, 0] += 1
        ix = np.argmax(weights.min(1))
        L = weights[ix]
        if L.min() < -1e-8:
            raise ValueError("Shaft outside soil domain")
        rows.append(
            L if mesh.order == 1 else np.r_[L * (2 * L - 1), 4 * np.prod(L[EDGES], 1)]
        )
        nodes.append(mesh.cells[ids[ix]])
    return sp.csr_matrix(
        (
            np.ravel(rows),
            np.ravel(nodes),
            np.arange(len(points) + 1) * mesh.cells.shape[1],
        ),
        shape=(len(points), len(mesh.xyz)),
    )


def member(mesh, p):
    if (
        any(
            np.shape(a) != (3,)
            for a in (p.head, p.axis, p.transverse, p.motion, p.shaft)
        )
        or np.shape(p.EI) != (2,)
        or not isinstance(p.divisions, int)
        or p.divisions < 3
        or not 0 < p.depth < p.length
        or min(p.EA, *p.EI, *p.shaft) <= 0
        or not np.isfinite(
            np.r_[
                p.head,
                p.axis,
                p.transverse,
                p.motion,
                p.shaft,
                p.length,
                p.depth,
                p.EA,
                p.EI,
            ]
        ).all()
    ):
        raise ValueError("Invalid shaft properties")
    a = np.asarray(p.axis, float)
    b = np.cross(a, p.transverse)
    if np.linalg.norm(b) < 1e-12:
        raise ValueError("Degenerate section axes")
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    T = np.array([np.cross(b, a), b, a])
    n = p.divisions + 1
    s = np.linspace(0, p.length, n)
    h = s[1]
    P = sp.kron(interpolate(mesh, p.head + s[:, None] * a), T, format="csr")
    B = sp.diags(
        [-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csr"
    )
    D = (B[1:] - B[:-1]) / h
    K = (
        sp.kron(B.T @ B, sp.diags([0.0, 0.0, p.EA]))
        + sp.kron(D.T @ D, sp.diags([*p.EI, 0.0]))
    ) / h
    edge = np.r_[0, (s[:-1] + s[1:]) / 2, p.length]
    l, r = edge[:-1], edge[1:]
    split = np.clip(p.depth, l, r)
    size = np.array([split - l, r - split])
    z = np.array([(split + l) / 2, (split + r) / 2])
    z[size == 0] = p.depth
    k, cap = (v.reshape(2, n, 3) for v in p.soil.properties(z.ravel(), a, p.shaft))
    imposed = np.zeros_like(k)
    imposed[0] = (T @ p.motion) * (
        1 - (1 - p.soil.motion_at_slip) * z[0, :, None] / p.depth
    )

    def response(delta, fraction):
        f, J = _reaction(fraction * imposed - delta, k, cap, p.soil.lateral_interaction)
        return f * size[:, :, None], (J * size[:, :, None, None]).sum(0)

    return P, K, response, T


def pile_group(
    solid, fixed, piles, *, tol=1e-8, increments=1, common_translation=False
):
    """Solve the interaction correction in an elastic or elastoplastic host.

    An optional nonrotating cap ties head translations in global axes
    while leaving beam rotations free. Otherwise independent beams transmit nonlinear distributed tractions in all three
    directions. The host responds to equal and opposite spring forces.
    Prescribed free-field slip is independent of the interaction correction.
    """
    m = solid.mesh
    fixed = np.asarray(fixed)
    if (
        not piles
        or fixed.shape != m.xyz.shape
        or fixed.dtype.kind != "b"
        or not isinstance(increments, int)
        or increments < 1
        or solid.advanced is not None
        or not 0 < tol < 1
    ):
        raise ValueError(
            "Require a standard host, positive step count, restraint mask, piles and positive tolerance"
        )
    free = ~fixed.ravel()
    data = [member(m, p) for p in piles]
    P = sp.vstack([d[0] for d in data], format="csr")[:, free]
    A = sp.hstack([-P, sp.eye(P.shape[0])], format="csr")
    from fem3d import constitutive

    plastic = solid.law is not None
    nf = int(free.sum())
    hostK = solid.barK if plastic else solid.stiffness()
    K = sp.block_diag([hostK[free][:, free], *[d[1] for d in data]], format="csr")
    end = np.cumsum([p.divisions + 1 for p in piles])
    size = K.shape[0]
    if common_translation:
        heads = nf + 3 * np.r_[0, end[:-1]]
        keep = np.ones(size, bool)
        keep[(heads[:, None] + np.arange(3)).ravel()] = False
        rows = np.flatnonzero(keep)
        # Three global cap coordinates map to each local beam frame.
        C = sp.csr_matrix(
            (
                np.vstack([d[3] for d in data]).ravel(),
                (
                    np.repeat((heads[:, None] + np.arange(3)).ravel(), 3),
                    np.tile(np.arange(3), 3 * len(data)),
                ),
            ),
            shape=(size, 3),
        )
        R = sp.hstack([sp.eye(size, format="csr")[:, rows], C], format="csr")
    else:
        R = sp.eye(size, format="csr")
    u = np.zeros(size)
    old = np.zeros_like(m.xyz)
    stress = np.zeros((len(m.weights), 6))
    accumulated = np.zeros(len(stress))
    iterations = 0

    def residual(u, fraction):
        parts = np.split((A @ u).reshape(-1, 3), end[:-1])
        values = [d[2](v, fraction) for v, d in zip(parts, data)]
        f = np.concatenate([v[0].sum(0) for v in values]).ravel()
        r = K @ u - A.T @ f
        host = np.zeros_like(m.xyz)
        host[~fixed] = u[:nf]
        trial = None
        if plastic:
            predictor = stress + np.einsum(
                "ijk,ik->ij", solid.D, solid.strain(host - old)
            )
            trial = constitutive(predictor, solid.D, solid.law)
            r[:nf] += solid.internal(trial[0])[free]
        return R.T @ r, values, np.linalg.norm(f), host, trial

    for index in range(1, increments + 1):
        fraction = index / increments
        for _ in range(50):
            r, values, scale, host, trial = residual(u, fraction)
            error = np.linalg.norm(r)
            if error <= tol * max(scale, 1):
                if plastic:
                    stress, _, dl = trial
                    accumulated += dl
                    old = host
                break
            blocks = np.concatenate([v[1] for v in values])
            J = sp.bsr_matrix(
                (blocks, np.arange(len(blocks)), np.arange(len(blocks) + 1)),
                shape=(A.shape[0],) * 2,
            )
            tangent = K + A.T @ J @ A
            if plastic:
                correction = (solid.stiffness(trial[1]) - solid.barK)[free][:, free]
                tangent += sp.block_diag([correction, sp.csr_matrix((size - nf,) * 2)])
            du = R @ spsolve((R.T @ tangent @ R).tocsc(), r)
            iterations += 1
            for j in range(16):
                candidate = u - du * 0.5**j
                if np.linalg.norm(residual(candidate, fraction)[0]) < error:
                    u = candidate
                    break
            else:
                raise ArithmeticError(f"Pile group line search failed at step {index}")
        else:
            raise ArithmeticError(f"Pile group equilibrium failed at step {index}")
    net = np.array([f.sum((0, 1)) @ d[3] for (f, _), d in zip(values, data)])
    return {
        "host": host,
        "iterations": iterations,
        "residual": error,
        "plastic_multiplier": accumulated,
        "forces": np.array([f[0].sum(0) @ d[3] for (f, _), d in zip(values, data)]),
        "balance": net,
        "cap_reaction": -net if common_translation else np.zeros_like(net),
        "displacements": [
            part @ d[3]
            for part, d in zip(np.split(u[nf:].reshape(-1, 3), end[:-1]), data)
        ],
    }
