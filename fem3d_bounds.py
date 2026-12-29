"""Independent static and kinematic checks for dry, associated Mohr-Coulomb slopes."""

from collections import defaultdict

import numpy as np
from scipy import sparse as sp

from fem3d_limit import limit3d, reduction, solve_cones


def equilibrated_operator(mesh, supports):
    """P1 discontinuous symmetric stress. Impose div(sigma) and face tractions.

    supports is called at each exterior face with its three vertices. Return
    independent unit directions of free motion as rows, e.g. eye(3) for a
    traction-free face and zeros((0,3)) for a fixed face.
    """
    size = np.cbrt(mesh.volume.mean())
    faces = defaultdict(list)
    rows, cols, values = [], [], []
    tensor = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])

    def add(row, point, vector, directions):
        for k, d in enumerate(directions):
            t = np.bincount(tensor.ravel(), np.outer(d, vector).ravel(), minlength=6)
            nz = np.flatnonzero(t)
            rows.extend([row + k] * len(nz))
            cols.extend(6 * point + nz)
            values.extend(t[nz])

    for i, cell in enumerate(mesh.corners):
        for j, g in enumerate(mesh.grad[i]):
            add(3 * i, 4 * i + j, -size * g, np.eye(3))
            face = tuple(sorted(np.delete(cell, j)))
            faces[face].append(i)
    row = 3 * len(mesh.corners)
    by_node = defaultdict(list)
    for face, owners in faces.items():
        pts = mesh.vertices[list(face)]
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        n /= np.linalg.norm(n)
        if len(owners) > 2:
            raise ValueError("Nonmanifold tetrahedral mesh")
        d = np.eye(3) if len(owners) == 2 else np.asarray(supports(pts), float)
        if d.ndim != 2 or d.shape[1] != 3 or not np.allclose(d @ d.T, np.eye(len(d))):
            raise ValueError("Specify orthonormal free directions on each surface face")
        for node in face:
            for j, i in enumerate(owners):
                local = np.flatnonzero(mesh.corners[i] == node)[0]
                add(row, 4 * i + local, (-1) ** j * n, d)
            by_node[node].extend(range(row, row + len(d)))
            row += len(d)
    A = sp.csr_matrix((values, (rows, cols)), shape=(row, 24 * len(mesh.corners)))
    # Symmetry forces linear dependencies between traction equations meeting
    # at a vertex. Drop redundant rows within each independent vertex block.
    from scipy.linalg import qr

    keep = list(range(3 * len(mesh.corners)))
    for ids in by_node.values():
        if not ids:
            continue
        M = A[ids]
        R, order = qr(M[:, np.unique(M.indices)].toarray().T, mode="r", pivoting=True)
        rank = np.sum(np.abs(np.diag(R)) > 1e-11)
        keep.extend(np.array(ids)[order[:rank]])
    return A[keep].T.tocsr(), size


def static_bound(
    mesh, supports, body, c, phi, *, tension=None, tol=0.015, retry_scaling=False
):
    """Bracket the strength reduction limit of admissible linear stress fields.

    Body force per unit volume is constant in each cell. The feasible end
    is a static lower estimate for the idealized dry associated model.
    Check the returned residual, including stress continuity at face nodes.
    """
    B, L = equilibrated_operator(mesh, supports)
    n = len(mesh.corners)

    def field(a):
        return np.repeat(np.broadcast_to(a, (n,)), 4)

    live = np.zeros(B.shape[1])
    live[: 3 * n] = L * np.broadcast_to(body, (n, 3)).ravel()
    scale = max(abs(live).max(), field(c).max())
    if not np.isfinite(scale) or scale <= 0 or not np.any(live):
        raise ValueError("A finite nonzero volume load is required")
    live /= scale

    def check(F):
        reduced = np.degrees(np.arctan(np.tan(np.radians(field(phi))) / F))
        r = solve_cones(
            B,
            np.ones(4 * n),
            field(c) / (F * scale),
            reduced,
            0 * live,
            live,
            reserve=True,
            retry_scaling=retry_scaling,
            tension=None if tension is None else field(tension) / (F * scale),
        )
        err = B.T @ r["stress"].ravel() - live
        # With zero tensile strength a free surface forces the maximum
        # attainable margin to zero even at low loads. Treat margins within
        # numerical feasibility tolerance as zero, retaining the raw margin.
        margin = r.pop("multiplier")
        r["margin"] = margin * scale
        from fem3d import tensor

        principal = np.linalg.eigvalsh(tensor(r["stress"]))
        a, b = principal[:, 0], principal[:, 2]
        theta = np.radians(reduced)
        excess = (b - a + (b + a) * np.sin(theta)) * 0.5 - field(c) / (
            F * scale
        ) * np.cos(theta)
        if tension is not None:
            excess = np.maximum(excess, b - field(tension) / (F * scale))
        r["yield_excess"] = np.max(excess)
        r["reserve"] = (
            0.0 if abs(margin) <= 1.0e-5 and r["yield_excess"] <= 1.0e-5 else margin
        )
        if r["reserve"] >= 0 and r["yield_excess"] > 1.0e-5:
            raise ArithmeticError("Static strength feasibility violated")
        r["equilibrium_error"] = np.max(np.abs(err))
        if r["equilibrium_error"] > 1.0e-5:
            raise ArithmeticError("Unresolved stress equilibrium")
        r["stress"] *= scale
        return r

    if np.any((field(phi) < 0) | (field(phi) >= 90)):
        raise ValueError("Check friction angle")
    return reduction(check, tol, expand=True)


def kinematic_bound(mesh, fixed, load, c, phi, *, frames=None, tension=None, tol=0.015):
    """P2 compatible velocities with dissipation integrated at vertices.

    Linear strain rate interpolates vertex values. The convex dissipation
    function evaluated by vertex quadrature majorizes its cell integral.
    Loads must be work consistent. Associated flow, piecewise constant
    strengths, homogeneous restraints and zero pore pressure only.
    """
    from copy import copy

    if mesh.order != 2 or np.any((np.asarray(phi) < 0) | (np.asarray(phi) >= 90)):
        raise ValueError("Need a quadratic mesh and valid friction")
    q = copy(mesh)
    q.L = np.eye(4)
    q.B = q._strain(q.grad)

    def check(F):
        r = limit3d(
            q,
            fixed,
            np.asarray(c) / F,
            np.degrees(np.arctan(np.tan(np.radians(phi)) / F)),
            np.zeros_like(load),
            load,
            frames=frames,
            margin=True,
            tension=None if tension is None else np.asarray(tension) / F,
        )
        return r

    return reduction(check, tol, expand=True)


def refine_bound(mesh, solve, *, endpoint, levels=3, fraction=0.08, budget=1800):
    """Refine one side of the dry limit bracket using its incipient mechanism.

    solve(mesh, original_cell_ids) rebuilds all loads, strengths and supports.
    Use endpoint='lower' for static_bound and 'upper' for kinematic_bound.
    For the static problem strain is a dual indicator, not a physical strain.
    Retain the tightest certified side even if a subsequent solve is noisy.
    """
    from fem3d_limit import refine_tetrahedra

    if (
        endpoint not in ("lower", "upper")
        or not 0 < fraction <= 1
        or levels < 1
        or budget < len(mesh.volume)
    ):
        raise ValueError("Check endpoint and refinement controls")
    ids = np.arange(len(mesh.volume))
    best = None
    for level in range(levels):
        result = solve(mesh, ids)
        value = result[endpoint]
        if not np.isfinite(value) or not 0 < result["lower"] <= result["upper"]:
            raise ArithmeticError("Invalid strength bracket")
        best = (
            value
            if best is None
            else (max if endpoint == "lower" else min)(value, best)
        )
        yield {
            "level": level,
            "cells": len(ids),
            "estimate": value,
            "best": best,
            "residual": result["stable"]["residual"],
            "equilibrium": result["stable"].get("equilibrium_error", ""),
            "yield_excess": result["stable"].get("yield_excess", ""),
        }
        if level + 1 == levels:
            return
        # Variation of strain across a cell picks out shear fronts as well
        # as uniformly active elements. Dual weights already include volume.
        e = result["unstable"]["strain"].reshape(len(ids), 4, 6).copy()
        e[:, :, 3:] /= np.sqrt(2)
        score = np.linalg.norm(e - e.mean(axis=1, keepdims=True), axis=2).sum(
            1
        ) + np.linalg.norm(e, axis=2).sum(1)
        if endpoint == "upper":
            score *= mesh.volume
        if not np.any(score):
            raise ArithmeticError("No active mechanism")
        child, parents = refine_tetrahedra(mesh, score, fraction)
        if len(parents) > budget:
            return
        ids = ids[parents]
        mesh = child
