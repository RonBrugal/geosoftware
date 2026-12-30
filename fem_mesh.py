"""Conforming edge refinement and linear, quadratic and quartic displacement triangles."""

import numpy as np


def split(xy, cells, marked=None):
    """Red refinement with green transitions. Edge ij is shared by both neighbors."""
    edges = np.sort(cells[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
    keys, inv = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
    index = inv.reshape(-1, 3)
    active = np.ones(len(keys), bool)
    if marked is not None:
        active[:] = False
        active[index[marked]] = True
    mids = np.where(active, len(xy) + np.cumsum(active) - 1, -1)[index]
    nodes = np.vstack([xy, xy[keys[active]].mean(axis=1)])
    if len(nodes) > 35000:
        raise ValueError(
            "Refinement exceeds 35,000 nodes. Reduce mesh divisions or passes."
        )
    out = []
    for corners, m in zip(cells, mids):
        n = np.count_nonzero(m >= 0)
        if n == 0:
            out.append(corners)
        elif n == 3:
            a, b, c = corners
            i, j, k = m
            out.extend([(a, i, k), (i, b, j), (k, j, c), (i, j, k)])
        else:
            start = np.argmax(m >= 0) if n == 1 else (np.argmin(m) + 1) % 3
            a, b, c = np.roll(corners, -start)
            i, j, _ = np.roll(m, -start)
            if n == 1:
                out.extend([(a, i, c), (i, b, c)])
            else:
                out.append((i, b, j))
                if np.linalg.norm(nodes[a] - nodes[j]) < np.linalg.norm(
                    nodes[i] - nodes[c]
                ):
                    out.extend([(a, i, j), (a, j, c)])
                else:
                    out.extend([(a, i, c), (i, j, c)])
    return nodes, np.array(out), np.column_stack([cells, mids])


def basis(L):
    return np.column_stack([L * (2 * L - 1), 4 * L * np.roll(L, -1, axis=1)])


def gradient(B, L):
    return np.concatenate(
        [
            B * (4 * L[:, None, :] - 1),
            4
            * (
                B * np.roll(L, -1, axis=1)[:, None, :]
                + np.roll(B, -1, axis=2) * L[:, None, :]
            ),
        ],
        axis=2,
    )


def powers(order):
    if order == 1:
        return np.eye(3, dtype=int)
    if order == 2:
        return np.vstack((np.eye(3, dtype=int) * 2, [[1, 1, 0], [0, 1, 1], [1, 0, 1]]))
    if order != 4:
        raise ValueError("Displacement order must be 1, 2 or 4.")
    # Corner nodes must come first for interpolation and mass assembly.
    other = [
        (i, j, 4 - i - j)
        for i in range(4, -1, -1)
        for j in range(4 - i, -1, -1)
        if max(i, j, 4 - i - j) < 4
    ]
    return np.vstack((4 * np.eye(3, dtype=int), other))


def lagrange(L, order):
    """Barycentric nodal shape functions and their three partial derivatives."""
    indices = powers(order)
    P = np.ones((len(L), 3, order + 1))
    d = np.zeros_like(P)
    for i in range(order):
        t = (order * L - i) / (i + 1)
        d[:, :, i + 1] = d[:, :, i] * t + P[:, :, i] * order / (i + 1)
        P[:, :, i + 1] = P[:, :, i] * t
    factors = [P[:, j, indices[:, j]] for j in range(3)]
    partials = np.stack(
        [
            d[:, j, indices[:, j]] * factors[(j + 1) % 3] * factors[(j + 2) % 3]
            for j in range(3)
        ],
        axis=1,
    )
    return factors[0] * factors[1] * factors[2], partials


def line_shape(t, order):
    nodes = np.linspace(0, 1, order + 1)
    return np.array(
        [
            np.prod((t - np.delete(nodes, i)) / (x - np.delete(nodes, i)))
            for i, x in enumerate(nodes)
        ]
    )


def quadrature(order):
    """Positive 4-point degree-two or 16-point degree-eight (Dunavant) rule."""
    if order == 2:
        L = np.vstack([np.eye(3) * 0.5 + 1 / 6, np.full(3, 1 / 3)])
        return 1 / 3 + (L - 1 / 3) * np.sqrt(4 / 3), np.full(4, 0.25)
    from itertools import permutations

    L = [[1 / 3] * 3]
    w = [0.144315607677787]
    for a, b, c, weight in [
        (0.081414823414554, 0.459292588292723, 0.459292588292723, 0.095091634267285),
        (0.658861384496480, 0.170569307751760, 0.170569307751760, 0.103217370534718),
        (0.898905543365938, 0.050547228317031, 0.050547228317031, 0.032458497623198),
        (0.008394777409958, 0.263112829634638, 0.728492392955404, 0.027230314174435),
    ]:
        group = sorted(set(permutations([a, b, c])))
        L.extend(group)
        w.extend([weight] * len(group))
    return np.array(L), np.array(w)


def child_rule(n):
    """Tensor-product Gauss quadrature on a reference triangle, weights sum to one."""
    p, w = np.polynomial.legendre.leggauss(n)
    for a, wa in zip((p + 1) / 2, w):
        for b, wb in zip((p + 1) / 2, w):
            yield np.array([1 - a - (1 - a) * b, a, (1 - a) * b]), (1 - a) * wa * wb / 2


def high_order(mesh, parent, order):
    """One mechanical parent per order² linear hydraulic cells."""
    from scipy.optimize import linear_sum_assignment

    count = order**2
    corners = mesh.xy[parent[:, :3]]
    A = np.concatenate([np.ones((*corners.shape[:2], 1)), corners], axis=2)
    mesh.parent_B = np.linalg.inv(A)[:, 1:, :]
    # All children are created by the same sequence of red splits.
    ids = mesh.cells.reshape(-1, count * 3)
    child = 1 / 3 + (mesh.xy[ids[0]] - corners[0].mean(0)) @ mesh.parent_B[0]
    child = np.rint(child * order) / order
    lookup = {tuple(row): i for i, row in enumerate(child)}
    mesh.parent = ids[:, [lookup[tuple(v)] for v in powers(order) / order]]
    mesh.mechanical = np.repeat(mesh.parent, count, axis=0)
    child = child.reshape(count, 3, 3)
    L, w = quadrature(order)
    _, perm = linear_sum_assignment(np.linalg.norm(child.mean(1)[:, None] - L, axis=2))
    L = L[perm]
    mesh.weights = mesh.area * count * np.tile(w[perm], len(parent))
    N, der = lagrange(L, order)
    mesh.shape = np.tile(N, (len(parent), 1))
    mesh.grad = np.einsum("eai,qij->eqaj", mesh.parent_B, der).reshape(
        len(mesh.cells), 2, -1
    )
    mesh.qpoints = np.einsum("qi,eia->eqa", L, corners).reshape(-1, 2)
    # Exact integral of N_p * (r * div N_u + N_ur) in radial geometry.
    # Do not use mechanical quadrature samples for the piecewise linear pressure.
    coupling = np.zeros((len(parent), count, 2, N.shape[1], 3))
    for l, weight in child_rule(3 if order == 2 else 4):
        ref = l @ child
        n, d = lagrange(ref, order)
        grad = np.einsum("eai,qij->eqaj", mesh.parent_B, d)
        if mesh.radial:
            grad *= (corners[:, :, 0] @ ref.T)[:, :, None, None]
            grad[:, :, 0] += n
        coupling += grad[..., None] * (l * weight)
    mesh.coupling = (
        coupling.transpose(0, 1, 3, 2, 4).reshape(len(mesh.cells), -1, 3)
        * mesh.area[:, None, None]
    )


def mark(mesh, values):
    """Area-weighted discrepancy between cell and recovered nodal fields."""
    weights = np.bincount(mesh.cells.ravel(), np.repeat(mesh.area, 3))
    score = np.zeros(len(mesh.cells))
    for v in values:
        recovered = (
            np.bincount(mesh.cells.ravel(), np.repeat(mesh.area * v, 3)) / weights
        )
        error = mesh.area * np.mean((recovered[mesh.cells] - v[:, None]) ** 2, axis=1)
        if error.sum() > 1e-20:
            score += error / error.sum()
    if hasattr(mesh, "parent"):
        score = score.reshape(-1, mesh.order**2).sum(axis=1)
    order = np.argsort(-score)
    if score.sum() == 0:
        return order[:0]
    n = np.searchsorted(np.cumsum(score[order]), 0.6 * score.sum()) + 1
    return order[: min(n, max(1, len(order) // 4))]


def refine_window(xy, cells, bounds, size, passes=4):
    """Conformingly refine triangles intersecting an axis-aligned window.

    bounds are (xmin, ymin, xmax, ymax). Use overlapping bounding boxes to
    include thin layers. Return the original parent of every output triangle
    so that discontinuous material fields are inherited without interpolation.
    The target is the maximum edge inside the window, subject to the pass cap.
    """
    xy, cells = np.asarray(xy, float), np.asarray(cells)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not np.isfinite(xy).all()
        or cells.ndim != 2
        or cells.shape[1] != 3
        or cells.dtype.kind not in "iu"
        or not len(cells)
        or cells.min() < 0
        or cells.max() >= len(xy)
    ):
        raise ValueError("Check coordinates and triangular connectivity")
    box = np.asarray(bounds, float)
    if (
        box.shape != (4,)
        or not np.isfinite(box).all()
        or np.any(box[:2] >= box[2:])
        or not np.isfinite(size)
        or size <= 0
        or not isinstance(passes, int)
        or passes < 0
    ):
        raise ValueError("Invalid local refinement bounds, size or pass count")
    parent = np.arange(len(cells))
    for _ in range(passes):
        p = xy[cells]
        keep = ((p.max(1) >= box[:2]) & (p.min(1) <= box[2:])).all(1)
        length = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2)
        marked = keep & (length.max(1) > size)
        if not marked.any():
            break
        xy, cells, mids = split(xy, cells, marked)
        # split produces one more child per bisected edge, including
        # partially refined neighbors, in original triangle order.
        parent = np.repeat(parent, 1 + (mids[:, 3:] >= 0).sum(1))
    return xy, cells, parent
