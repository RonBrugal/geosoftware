"""Internal force variables for associated finite-element collapse analysis.

G maps member forces into nodal equilibrium. C f <= b imposes local capacities.
Use consistent force units (per out-of-plane width in a section).
"""

import numpy as np
from scipy import sparse as sp


def pair_map(nodes, pairs, axes):
    pairs = np.asarray(pairs)
    axes = np.asarray(axes, float)
    n, d = nodes.shape
    if (
        pairs.shape != (len(axes), 2)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() >= n
        or axes.shape != (len(pairs), d)
        or not np.allclose(np.linalg.norm(axes, axis=1), 1)
    ):
        raise ValueError("Require valid pairs and unit axes")
    ids = (pairs[:, :, None] * d + np.arange(d)).reshape(len(pairs), 2 * d)
    return sp.csr_matrix(
        (np.c_[-axes, axes].ravel(), ids.ravel(), np.arange(len(pairs) + 1) * 2 * d),
        shape=(len(pairs), nodes.size),
    ).T.tocsr()


def cables_map(nodes, cables):
    """Bonded axial segments (start node, end node, tensile limit). No compression."""
    a, b, cap = map(np.asarray, zip(*cables))
    if (
        not np.isfinite(cap).all()
        or min(cap) < 0
        or any(
            x.dtype.kind not in "iu" or min(x) < 0 or max(x) >= len(nodes)
            for x in (a, b)
        )
    ):
        raise ValueError("Invalid end nodes or tensile capacity")
    dx = nodes[b] - nodes[a]
    length = np.linalg.norm(dx, axis=1)
    if min(length) <= 0:
        raise ValueError("Zero-length cable")
    G = pair_map(nodes, np.c_[a, b], dx / length[:, None])
    I = sp.eye(len(a))
    return G, sp.vstack([I, -I]), np.r_[cap, cap * 0]


def section_links(nodes, cables, joints, ties, factor):
    """Combine cables with frictional node pairs and capped tangential end ties.

    Joint rows (a,b,tangent,tributary length,c,tan_phi,reduce) have a on the
    left of the oriented line, b on the right. Compression positive. Ties are
    (a,b,direction,limit) with symmetric limits.
    """
    if not 0 < factor < np.inf or nodes.shape[1] != 2:
        raise ValueError("Require section coordinates and positive factor")
    maps = []
    if cables:
        maps.append(cables_map(nodes, cables))
    if joints:
        a, b, t, w, c, mu, red = map(np.asarray, zip(*joints))
        if np.any(w <= 0) or np.any(c < 0) or np.any(mu < 0):
            raise ValueError("Check joint properties")
        pairs = np.c_[a, b]
        if not np.allclose(nodes[a], nodes[b]):
            raise ValueError("Joint nodes must coincide")
        normal = np.c_[-t[:, 1], t[:, 0]]
        G = sp.hstack([pair_map(nodes, pairs, normal), pair_map(nodes, pairs, t)])
        I = sp.eye(len(a))
        f = np.where(red, factor, 1.0)
        M = sp.diags(-mu / f)
        C = sp.bmat([[-I, None], [M, I], [M, -I]])
        cap = w * c / f
        maps.append((G, C, np.r_[cap * 0, cap, cap]))
    if ties:
        a, b, t, cap = map(np.asarray, zip(*ties))
        I = sp.eye(len(a))
        if min(cap) < 0:
            raise ValueError("Invalid tie capacity")
        maps.append(
            (pair_map(nodes, np.c_[a, b], t), sp.vstack([I, -I]), np.r_[cap, cap])
        )
    if not maps:
        raise ValueError("No interaction elements")
    G, C, b = zip(*maps)
    return sp.hstack(G, format="csr"), sp.block_diag(C), np.concatenate(b)


def developed_cables(
    nodes,
    spans,
    start,
    end,
    strength,
    *,
    spacing=1.0,
    development=(0.0, 0.0),
    anchor=(0.0, 0.0),
):
    """Bonded tension-only segments per unit width in a section or solid.

    Interpolate available tension at segment midpoints, limiting by rupture
    and the development length and mechanical anchorage at both ends.
    Zero development length means that end can develop the full force.
    No pullout is counted here for an independently modelled slip interface.
    """
    pts = np.asarray(nodes, float)
    a, b = np.asarray(start, float), np.asarray(end, float)
    pairs = np.asarray(spans)
    dev, cap = np.asarray(development, float), np.asarray(anchor, float)
    if (
        pts.ndim != 2
        or a.shape != b.shape
        or a.shape != (pts.shape[1],)
        or pairs.ndim != 2
        or pairs.shape[1] != 2
        or not len(pairs)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() >= len(pts)
        or dev.shape != (2,)
        or cap.shape != (2,)
        or not np.isfinite(np.r_[a, b, dev, cap, spacing, strength]).all()
        or not np.isfinite(pts[pairs]).all()
        or min(spacing, strength) <= 0
        or min(*dev, *cap) < 0
        or np.array_equal(a, b)
    ):
        raise ValueError("Check reinforcement geometry, spacing and development")
    length = np.linalg.norm(b - a)
    axis = (b - a) / length
    station = (pts[pairs] - a) @ axis
    if (
        np.max(np.linalg.norm(pts[pairs] - a - station[:, :, None] * axis, axis=2))
        > 1.0e-6 * length
    ):
        raise ValueError("Reinforcement nodes must lie along the shaft")
    ordered = np.sort(station, axis=1)
    left, right = ordered[np.argsort(ordered[:, 0])].T
    if not np.allclose(
        np.r_[0, right], np.r_[left, length], rtol=0, atol=1.0e-6 * length
    ) or np.any(left >= right):
        raise ValueError("Reinforcement must cover the entire shaft exactly once")
    x = station.mean(1)
    available = np.full(len(x), float(strength))
    for d, L, t in zip((x, length - x), dev, cap):
        if L > 0:
            available = np.minimum(available, t + strength * d / L)
    return [(i, j, f / spacing) for (i, j), f in zip(pairs, available)]


def bonded_cable_map(
    nodes,
    spans,
    start,
    end,
    strength,
    *,
    spacing=1.0,
    development=(0.0, 0.0),
    anchor=(0.0, 0.0),
):
    """Linear transfer limits between successive segment midpoints.

    The first development length limits increases in tension moving from
    start to end. The second limits decreases. A zero length leaves that
    direction unrestricted. End anchorage raises the end capacity only.
    Force and bond resistance are both per unit out-of-plane width.
    """
    cables = developed_cables(
        nodes,
        spans,
        start,
        end,
        strength,
        spacing=spacing,
        development=development,
        anchor=anchor,
    )
    G, C, limit = cables_map(np.asarray(nodes), cables)
    if len(cables) == 1:
        return G, C, limit
    a, b = np.asarray(start, float), np.asarray(end, float)
    axis = (b - a) / np.linalg.norm(b - a)
    x = (np.asarray(nodes)[np.asarray(spans)].mean(axis=1) - a) @ axis
    order = np.argsort(x)
    delta = np.diff(x[order])
    I = sp.eye(len(cables), format="csr")[order]
    jump = I[1:] - I[:-1]
    rows, limits = [C], [limit]
    for sign, length in zip((1, -1), development):
        if length > 0:
            rows.append(sign * jump)
            limits.append(strength * delta / (spacing * length))
    return G, sp.vstack(rows, format="csr"), np.concatenate(limits)
