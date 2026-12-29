"""Plane strain checks on end faces of extruded jointed tetrahedral meshes."""

from collections import defaultdict

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog

from fem3d_capacity import section_links
from fem3d_limit import reduction, section, solve_cones


def trace_mesh(mesh, facets, end=None):
    """Extract a constant-y end section, preserving crack tips and intersections.

    Each joint trace splits its quadratic midpoint. Corners are split only
    where their triangle stars are disconnected after cutting the joints.
    Tangents run from lower to higher vertex index. Left and right sides
    are inferred geometrically, independently of the input face order.
    """
    x = mesh.vertices
    face = np.isclose(x[:, 1], x[:, 1].min() if end is None else end, rtol=0, atol=1e-7)
    t = mesh.faces[face[mesh.faces].all(1)]
    if not len(t):
        raise ValueError("No planar end surface")
    cuts = {tuple(sorted(f[face[f]])) for f in np.asarray(facets) if face[f].sum() == 2}
    adj = defaultdict(list)
    for i, tri in enumerate(t):
        for k in range(3):
            a, b = k, (k + 1) % 3
            if tri[a] > tri[b]:
                a, b = b, a
            adj[tri[a], tri[b]].append((i, a, b, k))
    if not cuts or cuts - set(adj):
        raise ValueError("Missing end traces")
    cells = np.arange(6 * len(t)).reshape(-1, 6)
    p = x[t][:, :, [0, 2]]
    nodes = np.concatenate([p, 0.5 * (p + np.roll(p, -1, axis=1))], axis=1).reshape(
        -1, 2
    )
    links = []
    weld = []
    for edge, owners in adj.items():
        if len(owners) == 1 and edge not in cuts:
            continue
        if len(owners) != 2:
            raise ValueError("Expected a two-sided interior edge")
        (i, a, b, k), (j, c, d, l) = owners
        left = cells[i, [a, b, k + 3]]
        right = cells[j, [c, d, l + 3]]
        if edge not in cuts:
            weld.extend(zip(left, right))
            continue
        tangent = p[i, b] - p[i, a]
        w = np.linalg.norm(tangent)
        tangent /= w
        normal = np.array([-tangent[1], tangent[0]])
        if normal @ (p[i].mean(0) - p[i, a]) < 0:
            left, right = right, left
        for u, v, coef in zip(left, right, [1, 1, 4]):
            links.append((u, v, tangent, w * coef / 6))
    edges = np.asarray(weld, int).reshape(-1, 2)
    graph = sp.csr_matrix(
        (np.ones(len(edges)), edges.T), shape=(len(nodes), len(nodes))
    )
    n, label = sp.csgraph.connected_components(graph, directed=False)
    q = np.empty((n, 2))
    q[label] = nodes
    return (
        q,
        label[cells],
        [(label[a], label[b], t, w) for a, b, t, w in links if label[a] != label[b]],
    )


def trace_reduction(mesh, facets, gamma, joint, material, *, end=None, tol=0.015):
    """Joint (c,phi), matrix (c,phi,tension) or None for unyielding blocks.

    Small displacement, associated flow, dry body weight only. End-section
    mechanisms omit out-of-plane restraint and finite rotations.
    """
    if not 0 < gamma < np.inf or joint[0] < 0 or not 0 <= joint[1] < 90:
        raise ValueError("Check unit weight and joint strength")
    nodes, cells, pairs = trace_mesh(mesh, facets, end)
    _, _, B, H, w = section(nodes, cells[:, :3], connectivity=cells)
    x, z = nodes.T
    bot = np.isclose(z, z.min(), atol=1.0e-7)
    free = np.c_[~(bot | np.isclose(x, x.min()) | np.isclose(x, x.max())), ~bot].ravel()
    f = np.c_[0 * x, -gamma * (H.T @ w)].ravel()[free]
    joints = [(*pair, joint[0], np.tan(np.radians(joint[1])), True) for pair in pairs]
    # Scale lengths and forces consistently for meshes in MPa and metres.
    L = np.sqrt(w.sum() / len(cells))
    S = gamma * np.ptp(z)
    loads = f / (L * S)
    B = B[:, free] * L
    if material is not None:
        c, phi, ft = material
        if not 0 <= phi < 90 or min(c, ft) < 0:
            raise ValueError("Check rock strength")
    else:
        # In the unyielding limit, eliminate internal forces by projecting
        # equilibrium onto the three rigid modes of each uncut block.
        links = sp.csr_matrix(
            (np.ones(cells.size), (cells.ravel(), np.repeat(np.arange(len(cells)), 6))),
            shape=(len(nodes), len(cells)),
        )
        blocks, labels = sp.csgraph.connected_components(
            links @ links.T, directed=False
        )
        centers = np.stack(
            [np.bincount(labels, weights=q) / np.bincount(labels) for q in nodes.T],
            axis=1,
        )
        arms = (nodes - centers[labels]) / L
        dofs = np.arange(nodes.size)
        R = sp.csr_matrix(
            (
                np.c_[
                    np.ones(nodes.size), np.c_[-arms[:, 1], arms[:, 0]].ravel()
                ].ravel(),
                (
                    np.repeat(dofs, 2),
                    (
                        np.repeat(labels, 2)[:, None] * 3
                        + np.c_[dofs % 2, np.full(len(dofs), 2)]
                    ).ravel(),
                ),
            ),
            shape=(nodes.size, blocks * 3),
        )
        rhs = R[free].T @ loads

    def check(F):
        G, C, b = section_links(nodes, [], joints, [], F)
        if material is None:
            A = sp.hstack([R.T @ G, R[~free].T], format="csr")
            bound = sp.hstack([C, sp.csr_matrix((len(b), np.sum(~free)))])
            r = linprog(
                np.zeros(A.shape[1]),
                A_ub=bound,
                b_ub=b / (S * L),
                A_eq=A,
                b_eq=rhs,
                bounds=(None, None),
                method="highs",
            )
            if r.status == 2:
                return {"multiplier": 0.0}
            if not r.success:
                raise ArithmeticError(r.message)
            return {
                "multiplier": 1.0,
                "residual": max(
                    abs(A @ r.x - rhs).max(), (bound @ r.x - b / (S * L)).max()
                ),
            }
        r = solve_cones(
            B,
            w / L**2,
            c / (S * F),
            np.rad2deg(np.arctan(np.tan(np.deg2rad(phi)) / F)),
            0 * loads,
            loads,
            tension=ft / (S * F),
            reserve=True,
            interaction=(G[free], C, b / (L * S)),
            interface_margin=np.tile([weight / L for _, _, _, weight in pairs], 3),
        )
        return dict(r, reserve=r["multiplier"])

    return dict(
        reduction(check, tol, expand=True), triangles=len(cells), links=len(pairs)
    )
