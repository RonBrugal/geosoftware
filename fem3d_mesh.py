"""Straight-sided three-dimensional tetrahedra. z is elevation."""

from itertools import combinations
from math import factorial

import numpy as np
from scipy.sparse import coo_matrix

EDGES = np.array(list(combinations(range(4), 2)))
PAIRS = ((0, 1), (1, 2), (2, 0))


def assemble(a, rows, cols, shape):
    i = np.broadcast_to(rows[:, :, None], a.shape)
    j = np.broadcast_to(cols[:, None, :], a.shape)
    k = coo_matrix((a.ravel(), (i.ravel(), j.ravel())), shape=shape).tocsr()
    k.eliminate_zeros()
    return k


def mass_shape(order):
    # Exact unit-volume integral of products of barycentric monomials.
    terms = [[(1, (i,))] for i in range(4)]
    if order == 2:
        terms = [[(2, (i, i)), (-1, (i,))] for i in range(4)] + [
            [(4, (i, j))] for i, j in EDGES
        ]

    def integral(t):
        return (
            6
            * np.prod([factorial(t.count(i)) for i in range(4)])
            / factorial(3 + len(t))
        )

    return np.array(
        [
            [sum(a * b * integral(i + j) for a, i in u for b, j in v) for v in terms]
            for u in terms
        ]
    )


def axis(x):
    v = np.asarray(x, float)
    if v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all() or np.any(np.diff(v) <= 0):
        raise ValueError("Provide increasing, finite axis stations.")
    return v


class Mesh:
    """Input is corner coordinates and four indices per cell. Shared midsides are generated."""

    def __init__(self, xyz, cells, order=2, *, cubic_rule=False):
        p = np.asarray(xyz, float)
        c = np.asarray(cells)
        if (
            (cubic_rule and order != 2)
            or order not in (1, 2)
            or p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or c.ndim != 2
            or c.shape[1] != 4
            or not len(c)
            or c.dtype.kind not in "iu"
            or c.max() >= len(p)
            or c.min() < 0
            or len(np.unique(c)) != len(p)
            or len(np.unique(np.sort(c, axis=1), axis=0)) != len(c)
        ):
            raise ValueError(
                "Invalid tetrahedral mesh, unused nodes or duplicate cells."
            )
        self.order = order
        self.vertices = p.copy()
        self.corners = c = c.astype(int)
        d = p[c[:, 1:]] - p[c[:, :1]]
        det = np.linalg.det(d)
        if np.any(abs(det) < 1e-12 * np.linalg.norm(d, axis=(1, 2)) ** 3) or np.any(
            det == 0
        ):
            raise ValueError("Degenerate tetrahedron.")
        self.volume = abs(det) / 6
        g = np.linalg.inv(d).transpose(0, 2, 1)
        self.grad = g = np.concatenate([-g.sum(1, keepdims=True), g], axis=1)
        self.xyz = p.copy()
        self.cells = c
        self.mid = {}
        self.L = np.full((1, 4), 0.25)
        if order == 2:
            edges, ix = np.unique(
                np.sort(c[:, EDGES].reshape(-1, 2)), axis=0, return_inverse=True
            )
            self.mid = {tuple(e): len(p) + i for i, e in enumerate(edges)}
            self.xyz = np.vstack((p, p[edges].mean(1)))
            self.cells = np.column_stack((c, len(p) + ix.reshape(-1, 6)))
            b = (5 - np.sqrt(5)) / 20
            self.L = np.eye(4) * (1 - 4 * b) + b
            if cubic_rule:
                # Two symmetric four-point orbits with equal positive weights.
                # Averaged t^2 = 1/5 and t^3 = 1/15 integrate all cubics.
                self.L = np.vstack(
                    [
                        0.25 + t * (np.eye(4) - 0.25)
                        for t in (0.5481728219499559, -0.3154465997208117)
                    ]
                )
        self.dofs = (3 * self.cells[:, :, None] + np.arange(3)).reshape(len(c), -1)
        self.ndof = 3 * len(self.xyz)
        self.weights = np.repeat(self.volume / len(self.L), len(self.L))
        self.points = (self.L @ p[c]).reshape(-1, 3)
        self.B = self._strain(g)
        self.faces, self.owner = self.skin()

    def _strain(self, g):
        if self.order == 2:
            i, j = EDGES.T
            v = self.L[None, :, :, None]
            g = g[:, None, :, :]
            g = np.concatenate(
                (
                    (4 * v - 1) * g,
                    4 * (v[:, :, i] * g[:, :, j] + v[:, :, j] * g[:, :, i]),
                ),
                axis=2,
            )
        g = g.reshape(-1, self.cells.shape[1], 3)
        B = np.zeros((len(g), 6, self.dofs.shape[1]))
        for i in range(3):
            B[:, i, i::3] = g[:, :, i]
        for k, (i, j) in enumerate(PAIRS, 3):
            B[:, k, i::3] = g[:, :, j]
            B[:, k, j::3] = g[:, :, i]
        return B

    @classmethod
    def sweep(cls, xz, triangles, y, order=2):
        """Split each prism consistently across shared quadrilateral faces."""
        y = axis(y)
        xz = np.asarray(xz, float)
        tri = np.asarray(triangles)
        if xz.ndim != 2 or xz.shape[1] != 2 or not np.isfinite(xz).all():
            raise ValueError("Provide finite section coordinates (x, z).")
        n = len(xz)
        if (
            tri.ndim != 2
            or not len(tri)
            or tri.shape[1] != 3
            or tri.dtype.kind not in "iu"
            or tri.min() < 0
            or tri.max() >= n
        ):
            raise ValueError("Invalid section triangles.")
        xyz = np.vstack(
            [np.column_stack((xz[:, 0], np.full(n, t), xz[:, 1])) for t in y]
        )
        a, b, c = np.sort(tri.astype(int), axis=1).T
        cells = (
            np.stack(
                ([a, b, c, c + n], [a, b, b + n, c + n], [a, a + n, b + n, c + n]),
                axis=-1,
            )
            .transpose(1, 2, 0)
            .reshape(-1, 4)
        )
        mesh = cls(xyz, np.vstack([cells + k * n for k in range(len(y) - 1)]), order)
        mesh.parent = np.tile(np.repeat(np.arange(len(tri)), 3), len(y) - 1)
        return mesh

    @classmethod
    def crossed(cls, x, y, z, order=2):
        """Sweep a symmetric four-triangle fan per x-z rectangle.

        Removes the single preferred diagonal of a box grid. Keep all load
        breakpoints in x and layer elevations in z for contact alignment.
        """
        x, z = axis(x), axis(z)
        points = [(a, b) for a in x for b in z]
        cells = []
        for i in range(len(x) - 1):
            for j in range(len(z) - 1):
                a = i * len(z) + j
                b = a + len(z)
                center = len(points)
                points.append(((x[i] + x[i + 1]) / 2, (z[j] + z[j + 1]) / 2))
                cells.extend(
                    [
                        [a, b, center],
                        [b, b + 1, center],
                        [b + 1, a + 1, center],
                        [a + 1, a, center],
                    ]
                )
        return cls.sweep(points, cells, y, order)

    @classmethod
    def box(cls, x, y, z, order=2, *, alternating=False):
        """Sweep a structured section with uniform or checkerboard diagonals."""
        x, z = axis(x), axis(z)
        nodes = np.array([(i, k) for i in x for k in z])
        m = len(z)
        ids = np.arange(len(nodes)).reshape(-1, m)[:-1, :-1].ravel()
        if alternating:
            flip = (ids // m + ids % m) % 2 == 1
            a, b, c, d = ids, ids + m, ids + m + 1, ids + 1
            left = np.where(flip, b, a)
            right = np.where(flip, d, c)
            return cls.sweep(
                nodes,
                np.vstack(
                    (
                        np.c_[left, np.where(flip, c, b), right],
                        np.c_[left, np.where(flip, a, d), right],
                    )
                ),
                y,
                order,
            )
        return cls.sweep(
            nodes,
            np.vstack(
                (
                    np.column_stack((ids, ids + m, ids + m + 1)),
                    np.column_stack((ids, ids + 1, ids + m + 1)),
                )
            ),
            y,
            order,
        )

    def skin(self, active=None):
        ix = np.arange(len(self.cells)) if active is None else np.flatnonzero(active)
        f = np.sort(self.corners[ix][:, list(combinations(range(4), 3))].reshape(-1, 3))
        faces, first, count = np.unique(
            f, axis=0, return_index=True, return_counts=True
        )
        if np.any(count > 2):
            raise ValueError("Non-manifold tetrahedral mesh.")
        return faces[count == 1], ix[first[count == 1] // 4]

    def split_plane(
        self, axis, value, *, kn, kt, mu, integrated=False, sliding=False, **options
    ):
        """Split an existing planar internal mesh boundary, pairing both sides for contact.
        Return a new mesh and Contacts. Rebuild boundary masks after splitting.
        """
        from fem3d_analysis import Contacts

        if axis not in (0, 1, 2):
            raise ValueError("Choose a coordinate axis.")
        distance = self.vertices[:, axis] - value
        d = distance[self.corners]
        if np.any((d.min(1) < 0) & (d.max(1) > 0)):
            raise ValueError("Mesh must already conform to the contact plane.")
        side = d.max(1) > 0
        f, _ = self.skin(side)
        f = f[(distance[f] == 0).all(1)]
        other, _ = self.skin(~side)
        other = other[(distance[other] == 0).all(1)]
        if not len(f) or not np.array_equal(f, other):
            raise ValueError("Require matching internal faces on both sides.")
        ids = np.unique(f)
        mapping = np.arange(len(distance))
        mapping[ids] = len(distance) + np.arange(len(ids))
        c = self.corners.copy()
        c[side] = mapping[c[side]]
        m = Mesh(np.vstack([self.vertices, self.vertices[ids]]), c, self.order)
        left, right = m.face_nodes(f), m.face_nodes(mapping[f])
        a, b, c = self.vertices[f].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        if integrated or sliding:
            from fem3d_extensions import SurfaceJoint

            return m, SurfaceJoint(
                m, left, right, axis, area, kn, kt, mu, sliding=sliding, **options
            )
        pairs, idx = np.unique(
            np.column_stack([left.ravel(), right.ravel()]), axis=0, return_inverse=True
        )
        weights = np.bincount(
            idx.ravel(), np.repeat(area / left.shape[1], left.shape[1])
        )
        return m, Contacts(pairs, np.eye(3)[axis], weights, kn, kt, mu, **options)

    def plane(self, dim, value):
        return np.flatnonzero(np.isclose(self.xyz[:, dim], value, atol=1e-9, rtol=0))

    def face_nodes(self, faces):
        if self.order == 1:
            return faces
        return np.column_stack(
            [
                faces,
                [
                    [self.mid[tuple(sorted((a, b)))] for a, b in combinations(t, 2)]
                    for t in faces
                ],
            ]
        )

    def water_load(self, mask, level, gamma=9.81):
        """Inward hydrostatic traction on the submerged part of T4/T10 faces.

        level is an elevation or an elevation at each corner node, interpolated
        linearly within each face. Integrate pressure times the original shape
        functions over the clipped polygon using a cubic triangle rule.
        """
        mask = np.asarray(mask)
        head = np.broadcast_to(level, (len(self.vertices),)) - self.vertices[:, 2]
        if (
            mask.dtype.kind != "b"
            or mask.shape != (len(self.faces),)
            or not np.isfinite(head).all()
            or not 0 < gamma < np.inf
        ):
            raise ValueError("Check boundary mask, level and unit weight")
        force = np.zeros_like(self.xyz)
        rule = np.vstack([np.ones(3) / 3, np.eye(3) * 0.4 + 0.2])
        w = np.array([-27, 25, 25, 25]) / 48
        for face in np.flatnonzero(mask):
            ids = self.faces[face]
            h = head[ids]
            if h.max() <= 0:
                continue
            polygon = []
            for j, v in enumerate(np.eye(3)):
                u = np.eye(3)[j - 1]
                if h[j - 1] * h[j] < 0:
                    polygon.append(u + (v - u) * h[j - 1] / (h[j - 1] - h[j]))
                if h[j] >= 0:
                    polygon.append(v)
            nodes = self.face_nodes(ids[None])[0]
            for j in range(2, len(polygon)):
                sub = np.array([polygon[0], polygon[j - 1], polygon[j]])
                a, b, c = sub @ self.vertices[ids]
                normal = np.cross(b - a, c - a) / 2
                owner = self.vertices[self.corners[self.owner[face]]].mean(0)
                if normal @ (owner - a) < 0:
                    normal = -normal
                L = rule @ sub
                N = (
                    L
                    if self.order == 1
                    else np.c_[L * (2 * L - 1), 4 * L[:, [0, 0, 1]] * L[:, [1, 2, 2]]]
                )
                force[nodes] += gamma * np.outer((w * (L @ h)) @ N, normal)
        return force

    def traction(self, mask, vector, *, projected=False, faces=None):
        """Uniform force per actual face area, or per horizontal projected area."""
        vector = np.asarray(vector, float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("Provide three finite traction components.")
        f = (self.faces if faces is None else faces)[mask]
        if not len(f):
            raise ValueError("No loaded boundary triangles.")
        a, b, c = self.vertices[f].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area = (abs(normal[:, 2]) if projected else np.linalg.norm(normal, axis=1)) / 2
        # The quadratic face has zero integrated corner weights.
        ids = self.face_nodes(f)[:, -3:]
        out = np.zeros_like(self.xyz)
        np.add.at(out, ids, area[:, None, None] * vector / 3)
        return out
