"""Spatial rigid-block collapse on a T4 joint network. Tension-free point contacts."""

import numpy as np
from scipy import sparse as sp
from scipy.linalg import null_space
from scipy.spatial.transform import Rotation

from fem3d_limit import reduction
from fem3d_paths import split_network


def rigid_modes(points):
    """Map block translations and rotation rates to Cartesian point velocities."""
    points = np.asarray(points, float)
    G = np.tile(np.eye(3), (len(points), 1, 1))
    return np.concatenate((G, np.cross(points[:, None, :], G)), axis=2)


class BlockSystem:
    """Split at through-going joints and condense each intact piece to six modes.

    Internal crack tips with a path through intact material are welded. Forces
    act at triangle vertices with tributary areas, shared by both sides.
    Each side may have an independent finite rigid pose. Contact pairs are
    material points, so the model requires small relative tangential travel.
    """

    def __init__(self, mesh, faces):
        m, l, r = split_network(mesh, faces)
        graph = sp.csr_matrix(
            (
                np.ones(m.corners.size),
                (m.corners.ravel(), np.roll(m.corners, 1, axis=1).ravel()),
            ),
            shape=(len(m.xyz),) * 2,
        )
        n, block = sp.csgraph.connected_components(graph, directed=False)
        owner = block[m.corners[:, 0]]
        self.volume = np.bincount(owner, m.volume)
        self.center = np.stack(
            [np.bincount(owner, w * m.volume) / self.volume for w in m.points.T], axis=1
        )
        self.mesh = m
        self.block = block
        # Orient each facet out of its first block even for reentrant corners.
        live = block[l[:, 0]] != block[r[:, 0]]
        if not live.any():
            raise ValueError("No separated rigid blocks")
        left, right = l[live], r[live]
        flip = block[left[:, 0]] > block[right[:, 0]]
        left[flip], right[flip] = right[flip], left[flip]
        triangles = np.sort(
            m.corners[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3),
            axis=1,
        )
        width = len(m.xyz)

        def key(f):
            return np.sort(f.astype(np.int64), axis=1) @ np.array([width**2, width, 1])

        all_keys = key(triangles)
        lookup = all_keys.argsort()
        ids = lookup[np.searchsorted(all_keys[lookup], key(left))] // 4
        a, b, c = m.xyz[left].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal, axis=1) / 2
        normal /= 2 * area[:, None]
        normal[np.sum((m.points[ids] - a) * normal, axis=1) > 0] *= -1
        # Merge coincident coplanar contacts only. Retain corners on multiple planes.
        unique, first, index = np.unique(
            np.c_[left.ravel(), right.ravel(), np.repeat(normal.round(7), 3, axis=0)],
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        self.node = unique[:, :2].astype(int)
        self.pairs = block[self.node]
        self.normal = normal[first // 3]
        self.area = np.bincount(index.ravel(), np.repeat(area / 3, 3))
        self.rotation = Rotation.identity(n)
        self.shift = np.zeros_like(self.center)

    def move(self, translation, rotation):
        """Compose a global rotation vector (radians) about each current centroid."""
        a, b = np.asarray(translation, float), np.asarray(rotation, float)
        if (
            a.shape != self.center.shape
            or b.shape != a.shape
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("One translation and rotation vector per block")
        self.rotation = Rotation.from_rotvec(b) * self.rotation
        self.shift += a

    def geometry(self):
        p = self.block
        v = self.center + self.shift
        x = v[p] + self.rotation[p].apply(self.mesh.xyz - self.center[p])
        i, j = self.pairs.T
        n = self.rotation[i].apply(self.normal) + self.rotation[j].apply(self.normal)
        length = np.linalg.norm(n, axis=1)
        if np.min(length) < 1.0e-8:
            raise ValueError("Opposing normals have rotated out of contact")
        n /= length[:, None]
        a, b = x[self.node].transpose(1, 0, 2)
        return x, (a + b) * 0.5, n, np.sum((b - a) * n, axis=1)

    def capacity(self, fixed, forces, c, phi, *, moments=None, tol=0.01, gap=1.0e-8):
        """Bracket strength factor with force AND moment equilibrium per free mode.

        fixed is a boolean mask in split mesh order. forces and moments are
        total global vectors per block, taken at its displaced centroid.
        c and phi (degrees) are scalar or arrays per lumped contact.
        """
        import clarabel as cl

        x, points, normals, opening = self.geometry()
        centers = self.center + self.shift
        moments = (
            np.zeros_like(centers) if moments is None else np.asarray(moments, float)
        )
        forces = np.asarray(forces, float)
        fixed = np.asarray(fixed, bool)
        if (
            forces.shape != centers.shape
            or moments.shape != forces.shape
            or fixed.shape != x.shape
            or gap < 0
            or not np.isfinite([forces, moments]).all()
        ):
            raise ValueError("Check split restraints and applied loads")
        L = np.cbrt(self.volume.sum())
        bases = []
        for k, center in enumerate(centers):
            ids = np.flatnonzero((self.block == k) & fixed.any(1))
            J = rigid_modes((x[ids] - center) / L)[fixed[ids]]
            bases.append(null_space(J, rcond=1.0e-8))
        T = sp.block_diag(bases, format="csr")
        dead = T.T @ np.c_[forces, moments / L].ravel()
        scale = np.linalg.norm(dead)
        if not scale > 0:
            raise ValueError("No free loaded mode")
        keep = (opening <= gap) & np.array(
            [bool(bases[i].size or bases[j].size) for i, j in self.pairs]
        )
        m = int(keep.sum())
        if not m:
            raise ArithmeticError("No closed mobile contacts")
        area = self.area[keep]
        weights = area / area.sum()
        strength = np.broadcast_to(c, keep.shape)[keep]
        angle = np.broadcast_to(phi, keep.shape)[keep]
        if (
            np.any(strength < 0)
            or np.any((angle < 0) | (angle >= 90))
            or not np.isfinite([strength, angle]).all()
        ):
            raise ValueError("Invalid joint strength")
        n = normals[keep]
        u = np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)])
        u /= np.linalg.norm(u, axis=1)[:, None]
        basis = np.stack([n, u, np.cross(n, u)], axis=1)
        rows = np.arange(3 * m).reshape(m, 3, 1)

        def operator(labels):
            blocks = basis @ rigid_modes((points[keep] - centers[labels]) / L)
            ii, jj = np.broadcast_arrays(rows, labels[:, None, None] * 6 + np.arange(6))
            return (
                sp.csr_matrix(
                    (blocks.ravel(), (ii.ravel(), jj.ravel())),
                    shape=(3 * m, T.shape[0]),
                )
                @ T
            )

        i, j = self.pairs[keep].T
        eq = (operator(j) - operator(i)).T.tocsr()
        # Maximize common shear strength reserve. A negative reserve means
        # extra shear strength is required even with optimal redistribution.
        obj = np.r_[np.zeros(3 * m), -1.0]
        cones = [cl.ZeroConeT(len(dead)), cl.NonnegativeConeT(m)] + [
            cl.SecondOrderConeT(3) for _ in range(m)
        ]
        settings = cl.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        rhs = np.r_[
            -dead / scale,
            np.zeros(m),
            np.c_[strength * area / scale, np.zeros((m, 2))].ravel(),
        ]
        base = sp.vstack([eq, -sp.eye(3 * m, format="csr")[::3]])
        col = np.r_[np.zeros(base.shape[0]), np.c_[weights, np.zeros((m, 2))].ravel()]

        def check(F):
            d = np.full((m, 3), -float(F))
            d[:, 0] = -np.tan(np.radians(angle))
            A = sp.hstack(
                [sp.vstack([base, sp.diags(d.ravel())]), sp.csc_matrix(col[:, None])],
                format="csc",
            )
            r = cl.DefaultSolver(
                sp.csc_matrix((len(obj),) * 2), obj, A, rhs, cones, settings
            ).solve()
            if (
                str(r.status) not in ("Solved", "AlmostSolved")
                or max(r.r_prim, r.r_dual) > 1.0e-6
            ):
                raise ArithmeticError(f"Joint equilibrium: {r.status}")
            f = np.asarray(r.x[:-1])
            residual = np.linalg.norm(eq @ f + dead / scale)
            if residual > 1.0e-6:
                raise ArithmeticError("Unbalanced joint reactions")
            mode = (T @ np.array(r.z[: len(dead)])).reshape(-1, 6)
            mode[:, 3:] /= L
            return {
                "reserve": r.x[-1] + 1.0e-8,
                "contact_force": np.einsum("nji,nj->ni", basis, f.reshape(m, 3))
                * scale,
                "closed": np.flatnonzero(keep),
                "mode": mode,
                "residual": residual,
            }

        return reduction(check, tol, expand=True)
