"""Linear 3D structures. Static condensation of rotations and embedded pile motion."""

import itertools

import numpy as np
from scipy.sparse import coo_matrix


def frame(a, b, EA, EI, GJ):
    """Prismatic Euler-Bernoulli beam with equal bending stiffness about both axes."""
    L = np.linalg.norm(b - a)
    if min(L, EA, EI, GJ) <= 0:
        raise ValueError("Check member geometry and rigidities.")
    x = (b - a) / L
    y = np.cross(x, np.eye(3)[np.argmin(abs(x))])
    y /= np.linalg.norm(y)
    T = np.kron(np.eye(4), np.stack([x, y, np.cross(x, y)]))
    k = np.zeros((12, 12))
    for i, v in ((0, EA), (3, GJ)):
        k[np.ix_([i, i + 6], [i, i + 6])] = v / L * np.array([[1, -1], [-1, 1]])
    for ix, h in (([1, 5, 7, 11], L), ([2, 4, 8, 10], -L)):
        k[np.ix_(ix, ix)] = (
            EI
            / L**3
            * np.array(
                [
                    [12, 6 * h, -12, 6 * h],
                    [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                    [-12, -6 * h, 12, -6 * h],
                    [6 * h, 2 * h * h, -6 * h, 4 * h * h],
                ]
            )
        )
    return T.T @ k @ T


def shell(points, E, nu, t, membrane=True, thin=False):
    """Flat three-node Reissner-Mindlin triangle with edge-sampled transverse shear."""
    a, b, c = points
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n) / 2
    if area <= 0 or min(E, t) <= 0 or not -1 < nu < 0.5:
        raise ValueError("Invalid shell triangle.")
    x = (b - a) / np.linalg.norm(b - a)
    n /= 2 * area
    R = np.stack([x, np.cross(n, x), n])
    T = np.kron(np.eye(6), R)
    xy = (points - a) @ R[:2].T
    dx, dy = np.linalg.inv(np.column_stack([np.ones(3), xy]))[1:]
    C = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    B = np.zeros((3, 18))
    B[0, 0::6], B[1, 1::6] = dx, dy
    B[2, 0::6], B[2, 1::6] = dy, dx
    H = np.zeros_like(B)
    H[:, 4::6] = B[:, 0::6]
    H[:, 3::6] = -B[:, 1::6]
    Q = np.zeros_like(B)
    for i in range(3):
        j = (i + 1) % 3
        u, v = xy[j] - xy[i]
        Q[i, 6 * j + 2] = 1
        Q[i, 6 * i + 2] = -1
        for k in (i, j):
            Q[i, 6 * k + 3] = -v / 2
            Q[i, 6 * k + 4] = u / 2
    if thin:
        # Discrete Kirchhoff triangle. Quadratic slopes interpolate nodal
        # rotations. Hermite edge slopes enforce zero midpoint shear.
        K = t * membrane * B.T @ C @ B
        edge = np.roll(xy, -1, axis=0) - xy
        corr = -1.5 * edge[:, :, None] * Q[:, None, :] / (edge**2).sum(1)[:, None, None]
        for L in np.eye(3) / 2 + 1 / 6:
            grad = np.array([dx, dy]).T
            g = 4 * (
                L[:, None] * np.roll(grad, -1, axis=0) + np.roll(L, -1)[:, None] * grad
            )
            D = np.einsum("ia,ibj->abj", g, corr)
            curvature = H + np.stack([D[0, 0], D[1, 1], D[0, 1] + D[1, 0]])
            K += t**3 / 36 * curvature.T @ C @ curvature
        return area * T.T @ K @ T
    # Reconstruct the shear vector from the two incident edge projections at each vertex.
    shear = np.zeros((18, 18))
    for i in range(3):
        ix = [i - 1, i]
        S = np.linalg.solve((np.roll(xy, -1, axis=0) - xy)[ix], Q[ix])
        shear += S.T @ S / 3
    K = area * (
        t * membrane * B.T @ C @ B
        + t**3 / 12 * H.T @ C @ H
        + 5 / 6 * t * E / (2 * (1 + nu)) * shear
    )
    return T.T @ K @ T


class Structure:
    """Small assemblies of frames, flat shells, plates and spring-connected embedded beams."""

    def __init__(self):
        self.elements = []
        self.piles = []

    def beam(self, i, j, EA, EI, GJ):
        self.elements.append(((i, j), frame, (EA, EI, GJ)))
        return self

    def shell(self, ids, E, nu, t, *, membrane=True, thin=False):
        self.elements.append((tuple(ids), shell, (E, nu, t, membrane, thin)))
        return self

    def pile(self, ids, EA, EI, GJ, shaft, lateral, tip):
        """Head bonded to soil node. Distributed elastic shaft/lateral springs per length and toe spring."""
        if len(ids) < 2 or min(shaft, lateral, tip) < 0 or lateral == 0:
            raise ValueError("Check pile springs.")
        self.piles.append((tuple(ids), EA, EI, GJ, shaft, lateral, tip))
        return self

    def condense(self, m):
        nodes = sorted({i for ids, *_ in self.elements + self.piles for i in ids})
        if not nodes or min(nodes) < 0 or max(nodes) >= len(m.xyz):
            raise ValueError("Invalid structure nodes.")
        self.nodes = np.asarray(nodes)
        n = len(nodes)
        dim = 6 * (n + sum(len(p[0]) for p in self.piles))
        if dim > 2400:
            raise ValueError("Reduce structure size for dense condensation.")
        K = np.zeros((dim, dim))
        self.members = []

        def add(ix, k):
            K[np.ix_(ix, ix)] += k
            self.members.append((ix, k))

        for ids, kind, args in self.elements:
            p = m.xyz[list(ids)]
            ix = np.concatenate([np.arange(6) + 6 * nodes.index(i) for i in ids])
            add(ix, kind(*p, *args) if kind is frame else kind(p, *args))
        start = 6 * n
        for ids, EA, EI, GJ, ks, kl, kb in self.piles:
            p = m.xyz[list(ids)]
            dofs = start + np.arange(6 * len(ids)).reshape(-1, 6)
            dofs[0, :3] = np.arange(3) + 6 * nodes.index(ids[0])
            for j, (a, b) in enumerate(itertools.pairwise(p)):
                add(dofs[j : j + 2].ravel(), frame(a, b, EA, EI, GJ))
                L = np.linalg.norm(b - a)
                nn = np.outer(b - a, b - a) / L**2
                for i in (j, j + 1):
                    if i == 0:
                        continue
                    k = L / 2 * (kl * np.eye(3) + (ks - kl) * nn)
                    if i == len(ids) - 1:
                        k += kb * nn
                    ix = np.r_[dofs[i, :3], 6 * nodes.index(ids[i]) + np.arange(3)]
                    add(ix, np.block([[k, -k], [-k, k]]))
            start += 6 * len(ids)
        a = (6 * np.arange(n)[:, None] + np.arange(3)).ravel()
        self.ids = (3 * self.nodes[:, None] + np.arange(3)).ravel()
        b = np.setdiff1d(np.arange(dim), a)
        T = np.zeros((dim, len(a)))
        T[a] = np.eye(len(a))
        # Drilling rotations and the rigid twist of an uncapped pile have zero energy.
        T[b] = (
            -np.linalg.pinv(K[np.ix_(b, b)], hermitian=True, rcond=1e-12)
            @ K[np.ix_(b, a)]
        )
        self.T = T
        out = T.T @ K @ T
        i, j = np.nonzero(out)
        return coo_matrix(
            (out[i, j], (self.ids[i], self.ids[j])), shape=(m.ndof, m.ndof)
        ).tocsr()

    def forces(self, displacement):
        u = self.T @ np.asarray(displacement).ravel()[self.ids]
        return [k @ u[ix] for ix, k in self.members]


def flexure(length, EI, mass, n, *, shear=None, cantilever=False):
    """Uniform beam or unit-width plate strip, consistent translational mass.
    Return full bending stiffness, mass and free DOFs in (deflection, slope) order.
    """
    from fem3d_mesh import assemble

    if n < 1 or min(length, EI, mass) <= 0 or (shear is not None and shear <= 0):
        raise ValueError("Invalid flexural member.")
    h = length / n
    k = frame(np.zeros(3), np.array([h, 0, 0]), 1, EI, 1)
    ix = [1, 5, 7, 11]
    k = k[np.ix_(ix, ix)]
    if shear is not None:
        phi = 12 * EI / (shear * h * h)
        rot = np.array([0, 1, 0, -1])
        k = (k + phi * EI / h * np.outer(rot, rot)) / (1 + phi)
    m = (
        mass
        * h
        / 420
        * np.array(
            [
                [156, 22 * h, 54, -13 * h],
                [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                [54, 13 * h, 156, -22 * h],
                [-13 * h, -3 * h * h, -22 * h, 4 * h * h],
            ]
        )
    )
    ids = 2 * np.arange(n)[:, None] + np.arange(4)
    size = 2 * n + 2

    def build(a):
        return assemble(np.broadcast_to(a, (n, 4, 4)), ids, ids, (size, size))

    return (
        build(k),
        build(m),
        np.setdiff1d(np.arange(size), [0, 1 if cantilever else 2 * n]),
    )
