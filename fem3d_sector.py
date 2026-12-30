"""Cyclic symmetry for radial and vertical waves in a thin T4 sector."""

import numpy as np
from scipy.sparse import csr_matrix

from fem3d_mesh import Mesh


def sector(radius, z, angle=np.pi / 90):
    """Return mesh and radial/vertical constraint matrix. No torsion.

    Use a single angular cell with identical radial and axial motion on
    the two faces. Chord geometry converges as angle tends to zero.
    """
    if radius[0] != 0 or not 0 < angle < np.pi / 2:
        raise ValueError("Require axis at radius zero and an acute sector")
    raw = Mesh.box(radius, [0, angle], z, 1)
    r, t, h = raw.vertices.T
    xyz = np.c_[r * np.cos(t), r * np.sin(t), h]
    pts, index, inv = np.unique(xyz, axis=0, return_index=True, return_inverse=True)
    cells = inv.ravel()[raw.corners]
    mesh = Mesh(pts, cells[(np.diff(np.sort(cells, axis=1), axis=1) > 0).all(1)], 1)
    r, t, h = r[index], t[index], h[index]
    _, ids = np.unique(np.c_[r, h], axis=0, return_inverse=True)
    ids = ids.ravel()
    col = np.c_[2 * ids, 2 * ids, 2 * ids + 1].ravel()
    values = np.c_[np.cos(t) * (r != 0), np.sin(t) * (r != 0), np.ones_like(h)].ravel()
    active = values != 0
    _, cols = np.unique(col[active], return_inverse=True)
    P = csr_matrix(
        (values[active], (np.flatnonzero(active), cols)),
        shape=(mesh.ndof, len(np.unique(cols))),
    )
    return mesh, P
