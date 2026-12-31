"""Shared solid FEM operators. Engineering shear order is xy, yz, zx."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

I = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
A = [0, 1, 2, 0, 1, 2]
B = [0, 1, 2, 1, 2, 0]


def _tied_dofs(lock, ties, message):
    """Return each full DOF's representative, validating disjoint free groups."""
    mapping = np.arange(lock.size)
    used = set()
    for group in ties:
        ids = np.asarray(group)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(ids) < 2
            or ids.min() < 0
            or ids.max() >= lock.size
            or lock.ravel()[ids].any()
            or len(set(ids)) != len(ids)
            or used.intersection(ids)
        ):
            raise ValueError(message)
        used.update(ids)
        mapping[ids] = ids[0]
    return mapping


def constraint_projection(lock, ties, message, *, reduced=False):
    """Expand tied unknowns onto all displacement rows or only free pressure rows."""
    mapping = _tied_dofs(lock, ties, message)
    free = np.flatnonzero(~lock.ravel())
    labels, index = np.unique(mapping[free], return_inverse=True)
    rows = np.arange(len(free)) if reduced else free
    size = len(free) if reduced else lock.size
    matrix = csr_matrix((np.ones(len(free)), (rows, index)), shape=(size, len(labels)))
    return matrix, mapping


def tie_projection(lock, ties):
    """Map independent increments to free DOFs, summing tied reactions by transpose."""
    projection, _ = constraint_projection(
        lock, ties, "Ties need distinct, disjoint free degrees of freedom."
    )
    return projection


def tensor(stress):
    t = np.zeros((*stress.shape[:-1], 3, 3))
    t[..., A, B] = t[..., B, A] = stress
    return t


def constitutive(trial, D, law):
    """Spectral return using the existing three-principal-stress failure surfaces."""
    values, axes = np.linalg.eigh(tensor(trial))
    x, V = values[:, ::-1], axes[:, :, ::-1]
    a, b, k = law.envelope(x[:, 0], slice(None))
    ids = np.flatnonzero(
        (a * x[:, 0] - b * x[:, 2] > k + 1e-8) | (x[:, 0] > law.cut + 1e-8)
    )
    dl = np.zeros(len(x))
    if not len(ids):
        return trial, D, dl
    x, V = x[ids], V[ids]
    y, J, dl[ids] = law._principal(x, ids, True)
    VT = V.transpose(0, 2, 1)
    trial[ids] = ((V * y[:, None, :]) @ VT)[:, A, B]
    dx = x[:, :, None] - x[:, None, :]
    dy = y[:, :, None] - y[:, None, :]
    same = abs(dx) < 1e-10 * (1 + abs(x).max(1)[:, None, None])
    ratio = np.divide(
        dy, dx, out=J.diagonal(axis1=1, axis2=2)[:, :, None] - J, where=~same
    )
    tangent = D.copy()
    for col in range(6):
        t = VT @ tensor(D[ids, :, col]) @ V
        u = ratio * t
        u[:, range(3), range(3)] = np.einsum(
            "nij,nj->ni", J, t.diagonal(axis1=1, axis2=2)
        )
        tangent[ids, :, col] = (V @ u @ VT)[:, A, B]
    return trial, tangent, dl


def substep_return(stress, increment, D, law, count, compliance=None):
    """Integrate a straight strain path. Chain all local derivatives back to the global increment."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("Require at least one constitutive substep")
    elastic = np.einsum("nij,nj->ni", D, increment / count)
    if count == 1:
        return constitutive(stress + elastic, D, law)
    if compliance is None:
        compliance = np.linalg.inv(D)
    total = np.zeros(len(stress))
    derivative = np.zeros_like(D)
    for _ in range(count):
        stress, J, plastic = constitutive(stress + elastic, D, law)
        # J maps strain to stress, J @ compliance maps trial stress to returned stress.
        derivative = J / count + J @ (compliance @ derivative)
        total += plastic
    return stress, derivative, total


def factor(K, *, ordering="COLAMD"):
    try:
        lu = splu(K.tocsc(), permc_spec=ordering)
    except RuntimeError as exc:
        raise ArithmeticError(
            "Singular system. Check connectivity and restraints."
        ) from exc
    piv = abs(lu.U.diagonal())
    if len(piv) and piv.min() < 1.0e-14 * piv.max():
        raise ArithmeticError(
            "Ill-conditioned system. Check units, restraints and material stiffness."
        )
    return lu.solve
