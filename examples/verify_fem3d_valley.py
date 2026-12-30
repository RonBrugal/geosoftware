"""3D 1 reconstructed valley. T10, centroid pressure, loaded submerged faces."""

import numpy as np

from examples.verify_fem3d_volumes import valley
from fem3d import Mesh, Solid
from fem3d_limit import strength_reduction


def run(mode, *, domain=None):
    linear, p, top, tag = valley(strength=True) if domain is None else domain
    m = Mesh(linear.vertices, linear.corners, 2)
    X, Y, Z = m.xyz.T
    fixed = np.c_[
        (X == 0) | (X == X.max()) | (Z == 70),
        (Y == 0) | (Y == 225) | (Z == 70),
        Z == 70,
    ]
    s = Solid(m, 50000, 0.3, gamma=np.array([18.15, 21.58, 18.15, 18.15])[tag])
    load = s.gravity()
    f = linear.faces[top]
    a, b, c = m.vertices[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a) / 2
    n *= np.sign((n * (a - linear.points[linear.owner[top]])).sum(1))[:, None]
    # Integrate linear pressure times quadratic shape functions exactly.
    L = np.vstack([np.ones(3) / 3, np.eye(3) * 0.4 + 0.2])
    w = np.array([-27, 25, 25, 25]) / 48
    N = np.c_[L * (2 * L - 1), 4 * L[:, [0, 0, 1]] * L[:, [1, 2, 2]]]
    force = ((p[f] @ L.T) * w) @ N
    np.add.at(load, m.face_nodes(f), -force[:, :, None] * n[:, None, :])
    opts = (
        {"pressure": p[m.corners].mean(1)} if mode == "cell" else {"nodal_pressure": p}
    )
    drained = mode == "linear drained"
    result = strength_reduction(
        m,
        fixed,
        np.array([35 if drained else 70, 150, 35, 10])[tag],
        np.array([35 if drained else 0, 45, 15, 35])[tag],
        load,
        margin=True,
        retry_scaling=True,
        tol=0.015,
        **opts,
    )
    geo = (result["lower"] + result["upper"]) / 2
    row = [
        mode,
        len(tag),
        result["lower"],
        result["upper"],
        geo,
        1.34,
        100 * (geo / 1.34 - 1),
        result["stable"]["residual"],
    ]
    return row if domain is None else (row, result["unstable"]["strain"])


def refined(levels=3):
    """Hold geometry, strengths and the continuous pressure field fixed.
    Subdivide cells based on the integrated norm of the failure strain rate.
    """
    from fem3d_limit import refine_tetrahedra

    linear, p, top, tag = valley(strength=True)
    for level in range(levels):
        row, rate = run("linear", domain=(linear, p, top, tag))
        yield [level, *row]
        if level + 1 == levels:
            break
        score = np.linalg.norm(rate.reshape(len(tag), -1), axis=1) * linear.volume
        child, ids = refine_tetrahedra(linear, score, 0.12)
        tag = tag[ids]
        # Interpolate pressure from the parent so subdivision does not
        # also change the water table or the integrated external force.
        corner = linear.corners[ids, 0]
        delta = child.vertices[child.corners] - linear.vertices[corner, None, :]
        grad = np.einsum("eij,ei->ej", linear.grad, p[linear.corners])
        h = p[corner, None] + np.einsum("eij,ej->ei", delta, grad[ids])
        p = np.empty(len(child.vertices))
        p[child.corners] = h
        if not np.allclose(h, p[child.corners], atol=1.0e-8):
            raise ArithmeticError("Pressure field discontinuity")
        linear = child
        X, Y, Z = linear.vertices.T
        # Sloping exterior and the flat crest. Exclude the vertical sides.
        f = linear.faces
        top = (
            (Z[f] > 70).all(1) & (np.ptp(X[f], axis=1) > 0) & (np.ptp(Y[f], axis=1) > 0)
        )


if __name__ == "__main__":
    print("mode,cells,lower,upper,geo,reference,difference_pct,residual")
    for mode in ["linear", "linear drained", "cell"]:
        print(*run(mode), sep=",", flush=True)
