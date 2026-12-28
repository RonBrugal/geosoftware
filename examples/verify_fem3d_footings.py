"""Footing load paths. Last converged reaction is not an ultimate resistance."""

import numpy as np

from fem3d import Mesh, Solid


def path(case):
    plaxis = case == "PLAXIS Circular"
    strip = case == "RS3 Stress 4"
    a = 1 if plaxis else 3
    radius = a * np.array([0, 0.333333, 0.666667, 1, 1.25, 1.6, 2.4, 3.5, 5])
    depth = (
        np.array([0, 0.2, 0.5, 1, 1.6, 2.5, 4])
        if plaxis
        else np.array([0, 0.5, 1, 2, 3, 5, 9, 16, 30])
    )
    # Thin sector with a small inner cutoff. Project every node of a given
    # reference radius and elevation to common radial and vertical increments.
    from scipy.sparse import csr_matrix

    from fem3d_extensions import annulus

    angle = 0.06
    if not strip:
        radius[0] = 0.001 * a
    m = (
        Mesh.box(radius, [0, 1], -depth[::-1], 2)
        if strip
        else annulus(radius, -depth[::-1], 2, order=2, angle=angle)
    )
    x, y, z = m.xyz.T
    R = x.copy() if strip else np.hypot(x, y)
    if not strip:
        R[len(m.vertices) :] = np.array([(R[i] + R[j]) / 2 for i, j in m.mid])
    footprint = (R <= a + 1e-8) & (z == 0)
    fixed = np.zeros_like(m.xyz, bool)
    fixed[z == z.min()] = True
    fixed[footprint, 2] = True
    rows, cols, vals = [], [], []
    groups = {}
    for i, (r, h) in enumerate(zip(R, z)):
        for j, weight in enumerate([1, 0, 1] if strip else [x[i] / r, y[i] / r, 1]):
            if (
                fixed[i, j]
                or weight == 0
                or (j != 2 and (np.isclose(r, radius[0]) or np.isclose(r, radius[-1])))
            ):
                continue
            key = (round(r, 8), h, j == 2)
            rows.append(3 * i + j)
            cols.append(groups.setdefault(key, len(groups)))
            vals.append(weight)
    P = csr_matrix((vals, (rows, cols)), shape=(m.ndof, len(groups)))
    phi = 30 if plaxis else (0 if strip else 20)
    s = Solid(
        m,
        2400 if plaxis else 250000,
        0.2,
        gamma=16 if plaxis else 0,
        strength={
            "c": 1.6 if plaxis else 100,
            "phi": phi,
            "dilation": phi,
            "tension": 1e6,
        },
    )
    initial = (
        (16 * m.points[:, 2, None]) * np.array([0.5, 0.5, 1, 0, 0, 0])
        if plaxis
        else None
    )
    f = s.gravity()
    u = np.zeros_like(f)
    last = None
    for movement in np.geomspace(0.0002, 0.5 if plaxis else 0.3, 24):
        u[footprint, 2] = -movement
        try:
            r = s.solve(
                f,
                fixed,
                initial=initial,
                previous=last,
                prescribed=u,
                projection=P,
                backtrack=True,
                tol=1e-5,
                max_iter=30,
            )
        except ArithmeticError as exc:
            print(case, "stopped at", movement, exc, flush=True)
            break
        q = -r.reaction[footprint, 2].sum() / (
            a if strip else a * a * np.sin(angle / 2)
        )
        print(case, movement, q, flush=True)
        initial = None
        last = r


if __name__ == "__main__":
    for name in ("PLAXIS Circular", "RS3 Stress 4", "RS3 Stress 5"):
        path(name)
