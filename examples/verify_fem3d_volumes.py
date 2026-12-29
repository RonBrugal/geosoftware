"""Gravity equilibrium on extruded RS3 profiles. Elastic screening only."""

import itertools
import sys

import numpy as np
import triangle

from examples.verify_fem3d_limits import profiles
from examples.verify_fem3d_terrain import dams
from fem3d import Mesh, Solid


def prismatic(
    span,
    surface,
    materials,
    base=0,
    layers=(),
    water=None,
    gw=9.81,
    load=None,
    kh=0,
    kv=0,
):
    a, b = surface[0][0], surface[-1][0]
    polygon = np.vstack(([a, base], surface, [b, base], [a, base]))
    lines = [polygon, *layers]
    v, index = np.unique(np.vstack(lines), axis=0, return_inverse=True)
    seg = []
    j = 0
    for line in lines:
        ids = index.ravel()[j : j + len(line)]
        j += len(line)
        seg.extend((u, w) for u, w in itertools.pairwise(ids) if u != w)
    g = triangle.triangulate(
        {"vertices": v, "segments": np.array(seg)}, f"pq20a{((b - a) / 10) ** 2:.10f}Q"
    )
    m = Mesh.sweep(g["vertices"], g["triangles"], np.linspace(0, span, 4), 1)
    x, y, z = m.xyz.T
    fixed = np.c_[
        (z == base) | (x == a) | (x == b),
        (z == base) | (y == 0) | (y == span),
        z == base,
    ]
    u, _, w = m.points.T
    tag = np.zeros(len(u), int)
    for line in layers:
        tag += w < np.interp(u, *np.asarray(line).T)
    gamma = np.asarray(materials)[tag, 2]
    p = (
        np.zeros(len(x))
        if water is None
        else gw * np.maximum(0, np.interp(x, *np.asarray(water).T) - z)
    )
    s = Solid(m, 50000, 0.3, gamma=gamma)
    f = s.gravity()
    f[:, 0] = -kh * f[:, 2]
    f[:, 2] *= 1 + kv
    if load is not None:
        left, right, q = load
        mask = (
            (x[m.faces] >= left) & (x[m.faces] <= right) & (z[m.faces] == z.max())
        ).all(1)
        f += m.traction(mask, [0, 0, -q])
    top = ~(
        (x[m.faces] == a).all(1)
        | (x[m.faces] == b).all(1)
        | (z[m.faces] == base).all(1)
        | (y[m.faces] == 0).all(1)
        | (y[m.faces] == span).all(1)
    )
    f += ponding(m, p, top)
    return diagnostic(s, f, fixed, p)


def ponding(m, p, top):
    out = np.zeros_like(m.xyz)
    f = m.faces[top]
    a, b, c = m.xyz[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a) / 2
    n *= np.sign((n * (a - m.points[m.owner[top]])).sum(1))[:, None]
    # Integrate a linear head field with a consistent face mass matrix.
    np.add.at(out, f, -(p[f] @ ((1 + np.eye(3)) / 12))[:, :, None] * n[:, None, :])
    return out


def diagnostic(s, f, fixed, p):
    r = s.solve(f, fixed, pressure=p)
    net = np.linalg.norm(r.reaction.sum(0) + f.sum(0)) / np.linalg.norm(f.sum(0))
    return [
        len(s.mesh.cells),
        s.mesh.volume.sum(),
        -f[:, 2].sum(),
        r.pressure.max(),
        r.residual,
        net,
    ]


def valley(*, strength=False):
    x = [0, 95, 145, 215, 265, 360]
    y = [0, 47.5, 73.5, 97.5, 102.5, 132.5, 177.5, 225]
    m = Mesh.box(x, y, [0, 0.5, 1], 1)
    xyz = m.xyz.copy()
    X, Y, Z = xyz.T
    bed = np.interp(X, x, [100, 100, 75, 75, 100, 100])
    crest = np.interp(Y, y, [75, 75, 87, 100, 100, 90, 75, 75])
    Z[:] = 70 + Z * (np.maximum(bed, crest) - 70)
    m = Mesh(xyz, m.corners, 1)
    x, y, z = m.points.T
    core = (
        (x >= 95)
        & (x <= 265)
        & (z > 75)
        & (z < np.interp(y, [73.5, 97.5, 102.5, 132.5], [75, 100, 100, 75]))
    )
    tag = np.where(z < 75, 1, np.where(core, 2, np.where(y > 102.5, 3, 0)))
    s = Solid(m, 50000, 0.3, gamma=np.array([18.15, 21.58, 18.15, 18.15])[tag])
    fixed = np.c_[
        (X == 0) | (X == 360) | (Z == 70), (Y == 0) | (Y == 225) | (Z == 70), Z == 70
    ]
    p = 9.81 * np.maximum(np.interp(Y, [47.5, 117.5], [75, 97]) - Z, 0)
    top = (
        (Z[m.faces] > 70).all(1)
        & (np.ptp(X[m.faces], axis=1) > 0)
        & (np.ptp(Y[m.faces], axis=1) > 0)
    )
    if strength:
        return m, p, top, tag
    return diagnostic(s, s.gravity() + ponding(m, p, top), fixed, p)


def sector():
    # Figure 32.1. Quarter turn. Remove coincident axis stations.
    from scipy.spatial import Delaunay

    xy = np.array(
        [
            (r * np.cos(t), r * np.sin(t))
            for t in np.linspace(0, np.pi / 2, 13)
            for r in [15, 25, 35, 42.5, 50]
        ]
        + [(0, 0)]
    )
    m = Mesh.sweep(xy, Delaunay(xy).simplices, [0, 0.5, 1], 1)
    a, h, b = m.xyz.T
    m = Mesh(
        np.c_[a, b, h * np.interp(np.hypot(a, b), [15, 35], [10, 20])], m.corners, 1
    )
    x, y, z = m.xyz.T
    base = z == 0
    fixed = np.c_[base | np.isclose(x, 0), base | np.isclose(y, 0), base]
    s = Solid(m, 50000, 0.3, gamma=20)
    return diagnostic(s, s.gravity(), fixed, np.zeros(len(z)))


if __name__ == "__main__":
    spans = [50] * 6 + [
        64,
        66,
        66,
        96,
        96,
        200,
        200,
        40,
        40,
        40,
        40,
        10,
        100,
        200,
        50,
        50,
        80,
        80,
        80,
        80,
        140,
        140,
        700,
        255,
        255,
        1241,
        1241,
        240,
        240,
        280,
        280,
    ]
    print("case,tets,volume,downward_force,max_pore_pressure,residual,force_error")
    for g, ids, _, _, kw in profiles():
        if g != "2D-Extruded":
            continue
        try:
            for i in ids:
                print("E" + str(i), *prismatic(spans[i - 1], **kw), sep=",", flush=True)
        except (ValueError, ArithmeticError) as e:
            print(ids, e, file=sys.stderr)
    for i, _, span, kw in dams():
        print("E" + str(i), *prismatic(span, **kw), sep=",", flush=True)
    print("3D1", *valley(), sep=",")
    print("3D32", *sector(), sep=",")
