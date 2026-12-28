"""Run with python -m examples.verify_fem3d. References and assumptions in FEM3D.md."""

import csv
import sys

import numpy as np

from fem3d import Solid
from fem3d_mesh import Mesh


def compare():
    rows = []

    def add(name, unit, value, ref):
        rows.append(
            (name, unit, float(value), ref, 100 * (float(value) - ref) / abs(ref))
        )

    m = Mesh.box([0, 1], [0, 1], [0, 1])
    s = Solid(m, 1000, 0.25)

    def face(dim, level, load):
        return m.traction((m.vertices[m.faces, dim] == level).all(axis=1), load)

    right = face(0, 1, [-1, 0, 0])
    top = face(2, 1, [0, 0, -1])
    x, y, z = m.xyz.T
    lock = np.column_stack((x == 0, y >= 0, z == 0))
    for i, (load, ux, uz) in enumerate(
        [
            (right, -0.9375, 0.3125),
            (top, 0.3125, -0.9375),
            (top + right, -0.625, -0.625),
        ],
        1,
    ):
        u = s.solve(load, lock).displacement
        add(f"PLAXIS compression {i} ux", "mm", u[x == 1, 0].mean() * 1000, ux)
        add(f"PLAXIS compression {i} uz", "mm", u[z == 1, 2].mean() * 1000, uz)
    fixed = np.zeros_like(lock)
    fixed[z == 0, 2] = True
    fixed[(z == 0) & (x == 0)] = True
    f = (
        face(0, 0, [0, 0, 1])
        + face(0, 1, [0, 0, -1])
        + face(2, 0, [1, 0, 0])
        + face(2, 1, [-1, 0, 0])
    )
    r = s.solve(f, fixed)
    add(
        "PLAXIS shear magnitude",
        "strain",
        abs(s.strain(r.displacement)[:, 5]).mean(),
        0.0025,
    )
    mc = Solid(m, 1000, 0.25, strength={"phi": 30, "c": 1})
    start = mc.solve(right + top, lock)
    # Displacement control to obtain the capacity plateau without a singular force-controlled step.
    fixed = lock.copy()
    fixed[z == 1, 2] = True
    bc = np.zeros_like(m.xyz)
    bc[z == 1, 2] = -0.009
    r = mc.solve(right, fixed, previous=start, prescribed=bc, steps=20)
    add(
        "PLAXIS MC failure (displacement control)",
        "kPa",
        -r.reaction[z == 1, 2].sum(),
        6.4641,
    )
    m = Mesh.box([0, 1], [0, 1], np.linspace(0, 10, 21))
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 2] = m.xyz[:, 2] == 0
    s = Solid(m, 50000, 0, gamma=20)
    add("RS3 Dynamics 1 vertical period", "s", 1 / s.modes(fixed, 9.81, 1)[0][0], 0.256)
    # Grade the top drainage zone. One-dimensional kinematics, all soil elements are 3D.
    m = Mesh.box([0, 1], [0, 1], 10 * (1 - np.linspace(1, 0, 41) ** 1.5))
    fixed = np.ones_like(m.xyz, bool)
    fixed[:, 2] = m.xyz[:, 2] == 0
    s = Solid(m, 200, 0.3)
    f = face(2, 10, [0, 0, -1])
    tv = np.array([0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0])
    v = np.concatenate(
        [np.linspace(a, b, 21)[1:] for a, b in zip(np.r_[0, tv[:-1]], tv)]
    )
    scale = 100 / 0.2744
    steady = 10 * 1.3 * 0.4 / (200 * 0.7)
    for i, r in enumerate(
        s.consolidate(
            fixed,
            m.vertices[:, 2] == 10,
            0.01,
            9.81,
            v * scale,
            lambda t: f * min(1.0, t / (scale * 0.0001)),
        ),
        1,
    ):
        if i % 20:
            continue
        time = v[i - 1]
        a = (np.pi * (np.arange(2000) + 0.5)) ** 2
        exact = steady * (
            1
            - np.sum(
                2
                / a
                * np.exp(-a * (time - 0.0001))
                * (-np.expm1(-a * 0.0001))
                / (a * 0.0001)
            )
        )
        val = -r["displacement"][m.xyz[:, 2] == 10, 2].mean()
        add(f"RS3 Consolidation 1 analytical Tv={time:g}", "m", val, exact)
    add("RS3 Consolidation 1 plotted Tv=1", "m", val, 0.0341)
    # Stress 1. Unit resultant, one quadrant, compare surface displacement away from the singularity.
    for extent in (2, 20):
        stations = (
            np.r_[0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 1.5, 2]
            if extent == 2
            else np.r_[0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.6, 1.2, 2.8, 7, 20]
        )
        m = Mesh.box(stations, stations, -stations[::-1])
        s = Solid(m, 20000, 0.3)
        x, y, z = m.xyz.T
        fixed = np.column_stack((x == 0, y == 0, z == -extent))
        f = np.zeros_like(m.xyz)
        f[(x == 0) & (y == 0) & (z == 0), 2] = -0.25
        r = s.solve(f, fixed)
        for d in [0.1, 0.2, 0.3]:
            val = -r.displacement[(x == d) & (y == 0) & (z == 0), 2].item()
            add(
                f"RS3 Stress 1 Boussinesq {extent}m r={d:g}",
                "m per MN",
                val,
                (1 - 0.3**2) / (np.pi * 20000 * d),
            )
    # RS3 Groundwater 3, Figure 3-5. Approximate readings from the plotted
    # squares at 4 m depth. Unit conductivity and width for the invariant direction.
    m = Mesh.box(np.linspace(0, 40, 161), [0, 1], np.linspace(-10, 0, 41), order=1)
    x, y, z = m.vertices.T
    heads = {
        i: 5.0 if x[i] <= 8 else 0.0
        for i in np.flatnonzero((z == 0) & ((x <= 8) | (x >= 20)))
    }
    head, _, _ = Solid(m, 1, 0.25).flow(1, heads)
    for d, ref in zip(range(0, 41, 8), [4.49, 3.86, 1.87, 0.45, 0.14, 0.08]):
        value = head[(x == d) & (z == -4)].mean()
        add(f"RS3 Groundwater 3 plotted head x={d}m", "m", value, ref)
    # PLAXIS 3D Hardening Soil triaxial failure under 100 kPa confinement.
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    p = {
        "model": "hs",
        "phi": 35,
        "c": 1,
        "dilation": 5,
        "p_ref": 100,
        "E_ur": 60000,
        "E_50": 20000,
        "E_oed": 20000,
        "nu": 0.2,
        "pc": 100,
    }
    s = Solid(m, 60000, 0.2, strength=p)
    lock = m.xyz == 0
    f = [
        m.traction((m.vertices[m.faces, i] == 1).all(1), -100 * np.eye(3)[i])
        for i in range(3)
    ]
    r = s.solve(sum(f), lock, steps=4)
    top = m.xyz[:, 2] == 1
    lock[top, 2] = True
    for val, steps, mode, ref in [
        (-0.12, 24, "compression", -372.85),
        (0.06, 100, "extension", -26.06),
    ]:
        u = r.displacement.copy()
        u[top, 2] += val
        a = s.solve(
            sum(f[:2]),
            lock,
            previous=r,
            prescribed=u,
            steps=steps,
            ties=[np.r_[3 * m.plane(0, 1), 3 * m.plane(1, 1) + 1]],
        )
        add("PLAXIS HS triaxial " + mode, "kPa", a.reaction[top, 2].sum(), ref)
    # RS3 Groundwater 14, Gardner solution, lengths in m and time in days.
    from slope_seepage import Gardner

    m = Mesh.box([0, 0.002], [0, 0.002], np.linspace(0, 1, 101), 1)
    s = Solid(m, 1000, 0.25)
    bc = {i: 0 for i in m.plane(2, 0)}
    for flux in [0.000864, -0.000864]:
        q = m.traction((m.vertices[m.faces, 2] == 1).all(1), [0, 0, flux])[:, 2]
        result = next(
            s.richards(
                0.00864,
                Gardner(1, 0.05, 0.4),
                0,
                bc,
                [1],
                source=q,
                steady=True,
                tol=1e-16,
            )
        )
        for height in [0.5, 1.0]:
            exact = np.log(flux / 0.00864 + (1 - flux / 0.00864) * np.exp(-height))
            add(
                f"RS3 Groundwater 14 analytical v={flux:g} z={height:g}",
                "m",
                result["head"][m.plane(2, height)].mean() - height,
                exact,
            )
    # RS3 Stress 16. Isolated thin plate, center deflection, Eq 16.1.
    from scipy.sparse.linalg import spsolve

    from fem3d_mesh import assemble
    from fem3d_structure import shell

    E, nu, t, q = 200e9, 0.3, 0.1, 100e6
    D = E * t**3 / (12 * (1 - nu**2))
    a = np.arange(1, 202, 2)
    b = a[:, None]
    exact = (
        16
        * q
        * 10**4
        / (np.pi**6 * D)
        * np.sum(
            np.sin(a * np.pi / 2)
            * np.sin(b * np.pi / 2)
            / (a * b * (a * a + b * b) ** 2)
        )
    )
    for n in [8, 16, 32]:
        axis = np.linspace(0, 10, n + 1)
        x, y = np.meshgrid(axis, axis)
        pts = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        tri = np.vstack(
            [
                np.column_stack([i, i + 1, i + n + 2]),
                np.column_stack([i, i + n + 2, i + n + 1]),
            ]
        )
        ix = (3 * tri[:, :, None] + np.arange(3)).reshape(-1, 9)
        k = []
        for face in (tri[0], tri[len(i)]):
            K = shell(pts[face], E, nu, t, False, True)
            ids = np.array([2, 3, 4, 8, 9, 10, 14, 15, 16])
            k.append(K[np.ix_(ids, ids)])
        K = assemble(np.repeat(k, len(i), axis=0), ix, ix, (3 * x.size, 3 * x.size))
        free = np.ones((x.size, 3), bool)
        free[np.isin(pts[:, :2], [0, 10]).any(1), 0] = False
        u = np.zeros(free.size)
        f = u.copy()
        np.add.at(f, 3 * tri, q * (10 / n) ** 2 / 6)
        ix = np.flatnonzero(free)
        u[ix] = spsolve(K[ix][:, ix], f[ix])
        add(
            f"RS3 Stress 16 analytical thin plate n={n}",
            "m",
            u[3 * (x.size // 2)],
            exact,
        )
    return rows


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "unit", "geo_freeware", "reference", "difference_pct"])
    writer.writerows(compare())
