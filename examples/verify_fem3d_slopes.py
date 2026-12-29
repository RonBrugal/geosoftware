"""RS3 Extruded 1–6. Numerical equilibrium brackets, not certified failure loads."""

import numpy as np

from fem3d import Mesh, Solid


def model(kind, spacing=2.5):
    x = np.linspace(20, 70, int(50 / spacing) + 1)
    z = np.linspace(0, 1, 9)
    m = Mesh.box(x, [0, 50], z, 1)
    xyz = m.xyz.copy()
    xyz[:, 2] = 20 + xyz[:, 2] * np.interp(xyz[:, 0], [20, 30, 50, 70], [5, 5, 15, 15])
    m = Mesh(xyz, m.corners, 1)
    a, _, b = m.points.T
    tags = np.where(
        b > np.interp(a, [30, 40, 50, 54], [25, 27, 29, 31]),
        0,
        np.where(b > np.interp(a, [30, 40, 52], [25, 27, 24]), 1, 2),
    )
    c, phi, gamma = (
        (3, 19.6, 20)
        if kind == 1
        else (np.array([0, 5.3, 7.2])[tags], np.array([38, 23, 20])[tags], 19.5)
    )
    s = Solid(m, 30000, 0.3, gamma=gamma, strength={"c": c, "phi": phi})
    fixed = np.ones_like(xyz, bool)
    fixed[:, 2] = xyz[:, 2] == 20
    fixed[:, 0] = fixed[:, 2] | np.isin(xyz[:, 0], [20, 70])
    half = len(xyz) // 2
    ties = [
        [3 * i + j, 3 * (i + half) + j]
        for i in range(half)
        for j in (0, 2)
        if not fixed[i, j]
    ]
    f = s.gravity()
    if kind == 5:
        f[:, 0] = 0.15 * f[:, 2]
    return s, f, fixed, ties


def trials(kind, spacing=2.5):
    s, f, fixed, ties = model(kind, spacing)
    law = s.law

    def test(F):
        s.law = law.reduced(F)
        try:
            start = s.solve(
                s.gravity(), fixed, ties=ties, backtrack=True, max_iter=45, tol=1e-6
            )
            r = (
                start
                if kind != 5
                else s.solve(
                    f,
                    fixed,
                    previous=start,
                    steps=5,
                    ties=ties,
                    backtrack=True,
                    max_iter=45,
                    tol=1e-6,
                )
            )
            print(
                kind,
                F,
                "converged",
                np.linalg.norm(r.displacement, axis=1).max(),
                flush=True,
            )
            return True
        except ArithmeticError as e:
            print(kind, F, "failed", e, flush=True)
            return False

    lo, hi = 0.5, 2.5
    if not test(lo) or test(hi):
        return
    for _ in range(7):
        mid = (lo + hi) / 2
        if test(mid):
            lo = mid
        else:
            hi = mid
    print("BRACKET", kind, spacing, lo, hi, flush=True)


if __name__ == "__main__":
    for spacing in [2.5, 1.25]:
        for case in (1, 3, 5):
            trials(case, spacing)
