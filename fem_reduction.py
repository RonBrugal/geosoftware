"""Fixed-pressure FEM strength reduction by independent equilibrium trials."""

import itertools

import numpy as np
from scipy.sparse.linalg import splu


def search(body, stress, force, law, options, check=None):
    """Redistribute stresses with the elastic stiffness held fixed (initial stress method).

    The seed is equilibrated at the actual loads. Each trial starts at that
    same state. The return map uses the stress at the previous redistribution
    iteration. Failure requires continuing movement as well as imbalance.
    """
    rows = body.free
    K = body.stiffness(law.D) + body.members
    solve = splu(K[rows][:, rows].tocsc()).solve
    scale = max(
        np.linalg.norm(force[rows]), np.linalg.norm(body.internal(stress)[rows]), 1.0
    )
    H = np.ptp(body.mesh.xy[:, 1])
    log = []
    limit = options["iterations"]

    def trial(F):
        current = law.reduced(F)
        u = np.zeros_like(force)
        sig = stress.copy()
        de = np.zeros_like(stress)
        plastic = np.zeros(len(sig))
        rates = []
        tail = np.zeros_like(u)
        status = "uncertain"
        for j in range(1, limit + 1):
            if check and (j == 1 or j % 20 == 0):
                check()
            sig, _, lam = current.update(sig, de, tangent=False)
            plastic += lam
            r = (force - body.internal(sig) - body.members @ u)[rows]
            res = np.linalg.norm(r) / scale
            if not np.isfinite(res):
                raise ArithmeticError("Non-finite reduction trial.")
            if res <= 1e-4 or (
                res <= 1e-3 and len(rates) > 10 and max(rates[-5:]) < 1e-6
            ):
                status = "equilibrium"
                break
            du = np.zeros_like(u)
            du[rows] = solve(r)
            u += du
            de = np.einsum("eij,ej->ei", body.B, du[body.dofs])
            rates.append(np.linalg.norm(du.reshape(-1, 2), axis=1).max() / H)
            if j > limit * 3 // 4:
                tail += du
        width = max(2, limit // 8)
        ratio = 0.0
        if status != "equilibrium":
            ratio = np.mean(rates[-width:]) / max(
                np.mean(rates[-3 * width : -2 * width]), 1e-30
            )
            movement = np.linalg.norm(tail.reshape(-1, 2), axis=1).max() / H
            if ratio >= 0.90 and movement > 1e-4 and np.any(plastic > 0):
                status = "flow"
        peak = np.linalg.norm(u.reshape(-1, 2), axis=1).max() / H
        log.append(
            {
                "factor": F,
                "status": status,
                "iterations": j,
                "residual": float(res),
                "movement": float(peak),
                "rate_ratio": float(ratio),
            }
        )
        # Localize ongoing flow using the final quarter, excluding the elastic seed.
        field = tail if status == "flow" else u
        strain = np.einsum("eij,ej->ei", body.B, field[body.dofs])
        shear = np.hypot(strain[:, 0] - strain[:, 1], strain[:, 3])
        return status, shear, np.linalg.norm(field.reshape(-1, 2), axis=1) * 12

    lo = hi = None
    shear = movement = None

    def evaluate(f):
        nonlocal lo, hi, shear, movement
        status, eps, u = trial(f)
        if status == "equilibrium" and (lo is None or f > lo):
            lo = f
        if status == "flow" and (hi is None or f < hi):
            hi = f
            shear, movement = eps, u
        if hi is None:
            shear, movement = eps, u
        return status

    evaluate(1.0)
    for f in (0.5, 0.25, 0.125):
        if lo is not None:
            break
        evaluate(f)
    for f in (1.5, 2.0, 3.0, 5.0, 8.0):
        if hi is not None:
            break
        evaluate(f)
    tol = options["tolerance"]
    factor = None
    if lo is not None and hi is not None and hi > lo:
        # Search each side of any indeterminate band separately. Do not
        # silently turn an exhausted iteration budget into physical failure.
        for _ in range(32):
            points = sorted(t["factor"] for t in log if lo <= t["factor"] <= hi)
            gap, x = max((b - a, a) for a, b in itertools.pairwise(points))
            if hi - lo <= 2 * tol or gap <= tol / 2:
                break
            evaluate(x + gap / 2)
            if hi <= lo:
                break
        if 0 < hi - lo <= 2 * tol:
            factor = (lo + hi) / 2
    result = {"factor": factor, "lower": lo, "upper": hi, "trials": log}
    return result, shear, movement
