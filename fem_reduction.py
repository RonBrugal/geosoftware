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

    if options.get("trial_factors") is not None:
        factors = np.asarray(options["trial_factors"], float)
        if (
            factors.ndim != 1
            or not len(factors)
            or not np.isfinite(factors).all()
            or factors.min() <= 0
            or len(np.unique(factors)) != len(factors)
        ):
            raise ValueError("Specify distinct, finite, positive trial factors")
        for F in factors:
            evaluate(float(F))
        # Prescribed trials are evidence only. Do not infer a critical factor.
        return (
            {"factor": None, "lower": lo, "upper": hi, "trials": log},
            shear,
            movement,
        )

    evaluate(1.0)
    focus = options.get("near_unity", False)
    for f in ((0.875,) if focus else ()) + (0.5, 0.25, 0.125):
        if lo is not None:
            break
        evaluate(f)
    for f in ((1.125,) if focus else ()) + (1.5, 2.0, 3.0, 5.0, 8.0):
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


def triangular_search(
    vertices,
    triangles,
    *,
    E,
    nu,
    gamma,
    c,
    phi,
    tension=0.0,
    dilation=0.0,
    water=None,
    water_weight=9.81,
    nodal_pressure=None,
    phi_b=0.0,
    suction_cap=None,
    loads=(),
    kh=0.0,
    kv=0.0,
    fixed=None,
    iterations=2000,
    tolerance=0.025,
    check=None,
    reduce_tension=True,
    near_unity=False,
    trial_factors=None,
    power=None,
    rock=None,
    elastic=False,
):
    """Displacement SSR for an arbitrary conforming plane-strain MC section.

    Parameters are scalars or one value per linear parent triangle in consistent
    units. Add midside nodes in sorted edge order. Use a flat fixed base and side
    rollers unless a boolean (n_T6_nodes,2) restraint mask is provided. gamma is
    total weight. Loads are (start, end, direction) as in SectionBoundary.
    Use water to apply both hydrostatic pressure and exterior ponding, or
    nodal_pressure for a signed T6 seepage field with separate exterior loads.
    Only the latter enables cohesion from suction via phi_b and suction_cap.
    Optional power=(A,b) uses an unshifted power law at zero dilation.
    Rock uses (UCS,mi,GSI,disturbance). Elastic triangles retain their
    stiffness without returning to a yield surface. reduce_tension=False
    holds an MC cutoff fixed, still bounded by the current tensile apex.
    near_unity adds bracket probes immediately below and above 1.
    Specify trial_factors for independent probes without a strength search.
    In this mode factor is always None. Inspect each trial verdict.
    Returns the equilibrium/flow evidence, including the elastic seed residual.
    """
    from fem_mesh import high_order, split
    from fem_tractions import SectionBoundary
    from mohr_coulomb import MohrCoulomb
    from section_fem import Body
    from slope_water import DarcyMesh

    v = np.asarray(vertices, float)
    tri = np.asarray(triangles)
    if (
        v.ndim != 2
        or v.shape[1] != 2
        or tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or not np.isfinite(v).all()
        or not np.array_equal(np.unique(tri), np.arange(len(v)))
    ):
        raise ValueError("Require a finite triangular section without unused nodes")
    if not isinstance(iterations, int) or iterations < 16 or not 0 < tolerance < 0.5:
        raise ValueError("Check iteration budget and bracket tolerance")

    def field(values):
        a = np.broadcast_to(values, (len(tri),))
        if not np.isfinite(a).all():
            raise ValueError("Require finite material data")
        return np.repeat(a, 4).astype(float)

    if (
        np.any(field(E) <= 0)
        or np.any(abs(field(nu)) >= 0.5)
        or np.any(field(gamma) < 0)
        or not np.isfinite([kh, kv]).all()
    ):
        raise ValueError(
            "Invalid elastic stiffness, body weight or seismic coefficients"
        )
    xy, cells, parent = split(v, tri)
    mesh = DarcyMesh(xy, cells, np.ones(len(cells)))
    mesh.order = 2
    high_order(mesh, parent, 2)
    effective = field(c)
    if nodal_pressure is not None:
        p = np.asarray(nodal_pressure, float)
        if water is not None or p.shape != (len(xy),) or not np.isfinite(p).all():
            raise ValueError("Supply a single pressure field on all quadratic nodes")
        signed = np.einsum("ei,ei->e", mesh.shape, p[mesh.mechanical])
        effective, u = unsaturated_strength(
            effective,
            signed,
            field(phi_b),
            None if suction_cap is None else field(suction_cap),
        )
    elif np.any(field(phi_b)) or suction_cap is not None:
        raise ValueError("Suction parameters require signed nodal pressure")
    if rock is not None:
        from mohr_coulomb import HoekBrown

        if power is not None or np.any(effective) or np.any(phi):
            raise ValueError("Use a single strength envelope")
        if not reduce_tension and np.any(tension):
            raise ValueError("Static rock tensile limit unsupported")
        law = HoekBrown(
            field(E),
            field(nu),
            *(field(q) for q in rock),
            field(dilation),
            field(tension),
        )
    elif power is None:
        law = MohrCoulomb(
            field(E),
            field(nu),
            field(phi),
            effective,
            field(dilation),
            field(tension),
            reduce_tension=reduce_tension,
        )
    else:
        from mohr_coulomb import PowerEnvelope

        if any(np.any(v) for v in (effective, phi, dilation, tension)):
            raise ValueError(
                "Power curve replaces MC and requires zero dilation and tension"
            )
        law = PowerEnvelope(field(E), field(nu), *power)

    if np.any(elastic):
        if np.asarray(elastic).dtype.kind != "b" or np.all(elastic):
            raise ValueError(
                "Specify a boolean elastic mask with at least one yielding cell"
            )
        law.elastic_mask = field(elastic).astype(bool)
    if fixed is None:
        x, z = xy.T
        base = np.isclose(z, z.min(), rtol=0, atol=1e-9)
        side = np.isclose(x, x.min(), rtol=0, atol=1e-9) | np.isclose(
            x, x.max(), rtol=0, atol=1e-9
        )
        fixed = np.c_[base | side, base]
    fixed = np.asarray(fixed)
    if fixed.shape != xy.shape or fixed.dtype.kind != "b" or fixed.all():
        raise ValueError("Check quadratic restraint mask")
    zero = np.zeros(len(cells))
    body = Body(mesh, law, fixed, np.ones(len(xy), bool), zero, zero)
    gravity = np.bincount(
        mesh.mechanical.ravel(),
        ((body.weights * field(gamma))[:, None] * mesh.shape).ravel(),
        minlength=len(xy),
    )
    boundary = SectionBoundary(v, tri)
    force = np.c_[kh * gravity, -(1 + kv) * gravity] + boundary.distributed(loads)
    if water is not None:
        force += boundary.hydrostatic(water, water_weight)
        x, z = mesh.qpoints.T
        u = water_weight * np.maximum(0, np.interp(x, *np.asarray(water).T) - z)
    if water is not None or nodal_pressure is not None:
        force += body.internal(u[:, None] * law.I).reshape(-1, 2)
    rows = body.free
    force = force.ravel()
    if not np.linalg.norm(force[rows]):
        raise ValueError("No driving load on free degrees of freedom")
    displacement = np.zeros_like(force)
    K = body.stiffness(law.D)
    displacement[rows] = splu(K[rows][:, rows].tocsc()).solve(force[rows])
    de = np.einsum("eij,ej->ei", body.B, displacement[body.dofs])
    seed = np.einsum("eij,ej->ei", law.D, de)
    error = np.linalg.norm((body.internal(seed) - force)[rows]) / np.linalg.norm(
        force[rows]
    )
    if not np.isfinite(error) or error > 1e-7:
        raise ArithmeticError("Elastic seed did not equilibrate")
    result, shear, movement = search(
        body,
        seed,
        force,
        law,
        {
            "iterations": iterations,
            "tolerance": tolerance,
            "near_unity": near_unity,
            "trial_factors": trial_factors,
        },
        check,
    )
    return dict(
        result,
        elastic_residual=error,
        effective_cohesion=effective.reshape(-1, 4),
        nodes=xy,
        shear=shear.reshape(-1, 4),
        movement=movement / 12,
    )


def unsaturated_strength(cohesion, pressure, phi_b, suction_cap=None):
    """Fredlund shear-strength intercept and compressive pore pressure.

    Constant pore-air pressure is the zero datum. Matric suction increases
    strength by s tan(phi_b). Do not apply suction again as Terzaghi pressure.
    """
    c, u, angle = np.broadcast_arrays(cohesion, pressure, phi_b)
    if (
        not np.isfinite([c, u, angle]).all()
        or (c < 0).any()
        or (angle < 0).any()
        or (angle >= 90).any()
    ):
        raise ValueError("Check suction angle, cohesion and pressure")
    suction = np.maximum(-u, 0)
    if suction_cap is not None:
        cap = np.asarray(suction_cap)
        if np.any(cap < 0) or not np.isfinite(cap).all():
            raise ValueError("Require nonnegative suction limit")
        suction = np.minimum(suction, cap)
    return c + suction * np.tan(np.radians(angle)), np.maximum(u, 0)
