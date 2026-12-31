"""Fixed-pressure FEM strength reduction by independent equilibrium trials."""

import itertools

import numpy as np
from scipy.sparse.linalg import splu


def search(body, stress, force, law, options, check=None):
    """Redistribute with the elastic stiffness and a safeguarded tangent correction.

    The seed is equilibrated at the actual loads. Each trial starts at that
    same state. The return map uses the stress at the previous redistribution
    iteration. Failure requires continuing movement as well as imbalance.
    """
    from fem_trial import TrialSolver

    solver = TrialSolver(body, stress, force, law, options, check)
    log = []

    lo = hi = None
    shear = movement = None

    def evaluate(f):
        nonlocal lo, hi, shear, movement
        info, eps, u = solver.run(f)
        log.append(info)
        status = info["status"]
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
    reinforcement=(),
    kh=0.0,
    kv=0.0,
    fixed=None,
    iterations=2000,
    initial_iterations=None,
    newton=True,
    confirm_flow=False,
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
    Reinforcement uses embedded station coordinates with EA, capacity and
    prestress per unit width. Supply bond_stiffness and bond_strength for slip.
    Signed nodal pressure enables suction strength via phi_b and suction_cap.
    Optional power=(A,b) uses an unshifted power law at zero dilation.
    Rock uses (UCS,mi,GSI,disturbance). Elastic triangles retain their
    stiffness without returning to a yield surface. reduce_tension=False
    holds an MC cutoff fixed, still bounded by the current tensile apex.
    near_unity adds bracket probes immediately below and above 1.
    confirm_flow=True defers flow decisions to the full iteration ceiling.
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
    load = force
    if reinforcement:
        from fem_reinforcement import Reinforcement
        from section_fem import SoilLaw

        body.ties = Reinforcement(mesh, reinforcement, {})
        body.ties.fraction = 1.0
        body.law = SoilLaw(field(E), field(nu), zero, zero, False)
        _, seed, *_ = body.increment(
            np.zeros((len(zero), 4)), force, np.zeros(len(xy)), None
        )
        # The equilibrated seed contains the installed bar actions. Subsequent
        # trials add only the *change* in tension at compatible displacements.
        force = load - body.ties.evaluate(np.zeros_like(force), tangent=False)[0]
    else:
        displacement = np.zeros_like(force)
        K = body.stiffness(law.D)
        displacement[rows] = splu(K[rows][:, rows].tocsc()).solve(force[rows])
        de = np.einsum("eij,ej->ei", body.B, displacement[body.dofs])
        seed = np.einsum("eij,ej->ei", law.D, de)
    error = np.linalg.norm((body.internal(seed) - force)[rows]) / np.linalg.norm(
        load[rows]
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
            "initial_iterations": initial_iterations,
            "newton": newton,
            "confirm_flow": confirm_flow,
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


def mesh_record(result, count, previous=None):
    """Do successive resolved factors agree, with the same side of unity?"""
    factor = result["factor"]
    row = {k: result[k] for k in ("factor", "lower", "upper")}
    row.update(elements=int(count), relative_change=None, stable=False)
    if previous and previous["factor"] is not None and factor is not None:
        row["relative_change"] = abs(factor / previous["factor"] - 1)
        row["stable"] = row["relative_change"] <= 0.02 and (
            row["upper"] < 1
            and previous["upper"] < 1
            or row["lower"] > 1
            and previous["lower"] > 1
        )
    return row


def mechanism_marks(cells, values, fraction=0.25):
    """Select parent triangles carrying the largest mechanism shear.

    Use the maximum integration-point shear per cell to retain narrow bands.
    """
    intensity = np.abs(np.asarray(values)).reshape(len(cells), -1).max(axis=1)
    if intensity.max() <= 0:
        return np.array([], int)
    ids = np.argsort(-intensity, kind="stable")
    return ids[
        : min(max(1, int(np.ceil(fraction * len(cells)))), np.count_nonzero(intensity))
    ]


def adaptive_search(vertices, triangles, *, passes=2, rebuild=None, **options):
    """Conforming, shear-guided T6 study. Refine each mesh from the unloaded state.

    Provide rebuild(vertices, triangles, original_cell_ids) for custom nodal
    pressures or restraints. It returns keyword overrides for triangular_search.
    Original element fields are inherited by all children. Explicit factors
    do not define a failure surface, so they cannot drive a mesh study.
    """
    from fem_mesh import split

    v, t = np.asarray(vertices, float), np.asarray(triangles)
    if (
        not isinstance(passes, int)
        or passes < 1
        or options.get("trial_factors") is not None
    ):
        raise ValueError("Specify at least one pass and an independent strength search")
    nodal = {key for key in ("fixed", "nodal_pressure") if options.get(key) is not None}
    if nodal and rebuild is None:
        raise ValueError("Supply a rebuild callback for mesh-dependent nodal data")
    root = np.arange(len(t))
    history = []
    for level in range(passes + 1):
        kw = options.copy()
        for k in (
            "gamma",
            "E",
            "nu",
            "c",
            "phi",
            "tension",
            "dilation",
            "phi_b",
            "suction_cap",
            "elastic",
        ):
            if np.ndim(kw.get(k)):
                kw[k] = np.broadcast_to(kw[k], (len(triangles),))[root]
        for k in ("rock", "power"):
            if options.get(k) is not None:
                kw[k] = tuple(
                    np.broadcast_to(x, (len(triangles),))[root] for x in options[k]
                )
        if rebuild:
            change = rebuild(v, t, root)
            if not nodal <= change.keys():
                raise ValueError("Rebuild all nodal fields on every mesh")
            kw.update(change)
        result = triangular_search(v, t, **kw)
        row = mesh_record(result, len(t), history[-1] if history else None)
        history.append(row)
        if level == passes or row["stable"]:
            break
        marks = mechanism_marks(t, result["shear"])
        if not len(marks):
            break
        v, children, edges = split(v, t, marks)
        root = np.repeat(root, 1 + (edges[:, 3:] >= 0).sum(axis=1))
        t = children
    return dict(
        result,
        mesh_history=history,
        mesh_converged=history[-1]["stable"],
        triangles=t,
        vertices=v,
    )
