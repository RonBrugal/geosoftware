"""Probabilistic slope calculations, distinct slip modes and one-way sliding blocks."""

import math
from copy import copy
from itertools import pairwise

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import norm, truncnorm


def reliability(evaluate, variables, *, samples=1000, seed=0, correlation=None):
    """Monte Carlo on scalar FS or minimum of a set. Correlation applies to latent normals."""
    n = len(variables)
    if samples < 2 or n == 0:
        raise ValueError("Specify variables and at least two samples")
    C = np.eye(n) if correlation is None else np.asarray(correlation, float)
    if (
        C.shape != (n, n)
        or not np.allclose(C, C.T)
        or not np.allclose(C.diagonal(), 1)
        or not np.isfinite(C).all()
    ):
        raise ValueError("Invalid correlation matrix")
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(np.zeros(n), C, size=samples, check_valid="raise")
    for i, spec in enumerate(variables.values()):
        m, sd = spec["mean"], spec["sd"]
        if not math.isfinite(m) or not 0 < sd < math.inf:
            raise ValueError("Invalid mean or deviation")
        family = spec.get("distribution", "normal")
        if family == "lognormal" and m > 0:
            sig = math.sqrt(math.log1p((sd / m) ** 2))
            z[:, i] = np.exp(math.log(m) - sig**2 / 2 + sig * z[:, i])
        elif family == "normal":
            a, b = spec.get("bounds", (-np.inf, np.inf))
            if not a < b:
                raise ValueError("Invalid truncation")
            z[:, i] = truncnorm.ppf(
                norm.cdf(z[:, i]), (a - m) / sd, (b - m) / sd, loc=m, scale=sd
            )
        elif family == "uniform":
            z[:, i] = m + math.sqrt(3) * sd * (2 * norm.cdf(z[:, i]) - 1)
        else:
            raise ValueError("Unknown distribution or invalid lognormal mean")
    valid = []
    for row in z:
        fs = np.atleast_1d(np.asarray(evaluate(**dict(zip(variables, row))), float))
        if fs.size and np.isfinite(fs).all():
            valid.append(float(fs.min()))
    if len(valid) < 2:
        raise ArithmeticError("Too few solved realizations")
    mean = float(np.mean(valid))
    sd = float(np.std(valid, ddof=1))
    failures = sum(v < 1 for v in valid)
    p = failures / len(valid)
    N = len(valid)
    k = float(norm.ppf(0.975))
    centre = (p + k * k / (2 * N)) / (1 + k * k / N)
    delta = k * math.sqrt(p * (1 - p) / N + k * k / (4 * N * N)) / (1 + k * k / N)
    beta_log = (
        float(np.mean(np.log(valid)) / np.std(np.log(valid), ddof=1))
        if min(valid) > 0 and sd > 0
        else None
    )
    return {
        "beta_log": beta_log,
        "mean": mean,
        "sd": sd,
        "pf": p,
        "beta": (mean - 1) / sd if sd else None,
        "beta_pf": -float(norm.ppf(p)) if 0 < p < 1 else None,
        "failures": failures,
        "valid": N,
        "rejected": samples - N,
        "seed": seed,
        "interval": (max(0, centre - delta), min(1, centre + delta)),
    }


def multimodal(model, *, separation=None, limit=5, iterations=120, **search):
    """Seed separate basins from grid circles and refine each within its search box."""
    sep = model.H * 0.25 if separation is None else separation
    if not 0 < sep < math.inf or limit < 1:
        raise ValueError("Invalid mode spacing or count")
    search["refine"] = False
    for key in ("xc_range", "yc_range", "max_depth_below_toe"):
        if search.get(key) is None:
            search.pop(key, None)
    trials = model.search_critical_circle(**search)["trials"]

    def location(r):
        return (r["x_entry"], r["x_exit"], r["yc"] - r["R"])

    seeds = []
    for r in sorted(trials, key=lambda t: t["FS"]):
        if all(math.dist(location(r), location(t)) >= sep for t in seeds):
            seeds.append(r)
        if len(seeds) >= limit * 3:
            break
    modes = []
    for seed in seeds:
        best = model.analyze_circle(
            seed["xc"],
            seed["yc"],
            seed["R"],
            entry_range=search.get("entry_range"),
            exit_range=search.get("exit_range"),
        )

        def score(v, seed=seed):
            nonlocal best
            x, y, r = v
            entry = search.get("entry_range")
            if entry and entry[0] == entry[1]:
                r = math.hypot(x - entry[0], y - model.surface_y(entry[0]))
            xl, xr = search.get("xc_range", (-0.5 * model.L_slope, 1.5 * model.L_slope))
            yl, yr = search.get("yc_range", (1.01 * model.H, 4 * model.H))
            if not (xl <= x <= xr and yl <= y <= yr and r > 0):
                return 1e9
            z = model.analyze_circle(
                x, y, r, entry_range=entry, exit_range=search.get("exit_range")
            )
            if (
                not model._valid(z)
                or z["lowest"] < -search.get("max_depth_below_toe", model.H) - 1.0e-8
                or max(s["height"] for s in z["slices"]) < search.get("min_depth", 0)
                or math.dist(location(z), location(seed)) > sep
            ):
                return 1e9
            if z["FS"] < best["FS"]:
                best = z
            return z["FS"]

        opt = minimize(
            score,
            [seed["xc"], seed["yc"], seed["R"]],
            method="Nelder-Mead",
            options={"maxiter": iterations},
        )
        best["refinement_converged"] = bool(opt.success)
        modes.append(best)
    kept = []
    for m in sorted(modes, key=lambda t: t["FS"]):
        if all(math.dist(location(m), location(t)) >= sep for t in kept):
            kept.append(m)
    return kept[:limit]


def critical_acceleration(model, circle, upper=1.0):
    """Yield coefficient for the specified circle, assuming a downhill horizontal load."""
    temp = copy(model)

    def objective(k):
        temp.kh = k
        f = temp.analyze_circle(*circle)["FS"]
        if f is None:
            raise ArithmeticError("No equilibrium while bracketing yield")
        return f - 1.0

    if objective(0) <= 0:
        return 0.0
    if upper <= 0 or objective(upper) > 0:
        raise ValueError("Yield coefficient outside bracket")
    k = brentq(objective, 0, upper)
    if abs(objective(k)) > 1e-6:
        raise ArithmeticError("Discontinuous yield solution")
    return k


def newmark(acceleration, dt, ky, *, g=9.80665):
    """One-way Newmark sliding block, interval accelerations in g, positive downhill."""
    values = np.asarray(acceleration, float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or not (0 < dt < math.inf and 0 <= ky < math.inf and 0 < g < math.inf)
    ):
        raise ValueError("Invalid record or yield coefficient")
    v = d = 0.0
    for a in (values - ky) * g:
        step = min(dt, -v / a) if a < 0 else dt
        d += v * step + a * step**2 / 2
        v = max(0.0, v + a * step)
    return {"displacement": d, "velocity": v}


def noncircular_multimodal(
    model,
    *,
    entry_range,
    exit_range,
    paths=(),
    vertices=5,
    samples=100,
    limit=4,
    separation=None,
    min_depth=0.0,
    floor=None,
    iterations=160,
    seed=0,
    allow_tension=False,
    convex=False,
    max_angle=90.0,
    min_width=0.0,
):
    """Generate, cluster and independently optimize polyline slip surfaces.

    Entry is the left daylight point. Exit is on the right at grade or crack base.
    Separation combines endpoint distance with RMS elevation change along a path.
    """
    from scipy.stats import qmc

    from slope_stability import profile

    if model.mode in ("ordinary", "bishop"):
        raise ValueError("Use Spencer, Morgenstern-Price, Janbu or Modified Swedish")
    sep = model.H * 0.25 if separation is None else separation
    if (
        not all(
            isinstance(v, (int, np.integer))
            for v in (vertices, samples, limit, iterations)
        )
        or vertices < 3
        or samples < 0
        or limit < 1
        or iterations < 1
        or not 0 < sep < math.inf
        or not 0 <= min_depth < math.inf
        or not 0 < max_angle <= 90
        or not 0 <= min_width < math.inf
        or (floor is not None and not math.isfinite(floor))
    ):
        raise ValueError("Invalid polyline search controls")
    for bounds in (entry_range, exit_range):
        a, b = bounds
        if not -math.inf < a <= b < math.inf or (
            model.ground and (a < model.ground[0][0] or b > model.ground[-1][0])
        ):
            raise ValueError("Invalid daylight range")
    if entry_range[0] >= exit_range[1]:
        raise ValueError("No positive span available")
    rejected = {}
    trials = valid = 0

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    def evaluate(path):
        nonlocal trials, valid
        trials += 1
        a, b = path[0][0], path[-1][0]
        if not (
            entry_range[0] <= a <= entry_range[1]
            and exit_range[0] <= b <= exit_range[1]
            and a < b
        ) or (floor is not None and min(y for x, y in path) < floor):
            return reject("bounds")
        last = -math.inf
        for (x, y), (u, v) in pairwise(path):
            if u <= x or u - x < min_width:
                return reject("geometry")
            angle = math.degrees(math.atan2(v - y, u - x))
            if abs(angle) > max_angle or (convex and angle < last - 1e-8):
                return reject("shape")
            last = angle
        try:
            r = model.analyze_surface(path)
        except ValueError as exc:
            if str(exc) != "Disconnected path":
                raise
            return reject("geometry")
        if not model._valid(r):
            return reject(r.get("note", "equilibrium"))
        if max(s["height"] for s in r["slices"]) < min_depth:
            return reject("shallow")
        if not allow_tension and r.get("warnings"):
            return reject("tension")
        valid += 1
        # Normalize the sample count so separation is measured in model lengths.
        yy = np.interp(np.linspace(a, b, 33), *zip(*r["path"]))
        r["mode_location"] = np.r_[a, b, yy / np.sqrt(len(yy))]
        return r

    candidates = []
    for p in paths:
        path = profile(p)
        if len(path) < 3:
            raise ValueError("Use at least three vertices in seed paths")
        res = evaluate(path)
        if res is not None:
            candidates.append(res)

    def within(bounds, u):
        return bounds[0] + u * (bounds[1] - bounds[0])

    # Stratify the endpoints, sag, skew and interior knot locations independently.
    for u in qmc.LatinHypercube(vertices + 2, seed=seed).random(samples):
        a, b = within(entry_range, u[0]), within(exit_range, u[1])
        y0, y1 = model.surface_y(a), model.surface_y(b) - model.crack_depth
        path = [(a, y0)]
        for j in range(1, vertices - 1):
            f = (j + 0.6 * (u[j + 3] - 0.5)) / (vertices - 1)
            x = a + f * (b - a)
            sag = (
                4
                * f
                * (1 - f)
                * (0.04 + 0.95 * u[2])
                * (1 + (u[3] - 0.5) * (2 * f - 1))
                * model.H
            )
            y = min(y0 + f * (y1 - y0), model.surface_y(x)) - sag
            path.append((x, max(y, floor) if floor is not None else y))
        path.append((b, y1))
        res = evaluate(path)
        if res is not None:
            candidates.append(res)

    def distinct(results, count):
        kept = []
        for r in sorted(results, key=lambda item: item["FS"]):
            if all(
                np.linalg.norm(r["mode_location"] - q["mode_location"]) >= sep
                for q in kept
            ):
                kept.append(r)
                if len(kept) == count:
                    break
        return kept

    refined = []
    for start in distinct(candidates, 2 * limit):
        best = start
        original = np.array(start["path"], float)
        mask = np.ones_like(original, bool)
        mask[[0, -1], 1] = False
        mask[0, 0] = entry_range[0] != entry_range[1]
        mask[-1, 0] = exit_range[0] != exit_range[1]

        def objective(step, original=original, mask=mask):
            nonlocal best
            path = original.copy()
            path[mask] += step * model.H
            path[0, 1] = model.surface_y(path[0, 0])
            path[-1, 1] = model.surface_y(path[-1, 0]) - model.crack_depth
            r = evaluate(path.tolist())
            if r is None:
                return 1.0e9
            if r["FS"] < best["FS"]:
                best = r
            return r["FS"]

        size = mask.sum()
        fit = minimize(
            objective,
            np.zeros(size),
            method="Nelder-Mead",
            options={
                "initial_simplex": np.vstack([np.zeros(size), 0.015 * np.eye(size)]),
                "maxiter": iterations,
                "adaptive": True,
                "xatol": 0.0005,
            },
        )
        best["seed_FS"] = start["FS"]
        best["refinement_converged"] = bool(fit.success)
        refined.append(best)
    modes = distinct(refined + candidates, limit)
    for mode in modes:
        mode.setdefault("refinement_converged", False)
        mode.setdefault("seed_FS", mode["FS"])
    return {
        "critical": modes[0] if modes else None,
        "modes": modes,
        "n_trials": trials,
        "n_valid": valid,
        "rejected": rejected,
        "warnings": modes[0]["warnings"] if modes else [],
    }


def polyline_seed(model, circle_result, vertices=9):
    """Discretize a solved circular mechanism with extra knots at changes of grade."""
    if vertices < 3 or not model._valid(circle_result):
        raise ValueError("Provide a solved circle and at least three vertices")
    a, b = circle_result["x_entry"], circle_result["x_exit"]
    cx, cy, r = (circle_result[k] for k in ("xc", "yc", "R"))
    angles = np.arcsin(np.clip((np.array([a, b]) - cx) / r, -1, 1))
    knots = {cx + r * math.sin(q) for q in np.linspace(*angles, vertices)[1:-1]}
    for x, y in model.ground or [(0, 0), (model.L_slope, model.H)]:
        if a < x < b and all(abs(x - u) > model.H * 1e-7 for u in knots):
            knots.add(x)
    return [
        (a, model.surface_y(a)),
        *((x, cy - math.sqrt(max(0.0, r * r - (x - cx) ** 2))) for x in sorted(knots)),
        (b, model.surface_y(b) - model.crack_depth),
    ]
