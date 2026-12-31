"""Probabilistic slope calculations, distinct slip modes and one-way sliding blocks."""

import math
from copy import copy

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import norm, truncnorm

# Retain the public import paths used by analysis scripts and saved workflows.
from slope_search import _pattern_minimum as _pattern_minimum
from slope_search import bedding_paths as bedding_paths
from slope_search import dry_crest_margin as dry_crest_margin
from slope_search import noncircular_multimodal as noncircular_multimodal


def _draw(variables, samples, seed, correlation, latin):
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
    if latin:
        from scipy.stats import qmc

        raw = norm.ppf(qmc.LatinHypercube(n, seed=seed).random(samples))
        eigen, vectors = np.linalg.eigh(C)
        if eigen.min() < -1e-10:
            raise ValueError("Indefinite correlation matrix")
        z = raw @ ((vectors * np.sqrt(eigen.clip(0))) @ vectors.T)
    else:
        z = rng.multivariate_normal(np.zeros(n), C, size=samples, check_valid="raise")
    for i, spec in enumerate(variables.values()):
        m, sd = spec["mean"], spec["sd"]
        if not math.isfinite(m) or not 0 < sd < math.inf:
            raise ValueError("Invalid mean or deviation")
        family = spec.get("distribution", "normal")
        if family == "lognormal" and m > 0:
            sig = math.sqrt(math.log1p((sd / m) ** 2))
            mu = math.log(m) - sig**2 / 2
            if "bounds" in spec:
                a, b = spec["bounds"]
                if not 0 <= a < b:
                    raise ValueError("Invalid lognormal truncation")
                left = (math.log(a) - mu) / sig if a else -np.inf
                z[:, i] = truncnorm.ppf(
                    norm.cdf(z[:, i]), left, (math.log(b) - mu) / sig
                )
            z[:, i] = np.exp(mu + sig * z[:, i])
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
    return z


def reliability(
    evaluate, variables, *, samples=1000, seed=0, correlation=None, latin=False
):
    """Evaluate the governing surface in each realization."""
    z = _draw(variables, samples, seed, correlation, latin)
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
        "interval": None if latin else (max(0, centre - delta), min(1, centre + delta)),
        "sampling": "latin" if latin else "monte_carlo",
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


def critical_acceleration(model, circle=None, upper=1.0, *, path=None):
    """Yield coefficient on one specified circle or polyline for downhill loading."""
    if (path is None) == (circle is None):
        raise ValueError("Specify exactly one circle or path")
    temp = copy(model)

    def objective(k):
        temp.kh = k
        f = (
            temp.analyze_circle(*circle)
            if path is None
            else temp.analyze_surface(path, resolve_layers=True)
        )["FS"]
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


def spatial_field(points, lengths, *, mean, sd, samples=1, seed=0, lognormal=False):
    """Anisotropic exponential covariance at arbitrary 2D sample points."""
    xy = np.asarray(points, float)
    lengths = np.asarray(lengths, float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not len(xy)
        or not np.isfinite(xy).all()
        or lengths.shape != (2,)
        or not np.isfinite(lengths).all()
        or min(lengths) <= 0
        or not 0 <= sd < math.inf
        or not math.isfinite(mean)
        or samples < 1
        or (lognormal and mean <= 0)
    ):
        raise ValueError("Invalid field parameters")
    from scipy.spatial.distance import cdist

    cov = np.exp(-cdist(xy / lengths, xy / lengths))
    z = np.random.default_rng(seed).multivariate_normal(
        np.zeros(len(xy)), cov, size=samples, check_valid="raise"
    )
    if lognormal:
        scale = math.sqrt(math.log1p((sd / mean) ** 2))
        return mean * np.exp(scale * z - 0.5 * scale**2)
    return mean + sd * z


def response_surface(
    evaluate,
    variables,
    *,
    training,
    validation=50,
    samples=10000,
    correlation=None,
    seed=0,
):
    """Quadratic response per mechanism. Check held-out errors before using Pf."""
    n = len(variables)
    if training < (n + 1) * (n + 2) // 2 or validation < 2:
        raise ValueError("Insufficient training or validation points")

    def design(x):
        return np.column_stack(
            [
                np.ones(len(x)),
                x,
                *[x[:, i] * x[:, j] for i in range(n) for j in range(i + 1)],
            ]
        )

    mean = np.array([v["mean"] for v in variables.values()])
    sd = np.array([v["sd"] for v in variables.values()])

    def batch(size, key):
        x = _draw(variables, size, key, correlation, True)
        y = np.array(
            [np.atleast_1d(evaluate(**dict(zip(variables, row)))) for row in x], float
        )
        if y.ndim != 2 or not np.isfinite(y).all() or not y.shape[1]:
            raise ArithmeticError("Missing equilibrium in response surface sample")
        return design((x - mean) / sd), y

    a, y = batch(training, seed)
    fit, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    if rank < a.shape[1]:
        raise ValueError("Rank-deficient response surface")
    hold, target = batch(validation, seed + 1)
    truth = target.min(axis=1)
    prediction = (hold @ fit).min(axis=1)

    def predict(**kw):
        x = np.array([[kw[k] for k in variables]])
        return (design((x - mean) / sd) @ fit)[0]

    report = reliability(
        predict, variables, samples=samples, correlation=correlation, seed=seed + 2
    )
    report.update(
        validation_rmse=float(np.mean((prediction - truth) ** 2) ** 0.5),
        max_error=float(np.max(abs(prediction - truth))),
        validation_crossings=int(sum((truth < 1) != (prediction < 1))),
        training=training,
        validation=validation,
        coefficients=fit.tolist(),
    )
    return report


def sliding_history(
    acceleration, dt, ky, *, reverse=None, period=None, damping=0.05, g=9.80665
):
    """Signed sliding under interval acceleration in g, with optional linear site oscillator."""
    from scipy.linalg import expm

    a = np.asarray(acceleration, float)
    if (
        a.ndim != 1
        or not a.size
        or not np.isfinite(a).all()
        or not 0 < dt < math.inf
        or not 0 <= ky < math.inf
        or not 0 < g < math.inf
        or (reverse is not None and not 0 <= reverse < math.inf)
    ):
        raise ValueError("Invalid record or yield data")
    if period is not None:
        if not (
            0 < period < math.inf and 0 <= damping < math.inf and dt <= period / 10
        ):
            raise ValueError("Use at least ten intervals per oscillator period")
        w = 2 * math.pi / period
        step = expm(
            np.array([[0, 1, 0], [-w * w, -2 * w * damping, -1], [0, 0, 0]]) * dt
        )
        x = v = 0.0
        filtered = []
        for value in a:
            x, next_v, _ = step @ [x, v, value]
            filtered.append(value + (next_v - v) / dt)
            v = next_v
        a = np.asarray(filtered)
    v = d = 0.0
    velocities = [v]
    displacements = [d]
    for load in a:
        remaining = dt
        for _ in range(2):
            if v > 0 or (v == 0 and load > ky):
                acc = g * (load - ky)
            elif reverse is not None and (v < 0 or (v == 0 and load < -reverse)):
                acc = g * (load + reverse)
            else:
                break
            stop = -v / acc if v * acc < 0 else math.inf
            t = min(stop, remaining)
            d += v * t + 0.5 * acc * t * t
            v = 0.0 if stop <= remaining else v + acc * t
            remaining -= t
            if remaining <= 0:
                break
        velocities.append(v)
        displacements.append(d)
    return {
        "displacement": d,
        "velocity": v,
        "displacements": displacements,
        "velocities": velocities,
        "acceleration": a.tolist(),
    }


def seismic_envelope(
    model, acceleration, dt, *, circles=(), paths=(), upper=1, **options
):
    """Compare candidate surfaces. Report unresolved roots, never infer zero movement."""
    runs = []
    failed = []
    for name, items in (("circle", circles), ("path", paths)):
        for item in items:
            try:
                ky = critical_acceleration(model, upper=upper, **{name: item})
            except (ArithmeticError, ValueError) as error:
                failed.append({name: item, "reason": str(error)})
                continue
            runs.append(
                {
                    name: item,
                    "ky": ky,
                    **sliding_history(acceleration, dt, ky, **options),
                }
            )
    return {
        "results": runs,
        "failed": failed,
        "critical": max(runs, key=lambda r: abs(r["displacement"]), default=None),
    }


def comparison_status(reference, computed, *, error_free=None):
    """Manual verification classification only. Never used to select or alter FS."""
    if not 0 < reference < math.inf:
        raise ValueError("Positive finite reference required")
    if computed is None or not 0 < computed < math.inf:
        return "unsolved"
    if error_free is False:
        return "error"
    if reference < 1 < computed:
        if computed >= reference * 1.05 or math.isclose(
            computed, reference * 1.05, rel_tol=1e-14
        ):
            return "discrepancy"
        return "adequate" if error_free is True else "review"
    if computed < 1 <= reference or computed == 1 and reference < 1:
        return "review"
    return (
        "within 5%" if abs(computed - reference) <= 0.05 * reference else "discrepancy"
    )
