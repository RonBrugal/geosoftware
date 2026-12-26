"""Probabilistic slope calculations, distinct slip modes and one-way sliding blocks."""

import math
from copy import copy
from itertools import pairwise

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import norm, truncnorm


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


def dry_crest_margin(model, result):
    """Limit of compressive admissibility at a dry, unloaded crest crack.

    Compare downslope demand and mobilized resistance at zero side traction
    per unit horizontal width. A negative margin requires tensile side force.
    """
    from slope_mechanics import strength_at

    if (
        model.crack_water
        or model.kh
        or model.kv
        or model.surcharges
        or model.ponds
        or model.reinforcement
        or model.supports
        or model.pressure_field is not None
        or model.ru is not None
        or model.water_line
        or model.gwt_depth is not None
        or any("power" in l for l in model.layers)
    ):
        raise ValueError("Crest limit requires dry static unloaded Mohr-Coulomb layers")
    x, y = result["path"][-1]
    weight = model._column_weight(x, y, model.surface_y(x), 1.0)
    tip = result["slices"][-1]
    c, s = tip["cos"], tip["sin"]
    soil = model._layer_at(y, x)
    end = {
        "x_mid": x,
        "alpha_deg": tip["alpha_deg"],
        "phi_base": soil["phi"],
        "c_base": soil["c"]
        + soil.get("c_gradient", 0) * max(0.0, soil.get("c_datum", 0) - y),
    }
    strength_at(soil, end)
    factor = result.get("FS_uncorrected", result["FS"])
    return (
        weight * s
        - (end["c_base"] / c + weight * c * math.tan(math.radians(end["phi_base"])))
        / factor
    )


def bedding_paths(model, profile_points, entries, exits, starts, ends, offsets=(0.0,)):
    """Generate polyline seeds along a mapped seam between selected intersections."""
    from itertools import product

    from slope_stability import interp, profile

    bed = profile(profile_points)
    for a, b, l, r, offset in product(entries, exits, starts, ends, offsets):
        if not (a < l < r < b and bed[0][0] <= l and r <= bed[-1][0]):
            continue
        knots = [l, *[x for x, y in bed if l < x < r], r]
        yield [
            (a, model.surface_y(a)),
            *((x, interp(bed, x) + offset) for x in knots),
            (b, model.surface_y(b) - model.crack_depth),
        ]


def _pattern_minimum(score, size, iterations, step=0.02, tolerance=0.0005):
    """Bidirectional coordinate search, including at feasible-region boundaries."""
    position = np.zeros(size)
    value = score(position)
    for _ in range(iterations):
        changed = False
        for i in range(size):
            origin = position[i]
            choice = origin
            for sign in (1, -1):
                position[i] = origin + sign * step
                trial = score(position)
                if trial < value - 1e-9:
                    choice = position[i]
                    value = trial
                    changed = True
            position[i] = choice
        if not changed:
            step *= 0.5
            if step < tolerance:
                return True
    return False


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
    crack_depths=(),
    bedding=None,
    refinement="simplex",
    resolve_layers=False,
    confirm_slices=None,
    check_crest=False,
    swarm_steps=0,
    particles=16,
    track_layers=False,
    seam_samples=0,
    mesh_tolerance=None,
    audit_slices=None,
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
    if refinement not in ("simplex", "pattern"):
        raise ValueError("Select simplex or pattern refinement")
    if (
        not isinstance(seam_samples, int)
        or seam_samples < 0
        or not isinstance(swarm_steps, int)
        or swarm_steps < 0
        or not isinstance(particles, int)
        or particles < 2
    ):
        raise ValueError("Invalid particle swarm controls")
    depths = tuple(dict.fromkeys([model.crack_depth, *crack_depths]))
    sections = {}
    for d in depths:
        if not model.crack_water <= d < math.inf:
            raise ValueError("Crack must be finite and accommodate prescribed water")
        sections[d] = copy(model)
        sections[d].crack_depth = d
    if mesh_tolerance is not None and (
        confirm_slices is None or not 0 < mesh_tolerance < 1
    ):
        raise ValueError(
            "Specify confirmation slices and a relative tolerance between 0 and 1"
        )
    if confirm_slices is not None and model._count(confirm_slices) <= model.num_slices:
        raise ValueError("Confirmation needs a finer slice count")
    if audit_slices is not None and (
        mesh_tolerance is None or model._count(audit_slices) <= confirm_slices
    ):
        raise ValueError("Final audit requires a finer mesh and mesh_tolerance")
    check_sides = (
        len(depths) > 1
        or bedding is not None
        or confirm_slices is not None
        or check_crest
        or seam_samples > 0
    )

    def has_tension(r):
        if (
            check_sides
            and model.mode in ("janbu", "swedish")
            and min(s["E_right"] for s in r["slices"])
            < -1e-7 * sum(s["W"] for s in r["slices"])
        ):
            r["warnings"].append("Tensile interslice force")
        return any(
            "tensile" in w.lower() or "tension" in w.lower()
            for w in r.get("warnings", [])
        )

    rejected = {}
    trials = valid = 0
    excluded = None

    def screen(r, depth, reason):
        nonlocal excluded
        if excluded is None or r["FS"] < excluded["FS"]:
            excluded = {
                "FS": r["FS"],
                "path": r["path"],
                "crack_depth": depth,
                "reason": reason,
                "contact_review": r["contact_review"],
            }
        return reject(reason)

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    def evaluate(path, depth):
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
            r = sections[depth].analyze_surface(path, resolve_layers=resolve_layers)
        except ValueError as exc:
            if str(exc) != "Disconnected path":
                raise
            return reject("geometry")
        if not model._valid(r):
            return reject(r.get("note", "equilibrium"))
        if max(s["height"] for s in r["slices"]) < min_depth:
            return reject("shallow")
        if has_tension(r) and not allow_tension:
            return screen(r, depth, "tension")
        if confirm_slices is not None:
            fine = sections[depth].analyze_surface(
                path, confirm_slices, resolve_layers=resolve_layers
            )
            if not model._valid(fine):
                return reject("fine equilibrium")
            if has_tension(fine) and not allow_tension:
                return screen(fine, depth, "fine tension")
            if max(s["height"] for s in fine["slices"]) < min_depth:
                return reject("fine shallow")
            fine["mesh_change"] = abs(r["FS"] / fine["FS"] - 1)
            if mesh_tolerance is not None and fine["mesh_change"] > mesh_tolerance:
                return screen(fine, depth, "mesh change")
            fine["coarse_FS"] = r["FS"]
            fine["warnings"] = list(dict.fromkeys(r["warnings"] + fine["warnings"]))
            r = fine
        if check_crest:
            r["crest_margin"] = dry_crest_margin(sections[depth], r)
            if r["crest_margin"] < -1e-8:
                if not allow_tension:
                    return screen(r, depth, "crest tension")
                r["warnings"].append("Tensile limit at crest")
        r["crack_depth"] = depth
        valid += 1
        # Normalize the sample count so separation is measured in model lengths.
        yy = np.interp(np.linspace(a, b, 33), *zip(*r["path"]))
        r["mode_location"] = np.r_[a, b, yy / np.sqrt(len(yy))]
        return r

    candidates = []

    def seed_path(path):
        # Reform the last segment to meet the vertical crack, then recalculate
        # weight, water thrust and all slice forces with the new geometry.
        for depth in depths:
            b = path[-1][0]
            trial = (
                path
                if depth == model.crack_depth
                else [*path[:-1], (b, model.surface_y(b) - depth)]
            )
            res = evaluate(trial, depth)
            if res is not None:
                candidates.append(res)

    # Use variables tied to the seam rather than independent Cartesian
    # vertex offsets. This preserves very thin, dipping and kinked bands.
    if seam_samples:
        from slope_stability import interp

        if len(model.layers) < 3:
            raise ValueError("Seam search requires a bounded stratum")
        resolve_layers = True
        samples6 = qmc.LatinHypercube(d=6, seed=seed).random(seam_samples)
        for upper, lower in pairwise(model.layers[:-1]):
            knots = sorted(
                {x for d in (upper, lower) for x, _ in d.get("boundary", [])}
            )

            def elevation(layer, x):
                return (
                    interp(layer["boundary"], x)
                    if "boundary" in layer
                    else layer["bottom_elev"]
                )

            for depth in depths:
                seeds = []

                def seam(t, depth=depth, upper=upper, lower=lower, knots=knots):
                    if np.any(t < 0) or np.any(t > 1):
                        return None
                    a = entry_range[0] + t[0] * (entry_range[1] - entry_range[0])
                    b = exit_range[0] + t[1] * (exit_range[1] - exit_range[0])
                    l = a + (b - a) * (0.01 + 0.44 * t[2])
                    h = b - (b - a) * (0.01 + 0.44 * t[3])
                    if h <= l:
                        return None
                    inner = []
                    for x in [l, *[k for k in knots if l < k < h], h]:
                        top, bottom = elevation(upper, x), elevation(lower, x)
                        if not math.isfinite(top - bottom) or top <= bottom:
                            return None
                        f = t[4] + (t[5] - t[4]) * (x - l) / (h - l)
                        y = bottom + (0.001 + 0.998 * f) * (top - bottom)
                        if y >= model.surface_y(x):
                            return None
                        inner.append((float(x), float(y)))
                    return evaluate(
                        [
                            (float(a), model.surface_y(a)),
                            *inner,
                            (float(b), model.surface_y(b) - depth),
                        ],
                        depth,
                    )

                for t in samples6:
                    r = seam(t)
                    if r is not None:
                        seeds.append((r, t))
                for initial, t in sorted(seeds, key=lambda pair: pair[0]["FS"])[:limit]:
                    pool = [initial]

                    def score(step, t=t, pool=pool):
                        r = seam(t + step)
                        if not r:
                            return 1e9
                        if r["FS"] < pool[0]["FS"]:
                            pool[0] = r
                        return r["FS"]

                    done = _pattern_minimum(score, 6, iterations, step=0.08)
                    pool[0]["seam_converged"] = done
                    pool[0]["seam_seed_FS"] = initial["FS"]
                    candidates.append(pool[0])
    if track_layers:
        # Follow the middle of each bounded stratum including its slope breaks.
        from slope_stability import interp

        for upper, lower in pairwise(model.layers[:-1]):
            knots = sorted(
                {x for d in (upper, lower) for x, y in d.get("boundary", [])}
            )

            def level(d, x):
                return interp(d["boundary"], x) if "boundary" in d else d["bottom_elev"]

            for a in (
                np.linspace(*entry_range, 3)
                if entry_range[0] != entry_range[1]
                else [entry_range[0]]
            ):
                for b in (
                    np.linspace(*exit_range, 3)
                    if exit_range[0] != exit_range[1]
                    else [exit_range[0]]
                ):
                    if a >= b:
                        continue
                    for u in (0.08, 0.2, 0.32):
                        for v in (0.68, 0.8, 0.92):
                            l, h = a + (b - a) * u, a + (b - a) * v
                            xs = [l, *[x for x in knots if l < x < h], h]
                            inner = [
                                (x, (level(upper, x) + level(lower, x)) / 2) for x in xs
                            ]
                            if all(
                                math.isfinite(y) and y < model.surface_y(x)
                                for x, y in inner
                            ):
                                seed_path(
                                    [
                                        (a, model.surface_y(a)),
                                        *inner,
                                        (b, model.surface_y(b) - model.crack_depth),
                                    ]
                                )
    if bedding is not None:
        for path in bedding_paths(model, **bedding):
            seed_path(path)
    for p in paths:
        path = profile(p)
        if len(path) < 3:
            raise ValueError("Use at least three vertices in seed paths")
        seed_path(path)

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
        seed_path(path)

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

    if swarm_steps:
        # Independent swarms for each crack and topology. Include virgin particles
        # over the full span to avoid restricting the search to one seeded seam.
        rng = np.random.default_rng(seed)
        for depth in depths:
            initial = [r for r in candidates if r["crack_depth"] == depth]
            for count in sorted({vertices, *(len(r["path"]) for r in initial)}):
                seeds = distinct(
                    [r for r in initial if len(r["path"]) == count], particles // 2
                )
                lo = entry_range[0]
                hi = exit_range[1]
                bottom = (
                    floor
                    if floor is not None
                    else min(model.surface_y(lo), model.surface_y(hi)) - model.H
                )
                top = max(
                    [
                        model.surface_y(lo),
                        model.surface_y(hi),
                        *[y for x, y in (model.ground or [])],
                    ]
                )
                if top <= bottom:
                    continue
                bounds = np.array(
                    [entry_range, exit_range] + [(lo, hi), (bottom, top)] * (count - 2)
                )
                span = bounds[:, 1] - bounds[:, 0]
                pos = rng.uniform(*bounds.T, size=(particles, len(span)))
                for i, rec in enumerate(seeds):
                    pts = rec["path"]
                    pos[i] = [pts[0][0], pts[-1][0], *np.ravel(pts[1:-1])]
                vel = rng.uniform(-0.08, 0.08, pos.shape) * span
                personal = pos.copy()
                costs = np.full(particles, np.inf)
                for step in range(swarm_steps):
                    for i, z in enumerate(pos):
                        a, b = z[:2]
                        inner = sorted(map(tuple, z[2:].reshape(-1, 2)))
                        path = [
                            (a, model.surface_y(a)),
                            *inner,
                            (b, model.surface_y(b) - depth),
                        ]
                        r = evaluate(path, depth)
                        if r and r["FS"] < costs[i]:
                            personal[i] = z
                            costs[i] = r["FS"]
                            candidates.append(r)
                    leader = (
                        personal[costs.argmin()]
                        if np.isfinite(costs).any()
                        else rng.uniform(*bounds.T)
                    )
                    vel = (
                        0.72 * vel
                        + 1.49 * rng.random(pos.shape) * (personal - pos)
                        + 1.49 * rng.random(pos.shape) * (leader - pos)
                    )
                    pos = np.clip(
                        pos + np.clip(vel, -0.25 * span, 0.25 * span), *bounds.T
                    )

    refined = []
    for start in distinct(candidates, 2 * limit):
        best = start
        original = np.array(start["path"], float)
        mask = np.ones_like(original, bool)
        mask[[0, -1], 1] = False
        mask[0, 0] = entry_range[0] != entry_range[1]
        mask[-1, 0] = exit_range[0] != exit_range[1]

        def objective(step, original=original, mask=mask, depth=start["crack_depth"]):
            nonlocal best
            path = original.copy()
            path[mask] += step * model.H
            path[0, 1] = model.surface_y(path[0, 0])
            path[-1, 1] = model.surface_y(path[-1, 0]) - depth
            r = evaluate(path.tolist(), depth)
            if r is None:
                return 1.0e9
            if r["FS"] < best["FS"]:
                best = r
            return r["FS"]

        size = mask.sum()
        if refinement == "pattern":
            converged = _pattern_minimum(objective, size, iterations)
        else:
            fit = minimize(
                objective,
                np.zeros(size),
                method="Nelder-Mead",
                options={
                    "initial_simplex": np.vstack(
                        [np.zeros(size), 0.015 * np.eye(size)]
                    ),
                    "maxiter": iterations,
                    "adaptive": True,
                    "xatol": 0.0005,
                },
            )
            converged = bool(fit.success)
        best["seed_FS"] = start["FS"]
        best["refinement_converged"] = converged
        refined.append(best)
    finalists = refined + candidates
    if audit_slices is not None:
        # The optimizer never sees this mesh. Repeat screening at higher
        # density to detect branch switching and contact loss near the crest.
        audited = []
        seen = set()
        for r in sorted(finalists, key=lambda z: z["FS"]):
            depth = r["crack_depth"]
            key = (depth, tuple(map(tuple, r["path"])))
            if key in seen:
                continue
            seen.add(key)
            final = sections[depth].analyze_surface(
                r["path"], audit_slices, resolve_layers=resolve_layers
            )
            trials += 1
            if not model._valid(final):
                reject("audit equilibrium")
                continue
            if has_tension(final) and not allow_tension:
                screen(final, depth, "audit tension")
                continue
            if max(s["height"] for s in final["slices"]) < min_depth:
                reject("audit depth")
                continue
            if check_crest:
                final["crest_margin"] = dry_crest_margin(sections[depth], final)
                if final["crest_margin"] < -1e-8 and not allow_tension:
                    screen(final, depth, "audit crest tension")
                    continue
            change = abs(r["FS"] / final["FS"] - 1)
            if change > mesh_tolerance:
                screen(r, depth, "audit mesh change")
                continue
            valid += 1
            for field in (
                "crack_depth",
                "mode_location",
                "seed_FS",
                "refinement_converged",
                "seam_seed_FS",
                "seam_converged",
                "coarse_FS",
            ):
                if field in r:
                    final[field] = r[field]
            final.update(
                confirmation_FS=r["FS"],
                mesh_change=change,
                warnings=list(dict.fromkeys(r["warnings"] + final["warnings"])),
            )
            audited.append(final)
        finalists = audited
    modes = distinct(finalists, limit)
    for mode in modes:
        mode.setdefault("refinement_converged", False)
        mode.setdefault("seed_FS", mode["FS"])
    notes = list(modes[0]["warnings"]) if modes else []
    if excluded and (not modes or excluded["FS"] < modes[0]["FS"]):
        notes.append(
            f"Lower FS {excluded['FS']:.4g} excluded by {excluded['reason']} screening. Review the excluded path and crack geometry."
        )
    return {
        "requires_review": bool(
            notes or not modes or not modes[0]["refinement_converged"]
        ),
        "lowest_excluded": excluded,
        "critical": modes[0] if modes else None,
        "modes": modes,
        "n_trials": trials,
        "n_valid": valid,
        "rejected": rejected,
        "warnings": notes,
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
