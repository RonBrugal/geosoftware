"""Generation, refinement and independent auditing of noncircular slip surfaces."""

import math
from copy import copy
from dataclasses import dataclass, field
from itertools import pairwise, product

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc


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
        or any("power" in layer for layer in model.layers)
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
    from slope_stability import interp, profile

    bed = profile(profile_points)
    for a, b, left, right, offset in product(entries, exits, starts, ends, offsets):
        if not (a < left < right < b and bed[0][0] <= left and right <= bed[-1][0]):
            continue
        knots = [left, *[x for x, y in bed if left < x < right], right]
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


@dataclass
class _SurfaceSearch:
    """Screening criteria and diagnostics shared by every candidate generator."""

    model: object
    sections: dict
    entry_range: tuple
    exit_range: tuple
    floor: float | None
    min_depth: float
    min_width: float
    max_angle: float
    convex: bool
    allow_tension: bool
    resolve_layers: bool
    check_sides: bool
    check_crest: bool
    confirm_slices: int | None
    mesh_tolerance: float | None
    trials: int = field(init=False, default=0)
    valid: int = field(init=False, default=0)
    rejected: dict = field(init=False, default_factory=dict)
    excluded: dict | None = field(init=False, default=None)

    def has_tension(self, r):
        if (
            self.check_sides
            and self.model.mode in ("janbu", "swedish")
            and min(s["E_right"] for s in r["slices"])
            < -1e-7 * sum(s["W"] for s in r["slices"])
        ):
            r["warnings"].append("Tensile interslice force")
        return any(
            "tensile" in w.lower() or "tension" in w.lower()
            for w in r.get("warnings", [])
        )

    def screen(self, r, depth, reason):
        """Keep the lowest rejected FS even if no candidate survives the checks."""
        if self.excluded is None or r["FS"] < self.excluded["FS"]:
            self.excluded = {
                "FS": r["FS"],
                "path": r["path"],
                "crack_depth": depth,
                "reason": reason,
                "contact_review": r["contact_review"],
            }
        return self.reject(reason)

    def reject(self, reason):
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def evaluate(self, path, depth):
        self.trials += 1
        a, b = path[0][0], path[-1][0]
        if not (
            self.entry_range[0] <= a <= self.entry_range[1]
            and self.exit_range[0] <= b <= self.exit_range[1]
            and a < b
        ) or (self.floor is not None and min(y for x, y in path) < self.floor):
            return self.reject("bounds")
        last = -math.inf
        for (x, y), (u, v) in pairwise(path):
            if u <= x or u - x < self.min_width:
                return self.reject("geometry")
            angle = math.degrees(math.atan2(v - y, u - x))
            if abs(angle) > self.max_angle or (self.convex and angle < last - 1e-8):
                return self.reject("shape")
            last = angle
        try:
            r = self.sections[depth].analyze_surface(
                path, resolve_layers=self.resolve_layers
            )
        except ValueError as exc:
            if str(exc) != "Disconnected path":
                raise
            return self.reject("geometry")
        if not self.model._valid(r):
            return self.reject(r.get("note", "equilibrium"))
        if max(s["height"] for s in r["slices"]) < self.min_depth:
            return self.reject("shallow")
        if self.has_tension(r) and not self.allow_tension:
            return self.screen(r, depth, "tension")
        if self.confirm_slices is not None:
            r = self._confirm(path, depth, r)
            if r is None:
                return None
        if self.check_crest:
            r["crest_margin"] = dry_crest_margin(self.sections[depth], r)
            if r["crest_margin"] < -1e-8:
                if not self.allow_tension:
                    return self.screen(r, depth, "crest tension")
                r["warnings"].append("Tensile limit at crest")
        r["crack_depth"] = depth
        self.valid += 1
        # Normalize the sample count so separation is measured in model lengths.
        yy = np.interp(np.linspace(a, b, 33), *zip(*r["path"]))
        r["mode_location"] = np.r_[a, b, yy / np.sqrt(len(yy))]
        return r

    def _confirm(self, path, depth, r):
        fine = self.sections[depth].analyze_surface(
            path, self.confirm_slices, resolve_layers=self.resolve_layers
        )
        if not self.model._valid(fine):
            return self.reject("fine equilibrium")
        if self.has_tension(fine) and not self.allow_tension:
            return self.screen(fine, depth, "fine tension")
        if max(s["height"] for s in fine["slices"]) < self.min_depth:
            return self.reject("fine shallow")
        fine["mesh_change"] = abs(r["FS"] / fine["FS"] - 1)
        if (
            self.mesh_tolerance is not None
            and fine["mesh_change"] > self.mesh_tolerance
        ):
            return self.screen(fine, depth, "mesh change")
        fine["coarse_FS"] = r["FS"]
        fine["warnings"] = list(dict.fromkeys(r["warnings"] + fine["warnings"]))
        return fine

    def audit(self, finalists, audit_slices):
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
            final = self.sections[depth].analyze_surface(
                r["path"], audit_slices, resolve_layers=self.resolve_layers
            )
            self.trials += 1
            if not self.model._valid(final):
                self.reject("audit equilibrium")
                continue
            if self.has_tension(final) and not self.allow_tension:
                self.screen(final, depth, "audit tension")
                continue
            if max(s["height"] for s in final["slices"]) < self.min_depth:
                self.reject("audit depth")
                continue
            if self.check_crest:
                final["crest_margin"] = dry_crest_margin(self.sections[depth], final)
                if final["crest_margin"] < -1e-8 and not self.allow_tension:
                    self.screen(final, depth, "audit crest tension")
                    continue
            change = abs(r["FS"] / final["FS"] - 1)
            if change > self.mesh_tolerance:
                self.screen(r, depth, "audit mesh change")
                continue
            self.valid += 1
            for key in (
                "crack_depth",
                "mode_location",
                "seed_FS",
                "refinement_converged",
                "seam_seed_FS",
                "seam_converged",
                "coarse_FS",
            ):
                if key in r:
                    final[key] = r[key]
            final.update(
                confirmation_FS=r["FS"],
                mesh_change=change,
                warnings=list(dict.fromkeys(r["warnings"] + final["warnings"])),
            )
            audited.append(final)
        return audited

    def report(self, modes):
        for mode in modes:
            mode.setdefault("refinement_converged", False)
            mode.setdefault("seed_FS", mode["FS"])
        notes = list(modes[0]["warnings"]) if modes else []
        if self.excluded and (not modes or self.excluded["FS"] < modes[0]["FS"]):
            notes.append(
                f"Lower FS {self.excluded['FS']:.4g} excluded by {self.excluded['reason']} screening. Review the excluded path and crack geometry."
            )
        return {
            "requires_review": bool(
                notes or not modes or not modes[0]["refinement_converged"]
            ),
            "lowest_excluded": self.excluded,
            "critical": modes[0] if modes else None,
            "modes": modes,
            "n_trials": self.trials,
            "n_valid": self.valid,
            "rejected": self.rejected,
            "warnings": notes,
        }

    def seed_path(self, path):
        """Recompute weight, water thrust and slice forces for each crack depth."""
        b = path[-1][0]
        for depth in self.sections:
            trial = (
                path
                if depth == self.model.crack_depth
                else [*path[:-1], (b, self.model.surface_y(b) - depth)]
            )
            result = self.evaluate(trial, depth)
            if result is not None:
                yield result


def _bounded_layers(model):
    """Yield each bounded stratum with all breaks in its top and bottom profiles."""
    for upper, lower in pairwise(model.layers[:-1]):
        knots = sorted(
            {x for layer in (upper, lower) for x, _ in layer.get("boundary", [])}
        )
        yield upper, lower, knots


def _elevation(layer, x):
    from slope_stability import interp

    return interp(layer["boundary"], x) if "boundary" in layer else layer["bottom_elev"]


def _within(bounds, fraction):
    return bounds[0] + fraction * (bounds[1] - bounds[0])


def _seam_trial(search, layer, depth, t):
    """Tie interior vertices to the seam so even thin or kinked bands are preserved."""
    model = search.model
    upper, lower, knots = layer
    if np.any(t < 0) or np.any(t > 1):
        return None
    a, b = _within(search.entry_range, t[0]), _within(search.exit_range, t[1])
    left = a + (b - a) * (0.01 + 0.44 * t[2])
    right = b - (b - a) * (0.01 + 0.44 * t[3])
    if right <= left:
        return None
    inner = []
    for x in [left, *[k for k in knots if left < k < right], right]:
        top, bottom = _elevation(upper, x), _elevation(lower, x)
        if not math.isfinite(top - bottom) or top <= bottom:
            return None
        f = t[4] + (t[5] - t[4]) * (x - left) / (right - left)
        y = bottom + (0.001 + 0.998 * f) * (top - bottom)
        if y >= model.surface_y(x):
            return None
        inner.append((float(x), float(y)))
    return search.evaluate(
        [
            (float(a), model.surface_y(a)),
            *inner,
            (float(b), model.surface_y(b) - depth),
        ],
        depth,
    )


def _refine_seam(search, layer, depth, initial, t, iterations):
    best = initial

    def score(step):
        nonlocal best
        result = _seam_trial(search, layer, depth, t + step)
        if result is None:
            return 1e9
        if result["FS"] < best["FS"]:
            best = result
        return result["FS"]

    converged = _pattern_minimum(score, 6, iterations, step=0.08)
    best["seam_converged"] = converged
    best["seam_seed_FS"] = initial["FS"]
    return best


def _seam_candidates(search, samples, seed, limit, iterations):
    if len(search.model.layers) < 3:
        raise ValueError("Seam search requires a bounded stratum")
    points = qmc.LatinHypercube(d=6, seed=seed).random(samples)
    for layer in _bounded_layers(search.model):
        for depth in search.sections:
            seeds = []
            for t in points:
                result = _seam_trial(search, layer, depth, t)
                if result is not None:
                    seeds.append((result, t))
            for initial, t in sorted(seeds, key=lambda pair: pair[0]["FS"])[:limit]:
                yield _refine_seam(search, layer, depth, initial, t, iterations)


def _tracked_paths(search):
    """Follow the center of each bounded stratum, including its slope breaks."""

    def endpoints(bounds):
        return np.linspace(*bounds, 3) if bounds[0] != bounds[1] else [bounds[0]]

    model = search.model
    entries, exits = endpoints(search.entry_range), endpoints(search.exit_range)
    for upper, lower, knots in _bounded_layers(model):
        for a, b in product(entries, exits):
            if a >= b:
                continue
            for u, v in product((0.08, 0.2, 0.32), (0.68, 0.8, 0.92)):
                left, right = a + (b - a) * u, a + (b - a) * v
                xs = [left, *[x for x in knots if left < x < right], right]
                inner = [
                    (x, (_elevation(upper, x) + _elevation(lower, x)) / 2) for x in xs
                ]
                if all(math.isfinite(y) and y < model.surface_y(x) for x, y in inner):
                    yield [
                        (a, model.surface_y(a)),
                        *inner,
                        (b, model.surface_y(b) - model.crack_depth),
                    ]


def _seed_paths(search, paths, track_layers, bedding, samples, vertices, seed):
    from slope_stability import profile

    model, floor = search.model, search.floor
    if track_layers:
        yield from _tracked_paths(search)
    if bedding is not None:
        yield from bedding_paths(model, **bedding)
    for p in paths:
        path = profile(p)
        if len(path) < 3:
            raise ValueError("Use at least three vertices in seed paths")
        yield path

    # Stratify the endpoints, sag, skew and interior knot locations independently.
    for u in qmc.LatinHypercube(vertices + 2, seed=seed).random(samples):
        a, b = _within(search.entry_range, u[0]), _within(search.exit_range, u[1])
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
        yield path


def _distinct(results, count, sep):
    kept = []
    for r in sorted(results, key=lambda item: item["FS"]):
        if all(
            np.linalg.norm(r["mode_location"] - q["mode_location"]) >= sep for q in kept
        ):
            kept.append(r)
            if len(kept) == count:
                break
    return kept


def _swarm(search, depth, count, seeds, rng, particles, swarm_steps):
    model, floor = search.model, search.floor
    entry_range, exit_range = search.entry_range, search.exit_range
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
        return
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
            r = search.evaluate(path, depth)
            if r and r["FS"] < costs[i]:
                personal[i] = z
                costs[i] = r["FS"]
                yield r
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
        pos = np.clip(pos + np.clip(vel, -0.25 * span, 0.25 * span), *bounds.T)


def _add_swarms(search, candidates, seed, vertices, particles, swarm_steps, sep):
    """Use a separate swarm for each crack depth and vertex count."""
    rng = np.random.default_rng(seed)
    for depth in search.sections:
        initial = [r for r in candidates if r["crack_depth"] == depth]
        for count in sorted({vertices, *(len(r["path"]) for r in initial)}):
            seeds = _distinct(
                [r for r in initial if len(r["path"]) == count], particles // 2, sep
            )
            candidates.extend(
                _swarm(search, depth, count, seeds, rng, particles, swarm_steps)
            )


def _refine(search, start, refinement, iterations):
    model = search.model
    entry_range, exit_range = search.entry_range, search.exit_range
    depth = start["crack_depth"]
    best = start
    original = np.array(start["path"], float)
    mask = np.ones_like(original, bool)
    mask[[0, -1], 1] = False
    mask[0, 0] = entry_range[0] != entry_range[1]
    mask[-1, 0] = exit_range[0] != exit_range[1]

    def objective(step):
        nonlocal best
        path = original.copy()
        path[mask] += step * model.H
        path[0, 1] = model.surface_y(path[0, 0])
        path[-1, 1] = model.surface_y(path[-1, 0]) - depth
        r = search.evaluate(path.tolist(), depth)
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
                "initial_simplex": np.vstack([np.zeros(size), 0.015 * np.eye(size)]),
                "maxiter": iterations,
                "adaptive": True,
                "xatol": 0.0005,
            },
        )
        converged = bool(fit.success)
    best["seed_FS"] = start["FS"]
    best["refinement_converged"] = converged
    return best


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
    search = _SurfaceSearch(
        model,
        sections,
        entry_range,
        exit_range,
        floor=floor,
        min_depth=min_depth,
        min_width=min_width,
        max_angle=max_angle,
        convex=convex,
        allow_tension=allow_tension,
        resolve_layers=resolve_layers or seam_samples > 0,
        check_sides=check_sides,
        check_crest=check_crest,
        confirm_slices=confirm_slices,
        mesh_tolerance=mesh_tolerance,
    )

    candidates = []
    if seam_samples:
        candidates.extend(
            _seam_candidates(search, seam_samples, seed, limit, iterations)
        )
    for path in _seed_paths(
        search, paths, track_layers, bedding, samples, vertices, seed
    ):
        candidates.extend(search.seed_path(path))
    if swarm_steps:
        _add_swarms(search, candidates, seed, vertices, particles, swarm_steps, sep)

    refined = [
        _refine(search, start, refinement, iterations)
        for start in _distinct(candidates, 2 * limit, sep)
    ]
    finalists = refined + candidates
    if audit_slices is not None:
        finalists = search.audit(finalists, audit_slices)
    return search.report(_distinct(finalists, limit, sep))
