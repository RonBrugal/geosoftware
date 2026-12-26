"""Triangular Darcy FEM and fixed-surface drawdown calculations."""

import math
from copy import copy, deepcopy

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from slope_equilibrium import solve


class DarcyMesh:
    """Linear saturated Darcy flow on a user-defined 2D triangular mesh."""

    def __init__(self, nodes, triangles, kx, ky=None, storage=0.0, *, radial=False):
        self.xy = np.asarray(nodes, float)
        if not np.issubdtype(np.asarray(triangles).dtype, np.integer):
            raise ValueError("Use integer node indices")
        self.cells = np.asarray(triangles, int)
        if (
            self.xy.ndim != 2
            or self.xy.shape[1] != 2
            or not np.isfinite(self.xy).all()
            or self.cells.ndim != 2
            or self.cells.shape[1] != 3
            or not len(self.cells)
            or self.cells.min() < 0
            or self.cells.max() >= len(self.xy)
        ):
            raise ValueError("Invalid triangular mesh")
        n = len(self.xy)
        x, y = self.xy[self.cells].transpose(2, 0, 1)
        area2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (
            y[:, 1] - y[:, 0]
        )
        if (area2 <= 0).any():
            raise ValueError("Use nondegenerate counterclockwise cells")
        self.area = area2 / 2
        self.radial = radial
        if radial and x.min() < 0:
            raise ValueError("Axisymmetric radius must be nonnegative.")
        # Volume per radian or per unit width. Integrate r*N_i exactly for storage.
        self.volume = self.area * x.mean(axis=1) if radial else self.area
        self.lump = (
            self.area[:, None] * (x.sum(axis=1, keepdims=True) + x) / 12
            if radial
            else np.repeat(self.area[:, None] / 3, 3, axis=1)
        )
        self.B = (
            np.stack(
                [
                    np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1),
                    np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1),
                ],
                axis=1,
            )
            / area2[:, None, None]
        )
        self.k = np.column_stack(
            [
                np.broadcast_to(v, self.area.shape)
                for v in (kx, kx if ky is None else ky)
            ]
        )
        if not np.isfinite(self.k).all() or self.k.min() <= 0:
            raise ValueError("Invalid conductivity")
        self.principal_k = self.k.copy()
        self.orient(0.0)
        masses = self.lump * np.broadcast_to(storage, self.area.shape)[:, None]
        if not np.isfinite(masses).all() or masses.min() < 0:
            raise ValueError("Invalid storage")
        self.mass = np.bincount(self.cells.ravel(), masses.ravel(), minlength=n)
        self.mesh = Triangulation(*self.xy.T, triangles=self.cells)

    def orient(self, degrees):
        """Rotate the principal conductivity tensor from the global x direction."""
        theta = np.radians(np.broadcast_to(degrees, self.area.shape))
        if not np.isfinite(theta).all():
            raise ValueError("Non-finite hydraulic orientation.")
        c, s = np.cos(theta), np.sin(theta)
        a, b = self.principal_k.T
        self.tensor = np.empty((len(theta), 2, 2))
        self.tensor[:, 0, 0] = a * c * c + b * s * s
        self.tensor[:, 1, 1] = a * s * s + b * c * c
        self.tensor[:, 1, 0] = self.tensor[:, 0, 1] = (a - b) * s * c
        self.k = self.tensor.diagonal(axis1=1, axis2=2)
        n = len(self.xy)
        local = self.local = np.einsum(
            "eai,eab,ebj,e->eij", self.B, self.tensor, self.B, self.volume
        )
        self.K = coo_matrix(
            (
                local.ravel(),
                (
                    self.cells.repeat(3, axis=1).ravel(),
                    np.tile(self.cells, (1, 3)).ravel(),
                ),
            ),
            shape=(n, n),
        ).tocsr()

    def darcy_flux(self, h):
        return -np.einsum("eab,ebi,ei->ea", self.tensor, self.B, h[self.cells])

    def solve(self, heads, *, source=None, previous=None, dt=None):
        """Prescribed total heads by node. Remaining edges are no-flow unless loaded."""
        n = len(self.xy)
        A = self.K
        b = np.zeros(n) if source is None else np.asarray(source, float).copy()
        if not heads or b.shape != (n,) or not np.isfinite(b).all():
            raise ValueError("Missing boundary or invalid nodal flow")
        if previous is not None or dt is not None:
            if (
                dt is None
                or not 0 < dt < math.inf
                or np.shape(previous) != (n,)
                or self.mass.max() <= 0
            ):
                raise ValueError(
                    "Transient calculation requires positive storage, step and previous heads"
                )
            A = A + diags(self.mass / dt)
            b += self.mass * np.asarray(previous) / dt
        if not all(
            isinstance(a, (int, np.integer)) and math.isfinite(v)
            for a, v in heads.items()
        ):
            raise ValueError("Expected finite nodal heads at integer indices")
        fixed = np.array(list(heads), int)
        if fixed.min() < 0 or fixed.max() >= n:
            raise ValueError("Invalid head node")
        h = np.zeros(n)
        h[fixed] = list(heads.values())
        free = np.setdiff1d(np.arange(n), fixed)
        h[free] = spsolve(A[free][:, free], (b - A @ h)[free])
        residual = A @ h - b
        if not np.isfinite(h).all() or not np.allclose(
            residual[free], 0, atol=1e-8 * max(1.0, np.abs(residual).max())
        ):
            raise ArithmeticError("Seepage did not balance")
        return {
            "head": h,
            "flux": self.darcy_flux(h),
            "reactions": residual,
        }

    def pressures(self, head, gamma_w=9.81, *, signed=False):
        if not 0 < gamma_w < math.inf:
            raise ValueError("Invalid water weight")
        interp = LinearTriInterpolator(self.mesh, np.asarray(head, dtype=float))

        def pressure(points):
            x, y = np.asarray(points, float).T
            pressure_head = interp(x, y).filled(np.nan) - y
            return gamma_w * (
                pressure_head if signed else np.maximum(0.0, pressure_head)
            )

        return pressure


def _at_level(model, level):
    if model.ground:
        l, r = model.ground[0][0], model.ground[-1][0]
    else:
        l, r = -1.0e10, 1.0e10
    p = copy(model)
    p._pool_level = level
    p.ponds = [(l, r, level)]
    p.water_line = [(l, level), (r, level)]
    return p


def dww_strength(sigma, tau, cohesion, phi, c_r, phi_r):
    """USACE EM 1110-2-1902 Appendix G, Eqs G-7 to G-12. Angles in degrees.

    A noncompressive minor principal stress leaves no finite stress ratio.
    Return the smaller endpoint in that case and flag the slice for review.
    """
    if not all(0 <= v < math.inf for v in (tau, cohesion, c_r)) or not (
        math.isfinite(sigma) and 0 <= phi < 90 and 0 <= phi_r < 90
    ):
        raise ValueError("Invalid consolidation stress or strength parameters")
    p, r = map(math.radians, (phi, phi_r))
    sn, cs = math.sin(p), math.cos(p)
    iso = (c_r * math.cos(r) + max(0.0, sigma) * math.sin(r)) * cs / (1 - math.sin(r))
    drained = cohesion + max(0.0, sigma) * math.tan(p)
    minor = sigma + tau * (sn - 1) / cs
    k_c = 1 + 2 * tau / (cs * minor) if minor > 0 else None
    k_f = (
        (sigma + cohesion * cs) * (1 + sn) / ((sigma - cohesion * cs) * (1 - sn))
        if sigma > cohesion * cs
        else None
    )
    warning = None
    if k_c is None or k_f is None:
        warning = "Noncompressive principal stress. Lower endpoint used."
        fraction = float(drained < iso)
    elif k_f == 1:
        fraction = 1.0  # frictionless, cohesionless drained material
    else:
        fraction = (k_c - 1) / (k_f - 1)
        if fraction > 1:
            warning = "Initial stresses beyond failure. Interpolation limited to Kf."
            fraction = 1.0
    return {
        "sigma_c": sigma,
        "tau_c": tau,
        "Kc": k_c,
        "Kf": k_f,
        "su_iso": iso,
        "su_failure": drained,
        "fraction": fraction,
        "su": (1 - fraction) * iso + fraction * drained,
        "warning": warning,
    }


def rapid_drawdown(
    model,
    circle,
    initial,
    final,
    *,
    method="three_stage",
    r_envelope=None,
    b_bar=1.0,
    initial_pressure=None,
    final_pressure=None,
    entry_range=None,
    exit_range=None,
):
    """Horizontal pool with level falling on entire modeled slope, frozen wet weights.
    The three-stage option uses the Duncan-Wright-Wong stress path.
    Optional pressure fields replace hydrostatic base pressures, in stress units.
    """
    if (
        not -math.inf < final < initial < math.inf
        or method not in ("two_stage", "three_stage", "b_bar")
        or not 0 <= b_bar <= 1
    ):
        raise ValueError("Invalid drawdown")
    if (
        model.pressure_field is not None
        or model.ru is not None
        or model.water_line
        or model.gwt_depth is not None
        or model.crack_water
        or model.ponds
    ):
        raise ValueError("Specify pool levels only for drawdown")
    if method != "b_bar" and any(
        any(k in l for k in ("power", "directional", "hoek_brown", "joints"))
        for l in model.layers
    ):
        raise ValueError("R-envelope stages require Mohr-Coulomb materials")
    if model.supports:
        raise ValueError("Recalculate support limits separately at each water level")
    old = _at_level(model, initial)
    if method == "b_bar" and (
        initial_pressure is not None or final_pressure is not None
    ):
        raise ValueError("B-bar requires hydrostatic pool levels")
    if initial_pressure is not None:

        def initial_field(points):
            v = np.asarray(initial_pressure(points), float)
            if v.shape != (len(points),) or not np.isfinite(v).all():
                raise ValueError("Missing initial pressure along slip base")
            return np.maximum(v, 0.0)

        old.pressure_field = initial_field
    first = old.analyze_circle(*circle, entry_range=entry_range, exit_range=exit_range)
    if not first["converged"]:
        return {
            "initial": first,
            "FS": None,
            "converged": False,
            "note": "Initial stage failed",
        }
    lowered = _at_level(model, final)
    # Retain saturated weights as the external load drops.
    lowered.water_line = old.water_line
    trial = lowered.analyze_circle(
        *circle, entry_range=(first["x_entry"],) * 2, exit_range=(first["x_exit"],) * 2
    )
    if "slices" not in trial or any(
        trial[key] != first[key] for key in ("x_entry", "x_exit", "num_slices")
    ):
        return {
            "initial": first,
            "FS": None,
            "converged": False,
            "note": "Drawdown changed geometry",
        }

    def fresh(src):
        return deepcopy(
            {
                k: src[k]
                for k in (
                    "xc",
                    "yc",
                    "R",
                    "slices",
                    "num_slices",
                    "x_entry",
                    "x_exit",
                    "end_heights",
                    "crack_thrust",
                )
                if k in src
            }
        )

    state = fresh(trial)
    slices = state["slices"]
    if final_pressure is not None:
        pressure = np.asarray(
            final_pressure([(s["x_mid"], s["base_y"]) for s in slices]), float
        )
        if pressure.shape != (len(slices),) or not np.isfinite(pressure).all():
            raise ValueError("Missing final pressure along slip base")
    else:
        pressure = [model.gamma_w * (final - s["base_y"]) for s in slices]
    for s, p in zip(slices, pressure):
        s["final_u"] = max(0.0, float(p))
    warnings = []
    for s, t in zip(state["slices"], first["slices"]):
        x, y = s["x_mid"], s["base_y"]
        if method == "b_bar":
            loss = max(0, initial - model.surface_y(x)) - max(
                0, final - model.surface_y(x)
            )
            s["u"] = max(0.0, t["u"] - b_bar * model.gamma_w * loss)
            continue
        layer = model._layer_at(y, x)
        if layer.get("drained") or (
            method == "two_stage" and y >= initial and initial_pressure is None
        ):
            s["u"] = s["final_u"]
            continue
        envelope = layer.get("r_envelope", r_envelope)
        if envelope is None:
            raise ValueError("Missing R envelope for undrained layer")
        c, phi = envelope
        if not (0 <= c < math.inf and 0 <= phi < 90):
            raise ValueError("Invalid R envelope")
        length = t["base_length"]
        sigma = t["N_eff"] / length
        if method == "three_stage":
            tau = t["resisting"] / first.get("FS_uncorrected", first["FS"]) / length
            path = dww_strength(sigma, tau, t["c_base"], t["phi_base"], c, phi)
            if path["warning"]:
                warnings.append(f"x={x:g} {path['warning']}")
            s["stress_path"] = path
            su = path["su"]
        else:
            su = c + max(0.0, sigma) * math.tan(math.radians(phi))
        s.pop("power", None)
        s.update(c_base=su, phi_base=0.0, u=0.0, su=su)
    second = lowered._review(solve(lowered, state))
    out = {"initial": first, "second": second}
    if method == "three_stage" and second["converged"]:
        third = fresh(second)
        for s, t in zip(third["slices"], trial["slices"]):
            if "su" not in s:
                continue
            u = s["final_u"]
            sigma = max(0.0, s["N_eff"] / s["base_length"] - u)
            drained = t["c_base"] + sigma * math.tan(math.radians(t["phi_base"]))
            s["stress_path"].update(
                sigma_d=sigma,
                drained_strength=drained,
                governing="drained" if drained < s["su"] else "undrained",
            )
            if drained < s["su"]:
                s.update(c_base=t["c_base"], phi_base=t["phi_base"], u=u)
        out["third"] = lowered._review(solve(lowered, third))
    result = out.get("third", second)
    return dict(
        out,
        warnings=warnings
        + list(
            dict.fromkeys(
                w for stage in out.values() for w in stage.get("warnings", [])
            )
        ),
        FS=result["FS"],
        converged=result["converged"],
        note=result.get("note"),
    )


def search_drawdown(
    model,
    initial,
    final,
    *,
    circles=(),
    grid=None,
    iterations=16,
    crack_depths=(),
    allow_tension=False,
    starts=1,
    **parameters,
):
    """Search each stage independently while retaining full same-circle histories.

    grid accepts the bounds and density of search_critical_circle. An omitted grid
    uses the default grid unless explicit circles were supplied. Setting iterations
    to zero evaluates the seeds alone. Only the terminal governing history supplies FS.
    """
    from collections import Counter

    from slope_analysis import _pattern_minimum

    method = parameters.get("method", "three_stage")
    if not (
        -math.inf < final < initial < math.inf
        and method in ("three_stage", "two_stage", "b_bar")
        and isinstance(iterations, int)
        and iterations >= 0
        and isinstance(starts, int)
        and starts >= 1
    ):
        raise ValueError("Invalid drawdown search")
    names = ["initial", "second"]
    if method == "three_stage":
        names.append("third")
    seeds = list(circles)
    options = dict(grid or {})
    options["refine"] = False
    if grid is not None or not seeds:
        if options.get("xc_range") is None:
            options["xc_range"] = (-0.5 * model.L_slope, 1.5 * model.L_slope)
        if options.get("yc_range") is None:
            options["yc_range"] = (1.01 * model.H, 4 * model.H)
    if any(key in parameters for key in ("entry_range", "exit_range")):
        raise ValueError("Supply daylight ranges inside grid")
    depths = tuple(dict.fromkeys([model.crack_depth, *crack_depths]))
    sections = {}
    best = {}
    rejected = Counter()
    scores = {}
    excluded = None
    trial_count = 0
    valid = 0
    limits = options.get("max_depth_below_toe")
    if limits is None and (grid is not None or not seeds):
        limits = model.H

    def evaluate(v, depth):
        nonlocal trial_count, valid, excluded
        x, y, r = map(float, v)
        entry = options.get("entry_range")
        if entry and entry[0] == entry[1]:
            r = math.hypot(x - entry[0], y - model.surface_y(entry[0]))
        key = (x, y, r, depth)
        if key in scores:
            return scores[key]
        trial_count += 1
        values = scores[key] = {}
        if (
            r <= 0
            or not all(map(math.isfinite, key))
            or any(
                options.get(k) is not None
                and not options[k][0] <= value <= options[k][1]
                for k, value in [("xc_range", x), ("yc_range", y)]
            )
        ):
            rejected["bounds"] += 1
            return values
        history = rapid_drawdown(
            sections[depth],
            (x, y, r),
            initial,
            final,
            entry_range=entry,
            exit_range=options.get("exit_range"),
            **parameters,
        )
        first = history["initial"]
        if not model._valid(first):
            rejected["initial equilibrium"] += 1
            return values
        if (
            (limits is not None and first["lowest"] < -limits - model.H * 1e-9)
            or max(s["height"] for s in first["slices"]) < options.get("min_depth", 0.0)
            or any(
                options.get(k)
                and not options[k][0] - model.H * 1e-8
                <= first[t]
                <= options[k][1] + model.H * 1e-8
                for t, k in [("x_entry", "entry_range"), ("x_exit", "exit_range")]
            )
        ):
            rejected["geometry"] += 1
            return values
        for name in names:
            stage = history.get(name)
            if not stage or not model._valid(stage):
                rejected[name + " equilibrium"] += 1
                return values
            if not allow_tension and (
                stage.get("warnings")
                or (
                    name != "initial"
                    and any(
                        s.get("stress_path", {}).get("warning") for s in stage["slices"]
                    )
                )
            ):
                rejected[name + " stress"] += 1
                terminal = history.get(names[-1])
                if (
                    terminal
                    and model._valid(terminal)
                    and (excluded is None or terminal["FS"] < excluded["FS"])
                ):
                    excluded = {
                        "circle": (x, y, r),
                        "crack_depth": depth,
                        "stage": name,
                        "FS": terminal["FS"],
                        "warnings": history.get("warnings", []),
                    }
                return values
            values[name] = stage["FS"]
            if name not in best or values[name] < best[name]["FS"]:
                best[name] = {
                    "circle": (x, y, r),
                    "crack_depth": depth,
                    "FS": values[name],
                    "history": history,
                }
        valid += 1
        return values

    for d in depths:
        if not model.crack_water <= d < math.inf:
            raise ValueError("Invalid crack depth")
        m = sections[d] = copy(model)
        m.crack_depth = d
        if grid is not None or not seeds:
            high = _at_level(m, initial)
            high.pressure_field = parameters.get("initial_pressure")
            candidates = high.search_critical_circle(**options)
            for t in candidates["trials"]:
                evaluate((t["xc"], t["yc"], t["R"]), d)
        for circle in seeds:
            evaluate(circle, d)

    # Re-evaluate the full stress path even when optimizing a later stage.
    optimized = {}
    for name in names:
        if name not in best or not iterations:
            continue
        origins = []
        for key in sorted(
            (k for k, v in scores.items() if name in v), key=lambda k: scores[k][name]
        ):
            if all(
                key[3] != other[3] or math.dist(key[:3], other[:3]) > 0.1 * model.H
                for other in origins
            ):
                origins.append(key)
                if len(origins) == starts:
                    break
        for key in origins:
            origin = np.array(key[:3])
            d = key[3]
            reached = [scores[key][name]]

            def objective(step, origin=origin, d=d, name=name, reached=reached):
                value = evaluate(origin + model.H * step, d).get(name, 1e9)
                reached[0] = min(reached[0], value)
                return value

            converged = _pattern_minimum(objective, 3, iterations, step=0.05)
            if (
                converged
                and best[name]["crack_depth"] == d
                and reached[0] == best[name]["FS"]
            ):
                optimized[name] = best[name]["circle"]
    for name, record in best.items():
        record["refinement_converged"] = optimized.get(name) == record["circle"]
    last = best.get(names[-1])
    history = last["history"] if last else None
    warnings = (
        list(history["warnings"]) if last else ["No admissible terminal mechanism"]
    )
    if any("stress" in reason for reason in rejected):
        warnings.append(
            "Stress screening excluded mechanisms. Review tension, cracks and strength assumptions."
        )
    lower = bool(excluded and (not last or excluded["FS"] < last["FS"]))
    if lower:
        warnings.append(
            f"Lower terminal FS {excluded['FS']:.4g} excluded at {excluded['stage']} stage. Check stress path and trial bounds."
        )
    if last:
        if any(
            abs(coord - bound) <= 0.001 * model.H
            for k, coord in zip(("xc_range", "yc_range"), last["circle"][:2])
            for bound in options.get(k, ())
        ):
            warnings.append("Governing center at a search limit. Expand the grid.")
        if len(depths) > 1 and last["crack_depth"] == max(depths):
            warnings.append(
                "Governing crack at maximum trial depth. Check geological plausibility."
            )
    if last and iterations and not last["refinement_converged"]:
        warnings.append("Final surface refinement unconfirmed")
    return {
        "lowest_excluded": excluded,
        "requires_review": bool(warnings or not last),
        "critical_by_stage": best,
        "stages": history,
        "FS": last["FS"] if last else None,
        "critical": history[names[-1]] if last else None,
        "converged": bool(last),
        "n_trials": trial_count,
        "n_valid": valid,
        "rejected": dict(rejected),
        "warnings": warnings,
    }
