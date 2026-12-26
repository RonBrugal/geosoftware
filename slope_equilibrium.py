"""2D slice equilibrium. Positive x points uphill. Forces per unit out-of-plane width."""

import math

from scipy.optimize import brentq, root

from slope_mechanics import power_normal, power_strength


def solve(model, result):
    """Close the equations required by the selected method, without clipping FS.

    At a slice boundary E acts to the right on the slice to its right,
    X = k E acts upward. At the base N acts along (-sin a, cos a) and
    mobilized shear T acts upslope. No friction on tensile effective normals.
    For circular moment equilibrium use the true centre. Otherwise take
    moments about the left endpoint and enforce both force components.
    """
    slices = result["slices"]
    mode = model.mode
    if mode == "sarma":
        from slope_wedges import sarma

        if any("power" in s for s in slices):
            raise ValueError("Sarma requires linear shear strength")
        wedges = [
            {
                "weight": s["W"],
                "V": s["vertical"],
                "H": s["horizontal"],
                "angle": s["alpha_deg"],
                "length": s["base_length"],
                "passive_H": s.get("passive_horizontal", 0),
                "passive_V": s.get("passive_vertical", 0),
                "U": s["u"] * s["base_length"],
                "c": s["c_base"],
                "phi": s["phi_base"],
            }
            for s in slices
        ]
        answer = sarma(wedges, [s["side"] for s in slices[:-1]])
        for s, forces in zip(slices, answer.pop("forces", [])):
            s.update(forces)
        result.update(answer)
        if answer["converged"]:
            result.update(
                sum_resisting=sum(s["resisting"] for s in slices),
                sum_driving=sum(s["driving"] for s in slices),
            )
        return result
    circle = "R" in result
    if not circle and mode in ("ordinary", "bishop"):
        raise ValueError("Use Spencer, M-P, Janbu or Modified Swedish for a polyline")
    x0, y0 = (
        (result["xc"], result["yc"])
        if circle
        else (result["x_entry"], slices[0]["base_y"])
    )
    span = result["x_exit"] - result["x_entry"]
    scale = sum(s["vertical"] + abs(s["horizontal"]) for s in slices)
    length = max(span, result.get("R", 0))
    terms = []
    passive_moment = 0.0
    nonlinear = False
    applied = 0.0
    oms = 0.0
    for s in slices:
        x, y = s["x_mid"] - x0, s["base_y"] - y0
        sn, cs = s["sin"], s["cos"]
        V, H = s["vertical"], s["horizontal"]
        u = s["u"] * s["base_length"]
        c = s["c_base"] * s["base_length"]
        t = 0.0 if "power" in s else math.tan(math.radians(s["phi_base"]))
        moment = -x * V + y * H + s["couple"]
        applied += moment
        passive_moment += (
            -x * s.get("passive_vertical", 0)
            + y * s.get("passive_horizontal", 0)
            + s.get("passive_couple", 0)
        )
        nonlinear = nonlinear or "power" in s or "passive_vertical" in s
        n = V * cs - H * sn - u
        if mode == "ordinary":
            alternative = n + (u * sn * sn if model.ordinary_pressure == "base" else 0)
            s["alternate_resistance"] = (
                power_strength(s, alternative)
                if "power" in s
                else c + max(alternative, 0) * t
            )
        if model.ordinary_pressure == "vertical":
            n += u * sn * sn
        strength = power_strength(s, n) if "power" in s else c + max(n, 0) * t
        oms += strength
        if mode == "ordinary":
            s.update(N_eff=n, resisting=strength, driving=-moment / result["R"])
        f = 1.0
        if mode in ("corps2", "lowe"):
            left = s["right"] - s["width"]
            surface = math.atan2(
                model.surface_y(s["right"]) - model.surface_y(left), s["width"]
            )
            f = math.tan(surface if mode == "corps2" else (surface + math.asin(sn)) / 2)
        if mode == "mp":
            f = model.interslice_factor((s["right"] - result["x_entry"]) / span)
        terms.append((sn, cs, V, H, u, c, t, x * cs + y * sn, x * sn - y * cs, f))

    def reject(reason):
        result.update(FS=None, converged=False, note=reason)
        return result

    if not all(map(math.isfinite, (scale, oms, applied))):
        return reject("Nonfinite load or shear resistance")
    if scale <= 0 or oms <= 0:
        return reject("No positive load or shear resistance")
    if circle and -applied <= 1e-10 * scale * length:
        return reject("No net driving moment")
    if circle:
        result["FS_oms"] = oms * result["R"] / (-applied)
    if mode == "ordinary":
        if any("passive_vertical" in s for s in slices):
            return reject("Choose Bishop or a force method for passive reinforcement")
        if not math.isfinite(result["FS_oms"]):
            return reject("Nonfinite equilibrium")
        result.update(
            FS=result["FS_oms"],
            FS_other_pressure=sum(s["alternate_resistance"] for s in slices)
            * result["R"]
            / (-applied),
            sum_resisting=oms,
            sum_driving=-applied / result["R"],
            converged=True,
            moment_residual=0.0,
        )
        return result

    def balance(F, lam, save=False):
        # Eliminate N and T from slice force equilibrium, marching left to right.
        # Use the actual shear strength and reject singular denominators.
        E = X = 0.0
        M = applied + passive_moment / F
        for i, (sn, cs, V, H, u, c, t, mn, ms, f) in enumerate(terms):
            k = f * lam
            A, B = cs + k * sn, sn - k * cs
            s = slices[i]
            if "passive_vertical" in s:
                V += s["passive_vertical"] / F
                H += s["passive_horizontal"] / F
            rhs = V - X + k * (E - H) - A * u - B * c / F
            if "power" in s:
                ne = power_normal(s, A, B, F, V - X + k * (E - H) - A * u)
                T = power_strength(s, ne) / F
            else:
                den = A + B * t / F if rhs > 0 else A
                if den <= 1.0e-7:
                    raise ArithmeticError
                ne = rhs / den
                T = (c + max(0, ne) * t) / F
            N = ne + u
            E += T * cs - N * sn - H
            X = k * E
            M += mn * N + ms * T
            if save:
                slices[i].update(
                    N_eff=ne, resisting=T * F, driving=T, E_right=E, X_right=X
                )
        return E / scale, M / (scale * length)

    def scalar(moment, k):
        # Start above all singularities. A sign change across a pole is invalid.
        floor = 0.00001
        for sn, cs, V, H, u, c, t, mn, ms, f in terms:
            slope = k * f
            if cs + slope * sn <= 1e-7:
                raise ArithmeticError
            floor = max(floor, -t * (sn - slope * cs) / (cs + slope * sn) + 1.0e-6)

        def residual(F):
            return balance(F, k)[int(moment)]

        if floor >= 1e4:
            raise ArithmeticError
        if nonlinear:
            # Avoid continuing across a singular branch.
            last = None
            for trial in (
                1.0e4,
                1000,
                100,
                20,
                10,
                5,
                3,
                2,
                1.5,
                1.2,
                1,
                0.8,
                0.6,
                0.45,
                0.3,
                0.2,
                0.1,
                0.05,
                0.02,
                0.01,
                0.001,
                floor,
            ):
                if trial < floor:
                    continue
                try:
                    value = residual(trial)
                except ArithmeticError:
                    last = None
                    continue
                if last and last[1] * value <= 0:
                    return brentq(residual, trial, last[0], xtol=1e-10)
                last = (trial, value)
            raise ArithmeticError
        return brentq(residual, floor, 1.0e4, xtol=1e-10)

    k = 0.0
    try:
        if mode in ("spencer", "mp"):
            # Solve horizontal force and total moment together. A successful
            # optimizer exit alone is insufficient evidence of equilibrium.
            seed = result.get("FS_oms", 1.0)
            guesses = [
                (seed, k0) for k0 in (0.5 * model.beta_rad, 0.0, model.beta_rad, -0.2)
            ]
            if model.resolve_contacts and result.get("support_results"):
                # Concentrated support loads can make the Ordinary seed unreliable.
                # Use the zero-thrust-angle moment solution as an independent scale.
                try:
                    estimate = scalar(True, 0.0)
                except (ArithmeticError, ValueError, RuntimeError):
                    estimate = 1.0
                guesses.extend(
                    (estimate, k0) for k0 in (0.25, 0.5, 0.75, 1.0, 1.5, -0.5)
                )
            for start_fs, guess in guesses:

                def objective(pair):
                    F, lam = map(float, pair)
                    if F <= 0 or abs(lam) > 5:
                        return (10.0, 10.0)
                    try:
                        return balance(F, lam)
                    except ArithmeticError:
                        return (10.0, 10.0)

                sol = root(objective, [start_fs, guess], tol=1.0e-9)
                F, k = map(float, sol.x)
                if (
                    0 < F < 1e4
                    and abs(k) < 5
                    and all(
                        math.isfinite(v) and abs(v) < 1.0e-7 for v in objective(sol.x)
                    )
                ):
                    break
            else:
                return reject("Force and moment did not close")
            result.update(
                FS_moment=F,
                FS_force=F,
                theta_deg=math.degrees(math.atan(k)),
                **{"lambda": k},
            )
        else:
            if mode == "swedish":
                k = math.tan(math.radians(model.interslice_angle_deg))
            elif mode == "corps1":
                k = (result["end_heights"][1] - result["end_heights"][0]) / span
            elif mode in ("corps2", "lowe"):
                k = 1.0
            F = scalar(mode == "bishop", k)
        force, moment = balance(F, k, True)
    except (ValueError, ArithmeticError, RuntimeError):
        return reject("No admissible equilibrium root")
    if not all(map(math.isfinite, (force, moment, F))) or F <= 0:
        return reject("Nonfinite equilibrium")
    if mode != "bishop":
        result["force_residual"] = force
    if mode in ("bishop", "spencer", "mp"):
        result["moment_residual"] = moment
    if any(
        abs(result.get(key, 0)) > 1e-7 for key in ("force_residual", "moment_residual")
    ):
        return reject("Excessive equilibrium residual")
    if mode == "janbu":
        has_c = any("power" in s or s["c_base"] > 0 for s in slices)
        has_phi = any("power" in s or s["phi_base"] > 0 for s in slices)
        b1 = (0.5 if has_phi else 0.69) if has_c else 0.31
        y1, y2 = result["end_heights"]
        slope = (y2 - y1) / span
        if circle:
            depth = result["R"] - abs(
                y0 - y1 - slope * (x0 - result["x_entry"])
            ) / math.hypot(1, slope)
        else:
            depth = max(
                y1 + slope * (x - result["x_entry"]) - y for x, y in result["path"]
            ) / math.hypot(1, slope)
        ratio = max(0.0, depth) / math.hypot(span, y2 - y1)
        f0 = 1 + b1 * (ratio - 1.4 * ratio**2)
        result.update(FS_uncorrected=F, FS_corrected=F * f0, f0=f0, d_over_L=ratio)
        if model.janbu_corrected:
            F *= f0
    if mode == "swedish":
        result["theta_deg"] = model.interslice_angle_deg
    result.update(
        FS=F,
        converged=True,
        sum_resisting=sum(s["resisting"] for s in slices),
        sum_driving=sum(s["driving"] for s in slices),
    )
    return result
