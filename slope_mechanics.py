"""Limit equilibrium extensions. Lengths and forces must use consistent units."""

import math
from bisect import bisect_right
from itertools import pairwise

import numpy as np
from scipy.optimize import brentq


def validate_strength(d):
    if "hoek_brown" in d:
        hoek_brown(0, **d["hoek_brown"])
        if any(k in d for k in ("power", "directional", "phi_b", "c_gradient")):
            raise ValueError("Hoek-Brown replaces the intact strength envelope")
    if "joints" in d:
        for dip, band, c, phi in d["joints"]:
            if not (
                -90 <= dip <= 90
                and 0 < band <= 90
                and 0 <= c < math.inf
                and 0 <= phi < 90
            ):
                raise ValueError("Invalid weak plane dip, band, cohesion or friction")
        if "phi_b" in d:
            raise ValueError("Joint suction strength is unsupported")
    if not 0 <= d.get("phi_b", 0) < 90 or ("power" in d and "phi_b" in d):
        raise ValueError("Suction angle requires Mohr-Coulomb and 0 <= phi_b < 90")
    if "directional_interpolation" in d and (
        "directional" not in d
        or d["directional_interpolation"] not in ("angle", "strength")
    ):
        raise ValueError("Expected directional interpolation by angle or strength")
    if "dip_profile" in d:
        dips = d["dip_profile"]
        if (
            "directional" not in d
            or not dips
            or not all(math.isfinite(x) and -90 <= dip <= 90 for x, dip in dips)
            or any(a[0] >= b[0] for a, b in pairwise(dips))
        ):
            raise ValueError(
                "Expected increasing x and local dip angles with directional strengths"
            )

    if "power" in d:
        a, b, c, shift = d["power"]
        if not (
            0 < a < math.inf
            and 0 < b <= 1
            and 0 <= c < math.inf
            and 0 <= shift < math.inf
        ):
            raise ValueError(
                "Expected power law [a, exponent in (0,1], intercept, stress shift]"
            )
        if "directional" in d:
            raise ValueError("Choose either power law or directional Mohr-Coulomb")
    if "directional" in d:
        rows = d["directional"]
        if (
            len(rows) < 2
            or any(
                not (-90 <= angle <= 90 and 0 <= c < math.inf and 0 <= phi < 90)
                for angle, c, phi in rows
            )
            or any(l[0] >= r[0] for l, r in pairwise(rows))
        ):
            raise ValueError("Use increasing base angles with cohesion and friction")


def strength_at(d, s):
    if "directional" in d:
        ang, c, p = zip(*d["directional"])
        angle = s["alpha_deg"]
        if "dip_profile" in d:
            rows = d["dip_profile"]
            i = max(0, bisect_right(rows, s["x_mid"], key=lambda row: row[0]) - 1)
            angle = (angle - rows[i][1] + 90) % 180 - 90
            s["relative_angle"] = angle
        s["c_base"] = float(np.interp(angle, ang, c))
        if d.get("directional_interpolation") == "strength":
            s["phi_base"] = math.degrees(
                math.atan(np.interp(angle, ang, np.tan(np.radians(p))))
            )
        else:
            s["phi_base"] = float(np.interp(angle, ang, p))
    if "power" in d:
        s["power"] = d["power"]
    if "hoek_brown" in d or "joints" in d:
        planes = [
            (c, math.tan(math.radians(phi)))
            for dip, band, c, phi in d.get("joints", [])
            if abs((s["alpha_deg"] - dip + 90) % 180 - 90) <= band
        ]
        if planes or "hoek_brown" in d:
            s["envelope"] = (d.get("hoek_brown"), planes, s.get("power"))
            s["power"] = None  # nonlinear branch of the equilibrium solve


def power_strength(s, n):
    length = s["base_length"]
    if "envelope" in s:
        hb, planes, power = s["envelope"]
        sigma = max(0.0, n / length)
        if hb is not None:
            tau = hoek_brown(sigma, **hb)
        elif power:
            a, b, c, shift = power
            tau = c + a * (shift + sigma) ** b
        else:
            tau = s["c_base"] + sigma * math.tan(math.radians(s["phi_base"]))
        return length * min([tau] + [c + sigma * t for c, t in planes])
    a, b, c, shift = s["power"]
    return length * (c + a * (shift + max(0.0, n / length)) ** b)


def power_normal(s, A, B, F, rhs):
    """Solve A*N' + B*strength(N')/F = rhs on the positive-stiffness branch."""
    if A <= 1.0e-7:
        raise ArithmeticError
    if "envelope" not in s:
        a, b, _, shift = s["power"]

    def residual(n):
        return A * n + B * power_strength(s, n) / F - rhs

    if residual(0) >= 0:
        return -residual(0) / A
    lo = 0.0
    if B < 0 and "envelope" not in s:
        if b == 1:
            if A + B * a / F <= 1e-7:
                raise ArithmeticError
        else:
            turning = (-B * a * b / (F * A)) ** (1 / (1 - b))
            lo = max(0.0, s["base_length"] * (turning - shift))
    hi = max(2 * lo, abs(rhs) / A, 1.0)
    for _ in range(48):
        if residual(hi) >= 0:
            return brentq(residual, lo, hi)
        hi *= 2
    raise ArithmeticError


def reservoir(model, s, a, b):
    """Integrate water traction on the submerged ground, split at each shoreline."""
    x, y = s["x_mid"], s["base_y"]
    for left, right, elevation in model.ponds:
        l, r = max(a, left), min(b, right)
        if r <= l:
            continue
        knots = [
            l,
            *[
                t
                for t, _ in (model.ground or [(0, 0), (model.L_slope, model.H)])
                if l < t < r
            ],
            r,
        ]
        for u, v in pairwise(knots):
            z = model.surface_y(u)
            m = (model.surface_y(v) - z) / (v - u)
            p, q = elevation - z, elevation - model.surface_y(v)
            if max(p, q) <= 0:
                continue
            if p < 0:
                u, z, p = u + p / m, elevation, 0.0
            if q < 0:
                v, q = v + q / m, 0.0
            d = (v - u) * (p + 2 * q) / (3 * (p + q))
            V = model.gamma_w * (p + q) * (v - u) / 2
            H = -m * V
            s["vertical"] += V
            s["horizontal"] += H
            s["couple"] += H * (z + m * d - y) - V * (u + d - x)
            s["pond_vertical"] = s.get("pond_vertical", 0) + V


def helical_limits(split, *, plates, diameter, shaft, c, phi, effective_stress, head):
    """Equal-diameter helices in uniform soil. Distances are measured from the head.
    Slide2 Verification 111, Eqs. 111.1–111.13. Forces per anchor before spacing.
    """
    if not (
        plates
        and 0 <= split < math.inf
        and 0 <= shaft < diameter < math.inf
        and 0 <= phi < 90
        and all(0 <= v < math.inf for v in (head, c, effective_stress))
        and all(0 < a < b < math.inf for a, b in pairwise(plates))
        and 0 < plates[0] < math.inf
    ):
        raise ValueError("Invalid helix geometry or material")
    t = math.tan(math.radians(phi))
    nq = math.exp(math.pi * t) * math.tan(math.pi / 4 + math.radians(phi) / 2) ** 2
    nc = (nq - 1) / t if t else math.pi + 2
    bearing = (
        math.pi * (diameter**2 - shaft**2) / 4 * (1.3 * c * nc + effective_stress * nq)
    )
    shear = math.pi * diameter * (c + effective_stress * t)
    limits = {}
    for side, sign, extra in (("pullout", 1, 0.0), ("stripping", -1, head)):
        offsets = [sign * (p - split) for p in plates if sign * (p - split) > 0]
        span = max(offsets, default=0.0) - min(offsets, default=0.0)
        limits[side + "_shallow"] = extra + shear * max(offsets, default=0.0)
        limits[side + "_cylindrical"] = (
            extra + shear * span + (bearing if offsets else 0.0)
        )
        limits[side + "_individual"] = extra + bearing * len(offsets)
    return limits


def wall_thrust(profile, height, depth):
    """Horizontal force per width and depth of its resultant above a wall cut."""
    if not (
        0 <= depth <= height < math.inf
        and height > 0
        and len(profile) >= 2
        and profile[0][0] == 0
        and profile[-1][0] == 1
        and all(0 <= p < math.inf for _, p in profile)
    ):
        raise ValueError("Invalid wall pressures or depth")
    force = moment = 0.0
    for (a, p), (b, q) in pairwise(profile):
        if not a < b:
            raise ValueError("Expected increasing wall depths")
        a, b = a * height, b * height
        width = min(depth, b) - a
        if width <= 0:
            continue
        end = p + (q - p) * width / (b - a)
        load = (p + end) * width / 2
        moment += a * load + width**2 * (p + 2 * end) / 6
        force += load
    return force, moment / force if force else 0.0


def pullout_transfer(capacities, segment, axial_rigidity, slip_yield, slip):
    """Discrete axial bar with tributary elastic-plastic soil springs, free far end.
    capacities are integrated two-face resistance per segment, ordered from cut.
    """
    if not (
        capacities
        and all(0 <= v < math.inf for v in capacities)
        and all(0 < v < math.inf for v in (segment, axial_rigidity, slip_yield))
        and 0 <= slip < math.inf
    ):
        raise ValueError("Invalid pullout transfer data")

    def integrate(tip):
        force = 0.0
        displacement = tip
        for cap in reversed(capacities):
            displacement += 0.5 * segment * force / axial_rigidity
            force += cap * min(1.0, displacement / slip_yield)
            displacement += 0.5 * segment * force / axial_rigidity
        return displacement, force

    tip = brentq(lambda v: integrate(v)[0] - slip, 0.0, slip, xtol=1e-300, maxiter=1000)
    head, force = integrate(tip)
    if not math.isclose(head, slip, rel_tol=1e-7):
        raise ArithmeticError("Pullout compatibility failed")
    return force


def validate_support(d):
    if d.get("distribute_bond") and (
        "facing" not in d
        or not ("adhesion" in d or "friction" in d)
        or d.get("force_angle", d.get("angle", 0)) != d.get("angle", 0)
        or any(
            k in d for k in ("wall_pressure", "ito_diameter", "py_interaction", "helix")
        )
    ):
        raise ValueError(
            "Distributed transfer needs axial reinforcement, interface and facing"
        )
    if "pullout_law" in d:
        law = d["pullout_law"]
        if not ("friction" in d or "adhesion" in d) or set(law) != {
            "axial_rigidity",
            "slip_yield",
            "slip",
        }:
            raise ValueError("Specify interface strength and pullout law")
        pullout_transfer([1.0], 1.0, **law)
    if "facing_length" in d and not (
        0 < d["facing_length"] < d["length"] and "facing" in d
    ):
        raise ValueError("Specify facing capacity and embedded connection length")

    if "py_interaction" in d:
        args = d["py_interaction"]
        if (
            d.get("angle") != 90
            or d.get("force_angle", 0) != 0
            or any(key in d for key in ("wall_pressure", "helix", "centroid"))
        ):
            raise ValueError(
                "Use vertical p-y piles with horizontal shear at the slip plane"
            )
        if (
            not 0 < args["movement"] < math.inf
            or not 0 < args["moment_limit"] < math.inf
            or not 0 < args["shear_limit"] < math.inf
        ):
            raise ValueError("Expected positive movement and section limits")
    if "ito_diameter" in d:
        if d.get("angle") != 90 or "wall_pressure" in d or "helix" in d:
            raise ValueError("Use a vertical pile for Ito-Matsui")
        ito_matsui(d.get("spacing", 0), d["ito_diameter"], 0.0, 0.0, 0.0)
    if "series_stiffness" in d and (
        "stiffness" in d
        or not d["series_stiffness"]
        or not all(0 < v < math.inf for v in d["series_stiffness"])
    ):
        raise ValueError(
            "Supply positive series stiffnesses without a separate stiffness"
        )
    if "helix" in d:
        helical_limits(0.0, **d["helix"])
        if d["helix"]["plates"][-1] > d["length"]:
            raise ValueError("Helices beyond the end of the anchor")
    if "wall_pressure" in d:
        wall_thrust(d["wall_pressure"], d["length"], d["length"])
        if (
            d.get("angle") != 90
            or d.get("force_angle", 0) != 0
            or d.get("spacing", 1) != 1
            or "helix" in d
        ):
            raise ValueError(
                "Wall pressure requires a vertical wall per unit width with horizontal thrust"
            )
    if d.get("mode", "active") not in ("active", "passive"):
        raise ValueError("Unknown support mode")
    if not all(math.isfinite(d[k]) for k in ("x", "y", "length", "capacity")) or not (
        0 < d["length"]
        and -90 < d.get("angle", 0) <= 90
        and 0 < d.get("spacing", 1) < math.inf
        and 0 <= d.get("free", 0) < d["length"]
    ):
        raise ValueError("Invalid support geometry")
    for key in (
        "capacity",
        "bond",
        "facing",
        "adhesion",
        "friction",
        "shear",
        "moment",
        "displacement",
        "stiffness",
    ):
        if key in d and not 0 <= d[key] < math.inf:
            raise ValueError("Invalid support property")
    if not -90 <= d.get("force_angle", 0) <= 90:
        raise ValueError("Invalid support force direction")
    if "moment" in d and not 0 < d.get("lever", 0) < math.inf:
        raise ValueError("Invalid moment arm")
    if ("displacement" in d) != ("stiffness" in d or "series_stiffness" in d):
        raise ValueError("Specify displacement and stiffness together")


def mobilize(model, d, base, r):
    """Compute the available support force at the first exit from moving soil."""
    x, y, L = d["x"], d["y"], d["length"]
    ang = math.radians(d.get("angle", 0))
    dx, dy = math.cos(ang), -math.sin(ang)
    if not (
        r["x_entry"] - 1e-7 <= x < r["x_exit"]
        and base(x) < y <= model.surface_y(x) + 1.0e-7
    ):
        return None
    end = L if dx < 1e-12 else min(L, (r["x_exit"] - x) / dx)

    def gap(t):
        return y + t * dy - base(x + t * dx)

    knots = [
        0.0,
        *[
            (u - x) / dx
            for u, _ in r.get("path", [])
            if dx > 1e-12 and x < u < x + end * dx
        ],
        end,
    ]
    for l, h in pairwise(knots):
        if gap(h) <= 0:
            split = brentq(gap, l, h)
            break
    else:
        return None
    px, py = x + split * dx, y + split * dy
    # Stop bond at the next daylight or re-entry into moving material.
    if dx > 1e-12:
        for u, v in pairwise(knots):
            if u >= split and gap(v) > 0:
                L = min(L, brentq(gap, u, v))
                break
        if model.ground:
            L = min(L, (model.ground[-1][0] - x) / dx)
        cuts = [
            split,
            *[
                (t - x) / dx
                for t, _ in (model.ground or [(0, 0), (model.L_slope, model.H)])
                if px < t < x + L * dx
            ],
            L,
        ]

        def cover(t):
            return model.surface_y(x + t * dx) - y - t * dy

        for u, v in pairwise(cuts):
            if cover(v) < 0:
                L = brentq(cover, u, v)
                break
    # A connected facing can transmit tension through a cut inside the block.
    # Only the sheet beyond the back of the facing develops soil bond.
    free = max(d.get("free", 0), d.get("facing_length", 0))
    start = max(split, free)
    anchored = max(0.0, L - start)
    if anchored <= 1e-9 and "wall_pressure" not in d:
        return None
    limits = {"structural": d["capacity"]}
    bond_weights = []
    if "helix" in d:
        info = dict(d["helix"])
        info["plates"] = [p for p in info["plates"] if p <= L]
        if not info["plates"]:
            return None
        limits.update(helical_limits(split, **info))
    if "wall_pressure" in d:
        limits["wall"], centroid = wall_thrust(d["wall_pressure"], d["length"], split)
        py = y - centroid
    if "bond" in d:
        limits["pullout"] = anchored * d["bond"]
    if "friction" in d or "adhesion" in d:

        def interface(a, b, anchored_side=False):
            if b <= a:
                return 0.0
            caps = []
            count = 64 if "pullout_law" in d or "facing_length" in d else 16
            for i in range(count):
                t = a + (i + 0.5) * (b - a) / count
                X, Y = x + t * dx, y + t * dy
                wt = model._column_weight(X, Y, model.surface_y(X), 1.0)
                u = model.ru * wt if model.ru is not None else model._pressure(X, Y)
                if model.pressure_field is not None:
                    u = float(model.pressure_field([(X, Y)])[0])
                    if not math.isfinite(u):
                        raise ValueError("Support extends outside pressure grid")
                if d.get("include_surcharge"):
                    for lo, hi, q, *end in model.surcharges:
                        if lo <= X < hi:
                            wt += q + (
                                (end[0] - q) * (X - lo) / (hi - lo) if end else 0.0
                            )
                strength = d.get("adhesion", 0) + d.get("friction", 0) * max(
                    0, wt - max(0, u)
                )
                caps.append(2 * strength * (b - a) / count)
            if not anchored_side and d.get("distribute_bond"):
                for i, cap in enumerate(caps):
                    t = a + (i + 0.5) * (b - a) / count
                    bond_weights.append((x + t * dx, y + t * dy, cap))
            if anchored_side and "pullout_law" in d:
                limits["transfer"] = pullout_transfer(
                    caps, (b - a) / count, **d["pullout_law"]
                )
            return sum(caps)

        limits["interface"] = interface(start, L, True)
        if "facing" in d:
            limits["connection"] = d["facing"] + interface(free, split)
    elif "facing" in d:
        limits["connection"] = d["facing"] + max(0.0, split - free) * d.get("bond", 0)
    if "shear" in d:
        limits["shear"] = d["shear"]
    if "moment" in d:
        limits["bending"] = d["moment"] / d["lever"]
    if "stiffness" in d:
        limits["mobilized"] = d["stiffness"] * d["displacement"]
    if "series_stiffness" in d:
        limits["mobilized"] = d["displacement"] / sum(
            1 / k for k in d["series_stiffness"]
        )
    if "ito_diameter" in d:
        limits["arching"], centroid = pile_resultant(model, d, split)
        if d.get("centroid"):
            py = y - centroid
    interaction = {}
    if "py_interaction" in d:
        if not math.isclose(model.gamma_w, 62.4):
            raise ValueError("The lateral pile solver uses feet and pounds")
        interaction = pile_transfer(split, d["length"], **d["py_interaction"])
        limits["py_transfer"] = interaction["shear"]
    if d.get("distribute_bond"):
        bond_weights.append((x, y, d["facing"]))
    governing = min(limits, key=limits.get)
    force = limits[governing] / d.get("spacing", 1)
    direction = (
        0.0
        if "wall_pressure" in d or "ito_diameter" in d or "py_interaction" in d
        else math.radians(d.get("force_angle", d.get("angle", 0)))
    )
    if not math.isfinite(direction):
        raise ValueError("Invalid force direction")
    return {
        "x": px,
        "y": py,
        "anchored": anchored,
        "through_facing": split < d.get("facing_length", 0),
        **(
            {
                "load_shares": [
                    (X, Y, cap / limits["connection"])
                    for X, Y, cap in bond_weights
                    if cap > 0
                ]
            }
            if bond_weights
            else {}
        ),
        "force": force,
        "governing": governing,
        "limits": limits,
        **({"py_interaction": interaction} if interaction else {}),
        "V": force * math.sin(direction),
        "H": -force * math.cos(direction),
        "mode": d.get("mode", "active"),
    }


def apply_supports(model, base, r):
    slices = r["slices"]
    edges = [s["right"] for s in slices]
    r["support_results"] = []
    for d in model.supports:
        res = mobilize(model, d, base, r)
        if not res:
            continue
        r["support_results"].append(res)
        prefix = "passive_" if res["mode"] == "passive" else ""
        # Equal mobilization fraction along the moving side. Collinear
        # traction preserves both the resultant and moment of the cut force.
        for x, y, fraction in res.get("load_shares", [(res["x"], res["y"], 1.0)]):
            s = slices[min(len(slices) - 1, bisect_right(edges, x))]
            for key, value in [
                ("vertical", res["V"]),
                ("horizontal", res["H"]),
                ("couple", res["H"] * (y - s["base_y"]) - res["V"] * (x - s["x_mid"])),
            ]:
                s[prefix + key] = s.get(prefix + key, 0.0) + fraction * value


def ito_matsui(spacing, diameter, c, phi, stress):
    """Ito & Matsui (1975) line load per pile. D1 = pitch, D2 = clear gap."""
    if not (
        0 < diameter < spacing < math.inf
        and 0 <= c < math.inf
        and 0 <= phi < 90
        and 0 <= stress < math.inf
    ):
        raise ValueError("Invalid pile spacing, strength or vertical stress")
    gap = spacing - diameter
    p = math.radians(phi)
    t = math.tan(p)
    root = math.tan(math.pi / 4 + p / 2)
    n = root**2
    logratio = math.log(spacing / gap)
    power = root * t + n - 1
    b = diameter / gap * n * t * math.tan(math.pi / 8 + p / 4)
    if power * logratio + b > 700:
        raise ValueError("Pile arching outside numerical range")
    if phi < 1e-6:
        return (
            c
            * (
                spacing * (3 * logratio + diameter / gap * math.tan(math.pi / 8))
                - 2 * diameter
            )
            + stress * diameter
        )
    soil = spacing * math.exp(power * logratio) * (math.expm1(b) / (n * t) - 2 / root)
    soil += (
        spacing * math.expm1(power * logratio) * (2 * t + 2 * root + 1 / root) / power
        + 2 * gap / root
    )
    return c * soil + stress / n * (spacing * math.exp(power * logratio + b) - gap)


def pile_resultant(model, d, depth):
    """Integrate layered effective overburden; retain per-member units."""
    x, y = d["x"], d["y"]
    if model.pressure_field is not None or model.ru is not None or model.regions:
        raise ValueError("Ito-Matsui requires layered dry or phreatic soil")
    cuts = sorted(
        {
            0.0,
            depth,
            *[
                y - z
                for z in [*model._levels(x), model._water_elev(x)]
                if y - depth < z < y
            ],
        }
    )
    force = moment = 0.0
    for a, b in pairwise(cuts):
        for f in (-1, 1):
            z = (a + b) / 2 + f * (b - a) / math.sqrt(12)
            material = model._layer_at(y - z, x)
            if any(
                k in material
                for k in ("power", "directional", "hoek_brown", "joints", "c_gradient")
            ):
                raise ValueError(
                    "Pile arching requires constant Mohr-Coulomb strength per layer"
                )
            stress = model._column_weight(
                x, y - z, model.surface_y(x), 1.0
            ) - model._pressure(x, y - z)
            df = (
                ito_matsui(
                    d["spacing"],
                    d["ito_diameter"],
                    material["c"],
                    material["phi"],
                    max(0.0, stress),
                )
                * (b - a)
                / 2
            )
            force += df
            moment += z * df
    return force, moment / force if force else depth


def hoek_brown(sigma, sci, gsi, mi, disturbance=0):
    """Generalized Hoek–Brown shear envelope from tangent Mohr circles."""
    if not (
        0 < sci < math.inf
        and 0 <= gsi <= 100
        and 0 < mi < math.inf
        and 0 <= disturbance <= 1
        and 0 <= sigma < math.inf
    ):
        raise ValueError("Invalid compressive stress or Hoek-Brown parameters")
    mb = mi * math.exp((gsi - 100) / (28 - 14 * disturbance))
    s = math.exp((gsi - 100) / (9 - 3 * disturbance))
    a = 0.5 + (math.exp(-gsi / 15) - math.exp(-20 / 3)) / 6

    def state(x):
        u = max(0.0, mb * x + s)
        if not u:
            return x, 0.0
        q = u**a
        dq = a * mb * u ** (a - 1)
        return x + q / (2 + dq), sci * q * math.sqrt(1 + dq) / (2 + dq)

    p = brentq(lambda x: state(x)[0] - sigma / sci, -s / mb, sigma / sci, xtol=1e-16)
    return state(p)[1]


def pile_transfer(depth, length, *, movement, moment_limit, shear_limit, pile):
    """Free pile in moving soil above a slip plane. Units ft, lb, lb-ft."""
    from lateral_pile import LateralPileCapacity

    if not (
        0 < depth < length < math.inf
        and 0 < movement < math.inf
        and 0 < moment_limit < math.inf
        and 0 < shear_limit < math.inf
    ):
        raise ValueError("Invalid pile movement or structural limits")
    if (
        any(
            pile.get(key)
            for key in (
                "head_displacement",
                "lateral_load",
                "applied_moment",
                "free_length",
            )
        )
        or "distributed_load" in pile
        or "soil_movement" in pile
    ):
        raise ValueError("Use an unloaded pile starting at grade")
    p = LateralPileCapacity(pile_length=length, **pile)

    def trial(d):
        p.movement = np.where(p.z < depth, d, 0.0)
        r = p.solve()
        utilization = max(abs(r["M_max"]) / moment_limit, r["V_max"] / shear_limit)
        return utilization, r

    u, r = trial(movement)
    mobilized = movement
    if u > 1:
        mobilized = brentq(lambda d: trial(d)[0] - 1, 0.0, movement, xtol=1e-12)
        u, r = trial(mobilized)
    # Integrate actual spring reactions on the moving side, not peak section shear.
    shear = -float(p.weights[p.z < depth] @ r["soil_reaction"][p.z < depth])
    return {
        "shear": max(0.0, shear),
        "movement": mobilized,
        "maximum_moment": r["M_max"],
        "utilization": u,
    }
