"""Limit equilibrium extensions. Lengths and forces must use consistent units."""

import math
from bisect import bisect_right
from itertools import pairwise

import numpy as np
from scipy.optimize import brentq


def validate_strength(d):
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


def power_strength(s, n):
    a, b, c, shift = s["power"]
    length = s["base_length"]
    return length * (c + a * (shift + max(0.0, n / length)) ** b)


def power_normal(s, A, B, F, rhs):
    """Solve A*N' + B*strength(N')/F = rhs on the positive-stiffness branch."""
    if A <= 1.0e-7:
        raise ArithmeticError
    a, b, _, shift = s["power"]

    def residual(n):
        return A * n + B * power_strength(s, n) / F - rhs

    if residual(0) >= 0:
        return -residual(0) / A
    lo = 0.0
    if B < 0:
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


def validate_support(d):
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
    if ("displacement" in d) != ("stiffness" in d):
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
    start = max(split, d.get("free", 0))
    anchored = max(0.0, L - start)
    if anchored <= 1e-9 and "wall_pressure" not in d:
        return None
    limits = {"structural": d["capacity"]}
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

        def interface(a, b):
            if b <= a:
                return 0.0
            force = 0.0
            for i in range(16):
                t = a + (i + 0.5) * (b - a) / 16
                X, Y = x + t * dx, y + t * dy
                wt = model._column_weight(X, Y, model.surface_y(X), 1.0)
                u = model.ru * wt if model.ru is not None else model._pressure(X, Y)
                if model.pressure_field is not None:
                    u = float(model.pressure_field([(X, Y)])[0])
                    if not math.isfinite(u):
                        raise ValueError("Support extends outside pressure grid")
                force += d.get("adhesion", 0) + d.get("friction", 0) * max(
                    0, wt - max(0, u)
                )
            return 2 * force * (b - a) / 16

        limits["interface"] = interface(start, L)
        if "facing" in d:
            limits["connection"] = d["facing"] + interface(d.get("free", 0), split)
    elif "facing" in d:
        limits["connection"] = d["facing"] + max(0.0, split - d.get("free", 0)) * d.get(
            "bond", 0
        )
    if "shear" in d:
        limits["shear"] = d["shear"]
    if "moment" in d:
        limits["bending"] = d["moment"] / d["lever"]
    if "stiffness" in d:
        limits["mobilized"] = d["stiffness"] * d["displacement"]
    governing = min(limits, key=limits.get)
    force = limits[governing] / d.get("spacing", 1)
    direction = (
        0.0
        if "wall_pressure" in d
        else math.radians(d.get("force_angle", d.get("angle", 0)))
    )
    if not math.isfinite(direction):
        raise ValueError("Invalid force direction")
    return {
        "x": px,
        "y": py,
        "anchored": anchored,
        "force": force,
        "governing": governing,
        "limits": limits,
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
        s = slices[min(len(slices) - 1, bisect_right(edges, res["x"]))]
        prefix = "passive_" if res["mode"] == "passive" else ""
        for key, value in [
            ("vertical", res["V"]),
            ("horizontal", res["H"]),
            (
                "couple",
                res["H"] * (res["y"] - s["base_y"])
                - res["V"] * (res["x"] - s["x_mid"]),
            ),
        ]:
            s[prefix + key] = s.get(prefix + key, 0.0) + value
