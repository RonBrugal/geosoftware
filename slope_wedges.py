"""Sarma force equilibrium with prescribed interface geometry and shear direction."""

import math

from scipy.optimize import brentq


def sarma(wedges, sides):
    """Solve for a common reduction of base and inter-wedge shear strengths.

    A wedge has downward V and downhill H, base angle in degrees (positive
    uphill), length, c, phi and integrated water force U. Interior faces
    have the same strength data, angle clockwise from vertical and sign
    of shear acting on the wedge to the right. Forces are per unit width.
    """
    if not wedges or len(sides) != len(wedges) - 1:
        raise ValueError("Supply one internal face per adjacent pair of wedges")
    for d in [*wedges, *sides]:
        if not (
            -90 < d["angle"] < 90
            and 0 < d["length"] < math.inf
            and 0 <= d["phi"] < 90
            and 0 <= d["c"] < math.inf
            and 0 <= d.get("U", 0) < math.inf
            and d.get("sign", 1) in (-1, 1)
        ):
            raise ValueError("Invalid Sarma geometry or strength")
    if not all(math.isfinite(w["V"]) and math.isfinite(w.get("H", 0)) for w in wedges):
        raise ValueError("Nonfinite wedge load")
    scale = sum(abs(w["V"]) + abs(w.get("H", 0)) for w in wedges)
    if not scale > 0:
        raise ValueError("Missing driving load")

    def coeff(d, F, sign):
        a = math.radians(d["angle"])
        t = sign * math.tan(math.radians(d["phi"])) / F
        b = sign * d["c"] * d["length"] / F - t * d.get("U", 0)
        return math.cos(a), math.sin(a), t, b

    def march(F, save=None, kh=0.0):
        Lx = Ly = 0.0
        for i, w in enumerate(wedges):
            ca, sa, t, b = coeff(w, F, 1)
            nx, ny = -sa + t * ca, ca + t * sa
            if i < len(sides):
                side = sides[i]
                co, si, k, d = coeff(side, F, side.get("sign", 1))
            else:
                co, si, k, d = 1.0, 0.0, 0.0, 0.0
            ex, ey = co + k * si, -si + k * co
            ax = (
                w.get("H", 0)
                + kh * w.get("weight", w["V"])
                + w.get("passive_H", 0) / F
                - Lx
                - b * ca
                + d * si
            )
            ay = w["V"] + w.get("passive_V", 0) / F - Ly - b * sa + d * co
            det = ny * ex - nx * ey
            if det <= 1e-9:
                raise ArithmeticError
            N = (ay * ex - ax * ey) / det
            E = (nx * ay - ny * ax) / det
            Lx, Ly = E * ex + d * si, E * ey + d * co
            if save is not None:
                save.append(
                    {
                        "N_eff": N - w.get("U", 0),
                        "driving": t * N + b,
                        "resisting": (t * N + b) * F,
                        "E_right": E,
                        "X_right": k * E + d,
                        "side_effective": E
                        - (side.get("U", 0) if i < len(sides) else 0),
                    }
                )
        return E / scale

    # At unit FS the force residual is affine in additional horizontal inertia.
    try:
        residual = march(1.0)
        slope = march(1.0, kh=1.0) - residual
        kc = -residual / slope if abs(slope) > 1.0e-12 else None
    except ArithmeticError:
        kc = None
    last = None
    for i in range(101):
        trial = 10 ** (3 - i * 0.07)
        try:
            v = march(trial)
            if last and v * last[1] <= 0:
                fs = brentq(march, trial, last[0], xtol=1e-12)
                forces = []
                error = march(fs, forces)
                if abs(error) < 1.0e-7:
                    tension = any(
                        min(f["N_eff"], f["side_effective"]) < -1e-7 * scale
                        for f in forces
                    )
                    return {
                        "FS": fs,
                        "additional_kc": kc,
                        "converged": True,
                        "force_residual": error,
                        "forces": forces,
                        "warnings": ["Tension in Sarma wedge solution"]
                        if tension
                        else [],
                    }
            last = trial, v
        except (ArithmeticError, ValueError):
            last = None
    return {"FS": None, "converged": False, "note": "No Sarma force closure"}
