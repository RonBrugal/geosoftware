"""Rankine active/passive earth-pressure profile panel.

LateralEarthPressure works off a boring profile (depth + cohesion arrays). For a
self-contained panel we synthesize a uniform single-soil profile from the form
inputs, then plot the lateral pressure distribution σ(z) = K(z)·γ·z vs depth.
"""
import math

from gui.panels.base_panel import BasePanel
from gui.widgets import Field
from gui.plots import draw_lateral_pressure

from lateral_earth_pressures import LateralEarthPressure


class LateralPanel(BasePanel):
    title = "Lateral Earth Pressure (Rankine c-φ)"

    def fields(self):
        return [
            Field("mode", "Pressure case", kind="choice",
                  choices=[("Active", "active"), ("Passive", "passive")]),
            Field("wall_height", "Wall height H", 15.0, "ft",
                  minimum=0.5, maximum=500.0, step=1.0),
            Field("gamma", "Unit weight γ", 120.0, "pcf",
                  minimum=1.0, maximum=200.0, step=5.0),
            Field("phi", "Friction angle φ", 30.0, "deg", maximum=50.0, step=1.0),
            Field("cohesion", "Cohesion c", 100.0, "psf", maximum=1.0e5, step=25.0),
            Field("alpha", "Backfill slope α", 0.0, "deg", maximum=40.0, step=1.0),
            Field("n_points", "Profile points", 40, "", kind="int",
                  minimum=5, maximum=400, step=5),
        ]

    def compute(self, v):
        H = v["wall_height"]
        n = v["n_points"]
        gamma = v["gamma"]
        # Depths from a small positive value to H (avoid z=0 where K is undefined).
        depths = [H * (i + 1) / n for i in range(n)]
        cohesion = [v["cohesion"]] * n
        boring_data = {"B-1": {"depths": depths, "cohesion": cohesion}}

        lep = LateralEarthPressure(soil_layers=[], wall_height=H, theory="rankine")
        phi_rad = math.radians(v["phi"])
        alpha_rad = math.radians(v["alpha"])

        if v["mode"] == "active":
            prof = lep.calculate_rankine_ka_profile("B-1", boring_data, gamma,
                                                    phi_rad, alpha_rad)
            k_values = prof["ka_values"]
        else:
            prof = lep.calculate_rankine_kp_profile("B-1", boring_data, gamma,
                                                    phi_rad, alpha_rad)
            k_values = prof["kp_values"]

        # σ(z) = K(z)·γ·z  (Mazindrani & Ganjale coefficient already folds in c).
        zs, sigmas = [], []
        for z, k in zip(prof["depths"], k_values):
            if k is None:
                continue
            zs.append(z)
            sigmas.append(k * gamma * z)

        # Resultant thrust by trapezoidal integration over depth, and its
        # line of action (first moment about the top).
        P = 0.0
        M = 0.0
        for i in range(1, len(zs)):
            dz = zs[i] - zs[i - 1]
            s_avg = 0.5 * (sigmas[i] + sigmas[i - 1])
            z_avg = 0.5 * (zs[i] + zs[i - 1])
            P += s_avg * dz
            M += s_avg * dz * z_avg
        z_bar = (M / P) if P > 1e-9 else H * 2.0 / 3.0

        crit_depths = prof.get("critical depth") or []
        z_crit = crit_depths[0] if (v["mode"] == "active" and crit_depths) else None

        lines = [
            f"Resultant thrust  P = {P:,.1f} lb/ft",
            f"Line of action      = {z_bar:.2f} ft below top of wall",
            f"K at base           = {k_values[-1]:.3f}"
            if k_values and k_values[-1] is not None else "K at base = n/a",
        ]
        if z_crit:
            lines.append(f"Tension-crack depth z_crit = {z_crit:.2f} ft")

        ctx = (zs, sigmas, v["mode"], (P, z_bar), z_crit)
        return ctx, lines

    def draw(self, ax, v, ctx):
        zs, sigmas, mode, resultant, z_crit = ctx
        draw_lateral_pressure(ax, zs, sigmas, mode, resultant, z_crit)
