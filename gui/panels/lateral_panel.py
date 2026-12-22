"""Uniform-soil pressure profiles and horizontal design loads in US units."""
import math

from gui.panels.base_panel import BasePanel
from gui.widgets import Field
from gui.plots import draw_lateral_pressure
from caquot_kerisel import caquot_kerisel
from lateral_earth_pressures import LateralEarthPressure, Strut, integrate_pressure
from soil_properties import Stratums_and_SoilProps


class LateralPanel(BasePanel):
    title = "Lateral Earth Pressure"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.form.on_choice_changed("mode", self._show_fields)
        self._show_fields()

    def _show_fields(self):
        mode = self.form.values()["mode"]
        self.form.set_row_visible("alpha", mode in ("active", "passive"))
        self.form.set_row_visible("cohesion", mode in ("active", "passive", "shoring"))
        for key in ("front_delta", "grade"):
            self.form.set_row_visible(key, mode == "ck")
        for key in ("gamma", "phi"):
            self.form.set_row_visible(key, mode != "strip")
        for key in ("strip_q", "near", "far", "elevation"):
            self.form.set_row_visible(key, mode == "strip")
        for key in ("anchor", "lower", "uniform_q", "toe"):
            self.form.set_row_visible(key, mode == "fhwa")

    def fields(self):
        return [
            Field("mode", "Pressure case", kind="choice", choices=[
                ("Rankine active", "active"), ("Rankine passive, level", "passive"),
                ("Caltrans cohesive shoring", "shoring"),
                ("Caltrans strip only", "strip"), ("FHWA anchored sand", "fhwa"),
                ("Caquot–Kerisel passive", "ck")]),
            Field("wall_height", "Wall height H", 15., "ft", minimum=.5, maximum=500.),
            Field("gamma", "Unit weight γ", 120., "pcf", minimum=1., maximum=200., step=5.),
            Field("phi", "Friction angle φ", 30., "deg", maximum=50.),
            Field("cohesion", "Cohesion c", 100., "psf", step=25.),
            Field("alpha", "Backfill slope", 0., "deg", maximum=50.),
            Field("front_delta", "Wall friction δ", 15., "deg", maximum=45.),
            Field("grade", "Grade (+ rises)", 0., "deg", minimum=-45., maximum=45.),
            Field("strip_q", "Strip pressure", 300., "psf"),
            Field("near", "Near edge", 3., "ft"),
            Field("far", "Far edge", 15., "ft"),
            Field("elevation", "Strip above crest", 0., "ft"),
            Field("anchor", "Upper anchor depth", 5., "ft", minimum=.01),
            Field("lower", "Lower anchor depth (0 if none)", 0., "ft"),
            Field("uniform_q", "Vertical surcharge", 0., "psf"),
            Field("toe", "Support at cut", kind="choice",
                  choices=[("Include ground reaction", True), ("Anchors only", False)]),
            Field("n_points", "Profile points", 40, kind="int", minimum=5, maximum=400, step=5),
        ]

    def compute(self, v):
        H, n, mode = v["wall_height"], v["n_points"], v["mode"]
        gamma, phi = v["gamma"], v["phi"]
        depths = [H*i/(n-1) for i in range(n)]
        depths[-1] = H
        lep = LateralEarthPressure([], H)
        z_crit = None
        lines = []
        if mode == "ck":
            ck = caquot_kerisel(phi, v["front_delta"], v["grade"])
            sigmas = [ck.kph*gamma*z for z in depths]
            lines.extend([f"Full Kp {ck.full_kp:.4f}   R {ck.reduction:.4f}",
                          f"Inclined Kp′ {ck.kp:.4f}   Horizontal Kph {ck.kph:.4f}",
                          f"Inclined thrust {ck.kp*gamma*H**2/2:,.1f} lb/ft",
                          "Horizontal profile, dry granular soil. Verify available movement."])
        elif mode == "strip":
            sigmas = [lep.boussinesq_distributed_load(v["strip_q"], v["near"], v["far"],
                                                      z+v["elevation"]) for z in depths]
            lines.append("Horizontal strip pressure only. Add soil and water separately.")
        elif mode == "fhwa":
            anchors = [Strut(v["anchor"])]
            if v["lower"]:
                if v["lower"] <= v["anchor"]:
                    raise ValueError("Lower anchor must lie below the upper anchor")
                anchors.append(Strut(v["lower"]))
            layer = Stratums_and_SoilProps(thickness=H, unit_weight=gamma, phi=phi, cohesion=0)
            lep = LateralEarthPressure([layer], H, theory="fhwa", struts=anchors,
                                       uniform_surcharge=v["uniform_q"])
            top, bottom = lep._ramps()
            depths = sorted(set(depths + [top, H-bottom]))
            traffic = lep.calculate_rankine_ka(phi)*v["uniform_q"]
            sigmas = [lep.calculate_fhwa_envelope(z)+traffic for z in depths]
            for support in lep.calculate_strut_reactions(depths, sigmas, toe_support=v["toe"]):
                kind = "Toe" if support["kind"] == "toe" else "Anchor"
                lines.append(f"{kind} at {support['depth']:g} ft = "
                             f"{support['reaction_per_width']:,.1f} lb/ft horizontal")
        elif mode == "shoring":
            k = lep.calculate_rankine_ka(phi)
            apparent = max(.25, k-2*v["cohesion"]*math.sqrt(k)/(gamma*H))
            sigmas = [apparent*gamma*z for z in depths]
            lines.append(f"Caltrans 4-4-16   K apparent = {apparent:.4f}")
            lines.append("Soil only. Check water and construction surcharge separately.")
        else:
            if mode not in ("active", "passive"):
                raise ValueError("Unknown pressure case")
            active = mode == "active"
            slope = math.radians(v["alpha"])
            c = v["cohesion"]
            if active and c:
                z_crit = 2*c/(gamma*math.sqrt(lep.calculate_rankine_ka(phi)))
                if 0 < z_crit < H:
                    depths = sorted(set(depths + [z_crit]))
            data = {"B": {"depths": depths, "cohesion": [c]*len(depths)}}
            fn = lep.calculate_rankine_ka_profile if active else lep.calculate_rankine_kp_profile
            values = fn("B", data, gamma, math.radians(phi), slope)
            ks = values["ka_values" if active else "kp_values"]
            surface = 0. if active else 2*c*math.sqrt(lep.calculate_rankine_kp(phi))
            sigmas = [surface] + [k*gamma*z for k,z in zip(ks[1:], depths[1:])]
            lines.append(f"K at base = {ks[-1]:.5f}")
            if z_crit:
                lines.append(f"Tension-crack depth = {z_crit:.2f} ft (dry)")
            if not active:
                lines.append("Smooth wall. Check log-spiral resistance for rough walls.")

        force, moment = integrate_pressure(depths, sigmas)
        center = moment/force if force > 0 else 0.
        label = "Horizontal thrust" if mode == "ck" else "Resultant thrust"
        lines.insert(0, f"{label} P = {force:,.1f} lb/ft")
        if force > 0:
            lines.append(f"Line of action = {center:.3f} ft below top")
        else:
            lines.append("No positive pressure. Check the inputs and applicable minimum loads.")
        if mode == "active" and slope:
            lines.append(f"P acts parallel to fill. Horizontal = {force*math.cos(slope):,.1f} lb/ft")
        lines.append(f"Peak pressure = {max(sigmas):,.2f} psf")
        return (depths, sigmas, mode, (force, center), z_crit), lines

    def draw(self, ax, v, ctx):
        draw_lateral_pressure(ax, *ctx)
        if ctx[2] == "ck":
            ax.set_title("Caquot–Kerisel horizontal passive pressure")
            ax.lines[0].set_label("Horizontal component")
            ax.legend(loc="lower right", fontsize=9)
