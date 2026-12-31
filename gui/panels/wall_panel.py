"""Desktop static external stability for a strip retaining wall."""
import math

from gui.panels.base_panel import BasePanel
from gui.qt import QtWidgets
from gui.widgets import Field
from retaining_wall import (
    Foundation,
    RetainingWall,
    Soil,
    WallSection,
    Water,
    global_stability,
)


class WallPanel(BasePanel):
    title = "Retaining Wall Stability"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.results.setMaximumHeight(265)
        if not hasattr(self, "pages"):
            self.findChild(QtWidgets.QSplitter).setSizes([394, 560])
        self.form.on_choice_changed("units", self._convert)
        self.form.on_choice_changed("water", self._visibility)
        self.form.on_choice_changed("bearing", self._visibility)
        self._visibility()

    def _visibility(self):
        v = self.form.values()
        for k in ("toe_head", "heel_head", "water_weight", "sat", "front_sat", "soil_sat"):
            self.form.set_row_visible(k, bool(v["water"]))
        self.form.set_row_visible("effective", not v["water"])
        for k in ("overburden", "inclination"):
            self.form.set_row_visible(k, v["bearing"] == "vesic")
        self.form.set_row_visible("ultimate", v["bearing"] == "given")

    def _convert(self):
        # Convert quantities when changing the unit system, including hidden rows.
        us = self.form.values()["units"] == "US"
        factors = {"m": (1/.3048, "ft"), "kPa": (20.88543423, "psf"),
                   "kN/m³": (6.36588035, "pcf")}
        for f, box in self.form._editors.values():
            if f.units in factors:
                k, unit = factors[f.units]
                box.setValue(box.value()*(k if us else 1/k))
                self.form.layout().labelForField(box).setText(f"{f.label} ({unit if us else f.units})")
                self.form.update_help(f, box)
        self.results.clear()
        self.canvas.clear()
        self.canvas.refresh()

    def fields(self):
        def choice(key, label, choices):
            return Field(key, label, kind="choice", choices=choices)

        def angle(key, label, value, minimum=0):
            return Field(key, label, value, "°", minimum=minimum, maximum=89.)

        return [
            choice("units", "Units", [("SI · kN, m", "SI"), ("US · lb, ft", "US")]),
            Field("height", "Total height", 4, "m"),
            Field("width", "Base width", 3, "m"),
            Field("gamma", "Wall unit weight", 23, "kN/m³"),
            Field("slab", "Footing thickness", 0, "m"),
            Field("toe", "Toe projection", 0, "m"),
            Field("heel", "Heel projection", 0, "m"),
            Field("top", "Crest width (0 = uniform)", 0, "m"),
            Field("depth", "Front cover from base", .6, "m"),
            Field("fill", "Retained unit weight", 19, "kN/m³"),
            Field("sat", "Retained saturated", 20.81, "kN/m³"),
            angle("phi", "Retained φ", 35), angle("delta", "Rear plane δ", 20),
            angle("slope", "Rear grade (dry)", 0, -89),
            Field("q", "Vertical surcharge", 0, "kPa"),
            choice("on_heel", "Surcharge extent", [("Behind heel", False), ("Also over heel", True)]),
            Field("front", "Front unit weight", 19, "kN/m³"),
            Field("front_sat", "Front saturated", 20.81, "kN/m³"),
            angle("front_phi", "Front φ", 35), angle("front_delta", "Front δ", 20),
            angle("front_slope", "Front grade (dry)", 0, -89),
            Field("fraction", "Passive credit (0–1)", 0, maximum=1., step=.1),
            choice("water", "Base water", [("Dry", ""), ("Linear heads", "linear"),
                                           ("Average pressure", "average")]),
            Field("toe_head", "Front head above base", .6, "m"),
            Field("heel_head", "Rear head above base", 3.5, "m"),
            Field("water_weight", "Water weight", 9.81, "kN/m³"),
            angle("soil_phi", "Foundation φ", 35), angle("base_delta", "Base friction", 30),
            Field("effective", "Foundation dry", 18.5, "kN/m³"),
            Field("soil_sat", "Foundation saturated", 20.5, "kN/m³"),
            Field("cohesion", "Foundation c′", 0, "kPa"),
            Field("adhesion", "Base adhesion", 0, "kPa"),
            choice("bearing", "Bearing", [("Vesic strip", "vesic"), ("Specified ultimate", "given")]),
            Field("overburden", "Effective overburden", 0, "kPa"),
            choice("inclination", "Load inclination", [("Include", True), ("Vertical only", False)]),
            Field("ultimate", "Ultimate bearing", 300, "kPa"),
            choice("search", "Deep circular slips", [("Bishop · level grades", True), ("Skip", False)]),
        ]

    def compute(self, v):
        section = WallSection(v["height"], v["width"], v["gamma"], v["slab"], v["toe"],
                              v["heel"], v["top"] or None)
        water = (Water(v["toe_head"], v["heel_head"], v["water_weight"], v["water"])
                 if v["water"] else None)
        gamma_eff = v["soil_sat"] - water.gamma if water else v["effective"]
        foundation = Foundation(v["soil_phi"], gamma_eff, v["base_delta"], v["cohesion"],
                                v["adhesion"], v["overburden"],
                                v["ultimate"] if v["bearing"] == "given" else None, v["inclination"])
        wall = RetainingWall(section, Soil(v["fill"], v["phi"], v["delta"], v["sat"]),
                             foundation, v["depth"],
                             Soil(v["front"], v["front_phi"], v["front_delta"], v["front_sat"]),
                             water, v["q"], v["on_heel"], v["fraction"], v["front_slope"], v["slope"])
        r = wall.analyze()
        length, force, pressure = ("m", "kN/m", "kPa") if v["units"] == "SI" else ("ft", "lb/ft", "psf")
        lines = ["STATIC • per unit length • verify project criteria"]
        lines.extend("Warning — "+a for a in r["warnings"])
        if r["fs_sliding"] is not None:
            bearing = f"{r['fs_bearing']:.3f}" if r['fs_bearing'] is not None else "unavailable"
            ultimate = f"{r['q_ultimate']:.2f}" if r['q_ultimate'] is not None else "unavailable"
            lines += [(f"Sliding FS {r['fs_sliding']:.3f}   Overturning FS {r['fs_overturning']:.3f}"
                      f"   Bearing FS {bearing}"),
                      f"Reverse sliding FS {r['fs_reverse']:.3f}   Heel rotation FS {r['fs_heel']:.3f}",
                      f"Resultant from toe {r['resultant_x']:.3f}   e {r['eccentricity']:.3f} {length}",
                      f"Contact {r['contact_width']:.3f}   Effective width {r['effective_width']:.3f} {length}",
                      f"Toe {r['q_toe']:.2f}   Heel {r['q_heel']:.2f} {pressure}",
                      f"Effective bearing {r['q_effective']:.2f}   Ultimate {ultimate} {pressure}"]
        lines += [f"Net normal {r['normal']:.2f}   Shear {r['shear']:.2f} {force}",
                  f"Restoring {r['restoring_moment']:.2f}   Overturning {r['overturning_moment']:.2f} {force} × {length}"]
        if water:
            lines += [f"Foundation γ′ {gamma_eff:.3f} in selected weight units"]
            lines += [f"Uplift {r['uplift']:.2f} {force} at {r['uplift_x']:.3f} {length}   Uplift FS {r['fs_uplift']:.3f}"]
        if not v["inclination"] and v["bearing"] == "vesic":
            lines.append("Bearing check ignores load inclination by selection.")
        if r["ck"]:
            lines += [f"Caquot–Kerisel Kp′ {r['ck'].kp:.3f}   Kph {r['ck'].kph:.3f}",
                      f"Passive inclined {r['passive']:.2f}   Credited {r['passive_used']:.2f} {force}"]
        arc = None
        if v["search"]:
            try:
                arc = global_stability(wall)
                lines.insert(1, f"Deep Bishop grid minimum FS {arc['fs']:.3f} ({arc['checked']} arcs, screening only)")
                if arc["tension"]:
                    lines.append("Review uplift along the critical arc. Negative effective weights clipped.")
            except ValueError as error:
                lines.insert(1, f"Deep slip check unavailable — {error}")
        else:
            lines.append("Deep slip check skipped.")
        lines += ["", f"{'Action':20} {'H ←':>10} {'V ↓':>10} {'x':>8} {'z':>8}",
                  *[f"{a.name:20} {a.h:10.2f} {a.v:10.2f} {a.x:8.3f} {a.z:8.3f}" for a in r["actions"]]]
        return (wall, r, arc, length), lines

    def draw(self, ax, v, ctx):
        import numpy as np
        wall, r, arc, unit = ctx
        w = wall.section
        h, b, d = w.height, w.width, wall.embedment
        left, right = (arc["left"], arc["right"]) if arc else (-.65*h, b+.65*h)
        if arc:
            xc, yc, radius = arc["circle"]
            x = np.linspace(left, right, 301)
            ax.plot(x, yc-np.sqrt(radius**2-(x-xc)**2), color="#963f27",
                    label=f"Deep circle  FS {arc['fs']:.2f}")
        x1 = b-w.heel
        ax.fill([0,b,b,x1,x1,x1-w.crest,w.toe,0], [0,0,w.slab,w.slab,h,h,w.slab,w.slab],
                color="#bcc9ce", edgecolor="#27415b", lw=1.6)
        ax.plot([left,w.toe], [d-left*math.tan(math.radians(wall.front_slope)),d], color="#92692c")
        ax.plot([x1,right], [h,h+(right-b)*math.tan(math.radians(wall.back_slope))], color="#92692c")
        ax.plot([left,right],[0,0], ":", color="grey")
        if wall.water:
            ax.plot([left,0], [wall.water.toe]*2, color="#277ead", label="Water level")
            ax.plot([b,right], [wall.water.heel]*2, color="#277ead")
            if r["uplift"]:
                ax.annotate("U", (r["uplift_x"],0), (r["uplift_x"],-.32*h), color="#277ead",
                            arrowprops=dict(arrowstyle="->",color="#277ead"))
        if r["fs_sliding"] is not None:
            ax.scatter([r["resultant_x"]], [0], c="#933640", zorder=5, label="Base resultant")
        ax.set(xlabel=f"Distance from toe ({unit})", ylabel=f"Elevation ({unit})",
               title="Wall section and base equilibrium")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=.15)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="upper left")
