"""Log-spiral passive earth pressure panel.

Wraps LogSpiralEarthPressure (lateral_earth_pressures.py) and renders the trial
wedges with gui.plots.draw_logspiral — the same routine the standalone
_draw_logspiral.py script uses.
"""
from gui.panels.base_panel import BasePanel
from gui.widgets import Field
from gui.plots import draw_logspiral

from lateral_earth_pressures import LogSpiralEarthPressure


class LogSpiralPanel(BasePanel):
    title = "Log-Spiral Passive Earth Pressure"

    def fields(self):
        return [
            Field("wall_height", "Wall height H", 10.0, "ft",
                  minimum=0.1, maximum=1000.0, step=1.0),
            Field("gamma", "Unit weight γ", 120.0, "pcf",
                  minimum=1.0, maximum=200.0, step=5.0),
            Field("phi", "Friction angle φ", 30.0, "deg",
                  minimum=0.0, maximum=50.0, step=1.0),
            Field("cohesion", "Cohesion c", 200.0, "psf",
                  minimum=0.0, maximum=1.0e5, step=50.0),
            Field("wall_friction_delta", "Wall friction δ", 20.0, "deg",
                  minimum=0.0, maximum=45.0, step=1.0),
            Field("surcharge", "Surcharge q", 250.0, "psf",
                  minimum=0.0, maximum=1.0e5, step=50.0),
            Field("slope", "Slope (+ rises, c = q = 0)", 0., "deg", minimum=-50., maximum=50.),
            Field("spiral_segments", "Spiral segments", 200, "",
                  kind="int", minimum=10, maximum=1000, step=10),
        ]

    def compute(self, v):
        lp = LogSpiralEarthPressure(
            wall_height=v["wall_height"],
            gamma=v["gamma"],
            phi=v["phi"],
            cohesion=v["cohesion"],
            wall_friction_delta=v["wall_friction_delta"],
            surcharge=v["surcharge"],
            backfill_slope_deg=v.get("slope", 0.),
            spiral_segments=v["spiral_segments"],
        )
        result = lp.calculate_critical_passive()

        lines = [
            f"Horizontal thrust = {result['Pp_h_effective']:,.1f} lb/ft",
            f"Horizontal force / (0.5 γH²) = {result['Kph']:.4f}",
            f"Critical passive thrust  Pp = {result['Pp_critical']:,.1f}  /unit length",
            f"Critical d = {result['critical_d']:.3f} ft" if result["trials"] else "Straight Rankine limit",
            f"Trials swept                = {len(result['trials'])}",
        ]
        for w in result.get("warnings", []):
            lines.append(f"WARN: {w}")
        return (lp, result), lines

    def draw(self, ax, v, ctx):
        lp, result = ctx
        draw_logspiral(ax, lp, result)
