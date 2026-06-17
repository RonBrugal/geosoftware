"""Liquefaction triggering panel (Youd et al. 2001), consuming borings_data."""
from gui.panels.boring_panel import BoringPanel
from gui.widgets import Field
from gui.plots import draw_liquefaction

from liquefaction import Liquefaction


class LiquefactionPanel(BoringPanel):
    title = "Liquefaction Analysis (Youd et al. 2001)"

    def fields(self):
        return [
            Field("magnitude", "Earthquake M_w", 7.5, "", minimum=4.0, maximum=9.5, step=0.1),
            Field("amax_g", "Peak accel a_max", 0.20, "g",
                  minimum=0.0, maximum=2.0, decimals=3, step=0.05),
            Field("gwt_depth", "GWT depth", 5.0, "ft", minimum=0.0, maximum=500.0, step=1.0),
            Field("unit_weight", "Unit weight γ", 120.0, "pcf",
                  minimum=1.0, maximum=200.0, step=5.0),
            Field("f_exp", "K_sigma exponent f", 0.75, "",
                  minimum=0.5, maximum=1.0, decimals=2, step=0.05),
        ]

    def compute(self, v):
        bid = self.current_boring()
        if bid is None:
            raise ValueError("No boring selected. Build a profile in the "
                             "Subsurface (SPT) panel first.")
        data = self.window_ref.borings_data.get(bid, {})
        if not data.get("n160_values"):
            raise ValueError(f"Boring '{bid}' has no N160 profile. "
                             "Click 'Build profile' in the SPT panel.")

        liq = Liquefaction(
            self.window_ref.borings_data,
            magnitude=v["magnitude"],
            peak_acceleration_g=v["amax_g"],
            gwt_depth=v["gwt_depth"],
            unit_weight=v["unit_weight"],
            k_sigma_exponent_f=v["f_exp"],
        )
        result = liq.analyze_boring(bid)

        rows = result["rows"]
        computed = [r for r in rows if r["FS"] is not None]
        triggered = [r for r in computed if r["status"] == "liquefiable"]
        min_fs = min((r["FS"] for r in computed), default=None)

        lines = [
            f"Boring {bid}: {len(rows)} layers, {len(computed)} screened in",
            f"Liquefiable layers (FS < 1.0): {len(triggered)}",
            f"Minimum FS = {min_fs:.2f}" if min_fs is not None else "No analyzable layers",
        ]
        for r in triggered:
            lines.append(f"  z={r['depth_ft']:.1f} ft  FS={r['FS']:.2f}")
        return result, lines

    def draw(self, ax, v, ctx):
        draw_liquefaction(ax, ctx)
