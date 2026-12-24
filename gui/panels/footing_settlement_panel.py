"""Footing-on-sand settlement panel (Schmertmann & Burland-Burbridge).

Consumes the shared borings_data built by the SPT panel (needs n60_values and E)
and reports both methods' settlement at each analysis time, comparing them on a
settlement-vs-time plot.
"""
from gui.panels.boring_panel import BoringPanel
from gui.widgets import Field
from gui.plots import draw_footing_settlement

from settlements import FootingSettlementSand

_TIMES = (0.1, 1.0, 10.0, 50.0)  # years; matches FootingSettlementSand default


class FootingSettlementPanel(BoringPanel):
    title = "Footing Settlement on Sand"

    def fields(self):
        return [
            Field("footing_shape", "Footing shape", kind="choice",
                  choices=[("Rectangular", "rectangular"), ("Square", "square"),
                           ("Strip / continuous", "strip"), ("Circular", "circular")]),
            Field("footing_width", "Footing width B", 6.0, "ft",
                  minimum=0.5, maximum=200.0, step=0.5),
            Field("footing_length", "Footing length L", 10.0, "ft",
                  minimum=0.5, maximum=500.0, step=0.5),
            Field("footing_depth", "Footing depth D", 3.0, "ft",
                  minimum=0.0, maximum=200.0, step=0.5),
            Field("gross_pressure", "Gross pressure q", 4000.0, "psf",
                  minimum=0.0, maximum=1.0e6, step=100.0),
            Field("gwt_depth", "GWT depth", 50.0, "ft",
                  minimum=0.0, maximum=1000.0, step=1.0),
            Field("sigma_p", "Preconsol. σ'p (0 = NC)", 0.0, "psf",
                  minimum=0.0, maximum=1.0e6, step=100.0),
        ]

    def compute(self, v):
        bid = self.current_boring()
        if bid is None:
            raise ValueError("No boring selected. Build a profile in the "
                             "Subsurface (SPT) panel first.")
        data = self.window_ref.borings_data.get(bid, {})
        if not data.get("n60_values") or not data.get("E"):
            raise ValueError(f"Boring '{bid}' has no N60/E profile. "
                             "Click 'Build profile' in the SPT panel.")

        stress_column = None
        if hasattr(self, "footing_site"):
            from gui.site_model import Column
            site = self.footing_site
            stress_column = Column(site, site["footing"]["x"], v["gwt_depth"]).column
        calc = FootingSettlementSand(
            self.window_ref.borings_data,
            footing_width=v["footing_width"],
            footing_length=v["footing_length"],
            footing_shape=v["footing_shape"],
            footing_depth=v["footing_depth"],
            gross_pressure=v["gross_pressure"],
            gwt_depth=v["gwt_depth"],
            sigma_p_psf=(v["sigma_p"] if v["sigma_p"] > 0 else None),
            times_years=_TIMES,
            stress_column=stress_column,
        )

        # Run both methods independently so one failing still shows the other.
        def _safe(fn):
            try:
                return fn(bid)
            except (ValueError, KeyError, TypeError) as exc:
                return {"error": str(exc)}

        schm = _safe(calc.calculate_schmertmann)
        bb = _safe(calc.calculate_burland_burbridge)

        lines = [f"Boring {bid}  (B={calc.B:g} ft, L={calc.L:g} ft, "
                 f"D={v['footing_depth']:g} ft, q={v['gross_pressure']:g} psf)"]

        def _report(name, res):
            if "error" in res:
                lines.append(f"{name}: error — {res['error']}")
            elif "note" in res:
                lines.append(f"{name}: {res['note']}")
            else:
                sbt = res["settlement_by_time_in"]
                per_t = "  ".join(f"{t:g}yr={sbt[t]:.2f}in" for t in _TIMES)
                lines.append(f"{name}: {per_t}")

        _report("Schmertmann", schm)
        _report("Burland-Burbridge", bb)
        if "N_avg" in bb:
            lines.append(f"  B-B: N60_avg={bb['N_avg']:.1f}, "
                         f"zI={bb['zI_ft']:.1f} ft, {bb['condition']}")

        return (schm, bb), lines

    def draw(self, ax, v, ctx):
        schm, bb = ctx
        draw_footing_settlement(ax, schm, bb, _TIMES)
