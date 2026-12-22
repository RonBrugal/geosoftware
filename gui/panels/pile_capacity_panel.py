"""Pile geotechnical capacity panel (alpha/beta methods), consuming borings_data.

Like the liquefaction/settlement panels, this reads the layered subsurface
profile built in the Subsurface (SPT) panel: the boring's depths + soil-type
codes become the pile's soil layers, and the form supplies the pile geometry,
installation type, and analysis options.
"""
from gui.panels.boring_panel import BoringPanel
from gui.widgets import Field
from gui.plots import draw_pile_capacity

from pile_capacity import PileGeotechnicalCapacity


class PileCapacityPanel(BoringPanel):
    title = "Pile Geotechnical Capacity"

    def fields(self):
        return [
            Field("pile_diameter", "Pile diameter/width D", 1.5, "ft",
                  minimum=0.25, maximum=12.0, step=0.25),
            Field("embedded_length", "Embedded length L", 40.0, "ft",
                  minimum=1.0, maximum=300.0, step=1.0),
            Field("pile_type", "Pile type", kind="choice",
                  choices=[("Driven", "driven"), ("Drilled/bored", "drilled")]),
            Field("shape", "Cross-section", kind="choice",
                  choices=[("Circular", "circular"), ("Square", "square")]),
            Field("gwt_depth", "GWT depth (0 = dry)", 0.0, "ft",
                  minimum=0.0, maximum=300.0, step=1.0),
            Field("delta_ratio", "Interface ratio δ/φ", 0.8, "",
                  minimum=0.3, maximum=1.0, decimals=2, step=0.05),
            Field("K", "Earth-press. K (0 = auto)", 0.0, "",
                  minimum=0.0, maximum=3.0, decimals=2, step=0.1),
            Field("fs", "Factor of safety", 3.0, "",
                  minimum=1.0, maximum=5.0, decimals=1, step=0.5),
        ]

    def compute(self, v):
        bid = self.current_boring()
        if bid is None:
            raise ValueError("No boring selected. Build a profile in the "
                             "Subsurface (SPT) panel first.")
        data = self.window_ref.borings_data.get(bid, {})
        if not (data.get("depths") and
                (data.get("soil types") or data.get("soil_types"))):
            raise ValueError(f"Boring '{bid}' has no depth/soil-type profile. "
                             "Click 'Rebuild now' in the SPT panel.")

        gwt = v["gwt_depth"]
        K = v["K"]
        pile = PileGeotechnicalCapacity.from_borings_data(
            self.window_ref.borings_data, bid,
            pile_diameter=v["pile_diameter"],
            embedded_length=v["embedded_length"],
            pile_type=v["pile_type"],
            shape=v["shape"],
            gwt_depth=(gwt if gwt > 0 else None),
            delta_ratio=v["delta_ratio"],
            K=(K if K > 0 else None),
            fs=v["fs"],
        )
        result = pile.calculate_capacity()
        KIP = 1000.0

        lines = [
            f"Boring {bid}: {len(result['skin_friction']['layers'])} embedded layers",
            f"Q_s = {result['Q_s'] / KIP:,.1f} kip   "
            f"Q_p = {result['Q_p'] / KIP:,.1f} kip   "
            f"W = {result['W'] / KIP:,.1f} kip",
            f"COMPRESSION  Q_allow = {result['Q_allow_comp'] / KIP:,.1f} kip "
            f"(FS={result['fs']:g})",
            f"TENSION      Q_allow = {result['Q_allow_tension'] / KIP:,.1f} kip "
            f"(FS={result['fs']:g})",
        ]
        return result, lines

    def draw(self, ax, v, ctx):
        draw_pile_capacity(ax, ctx)
