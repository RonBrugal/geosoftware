"""Lateral pile capacity panel (p-y method), consuming borings_data.

Reads the layered subsurface profile built in the Subsurface (SPT) panel and
solves the laterally loaded pile by finite differences over p-y springs. The
form supplies pile geometry/stiffness, the head load (and moment), and the
head-fixity choice (free vs fixed).
"""
from gui.panels.boring_panel import BoringPanel
from gui.widgets import Field
from gui.plots import draw_lateral_pile

from lateral_pile import LateralPileCapacity


class LateralPilePanel(BoringPanel):
    title = "Lateral Pile Capacity (p-y method)"

    def fields(self):
        return [
            Field("pile_diameter", "Pile diameter b", 1.5, "ft",
                  minimum=0.25, maximum=12.0, step=0.25),
            Field("pile_length", "Pile length L", 40.0, "ft",
                  minimum=5.0, maximum=300.0, step=1.0),
            Field("head_fixity", "Head fixity", kind="choice",
                  choices=[("Free", "free"), ("Fixed", "fixed")]),
            Field("lateral_load", "Lateral load P", 20000.0, "lb",
                  minimum=0.0, maximum=2.0e7, step=1000.0),
            Field("applied_moment", "Head moment (free only)", 0.0, "lb-ft",
                  minimum=0.0, maximum=2.0e8, step=1000.0),
            Field("EI", "Flexural rigidity EI (0 = concrete)", 0.0, "lb-ft²",
                  minimum=0.0, maximum=1.0e13, decimals=0, step=1.0e7),
            Field("gwt_depth", "GWT depth (0 = dry)", 0.0, "ft",
                  minimum=0.0, maximum=300.0, step=1.0),
            Field("epsilon50", "Clay strain ε50", 0.01, "",
                  minimum=0.001, maximum=0.05, decimals=3, step=0.001),
            Field("n_nodes", "FD nodes", 121, "", kind="int",
                  minimum=21, maximum=401, step=10),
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
        EI = v["EI"]
        moment = v["applied_moment"] if v["head_fixity"] == "free" else 0.0
        pile = LateralPileCapacity.from_borings_data(
            self.window_ref.borings_data, bid,
            pile_diameter=v["pile_diameter"],
            pile_length=v["pile_length"],
            lateral_load=v["lateral_load"],
            head_fixity=v["head_fixity"],
            applied_moment=moment,
            EI=(EI if EI > 0 else None),
            gwt_depth=(gwt if gwt > 0 else None),
            epsilon50=v["epsilon50"],
            n_nodes=v["n_nodes"],
        )
        result = pile.solve()

        conv = "converged" if result["converged"] else "NOT CONVERGED"
        lines = [
            f"Boring {bid}  |  head: {result['head_fixity']}  |  "
            f"{conv} ({result['iterations']} iters)",
            f"Head deflection  y_top = {result['y_head_in']:.3f} in",
            f"Head moment      M_top = {result['M_head'] / 1000.0:,.1f} kip-ft",
            f"Max moment       M_max = {result['M_max'] / 1000.0:,.1f} kip-ft "
            f"at z = {result['M_max_depth']:.1f} ft",
            f"Max shear        V_max = {result['V_max'] / 1000.0:,.1f} kip",
        ]
        return result, lines

    def draw(self, ax, v, ctx):
        draw_lateral_pile(ax, ctx)
