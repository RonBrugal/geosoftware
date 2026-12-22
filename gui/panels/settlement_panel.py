"""Mat-foundation settlement panel (Boussinesq elastic), consuming borings_data."""
from gui.panels.boring_panel import BoringPanel
from gui.widgets import Field
from gui.plots import draw_settlement

from settlements import MatFoundationSettlement


class SettlementPanel(BoringPanel):
    title = "Mat Foundation Settlement"

    def fields(self):
        return [
            Field("width", "Mat width B", 30.0, "ft", minimum=1.0, maximum=500.0, step=1.0),
            Field("length", "Mat length L", 40.0, "ft", minimum=1.0, maximum=500.0, step=1.0),
            Field("depth", "Foundation depth", 4.0, "ft", minimum=0.0, maximum=200.0, step=0.5),
            Field("uniform_load", "Uniform load q", 2000.0, "psf",
                  minimum=0.0, maximum=1.0e6, step=100.0),
            Field("point_load", "Point load P", 0.0, "lb",
                  minimum=0.0, maximum=1.0e8, step=1000.0),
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

        calc = MatFoundationSettlement(
            width=v["width"], length=v["length"], depth=v["depth"],
            borings_data=self.window_ref.borings_data,
        )
        calc.set_uniform_load(v["uniform_load"])
        if v["point_load"] > 0:
            calc.add_point_load(v["point_load"])

        profile = calc.calculate_settlement(bid)
        total = calc.get_total_settlement(bid)

        lines = [
            f"Boring {bid}: total immediate settlement",
            f"  = {total * 12.0:,.3f} in  ({total:,.4f} ft)",
            f"Layers: {len(profile)}",
        ]
        return (profile, total), lines

    def draw(self, ax, v, ctx):
        profile, total = ctx
        draw_settlement(ax, profile, total)
