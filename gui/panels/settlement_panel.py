"""Flexible mats on boring profiles and rigid footings on an elastic half-space."""
import math

from gui.panels.boring_panel import BoringPanel
from gui.qt import QtWidgets
from gui.widgets import Field
from gui.plots import draw_settlement, draw_rigid_settlement

from settlements import MatFoundationSettlement, RigidFoundationSettlement


class SettlementPanel(BoringPanel):
    title = "Mat Foundation Settlement"

    def __init__(self, window=None, parent=None):
        super().__init__(window, parent)
        self.form.layout().setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.on_choice_changed("method", self._update_fields)
        self._update_fields()

    def extra_left_widgets(self):
        self._boring_box, = super().extra_left_widgets()
        self._rigid_help = QtWidgets.QLabel(
            "Use one representative Young’s modulus for the elastic half-space. "
            "The solver adds q × area and P. Set q to zero for force alone."
        )
        self._rigid_help.setWordWrap(True)
        return [self._boring_box, self._rigid_help]

    def _update_fields(self):
        method = self.form.values()["method"]
        rigid = method in ("rigid", "rigid_circle")
        circle = method == "rigid_circle"
        self._boring_box.setVisible(not rigid)
        self._rigid_help.setVisible(rigid)
        for key in ("depth", "contact_width", "contact_length"):
            self.form.set_row_visible(key, not rigid)
        for key in ("width", "length"):
            self.form.set_row_visible(key, not circle)
        self.form.set_row_visible("radius", circle)
        self.form.set_row_visible("modulus", rigid)
        self.results.clear()
        self.canvas.clear()
        self.canvas.refresh()

    def fields(self):
        return [
            Field("method", "Model", kind="choice",
                  choices=[("Flexible · 1D constrained", "constrained"),
                           ("Flexible · 3D elastic", "elastic"),
                           ("Rigid · rectangle", "rigid"),
                           ("Rigid · circle", "rigid_circle")]),
            Field("radius", "Radius a", 5.0, "ft", minimum=0.01, maximum=500.0, step=0.5),
            Field("modulus", "Young’s modulus E", 200.0, "ksf",
                  minimum=0.001, maximum=1.0e7, decimals=5, step=10.0),
            Field("width", "Mat width B", 30.0, "ft", minimum=1.0, maximum=500.0, step=1.0),
            Field("length", "Mat length L", 40.0, "ft", minimum=1.0, maximum=500.0, step=1.0),
            Field("depth", "Foundation depth", 4.0, "ft", minimum=0.0, maximum=200.0, step=0.5),
            Field("poisson_ratio", "Poisson ratio", 0.30, maximum=0.50, step=0.01),
            Field("uniform_load", "Net pressure q", 2000.0, "psf",
                  minimum=0.0, maximum=1.0e6, step=100.0),
            Field("point_load", "Added central force P", 0.0, "lb",
                  minimum=0.0, maximum=1.0e8, step=1000.0),
            Field("contact_width", "P contact width", 0.0, "ft", maximum=500.0),
            Field("contact_length", "P contact length", 0.0, "ft", maximum=500.0),
        ]

    def compute(self, v):
        if v["method"] in ("rigid", "rigid_circle"):
            dims = (dict(radius_ft=v["radius"]) if v["method"] == "rigid_circle"
                    else dict(width_ft=v["width"], length_ft=v["length"]))
            footing = RigidFoundationSettlement(modulus_ksf=v["modulus"],
                                                poisson_ratio=v["poisson_ratio"], **dims)
            r = footing.calculate(net_pressure_psf=v["uniform_load"],
                                  central_force_lb=v["point_load"])
            lines = [
                f"Uniform rigid settlement = {r['settlement_in']:.4f} in",
                f"Load qA + P = {r['total_load_lb']:,.1f} lb",
                f"Mean base pressure = {r['mean_pressure_psf']:,.2f} psf",
                f"Vertical stiffness = {r['stiffness_lb_per_ft']:,.1f} lb/ft",
                f"Homogeneous half-space, E = {footing.modulus_ksf:g} ksf, ν = {footing.poisson_ratio:g}",
                "Centered load, full contact. No embedment correction.",
            ]
            return (footing, r), lines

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
            poisson_ratio=v["poisson_ratio"], method=v["method"],
        )
        calc.set_uniform_load(v["uniform_load"])
        if v["point_load"] > 0:
            calc.add_point_load(v["point_load"], contact_width=v["contact_width"],
                                contact_length=v["contact_length"])

        profile = calc.calculate_settlement(bid)
        total = math.fsum(row["settlement"] for row in profile)

        lines = [
            f"Boring {bid}: center settlement",
            f"  = {total * 12.0:,.3f} in  ({total:,.4f} ft)",
            f"{calc.method}, ν = {calc.poisson_ratio:g}, E from SPT",
            f"{len(profile)} layers from {calc.depth:g} to {profile[-1]['depth']:g} ft",
            "Each sample is a layer bottom. No extrapolation.",
        ]
        return (profile, total), lines

    def draw(self, ax, v, ctx):
        if v["method"] in ("rigid", "rigid_circle"):
            draw_rigid_settlement(ax, *ctx)
        else:
            draw_settlement(ax, *ctx)
