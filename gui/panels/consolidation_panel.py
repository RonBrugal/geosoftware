"""Clay consolidation settlement panel (primary + secondary).

Self-contained: clay consolidation needs lab parameters (e0, Cc, Cr, C_alpha,
Cv) that are not part of the SPT borings_data, so the form supplies the clay
layer, soil state, applied load, and time-rate inputs directly.
"""
from gui.panels.base_panel import BasePanel
from gui.widgets import Field
from gui.plots import draw_consolidation

from settlements import ConsolidationSettlement


class ConsolidationPanel(BasePanel):
    title = "Consolidation Settlement of Clay"

    def fields(self):
        return [
            Field("clay_top_depth", "Depth to clay top", 10.0, "ft",
                  minimum=0.0, maximum=300.0, step=1.0),
            Field("clay_thickness", "Clay thickness H", 20.0, "ft",
                  minimum=1.0, maximum=200.0, step=1.0),
            Field("e0", "Initial void ratio e0", 0.9, "",
                  minimum=0.1, maximum=4.0, decimals=3, step=0.05),
            Field("Cc", "Compression index Cc", 0.30, "",
                  minimum=0.01, maximum=2.0, decimals=3, step=0.01),
            Field("Cr", "Recompression Cr (0 = Cc/6)", 0.0, "",
                  minimum=0.0, maximum=1.0, decimals=3, step=0.005),
            Field("Calpha", "Secondary Cα (0 = 0.04Cc)", 0.0, "",
                  minimum=0.0, maximum=0.5, decimals=4, step=0.001),
            Field("gamma_clay", "Clay unit weight", 110.0, "pcf",
                  minimum=70.0, maximum=160.0, step=5.0),
            Field("gamma_above", "Unit weight above clay", 120.0, "pcf",
                  minimum=70.0, maximum=160.0, step=5.0),
            Field("gwt_depth", "GWT depth", 0.0, "ft",
                  minimum=0.0, maximum=300.0, step=1.0),
            Field("sigma_p", "Preconsolidation σ'p (0 = NC)", 0.0, "psf",
                  minimum=0.0, maximum=5.0e5, step=250.0),
            Field("load_type", "Load type", kind="choice",
                  choices=[("Uniform Δσ", "uniform"), ("Footing 2:1", "footing")]),
            Field("delta_sigma", "Uniform Δσ", 1500.0, "psf",
                  minimum=0.0, maximum=5.0e5, step=100.0),
            Field("applied_pressure", "Footing net pressure q", 2000.0, "psf",
                  minimum=0.0, maximum=5.0e5, step=100.0),
            Field("footing_B", "Footing width B", 10.0, "ft",
                  minimum=1.0, maximum=200.0, step=1.0),
            Field("footing_L", "Footing length L (0 = strip)", 10.0, "ft",
                  minimum=0.0, maximum=500.0, step=1.0),
            Field("footing_depth", "Footing depth", 0.0, "ft",
                  minimum=0.0, maximum=100.0, step=1.0),
            Field("Cv", "Coeff. of consolidation Cv", 0.05, "ft²/day",
                  minimum=0.0, maximum=10.0, decimals=4, step=0.01),
            Field("drainage", "Drainage", kind="choice",
                  choices=[("Double", "double"), ("Single", "single")]),
            Field("service_time", "Service life (secondary)", 50.0, "yr",
                  minimum=1.0, maximum=200.0, step=5.0),
            Field("n_sublayers", "Sublayers", 10, "", kind="int",
                  minimum=1, maximum=50, step=1),
        ]

    def compute(self, v):
        sigma_p = v["sigma_p"] if v["sigma_p"] > 0 else None
        if v["load_type"] == "footing":
            kw = dict(applied_pressure=v["applied_pressure"],
                      footing_B=v["footing_B"],
                      footing_L=(v["footing_L"] if v["footing_L"] > 0 else None),
                      footing_depth=v["footing_depth"])
        else:
            kw = dict(delta_sigma=v["delta_sigma"])

        clay = ConsolidationSettlement(
            clay_top_depth=v["clay_top_depth"],
            clay_thickness=v["clay_thickness"],
            e0=v["e0"], Cc=v["Cc"],
            Cr=(v["Cr"] if v["Cr"] > 0 else None),
            Calpha=(v["Calpha"] if v["Calpha"] > 0 else None),
            gamma_clay=v["gamma_clay"], gamma_above=v["gamma_above"],
            sigma_p_psf=sigma_p, gwt_depth=v["gwt_depth"],
            Cv=(v["Cv"] if v["Cv"] > 0 else None),
            drainage=v["drainage"], service_time_years=v["service_time"],
            n_sublayers=v["n_sublayers"],
            **kw)
        r = clay.calculate()

        state = "NC" if sigma_p is None else f"OC (σ'p={sigma_p:,.0f} psf)"
        lines = [f"Clay {v['clay_thickness']:.0f} ft, {state}, "
                 f"{v['n_sublayers']} sublayers"]
        lines.append(f"PRIMARY settlement   = {r['S_primary_in']:.3f} in")
        if r["S_secondary_in"] is None:
            lines.append("SECONDARY settlement = n/a (supply Cv)")
        else:
            lines.append(f"End of primary t1    = {r['t_primary_years']:.3g} yr")
            lines.append(f"SECONDARY (to {clay.t_service:.0f} yr) = "
                         f"{r['S_secondary_in']:.3f} in")
        lines.append(f"TOTAL settlement     = {r['S_total_in']:.3f} in")
        return r, lines

    def draw(self, ax, v, ctx):
        draw_consolidation(ax, ctx)
