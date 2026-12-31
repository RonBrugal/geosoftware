"""Shallow-foundation bearing capacity panel (Brinch Hansen 1970 method)."""
from bearing_capacity import BearingCapacity
from gui.panels.base_panel import BasePanel
from gui.plots import draw_bearing
from gui.widgets import Field


class BearingPanel(BasePanel):
    title = "Bearing Capacity (Shallow Foundation)"

    def fields(self):
        return [
            Field("cohesion", "Cohesion c'", 200.0, "psf", maximum=1.0e5, step=50.0),
            Field("friction_angle", "Friction angle φ'", 30.0, "deg",
                  maximum=50.0, step=1.0),
            Field("unit_weight", "Unit weight γ", 120.0, "pcf",
                  minimum=1.0, maximum=200.0, step=5.0),
            Field("foundation_depth", "Foundation depth D", 4.0, "ft",
                  minimum=0.0, maximum=200.0, step=0.5),
            Field("foundation_width", "Foundation width B", 6.0, "ft",
                  minimum=0.1, maximum=200.0, step=0.5),
            Field("foundation_length", "Foundation length L", 6.0, "ft",
                  minimum=0.1, maximum=500.0, step=0.5),
            Field("gwt_depth", "GWT depth", 20.0, "ft",
                  minimum=0.0, maximum=500.0, step=1.0),
            Field("load_inclination", "Load inclination β", 0.0, "deg",
                  maximum=45.0, step=1.0),
            Field("base_tilt", "Base tilt η", 0.0, "deg",
                  maximum=45.0, step=1.0),
            Field("ground_slope", "Ground slope ψ", 0.0, "deg",
                  maximum=45.0, step=1.0),
            Field("vertical_load", "Vertical load V", 0.0, "lb",
                  minimum=0.0, maximum=1.0e7, step=1000.0),
            Field("gamma_sat", "Saturated γ", 125.0, "pcf",
                  minimum=1.0, maximum=200.0, step=5.0),
            Field("fs", "Factor of safety", 3.0, "",
                  minimum=1.0, maximum=10.0, step=0.5),
        ]

    def compute(self, v):
        calc = BearingCapacity(
            cohesion=v["cohesion"],
            friction_angle=v["friction_angle"],
            unit_weight=v["unit_weight"],
            foundation_depth=v["foundation_depth"],
            foundation_width=v["foundation_width"],
            gwt_depth=v["gwt_depth"],
            foundation_length=v["foundation_length"],
            load_inclination=v["load_inclination"],
            gamma_sat=v["gamma_sat"],
            base_tilt=v["base_tilt"],
            ground_slope=v["ground_slope"],
            # 0 means "no vertical load magnitude given" -> cohesionless i-factor path
            vertical_load=v["vertical_load"] or None,
        )
        result = calc.calculate_ultimate_bearing_capacity()
        qa = calc.calculate_allowable_bearing_capacity(v["fs"])

        params = {
            "B": v["foundation_width"],
            "D": v["foundation_depth"],
            "gwt_depth": v["gwt_depth"],
            "qu": result["qu"],
            "qa": qa,
            "FS": v["fs"],
        }
        lines = [
            f"Ultimate bearing capacity  qu = {result['qu']:,.1f} psf",
            f"Allowable (FS={v['fs']:g})          qa = {qa:,.1f} psf",
            "",
            f"Bearing capacity  Nc={result['Nc']:7.3f}  Nq={result['Nq']:7.3f}  Nγ={result['Ngamma']:7.3f}",
            f"Shape       sc={result['sc']:7.3f}  sq={result['sq']:7.3f}  sγ={result['sgamma']:7.3f}",
            f"Depth       dc={result['dc']:7.3f}  dq={result['dq']:7.3f}  dγ={result['dgamma']:7.3f}",
            f"Inclination ic={result['ic']:7.3f}  iq={result['iq']:7.3f}  iγ={result['igamma']:7.3f}",
            f"Base tilt   bc={result['bc']:7.3f}  bq={result['bq']:7.3f}  bγ={result['bgamma']:7.3f}",
            f"Ground slope gc={result['gc']:7.3f} gq={result['gq']:7.3f}  gγ={result['ggamma']:7.3f}",
            "",
            (f"terms: c={result['term1_cohesion']:,.0f}  "
            f"q={result['term2_surcharge']:,.0f}  "
            f"½γB={result['term3_self_weight']:,.0f}"),
        ]
        return (params, result), lines

    def draw(self, ax, v, ctx):
        params, result = ctx
        draw_bearing(ax, params, result)
