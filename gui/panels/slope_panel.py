"""Slope stability panel — grid-searches the critical circle for a chosen method.

The method picker selects which class (Ordinary/Bishop/Janbu/Spencer/
Morgenstern-Price/Modified Swedish) runs; they share the same constructor and
search_critical_circle() API.
"""
from gui.panels.base_panel import BasePanel
from gui.widgets import Field
from gui.plots import draw_slope

from slope_stability import (
    OrdinaryMethodOfSlices,
    BishopSimplifiedMethod,
    JanbuSimplifiedMethod,
    SpencerMethod,
    MorgensternPriceMethod,
    ModifiedSwedishMethod,
)

_METHODS = [
    ("Ordinary (Fellenius)", OrdinaryMethodOfSlices),
    ("Bishop simplified", BishopSimplifiedMethod),
    ("Janbu simplified", JanbuSimplifiedMethod),
    ("Spencer", SpencerMethod),
    ("Morgenstern-Price", MorgensternPriceMethod),
    ("Modified Swedish (USACE)", ModifiedSwedishMethod),
]


class SlopePanel(BasePanel):
    title = "Slope Stability (Method of Slices)"

    def fields(self):
        return [
            Field("method", "Method", kind="choice",
                  choices=[(name, cls) for name, cls in _METHODS]),
            Field("slope_height", "Slope height H", 20.0, "ft",
                  minimum=1.0, maximum=500.0, step=1.0),
            Field("slope_angle_deg", "Slope angle β", 30.0, "deg",
                  minimum=1.0, maximum=89.0, step=1.0),
            Field("gamma", "Unit weight γ", 120.0, "pcf",
                  minimum=1.0, maximum=200.0, step=5.0),
            Field("phi", "Friction angle φ'", 30.0, "deg", maximum=50.0, step=1.0),
            Field("cohesion", "Cohesion c'", 400.0, "psf", maximum=1.0e5, step=50.0),
            Field("gwt_depth", "GWT depth (0 = dry)", 0.0, "ft",
                  minimum=0.0, maximum=500.0, step=1.0),
            Field("num_slices", "Slices", 30, "", kind="int",
                  minimum=5, maximum=200, step=5),
            Field("n_centers", "Search grid (centers)", 10, "", kind="int",
                  minimum=3, maximum=30, step=1),
            Field("n_radii", "Search grid (radii)", 8, "", kind="int",
                  minimum=3, maximum=30, step=1),
        ]

    def compute(self, v):
        cls = v["method"]
        gwt = v["gwt_depth"]
        model = cls(
            slope_height=v["slope_height"],
            slope_angle_deg=v["slope_angle_deg"],
            gamma=v["gamma"],
            phi=v["phi"],
            cohesion=v["cohesion"],
            gwt_depth=(gwt if gwt > 0 else None),
            num_slices=v["num_slices"],
        )
        search = model.search_critical_circle(
            n_centers=v["n_centers"], n_radii=v["n_radii"]
        )
        crit = search["critical"]
        if crit is None:
            lines = ["No valid slip circle found — widen the search grid."]
        else:
            lines = [
                f"Minimum factor of safety  FS = {crit['FS']:.3f}",
                f"Critical center = ({crit['xc']:.1f}, {crit['yc']:.1f}), "
                f"R = {crit['R']:.1f} ft",
                f"Valid trials = {search['n_valid']} / {search['n_trials']}",
            ]
        return (model, search), lines

    def draw(self, ax, v, ctx):
        model, search = ctx
        draw_slope(ax, model, search)
