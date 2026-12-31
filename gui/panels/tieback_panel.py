"""Tieback anchor capacity panel (FHWA-IF-99-015 / PTI, Imperial)."""
from gui.panels.base_panel import BasePanel
from gui.plots import draw_tieback
from gui.widgets import Field
from lateral_earth_pressures import TiebackAnchorCapacity


class TiebackPanel(BasePanel):
    title = "Tieback Anchor Capacity"

    def fields(self):
        return [
            Field("bond_length", "Bond length L_b", 25.0, "ft",
                  minimum=1.0, maximum=200.0, step=1.0),
            Field("bond_diameter", "Bond diameter D", 6.0, "in",
                  minimum=1.0, maximum=24.0, step=0.5),
            Field("soil_type", "Soil type (1-6)", 4, "", kind="int",
                  minimum=1, maximum=6, step=1),
            Field("inclination_deg", "Inclination below horiz.", 15.0, "deg",
                  maximum=60.0, step=1.0),
            Field("num_strands", "Number of strands", 4, "", kind="int",
                  minimum=1, maximum=30, step=1),
            Field("strand_dia", "Strand diameter", 0.6, "in", kind="choice",
                  choices=[("0.6\"", 0.6), ("0.5\"", 0.5)]),
            Field("grout_fc", "Grout f'c", 4000.0, "psi",
                  minimum=1000.0, maximum=10000.0, step=500.0),
            Field("fs_geo", "FS (geotech bond)", 2.0, "",
                  minimum=1.0, maximum=5.0, step=0.5),
            Field("applied_load", "Applied load (0 = none)", 0.0, "kips",
                  minimum=0.0, maximum=5000.0, step=10.0),
        ]

    def compute(self, v):
        applied = v["applied_load"]
        anchor = TiebackAnchorCapacity(
            bond_length=v["bond_length"],
            bond_diameter=v["bond_diameter"],
            soil_type=v["soil_type"],
            inclination_deg=v["inclination_deg"],
            num_strands=v["num_strands"],
            strand_dia=v["strand_dia"],
            grout_fc=v["grout_fc"],
            fs_geo=v["fs_geo"],
            applied_load=(applied if applied > 0 else None),
        )
        gov = anchor.governing_capacity()

        lines = [(f"Governing capacity = {gov['governing_capacity']:,.1f} kips "
                 f"({gov['governing_mode']})")]
        for mode, cap in gov["modes"].items():
            lines.append(f"  {mode:<26} {cap:8.1f} kips")
        if "demand_capacity_ratio" in gov:
            lines.append(f"Applied = {gov['applied_load']:,.1f} kips  "
                         f"D/C = {gov['demand_capacity_ratio']:.2f}  -> {gov['status']}")
        return gov, lines

    def draw(self, ax, v, ctx):
        draw_tieback(ax, ctx)
