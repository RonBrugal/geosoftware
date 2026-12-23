"""Slope stability panel — grid-searches the critical circle for a chosen method.

The method picker selects which class (Ordinary/Bishop/Janbu/Spencer/
Morgenstern-Price/Modified Swedish) runs; they share the same constructor and
search_critical_circle() API.
"""

import json

from gui.panels.base_panel import BasePanel
from gui.plots import draw_slope
from gui.qt import QtWidgets
from gui.widgets import Field
from slope_stability import (
    BishopSimplifiedMethod,
    JanbuSimplifiedMethod,
    ModifiedSwedishMethod,
    MorgensternPriceMethod,
    OrdinaryMethodOfSlices,
    SpencerMethod,
)

_METHODS = [
    ("Ordinary (Fellenius)", OrdinaryMethodOfSlices),
    ("Bishop simplified", BishopSimplifiedMethod),
    ("Janbu corrected", JanbuSimplifiedMethod),
    ("Janbu simplified (raw)", "raw"),
    ("Spencer", SpencerMethod),
    ("Morgenstern-Price", MorgensternPriceMethod),
    ("Modified Swedish (USACE)", ModifiedSwedishMethod),
]


class SlopePanel(BasePanel):
    title = "Slope Stability (Method of Slices)"

    def extra_left_widgets(self):
        self.advanced = {}
        button = QtWidgets.QPushButton("Profile, layers, loads and slip paths…")

        def edit():
            dialog = QtWidgets.QDialog(self)
            dialog.setWindowTitle("Advanced slope inputs")
            layout = QtWidgets.QVBoxLayout(dialog)
            layout.addWidget(
                QtWidgets.QLabel(
                    "Enter a JSON object using ft, pcf, psf and lb per ft. Clear with {}. See SLOPE.md.\n"
                    "ground, water_line and path use [[x,y], …]. Choose Water line in the form.\n"
                    'layers use [{"bottom_elev":0, "gamma":120, "phi":30, "c":400}, …].\n'
                    "surcharges use [[left,right,pressure], …]. reinforcement uses [[x,y,force,angle], …].\n"
                    "Optional search keys include entry_range, exit_range, min_depth, max_depth_below_toe."
                )
            )
            box = QtWidgets.QPlainTextEdit(json.dumps(self.advanced, indent=2))
            layout.addWidget(box)
            buttons = QtWidgets.QDialogButtonBox(
                QtWidgets.QDialogButtonBox.StandardButton.Ok
                | QtWidgets.QDialogButtonBox.StandardButton.Cancel
            )
            layout.addWidget(buttons)

            def apply():
                try:
                    data = json.loads(box.toPlainText())
                    if not isinstance(data, dict):
                        raise TypeError("Expected a JSON object")
                    self.advanced = data
                    button.setText(
                        "Advanced inputs active • Edit…"
                        if data
                        else "Profile, layers, loads and slip paths…"
                    )
                    dialog.accept()
                except (TypeError, ValueError) as err:
                    QtWidgets.QMessageBox.warning(dialog, "Invalid JSON", str(err))

            buttons.accepted.connect(apply)
            buttons.rejected.connect(dialog.reject)
            dialog.exec()

        button.clicked.connect(edit)
        return [button]

    def fields(self):
        return [
            Field(
                "method",
                "Method",
                kind="choice",
                choices=[(name, cls) for name, cls in _METHODS],
            ),
            Field(
                "slope_height",
                "Slope height H",
                20.0,
                "ft",
                minimum=1.0,
                maximum=500.0,
                step=1.0,
            ),
            Field(
                "slope_angle_deg",
                "Slope angle β",
                30.0,
                "deg",
                minimum=1.0,
                maximum=89.0,
                step=1.0,
            ),
            Field(
                "gamma",
                "Unit weight γ",
                120.0,
                "pcf",
                minimum=1.0,
                maximum=200.0,
                step=5.0,
            ),
            Field("phi", "Friction angle φ'", 30.0, "deg", maximum=50.0, step=1.0),
            Field("cohesion", "Cohesion c'", 400.0, "psf", maximum=1.0e5, step=50.0),
            Field(
                "water",
                "Water",
                kind="choice",
                choices=[
                    ("Dry", "dry"),
                    ("Depth (0 = grade)", "depth"),
                    ("Pressure ratio", "ru"),
                    ("Water line (advanced)", "line"),
                    ("Pressure samples (advanced)", "points"),
                ],
            ),
            Field("ru", "Pressure ratio", 0.0, maximum=1, step=0.05),
            Field("gamma_sat", "Saturated γ (0 = same)", 0.0, "pcf", maximum=250),
            Field("kh", "Seismic kh", 0.0, minimum=-1, maximum=1, step=0.01),
            Field("kv", "Upward kv", 0.0, minimum=-0.99, maximum=0.99, step=0.01),
            Field("crack_depth", "Crack depth", 0.0, "ft"),
            Field("crack_water", "Water in crack", 0.0, "ft"),
            Field(
                "ordinary_pressure",
                "Ordinary pore force",
                kind="choice",
                choices=[
                    ("Normal to base", "base"),
                    ("Vertical projection", "vertical"),
                ],
            ),
            Field(
                "gwt_depth",
                "Depth below grade",
                0.0,
                "ft",
                minimum=0.0,
                maximum=500.0,
                step=1.0,
            ),
            Field(
                "num_slices",
                "Slices",
                30,
                "",
                kind="int",
                minimum=5,
                maximum=200,
                step=5,
            ),
            Field(
                "n_centers",
                "Search grid (centers)",
                10,
                "",
                kind="int",
                minimum=3,
                maximum=30,
                step=1,
            ),
            Field(
                "n_radii",
                "Search grid (radii)",
                8,
                "",
                kind="int",
                minimum=3,
                maximum=30,
                step=1,
            ),
        ]

    def compute(self, v):
        cls = v["method"]
        gwt = v["gwt_depth"]
        opts = dict(getattr(self, "advanced", {}))
        search_opts = {
            key: opts.pop(key)
            for key in (
                "entry_range",
                "exit_range",
                "min_depth",
                "max_depth_below_toe",
                "xc_range",
                "yc_range",
            )
            if key in opts
        }
        path = opts.pop("path", None)
        water = v.get("water", "depth" if gwt else "dry")
        if (water == "line") != ("water_line" in opts):
            raise ValueError(
                "Select Water line and specify water_line in advanced inputs together"
            )
        if (water == "points") != ("pressure_points" in opts):
            raise ValueError(
                "Select Pressure samples and specify pressure_points in advanced inputs together"
            )
        if cls == "raw":
            cls = JanbuSimplifiedMethod
            opts["janbu_corrected"] = False
        if any(
            k in opts and opts[k] is None for k in ("water_line", "pressure_points")
        ):
            raise ValueError("Supply water data as a nonempty list")
        model = cls(
            slope_height=v["slope_height"],
            slope_angle_deg=v["slope_angle_deg"],
            gamma=v["gamma"],
            phi=v["phi"],
            cohesion=v["cohesion"],
            gwt_depth=gwt if water == "depth" else None,
            ru=v["ru"] if water == "ru" else None,
            gamma_sat=v.get("gamma_sat") or None,
            kh=v.get("kh", 0),
            kv=v.get("kv", 0),
            crack_depth=v.get("crack_depth", 0),
            crack_water=v.get("crack_water", 0),
            ordinary_pressure=v.get("ordinary_pressure", "base"),
            **opts,
            num_slices=v["num_slices"],
        )
        if path is not None and search_opts:
            raise ValueError("Remove circle search options to run a prescribed path")
        search = (
            model.search_surfaces([path])
            if path is not None
            else model.search_critical_circle(
                n_centers=v["n_centers"], n_radii=v["n_radii"], **search_opts
            )
        )
        crit = search["critical"]
        if crit is None:
            lines = [
                "No admissible solution. Check geometry, loading and solver limits."
            ]
        else:
            lines = [
                f"Minimum factor of safety  FS = {crit['FS']:.3f}",
                "Specified polyline"
                if path is not None
                else f"Critical center = ({crit['xc']:.1f}, {crit['yc']:.1f}), "
                f"R = {crit['R']:.1f} ft",
                f"Valid trials = {search['n_valid']} / {search['n_trials']}",
            ]
            if "FS_uncorrected" in crit:
                lines.append(
                    f"Janbu raw {crit['FS_uncorrected']:.4f}, corrected {crit['FS_corrected']:.4f}"
                )
            for key in ("force_residual", "moment_residual"):
                if key in crit:
                    lines.append(f"{key.replace('_', ' ')} = {crit[key]:.2e}")
            lines.extend(search.get("warnings", []))
            if model.pressure_field is not None:
                lines.append(
                    "Pressure samples active. Check interpolation and coverage."
                )
            if model.reinforcement:
                lines.append(
                    "Prescribed forces only. Check pullout and capacity separately."
                )
        if search.get("rejected"):
            lines.append(
                "Rejected trials • "
                + " / ".join(f"{k} ({v})" for k, v in search["rejected"].items())
            )
        return (model, search), lines

    def draw(self, ax, v, ctx):
        model, search = ctx
        draw_slope(ax, model, search)
