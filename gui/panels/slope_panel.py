"""Slope stability with circular and polyline searches and staged drawdown."""

import json

from gui.hover_help import action_button
from gui.panels.base_panel import BasePanel
from gui.plots import draw_slope
from gui.qt import QtWidgets
from gui.widgets import Field
from slope_analysis import noncircular_multimodal
from slope_seepage import solve_section
from slope_stability import (
    BishopSimplifiedMethod,
    CorpsOneMethod,
    CorpsTwoMethod,
    JanbuSimplifiedMethod,
    LoweKarafiathMethod,
    ModifiedSwedishMethod,
    MorgensternPriceMethod,
    OrdinaryMethodOfSlices,
    SarmaMethod,
    SpencerMethod,
)
from slope_water import rapid_drawdown, search_drawdown

_METHODS = [
    ("Ordinary (Fellenius)", OrdinaryMethodOfSlices),
    ("Bishop simplified", BishopSimplifiedMethod),
    ("Janbu corrected", JanbuSimplifiedMethod),
    ("Janbu simplified (raw)", "raw"),
    ("Spencer", SpencerMethod),
    ("Morgenstern-Price", MorgensternPriceMethod),
    ("Modified Swedish (USACE)", ModifiedSwedishMethod),
    ("Corps #1 (chord)", CorpsOneMethod),
    ("Corps #2 (surface)", CorpsTwoMethod),
    ("Lowe–Karafiath", LoweKarafiathMethod),
    ("Sarma (vertical)", SarmaMethod),
]


class SlopePanel(BasePanel):
    title = "Slope Stability (Method of Slices)"

    def extra_left_widgets(self):
        self.advanced = {}
        button = action_button("Profile, layers, loads and slip paths…")

        self.advanced_button = button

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
                    "ponds use [[left,right,level], …]. supports use x, y, length and capacity. See SLOPE.md.\n"
                    "See SLOPE.md for noncircular search, drawdown and Richards seepage inputs."
                )
            )
            box = QtWidgets.QPlainTextEdit(json.dumps(self.advanced, indent=2))
            box.setToolTip(
                "Edit slope geometry, soil layers, water and loads as JSON. Enter {} to clear advanced inputs."
            )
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
                    self.site_colors = None
                    self.update_profile_fields()
                    button.setText(
                        "Advanced inputs active • Edit…"
                        if data
                        else "Profile, layers, loads and slip paths…"
                    )
                    if hasattr(self, "input_changed"):
                        self.input_changed()
                    dialog.accept()
                except (TypeError, ValueError) as err:
                    QtWidgets.QMessageBox.warning(dialog, "Invalid JSON", str(err))

            buttons.accepted.connect(apply)
            buttons.rejected.connect(dialog.reject)
            dialog.exec()

        button.clicked.connect(edit)
        return [button]

    def update_profile_fields(self):
        # The layer dictionary supersedes the homogeneous properties.
        for key in ("gamma", "phi", "cohesion", "gamma_sat"):
            self.form.set_row_visible(key, "layers" not in self.advanced)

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
                    ("Richards seepage (advanced)", "richards"),
                    ("Rapid drawdown (advanced)", "drawdown"),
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
        modes = opts.pop("noncircular", None)
        seepage = opts.pop("seepage", None)
        drawdown = opts.pop("drawdown", None)
        if (water == "richards") != (seepage is not None) or (water == "drawdown") != (
            drawdown is not None
        ):
            raise ValueError(
                "Match the selected water condition to the seepage or drawdown inputs"
            )
        if (
            sum(item is not None for item in (modes, drawdown, path))
            + bool(search_opts)
            > 1
        ):
            raise ValueError(
                "Choose one surface search, specified path or fixed-circle drawdown"
            )
        if getattr(self, "site_colors", None) and water in ("dry", "depth", "ru"):
            # Permit a local water scenario without destroying the site polyline.
            opts.pop("water_line", None)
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
        extra = []
        if seepage is not None:
            section, steps = solve_section(**seepage)
            flow = steps[-1]
            model.pressure_field = section.pressures(
                flow["head"], model.gamma_w, signed=True
            )
            extra.append(
                f"Richards flow • {len(steps)} steps, final balance {flow['balance']:.3g} ft² per time unit"
            )
            if "substeps" in flow:
                extra.append(
                    f"Final interval • {len(flow['substeps'])} substeps, volume error {flow['volume_error']:.3g} ft²"
                )
        if drawdown is not None:
            if "circle" in drawdown:
                stages = rapid_drawdown(model, **drawdown)
                if not stages["converged"]:
                    raise ValueError(stages.get("note") or "Drawdown failed")
                crit = stages.get("third", stages["second"])
                search = {
                    "critical": crit,
                    "n_trials": 1,
                    "n_valid": 1,
                    "warnings": stages["warnings"],
                    "stages": stages,
                }
            else:
                search = search_drawdown(model, **drawdown)
                for name, record in search["critical_by_stage"].items():
                    x, y, r = record["circle"]
                    extra.append(
                        f"{name.capitalize()} minimum FS {record['FS']:.4f} at ({x:.2f}, {y:.2f}), R {r:.2f} ft, crack {record['crack_depth']:.2f} ft"
                    )
                if search["critical"] is None:
                    return (model, search), search["warnings"] + extra
                stages = search["stages"]
                key = "third" if "third" in stages else "second"
                model.crack_depth = search["critical_by_stage"][key]["crack_depth"]
                extra.append("History on the governing final circle")
            model.ponds = [
                (
                    model.ground[0][0] if model.ground else -1e10,
                    model.ground[-1][0] if model.ground else 1e10,
                    drawdown["final"],
                )
            ]
            extra.extend(
                f"{name.capitalize()} FS = {stages[name]['FS']:.4f}"
                for name in ("initial", "second", "third")
                if name in stages
            )
        elif modes is not None:
            search = noncircular_multimodal(model, **modes)
            if search["critical"]:
                model.crack_depth = search["critical"]["crack_depth"]
            for i, r in enumerate(search["modes"], 1):
                status = (
                    "local convergence"
                    if r["refinement_converged"]
                    else "local convergence unconfirmed"
                )
                extra.append(
                    f"Mode {i} • FS {r['FS']:.4f} • crack {r['crack_depth']:.2f} ft • {status}"
                )
        elif path is not None:
            search = model.search_surfaces([path])
        else:
            search = model.search_critical_circle(
                n_centers=v["n_centers"], n_radii=v["n_radii"], **search_opts
            )
        if seepage is not None:
            search["seepage"] = (section, steps)
        crit = search["critical"]
        if crit is None:
            lines = [
                "No admissible solution. Check geometry, loading and solver limits.",
                *search.get("warnings", []),
            ]
        else:
            lines = [
                f"Factor of safety  FS = {crit['FS']:.3f}",
                "Noncircular search"
                if modes is not None
                else (
                    "Fixed-circle drawdown"
                    if "circle" in drawdown
                    else "Drawdown surface search"
                )
                if drawdown is not None
                else "Specified polyline"
                if path is not None
                else f"Critical center = ({crit['xc']:.1f}, {crit['yc']:.1f}), "
                f"R = {crit['R']:.1f} ft",
                f"Valid trials = {search['n_valid']} / {search['n_trials']}",
            ]
            review = crit.get("contact_review", {})
            if review.get("base_indices"):
                lines.append(
                    f"Tensile effective normal along {review['base_fraction']:.2%} of slip length"
                )
            if review.get("side_indices"):
                lines.append(
                    f"Tensile thrust at {len(review['side_indices'])} internal faces. Minimum thrust / weight = {review['min_side_ratio']:.3g}"
                )
            if "mesh_change" in crit:
                lines.append(f"FS change with finer slices = {crit['mesh_change']:.2%}")
            if "FS_other_pressure" in crit:
                lines.append(
                    f"Ordinary pore force • {model.ordinary_pressure}. Other convention on this circle FS = {crit['FS_other_pressure']:.4f}"
                )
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
            if model.ponds:
                lines.append(
                    "External water pressure applied. Check internal pore pressures separately."
                )
            if model.supports:
                forces = crit["support_results"]
                lines.append(
                    f"Intersecting supports = {len(forces)} of {len(model.supports)}"
                )
                for a in forces:
                    lines.append(
                        f"{a['mode']} at x = {a['x']:.2f} ft, {a['governing']} limit = {a['force']:.2f} lb/ft before FS scaling"
                    )
            if model.reinforcement:
                lines.append(
                    "Prescribed forces only. Check pullout and capacity separately."
                )
        if search.get("lowest_excluded") and (
            not crit or search["lowest_excluded"]["FS"] < crit["FS"]
        ):
            lines.insert(
                0,
                "Review required • stress screening excluded a lower factor of safety.",
            )
        if search.get("rejected"):
            lines.append(
                "Rejected trials • "
                + " / ".join(f"{k} ({v})" for k, v in search["rejected"].items())
            )
        return (model, search), lines + extra

    def draw(self, ax, v, ctx):
        model, search = ctx
        from gui.site_model import COLORS

        colors = [COLORS[i] for i in (getattr(self, "site_colors", None) or [])]
        region_colors = [COLORS[i] for i in getattr(self, "region_colors", [])]
        draw_slope(ax, model, search, colors=colors, region_colors=region_colors)
