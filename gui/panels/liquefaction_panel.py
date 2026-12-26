"""Liquefaction triggering panel (Youd et al. 2001), consuming borings_data."""
import csv

from gui.panels.boring_panel import BoringPanel
from gui.qt import QtWidgets
from gui.hover_help import action_button
from gui.widgets import Field
from gui.plots import draw_liquefaction
from liquefaction import Liquefaction, StressProfile


class LiquefactionPanel(BoringPanel):
    title = "Liquefaction Analysis (Youd et al. 2001)"

    def fields(self):
        return [
            Field("magnitude", "Earthquake M_w", 7.5, "", minimum=4.0, maximum=9.5, step=0.1),
            Field("amax_g", "Surface PGA", 0.20, "g",
                  minimum=0.0, maximum=2.0, decimals=3, step=0.05),
            Field("f_exp", "K_sigma exponent f", 0.75, "",
                  minimum=0.5, maximum=1.0, decimals=2, step=0.05),
        ]

    def extra_left_widgets(self):
        widgets = super().extra_left_widgets()
        self.profile = None
        self._bound_entry = None
        self.soil_summary = QtWidgets.QLabel()
        self.soil_summary.setWordWrap(True)
        box = QtWidgets.QGroupBox("Cyclic demand")
        layout = QtWidgets.QVBoxLayout(box)
        self.source_label = QtWidgets.QLabel()
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        load = action_button("Import stress CSV…")
        load.clicked.connect(self._choose_csv)
        self.clear_btn = action_button("Use surface PGA")
        self.clear_btn.clicked.connect(self._clear_profile)
        layout.addWidget(load)
        layout.addWidget(self.clear_btn)
        hint = QtWidgets.QLabel("Peak absolute shear and initial effective stress. CSV columns in order\n"
                                "depth_ft,tau_max_psf,sigma_v_eff_psf\n"
                                "or depth_m,tau_max_kpa,sigma_v_eff_kpa")
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 11px;")
        layout.addWidget(hint)
        self.boring_combo.currentTextChanged.connect(self._sync_profile)
        self.form.connect_changed(self._invalidate)
        return widgets + [self.soil_summary, box]

    def _invalidate(self):
        if hasattr(self.window_ref, "model_result"):
            self.window_ref.editor.drop_result(type(self).__name__)
        self.results.clear()
        self.canvas.clear()
        self.canvas.refresh()

    def _refresh_borings(self):
        super()._refresh_borings()
        self._sync_profile()

    def _sync_profile(self):
        entry = self.window_ref.borings_data.get(self.current_boring())
        if self._bound_entry is not entry:
            self._bound_entry = entry
            self._clear_profile()
        settings = (entry or {}).get("spt_settings")
        if settings:
            layers = entry.get("unit_weight_layers")
            bulk = f"{len(layers)} weight layers" if layers else f"{settings['unit_weight']:g} pcf"
            self.soil_summary.setText(f"From SPT • GWT {settings['gwt_depth']:g} ft • {bulk}")
        else:
            self.soil_summary.setText("Set groundwater and unit weights in Subsurface (SPT).")

    def _clear_profile(self):
        self.profile = None
        self.source_label.setText("Empirical PGA and depth reduction")
        self.clear_btn.setEnabled(False)
        self._invalidate()

    def _choose_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Peak stresses", "", "CSV (*.csv)")
        if path:
            try:
                self.load_csv(path)
            except (OSError, ValueError, csv.Error) as exc:
                self.results.setPlainText(f"Could not load stress profile. {exc}")

    def load_csv(self, path):
        self._sync_profile()
        self._clear_profile()
        if not self._bound_entry:
            raise ValueError("Select a valid boring first.")
        self.profile = StressProfile.from_csv(path)
        self.source_label.setText(f"{self.profile.source} • {len(self.profile.points)} depths\n"
                                  "Surface PGA is used for comparison only.")
        self.clear_btn.setEnabled(True)

    def compute(self, v):
        bid = self.current_boring()
        data = self.window_ref.borings_data.get(bid)
        if not data or not data.get("spt_settings"):
            raise ValueError("Build a valid profile in Subsurface (SPT) first.")
        if self.profile and self._bound_entry is not data:
            raise ValueError("The boring changed. Reload the stress CSV or select surface PGA.")
        liq = Liquefaction(
            self.window_ref.borings_data, magnitude=v["magnitude"],
            peak_acceleration_g=v["amax_g"], k_sigma_exponent_f=v["f_exp"],
            stress_profiles={bid: self.profile} if self.profile else None)
        result = liq.analyze_boring(bid)
        return result, liq.summary(result)

    def draw(self, ax, v, ctx):
        draw_liquefaction(ax, ctx)
