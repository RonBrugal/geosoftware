"""Liquefaction triggering analysis and factor of safety (Youd et al. 2001)."""
import csv
import math
from typing import ClassVar

from cli import parse_number_list, print_header, prompt_float
from site_response import StressProfile
from soil_profile import SoilColumn, check_value, overburden_factor, positive

__all__ = ["Liquefaction", "StressProfile"]


class Liquefaction:
    """
    Liquefaction triggering analysis and factor of safety per Youd et al. (2001),
    "Liquefaction Resistance of Soils: Summary Report from the 1996 NCEER and
    1998 NCEER/NSF Workshops on Evaluation of Liquefaction Resistance of Soils,"
    J. Geotech. Geoenviron. Eng., 127(10), 817-833.

    Procedure (SPT-based, simplified Seed-Idriss method):
      1) Cyclic Stress Ratio (CSR), Seed and Idriss (1971):
             CSR = 0.65 * (a_max/g) * (sigma_v / sigma'_v) * r_d
         Stress reduction r_d from Liao and Whitman (1986), as adopted in Youd
         et al. (2001) eqs. (5):
             z <= 9.15 m :  r_d = 1.0   - 0.00765 z
             9.15 < z <= 23 m : r_d = 1.174 - 0.0267  z
             23 < z <= 30 m :   r_d = 0.744 - 0.008   z
             z > 30 m :         r_d = 0.5
         (z in meters below ground surface.)
         Optional site response profile: CSR = 0.65 * tau_max / sigma_v0_eff.
         The imported stresses replace the empirical demand only.

      2) Cyclic Resistance Ratio (CRR_7.5), NCEER SPT clean-sand base curve,
         Youd et al. (2001) eq. (4):
             CRR_7.5 = 1/(34 - (N1)60cs) + (N1)60cs/135
                       + 50/(10*(N1)60cs + 45)^2 - 1/200
         Valid for (N1)60cs < 30. Denser samples are outside the curve.

      3) Fines correction to (N1)60cs, Youd et al. (2001) eqs. (6a-c, 7a-c):
             (N1)60cs = alpha + beta * (N1)60
         with alpha, beta functions of fines content FC (%).

      4) Magnitude Scaling Factor (MSF), Idriss recommendation in
         Youd et al. (2001) eq. (24):
             MSF = 10^2.24 / M_w^2.56

      5) Overburden correction K_sigma, Hynes-Olsen in Youd et al. (2001):
             K_sigma = (sigma'_v / Pa)^(f-1),  f ~ 0.7-0.8 for typical sands
         Computed only when sigma'_v > Pa; else K_sigma = 1. K_alpha (sloping
         ground) is left at 1.0 (level ground).

      6) Factor of Safety against triggering:
             FS = (CRR_7.5 / CSR) * MSF * K_sigma

    Susceptibility screening uses the soil-type codes in borings_data:
      types 1-4 (sands, gravelly sand) are screened in; type 5 (clayey sand)
      and type 6 (silts) are screened in only if FC < 35% — borderline
      candidates that still need the Bray and Sancio (2006) check the user
      should review. Samples above groundwater are excluded. Boundary
      samples require a saturation review.

    References:
    - Overall procedure / CRR_7.5 / fines correction / MSF : Youd et al. (2001)
    - Cyclic Stress Ratio (CSR)                            : Seed & Idriss (1971)
    - Stress reduction coefficient r_d                     : Liao & Whitman (1986)
    - Overburden correction K_sigma                        : Hynes & Olsen (1999)
    - Borderline fine-grained screening check              : Bray & Sancio (2006)
    """

    G_FT_S2 = 32.174   # gravity, ft/s^2 (for a_max input in ft/s^2 or as fraction of g)
    PA_PSF = 2116.0    # atmospheric pressure, psf
    M_PER_FT = 0.3048

    DEFAULT_FINES: ClassVar[dict[int, float]] = {
        1: 5.0,    # Sand (NC)
        2: 5.0,    # Sand (saturated)
        3: 5.0,    # Sand (OC)
        4: 3.0,    # Gravelly Sand
        5: 25.0,   # Clayey Sand
        6: 50.0,   # Silts, sandy silts, clayey silt
    }

    SUSCEPTIBLE_TYPES: ClassVar[set[int]] = {1, 2, 3, 4, 5, 6}

    def __init__(self,
                 borings_data: dict,
                 magnitude: float,
                 peak_acceleration_g: float,
                 gwt_depth: float | None = None,
                 unit_weight: float | None = None,
                 atm_pressure_psf: float | None = None,
                 fines_content: dict | None = None,
                 k_sigma_exponent_f: float = 0.75,
                 stress_profiles: dict | None = None):
        """
        Args:
            borings_data: dict produced by SPT/N60 with keys
                {boring_id: {'depths': [ft], 'n_values': [...],
                             'n60_values': [...], 'n160_values': [...],
                             'soil types': [1..6]}}
            magnitude: design earthquake moment magnitude M_w
            peak_acceleration_g: peak ground surface acceleration as fraction of g
            gwt_depth, unit_weight, atm_pressure_psf: optional overrides of
                stored SPT settings (ft, pcf, psf). A boring's unit_weight_layers
                supersede its uniform weight. Recompute N160 from stored N60
                when using the SPT workflow. Standalone N160 is accepted as given.
            fines_content: per-boring overrides of measured percentages.
            k_sigma_exponent_f: overburden exponent for level ground.
            stress_profiles: {boring_id: StressProfile}. Overrides CSR only.
                Keep empirical CSR for comparison. Excluded FS values are None.
        """
        self.borings_data = borings_data
        self.M_w = magnitude
        self.amax_g = peak_acceleration_g
        self.gwt_depth = gwt_depth
        self.gamma = unit_weight
        self.Pa = atm_pressure_psf
        self.fines = dict(fines_content or {})
        self.f_exp = k_sigma_exponent_f
        self.stress_profiles = dict(stress_profiles or {})
        for bid, profile in self.stress_profiles.items():
            if bid not in borings_data or not isinstance(profile, StressProfile):
                raise ValueError(f"Invalid stress profile or unknown boring {bid}.")

    def _settings(self, data):
        saved = data.get("spt_settings", {})
        gwt = self.gwt_depth if self.gwt_depth is not None else saved.get("gwt_depth")
        if gwt is None:
            raise ValueError("Provide groundwater depth or a corrected SPT profile.")
        gamma = self.gamma if self.gamma is not None else saved.get("unit_weight", 120.)
        pa = self.Pa if self.Pa is not None else saved.get("atmospheric_pressure", self.PA_PSF)
        column = SoilColumn(gwt, gamma, data.get("unit_weight_layers", ()))
        return column, positive(pa, "Atmospheric pressure")

    @staticmethod
    def _rd(z_ft: float) -> float:
        """Liao and Whitman (1986) stress reduction coefficient; z input in ft, converted to m."""
        z_m = z_ft * Liquefaction.M_PER_FT
        if z_m <= 9.15:
            return 1.0 - 0.00765 * z_m
        if z_m <= 23.0:
            return 1.174 - 0.0267 * z_m
        if z_m <= 30.0:
            return 0.744 - 0.008 * z_m
        return 0.5

    def _stresses(self, depth_ft: float, boring_id=None) -> tuple[float, float]:
        """Total and initial effective vertical stress at depth, in psf."""
        data = self.borings_data[boring_id] if boring_id is not None else {}
        return self._settings(data)[0].stresses(depth_ft)

    @staticmethod
    def _fines_correction(N1_60: float, FC: float) -> float:
        """Youd et al. (2001) eqs. (6a-c, 7a-c): convert (N1)60 to equivalent clean-sand (N1)60cs."""
        if FC <= 5.0:
            alpha = 0.0
            beta = 1.0
        elif FC < 35.0:
            alpha = math.exp(1.76 - 190.0 / (FC ** 2))
            beta = 0.99 + (FC ** 1.5) / 1000.0
        else:
            alpha = 5.0
            beta = 1.2
        return alpha + beta * N1_60

    @staticmethod
    def _crr_7p5(N1_60cs: float) -> float:
        """NCEER SPT clean-sand base curve, Youd et al. (2001) eq. (4)."""
        if N1_60cs >= 30.0:
            return float('inf')   # treat as non-liquefiable
        return (1.0 / (34.0 - N1_60cs)
                + N1_60cs / 135.0
                + 50.0 / (10.0 * N1_60cs + 45.0) ** 2
                - 1.0 / 200.0)

    def _msf(self) -> float:
        """Idriss MSF per Youd et al. (2001) eq. (24)."""
        return (10.0 ** 2.24) / (self.M_w ** 2.56)

    def _k_sigma(self, sigma_v_eff_psf, pa=None):
        if pa is None:
            pa = self.Pa if self.Pa is not None else self.PA_PSF
        return min(1.0, (sigma_v_eff_psf / pa) ** (self.f_exp - 1.0))

    def analyze_boring(self, boring_id: str) -> dict:
        """Evaluate one boring. Only rows with a numeric FS enter statistics."""
        if boring_id not in self.borings_data:
            raise ValueError(f"Boring '{boring_id}' not found")
        data = self.borings_data[boring_id]
        depths = data.get("depths")
        counts = data.get("n160_values")
        soils = data.get("soil types") or data.get("soil_types")
        if not depths or not counts or not soils:
            raise ValueError(f"{boring_id} needs depths, N160 and soil types.")
        measured = data.get("fines_content")
        overrides = self.fines.get(boring_id)
        n60 = data.get("n60_values") if "spt_settings" in data else None
        for vector in (counts, soils, measured, overrides, n60):
            if vector is not None and len(vector) != len(depths):
                raise ValueError(f"{boring_id} needs one entry per depth in each sample column.")
        positive(self.M_w, "Magnitude")
        check_value(self.amax_g, "Surface PGA")
        check_value(self.f_exp, "K-sigma exponent", 0.5, 1.0)
        column, pa = self._settings(data)
        profile = self.stress_profiles.get(boring_id)
        msf = self._msf()
        rows = []
        for i, (z, count, soil) in enumerate(zip(depths, counts, soils)):
            total, effective = column.stresses(z)
            if n60 is not None:
                count = n60[i] * overburden_factor(effective, pa)
            check_value(count, "Normalized blow count")
            rd = self._rd(z)
            fc = self.DEFAULT_FINES.get(soil)
            origin = "default"
            for values, source in ((measured, "sample"), (overrides, "override")):
                if values is not None and values[i] is not None:
                    fc = check_value(values[i], "Fines (%)", 0, 100)
                    origin = source
            row = dict(depth_ft=z, soil_type=soil, N160=count,
                       sigma_v_psf=total, sigma_v_eff_psf=effective, r_d=rd,
                       FC_pct=fc, FC_source=origin, MSF=msf, K_sigma=None,
                       N1_60cs=None, CRR_7_5=None, CSR=None, CSR_empirical=None,
                       tau_max_psf=None, imported_eff_psf=None, FS=None)
            rows.append(row)
            if math.isclose(z, column.gwt_depth, rel_tol=0, abs_tol=5e-7):
                row["status"] = "at water table - review saturation"
            elif z < column.gwt_depth:
                row["status"] = "above water table"
            elif soil not in self.SUSCEPTIBLE_TYPES:
                row["status"] = f"soil type {soil} outside screen"
            elif soil in (5, 6) and fc >= 35:
                row["status"] = "fines-dominated - check Bray & Sancio (2006)"
            else:
                self._evaluate(row, pa, profile)

        factors = [row["FS"] for row in rows if row["FS"] is not None]
        return dict(boring_id=boring_id, M_w=self.M_w, amax_g=self.amax_g,
                    gwt_depth_ft=column.gwt_depth, atm_pressure_psf=pa,
                    unit_weight_layers=column.layers, unit_weight=column.unit_weight,
                    stress_source=profile.source if profile else None, rows=rows,
                    computed_count=len(factors), excluded_count=len(rows) - len(factors),
                    triggered_count=sum(fs < 1 for fs in factors),
                    minimum_fs=min(factors, default=None))

    def _evaluate(self, row, pa, profile):
        """Use local stresses for resistance and the selected method for demand."""
        eff = row["sigma_v_eff_psf"]
        csr = 0.65 * self.amax_g * (row["sigma_v_psf"] / eff) * row["r_d"]
        row["CSR_empirical"] = csr
        clean = self._fines_correction(row["N160"], row["FC_pct"])
        row["N1_60cs"] = clean
        if clean >= 30:
            row["status"] = "dense - clean count >= 30"
            if profile is None:
                row["CSR"] = csr
            return
        if profile is not None:
            tau, initial = profile.at(row["depth_ft"])
            row.update(tau_max_psf=tau, imported_eff_psf=initial)
            csr = 0.65 * tau / initial
        row["CSR"] = csr
        row["CRR_7_5"] = self._crr_7p5(clean)
        row["K_sigma"] = self._k_sigma(eff, pa)
        if csr == 0:
            row["status"] = "zero cyclic demand"
            return
        fs = row["CRR_7_5"] * row["MSF"] * row["K_sigma"] / csr
        row["FS"] = positive(fs, "Factor of safety")
        row["status"] = "liquefiable" if fs < 1 else "marginal" if fs < 1.3 else "safe"

    def analyze_all(self) -> dict:
        return {bid: self.analyze_boring(bid) for bid in self.borings_data}

    def run(self):
        """Interactive terminal flow. Expects borings_data populated by SPT and N60."""
        if not self.borings_data:
            print("Error: no borings data. Run SPT -> N60 first.")
            return
        missing = [bid for bid, d in self.borings_data.items() if not d.get('n160_values')]
        if missing:
            print("Error: missing n160_values in borings: " + ", ".join(missing))
            print("Run N60 calculator first.")
            return

        print_header("Liquefaction Analysis - Youd et al. (2001)")
        try:
            self.M_w = prompt_float(f"Earthquake magnitude M_w [{self.M_w}]: ", self.M_w)
            self.amax_g = prompt_float(f"Peak ground accel a_max (g) [{self.amax_g}]: ", self.amax_g)
            self.f_exp = prompt_float(f"K-sigma exponent [{self.f_exp}]: ", self.f_exp)
            for bid, data in self.borings_data.items():
                if "spt_settings" not in data and self.gwt_depth is None:
                    self.gwt_depth = prompt_float("Groundwater depth (ft): ")
                if input(f"Override fines (%) for {bid}? (y/N): ").strip().lower().startswith("y"):
                    self.fines[bid] = parse_number_list(input("Fines by sample, comma-separated: "))
                path = input(f"{bid} peak shear CSV path (blank for empirical demand): ").strip()
                if path:
                    self.stress_profiles[bid] = StressProfile.from_csv(path)
                else:
                    self.stress_profiles.pop(bid, None)
            self.print_report()
        except (OSError, ValueError, csv.Error) as exc:
            print(f"Error: {exc}")

    @staticmethod
    def summary(result):
        """Shared text for the terminal and desktop, including every exclusion."""
        low = result["minimum_fs"]
        weights = result["unit_weight_layers"]
        bulk = f"{len(weights)} layers" if weights else f"{result['unit_weight']:g} pcf"
        lines = [
            (f"Boring {result['boring_id']}   |   {result['computed_count']} calculated, "
            f"{result['excluded_count']} excluded, {result['triggered_count']} below 1.0"),
            f"Minimum FS = {low:.3f}" if low is not None else "No calculated safety factors",
            (f"GWT {result['gwt_depth_ft']:g} ft   |   {bulk}   |   "
            f"Surface PGA {result['amax_g']:g} g   |   Mw {result['M_w']:g}"),
            "Demand source: " + (result["stress_source"] or "Empirical PGA and depth reduction"),
        ]
        if result["stress_source"]:
            lines.append("Check file and local stresses. Resistance uses local overburden.")
        lines.append("Depth ft   FC %    CSR    FS      Status   (* default fines)")

        def fmt(value):
            return f"{value:.3f}" if value is not None else "N/A"

        for row in result["rows"]:
            fc = str(row["FC_pct"]) if row["FC_pct"] is not None else "-"
            if row["FC_source"] == "default":
                fc += "*"
            lines.append(f"{row['depth_ft']:8.3f} {fc:>6} {fmt(row['CSR']):>6} "
                         f"{fmt(row['FS']):>7}   {row['status']}")
            if row["imported_eff_psf"] is not None:
                lines.append(f"  PGA-based CSR {row['CSR_empirical']:.3f}, "
                             f"peak shear {row['tau_max_psf']:.1f} psf, "
                             f"initial effective stress (file / local) "
                             f"{row['imported_eff_psf']:.1f} / {row['sigma_v_eff_psf']:.1f} psf")
        return lines

    def print_report(self) -> dict:
        results = self.analyze_all()
        print_header("LIQUEFACTION ANALYSIS - Youd et al. (2001)")
        for result in results.values():
            print("\n".join(self.summary(result)))
            print("Depth ft    N160    total psf    eff psf      rd    Ncs    CRR7.5    Ksig    MSF")
            for r in result["rows"]:
                print(" ".join(f"{r[k]:8.3f}" if r[k] is not None else "     N/A"
                               for k in ("depth_ft", "N160", "sigma_v_psf", "sigma_v_eff_psf",
                                         "r_d", "N1_60cs", "CRR_7_5", "K_sigma", "MSF")))
        print("FS < 1.0 liquefiable, 1.0 to < 1.3 marginal, >= 1.3 safe under this screen.")
        return results
