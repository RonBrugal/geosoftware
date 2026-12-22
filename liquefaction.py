"""Liquefaction triggering analysis and factor of safety (Youd et al. 2001)."""
import math
from typing import Optional, Tuple

from cli import print_header, prompt_float, parse_number_list

__all__ = ["Liquefaction"]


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

      2) Cyclic Resistance Ratio (CRR_7.5), NCEER SPT clean-sand base curve,
         Youd et al. (2001) eq. (4):
             CRR_7.5 = 1/(34 - (N1)60cs) + (N1)60cs/135
                       + 50/(10*(N1)60cs + 45)^2 - 1/200
         Valid for (N1)60cs < 30; at (N1)60cs >= 30 the soil is treated as too
         dense to liquefy (FS reported as a large sentinel).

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
      should review. Layers above the groundwater table are unsaturated and
      not analyzed.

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
    FS_NON_LIQUEFIABLE = 99.0   # sentinel for non-susceptible / too-dense layers

    DEFAULT_FINES = {
        1: 5.0,    # Sand (NC)
        2: 5.0,    # Sand (saturated)
        3: 5.0,    # Sand (OC)
        4: 3.0,    # Gravelly Sand
        5: 25.0,   # Clayey Sand
        6: 50.0,   # Silts, sandy silts, clayey silt
    }

    SUSCEPTIBLE_TYPES = {1, 2, 3, 4, 5, 6}

    def __init__(self,
                 borings_data: dict,
                 magnitude: float,
                 peak_acceleration_g: float,
                 gwt_depth: float,
                 unit_weight: float = 120.0,
                 atm_pressure_psf: float = 2116.0,
                 fines_content: Optional[dict] = None,
                 k_sigma_exponent_f: float = 0.75):
        """
        Args:
            borings_data: dict produced by SPT/N60 with keys
                {boring_id: {'depths': [ft], 'n_values': [...],
                             'n60_values': [...], 'n160_values': [...],
                             'soil types': [1..6]}}
            magnitude: design earthquake moment magnitude M_w
            peak_acceleration_g: peak ground surface acceleration as fraction of g
            gwt_depth: groundwater table depth (ft) below ground surface
            unit_weight: representative moist unit weight (pcf) used when a layer
                lacks a unit weight; effective unit weight below the gwt is
                unit_weight - 62.4
            atm_pressure_psf: atmospheric pressure Pa (psf), default 2116
            fines_content: optional dict {boring_id: [FC% per depth]}; if a
                boring or a depth is missing, falls back to DEFAULT_FINES
                keyed by soil type
            k_sigma_exponent_f: exponent f in K_sigma = (sigma'_v/Pa)^(f-1);
                Youd et al. (2001) suggests f ~ 0.7-0.8 for typical sands
        """
        self.borings_data = borings_data
        self.M_w = magnitude
        self.amax_g = peak_acceleration_g
        self.gwt_depth = gwt_depth
        self.gamma = unit_weight
        self.Pa = atm_pressure_psf
        self.fines = fines_content or {}
        self.f_exp = k_sigma_exponent_f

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

    def _stresses(self, depth_ft: float) -> Tuple[float, float]:
        """Return (total stress sigma_v, effective stress sigma'_v) at depth, in psf."""
        sigma_v = self.gamma * depth_ft
        if depth_ft <= self.gwt_depth:
            sigma_v_eff = sigma_v
        else:
            u = 62.4 * (depth_ft - self.gwt_depth)
            sigma_v_eff = sigma_v - u
        return sigma_v, sigma_v_eff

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

    def _k_sigma(self, sigma_v_eff_psf: float) -> float:
        """K_sigma overburden correction -- Hynes & Olsen (1999), as adopted in
        Youd et al. (2001). Capped at 1.0 for sigma'_v <= Pa."""
        if sigma_v_eff_psf <= self.Pa:
            return 1.0
        # K_sigma = (sigma'_v / Pa)^(f-1) -- Hynes & Olsen (1999)
        return (sigma_v_eff_psf / self.Pa) ** (self.f_exp - 1.0)

    def _fc_for(self, boring_id: str, idx: int, soil_type: int) -> float:
        per_boring = self.fines.get(boring_id)
        if per_boring is not None and idx < len(per_boring) and per_boring[idx] is not None:
            return float(per_boring[idx])
        return self.DEFAULT_FINES.get(soil_type, 15.0)

    def analyze_boring(self, boring_id: str) -> dict:
        """Run liquefaction triggering analysis for one boring."""
        if boring_id not in self.borings_data:
            raise ValueError(f"Boring '{boring_id}' not found")
        data = self.borings_data[boring_id]
        depths = data.get('depths')
        n160 = data.get('n160_values')
        soil_types = data.get('soil types') or data.get('soil_types')
        if not depths or not n160 or not soil_types:
            raise ValueError(
                f"Boring '{boring_id}' missing required fields. "
                "Need depths, n160_values, and soil types (run SPT -> N60 first)."
            )

        msf = self._msf()
        rows = []
        for i, (z, N160, st) in enumerate(zip(depths, n160, soil_types)):
            sigma_v, sigma_v_eff = self._stresses(z)
            rd = self._rd(z)

            if z <= self.gwt_depth:
                rows.append({
                    'depth_ft': z, 'soil_type': st, 'N160': N160,
                    'sigma_v_psf': sigma_v, 'sigma_v_eff_psf': sigma_v_eff,
                    'r_d': rd, 'CSR': None, 'CRR_7_5': None,
                    'N1_60cs': None, 'FC_pct': None,
                    'MSF': msf, 'K_sigma': None, 'FS': None,
                    'status': 'above groundwater - not liquefiable',
                })
                continue

            if st not in self.SUSCEPTIBLE_TYPES:
                rows.append({
                    'depth_ft': z, 'soil_type': st, 'N160': N160,
                    'sigma_v_psf': sigma_v, 'sigma_v_eff_psf': sigma_v_eff,
                    'r_d': rd, 'CSR': None, 'CRR_7_5': None,
                    'N1_60cs': None, 'FC_pct': None,
                    'MSF': msf, 'K_sigma': None, 'FS': self.FS_NON_LIQUEFIABLE,
                    'status': f'soil type {st} not susceptible',
                })
                continue

            FC = self._fc_for(boring_id, i, st)

            if st in (5, 6) and FC >= 35.0:
                rows.append({
                    'depth_ft': z, 'soil_type': st, 'N160': N160,
                    'sigma_v_psf': sigma_v, 'sigma_v_eff_psf': sigma_v_eff,
                    'r_d': rd, 'CSR': None, 'CRR_7_5': None,
                    'N1_60cs': None, 'FC_pct': FC,
                    'MSF': msf, 'K_sigma': None, 'FS': self.FS_NON_LIQUEFIABLE,
                    'status': f'fines-dominated (FC={FC:.0f}%) - check Bray & Sancio (2006)',
                })
                continue

            CSR = 0.65 * self.amax_g * (sigma_v / sigma_v_eff) * rd
            N1_60cs = self._fines_correction(N160, FC)
            CRR = self._crr_7p5(N1_60cs)
            K_sig = self._k_sigma(sigma_v_eff)

            if math.isinf(CRR):
                FS = self.FS_NON_LIQUEFIABLE
                status = '(N1)60cs >= 30 - too dense to liquefy'
            elif CSR <= 0:
                FS = self.FS_NON_LIQUEFIABLE
                status = 'CSR <= 0'
            else:
                FS = (CRR / CSR) * msf * K_sig
                status = 'liquefiable' if FS < 1.0 else 'marginal' if FS < 1.3 else 'safe'

            rows.append({
                'depth_ft': z, 'soil_type': st, 'N160': N160,
                'sigma_v_psf': sigma_v, 'sigma_v_eff_psf': sigma_v_eff,
                'r_d': rd, 'CSR': CSR, 'CRR_7_5': CRR if math.isfinite(CRR) else None,
                'N1_60cs': N1_60cs, 'FC_pct': FC,
                'MSF': msf, 'K_sigma': K_sig, 'FS': FS,
                'status': status,
            })

        return {'boring_id': boring_id, 'M_w': self.M_w, 'amax_g': self.amax_g,
                'gwt_depth_ft': self.gwt_depth, 'rows': rows}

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
            self.gwt_depth = prompt_float(f"Groundwater table depth (ft) [{self.gwt_depth}]: ", self.gwt_depth)
            self.gamma = prompt_float(f"Moist unit weight (pcf) [{self.gamma}]: ", self.gamma)
            self.Pa = prompt_float(f"Atmospheric pressure (psf) [{self.Pa}]: ", self.Pa)
            self.f_exp = prompt_float(f"K_sigma exponent f (0.7-0.8) [{self.f_exp}]: ", self.f_exp)
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        for bid in self.borings_data:
            ans = input(f"Override fines content (FC %) for {bid}? (y/N): ").strip().lower()
            if ans.startswith('y'):
                n = len(self.borings_data[bid].get('depths', []))
                try:
                    raw = input(f"  Enter {n} FC values (comma-separated, %): ").strip()
                    fc_list = parse_number_list(raw)
                    if len(fc_list) != n:
                        print(f"  Expected {n} values, got {len(fc_list)}. Using soil-type defaults.")
                    else:
                        self.fines[bid] = fc_list
                except ValueError:
                    print("  Invalid input; using soil-type defaults.")

        self.print_report()

    def print_report(self) -> dict:
        results = self.analyze_all()
        print("\n" + "=" * 110)
        print("LIQUEFACTION ANALYSIS - Youd et al. (2001)")
        print("=" * 110)
        print(f"  Earthquake magnitude M_w : {self.M_w:.2f}")
        print(f"  Peak ground accel a_max  : {self.amax_g:.3f} g")
        print(f"  Groundwater table        : {self.gwt_depth:.2f} ft")
        print(f"  Unit weight (moist)      : {self.gamma:.1f} pcf")
        print(f"  Atmospheric pressure Pa  : {self.Pa:.0f} psf")
        print(f"  K_sigma exponent f       : {self.f_exp:.2f}")

        for bid, r in results.items():
            print("\n" + "-" * 110)
            print(f"BORING: {bid}")
            print("-" * 110)
            header = (f"{'Depth':<7} {'Type':<5} {'N160':<7} "
                      f"{'sigv':<8} {chr(963)+chr(39)+'v':<8} {'rd':<6} "
                      f"{'CSR':<7} {'(N1)cs':<8} {'CRR':<7} {'K_sig':<7} "
                      f"{'FS':<7} {'Status':<32}")
            print(header)
            for row in r['rows']:
                def f(v, fmt):
                    return format(v, fmt) if isinstance(v, (int, float)) and v is not None else 'N/A'
                print(f"{row['depth_ft']:<7.1f} {row['soil_type']:<5} "
                      f"{row['N160']:<7.2f} "
                      f"{row['sigma_v_psf']:<8.0f} {row['sigma_v_eff_psf']:<8.0f} "
                      f"{row['r_d']:<6.3f} "
                      f"{f(row['CSR'], '<7.3f')} "
                      f"{f(row['N1_60cs'], '<8.2f')} "
                      f"{f(row['CRR_7_5'], '<7.3f')} "
                      f"{f(row['K_sigma'], '<7.3f')} "
                      f"{f(row['FS'], '<7.2f')} "
                      f"{row['status']:<32}")
        print("\n" + "=" * 110)
        print("Notes: FS < 1.0 = liquefiable, 1.0-1.3 = marginal, > 1.3 = safe.")
        print("       FS = 99.0 sentinel marks layers screened out (non-susceptible / too dense).")
        print("       Saturated silts/clayey sands with FC >= 35% should also be checked")
        print("       against Bray & Sancio (2006) criteria.")
        print("=" * 110)
        return results


