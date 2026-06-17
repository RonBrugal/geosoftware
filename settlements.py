"""Foundation settlement calculators.

Mat foundations via Boussinesq elastic theory, and shallow footings on sand
via the Schmertmann and Burland-Burbridge methods.
"""
import math
from typing import List, Optional, Tuple

from cli import print_header, prompt_float, parse_number_list
from soil_properties import Stratums_and_SoilProps

__all__ = ["MatFoundationSettlement", "FootingSettlementSand"]


class MatFoundationSettlement:
    """
    Calculate settlement under a mat foundation using Boussinesq's theory
    and geotechnical soil parameters.

    References:
    - Vertical-stress influence factor I_c     : Fadum (1948)
    - Elastic 1-D layer compression δ = σ·H/E  : elastic compression (Hooke);
      no single author (TODO: confirm source)
    """

    def __init__(self, width, length, depth, borings_data):
        """
        Initialize the mat foundation settlement calculator.

        Parameters:
        -----------
        width : float
            Width of mat foundation (ft)
        length : float
            Length of mat foundation (ft)
        depth : float
            Depth of mat foundation below ground surface (ft)
        borings_data : dict
            Dictionary with boring_id as key and dict containing 'depth', 'E' and 'n60' lists
            Example: {'B-1': {'depth': [5, 10, 15], 'n60': [10, 15, 20]}}
            Example: {'B-1': {'E': [1000, 1500, 2000]}}
        """
        self.width = width
        self.length = length
        self.depth = depth
        self.borings_data = borings_data

        # Storage for loading conditions
        self.point_load = 0  # lbs
        self.uniform_load = 2000  # psf

    def add_point_load(self, p):
        """
        Add a point load to the center of the mat foundation.

        Parameters:
        -----------
        P : float
            Point load magnitude (lbs)
        """
        self.point_load = p

    def set_uniform_load(self, q):
        """
        Set uniform distributed load on the mat foundation.

        Parameters:
        -----------
        q : float
            Uniform distributed load (psf)
        """
        self.uniform_load = q

    def _boussinesq_total_load(self, q, B, L, z):
        """
        Calculate vertical stress at depth z below center of rectangular area
        with uniform load using influence factor approximation.

        Parameters:
        -----------
        q : float
            Uniform load (psf)
        B : float
            Width of loaded area (ft)
        L : float
            Length of loaded area (ft)
        z : float
            Depth below foundation (ft)

        Returns:
        --------
        sigma_z : float
            Vertical stress at depth z (psf)
        """
        if z <= 0:
            return q

        # Simplified influence factor for rectangular loaded area
        # Using approximate formula for center point
        m1 = L / B
        n1 = z / (B / 2)
        #Influence factor I at center of rectangular area (Fadum's chart approximation) -- Fadum (1948)

        term1 = (m1 * n1) / (math.sqrt(1 + m1 ** 2 + n1 ** 2) * (1 + n1 ** 2) * (m1 ** 2 + n1 ** 2))
        term2 = (1 + m1 ** 2 + 2 * n1 ** 2) / ((1 + n1 ** 2) * (m1 ** 2 + n1 ** 2))
        term3 = math.asin(m1 / (math.sqrt(m1 ** 2 + n1 ** 2) * math.sqrt(1 + n1 ** 2)))
        I_c = (2 / math.pi) * (term1 * term2 + term3)
        sigma_z_pl = self.point_load / (self.length * self.width)
        sigma_z_tot = (q+sigma_z_pl) * I_c
        return sigma_z_tot

    def calculate_stress_under_footing(self, boring_id):
        """
        Calculate stress at all depths.

        Parameters:
        -----------
        boring_id : str
            Boring identifier

        Returns:
        --------
        stress_profile : list
            List of stresses at each sampled depth (psf)
        """
        if boring_id not in self.borings_data:
            raise ValueError(f"Boring ID '{boring_id}' not found in borings_data")

        depths = self.borings_data[boring_id]['depths']
        stress_profile = []

        for depth in depths:
            # Adjust depth to account for foundation depth
            z = depth - self.depth

            if z <= 0:
                stress_profile.append(0)
                continue

            # Calculate stress from uniform load
            sigma_total = self._boussinesq_total_load(
                self.uniform_load, self.width, self.length, z)

            # Total stress
            stress_profile.append(sigma_total)

        return stress_profile

    def calculate_settlement(self, boring_id):
        """
        Calculate immediate settlement.

        Parameters:
        -----------
        boring_id : str
            Boring identifier
        Returns:
        --------
        settlement_profile : list
            List of tuples (depth, stress, n60, E, settlement) for each layer
        """
        if boring_id not in self.borings_data:
            raise ValueError(f"Boring ID '{boring_id}' not found in borings_data")
        depths = self.borings_data[boring_id]['depths']
        n60_values = self.borings_data[boring_id]['n60_values']
        E_values = self.borings_data[boring_id]['E']
        stress_profile = self.calculate_stress_under_footing(boring_id)

        settlement_profile = []

        for i, (depth, stress, n60, E) in enumerate(zip(depths, stress_profile, n60_values, E_values)):

            # Determine layer thickness (distance to next depth or assumed increment)
            if i < len(depths) - 1:
                layer_thickness = depths[i + 1] - depth
            else:
                layer_thickness = 5  # Assume 5 ft for last layer

            # Elastic compression of the layer: delta = sigma * H / E.
            # Elastic 1-D compression (Hooke); no single author (TODO: confirm source).
            # stress (psf) * thickness (ft) / (E ksf -> psf) gives feet directly,
            # matching get_total_settlement's documented (ft) result.
            settlement = (stress * layer_thickness) / (E * 1000)

            settlement_profile.append({
                'depth': depth,
                'stress': stress,
                'n60': n60,
                'E': E,
                'settlement': settlement
            })

        return settlement_profile

    def get_total_settlement(self, boring_id):
        """
        Get total settlement by summing all layers.

        Parameters:
        -----------
        boring_id : str
            Boring identifier

        Returns:
        --------
        total_settlement : float
            Total immediate settlement (ft)
        """
        settlement_profile = self.calculate_settlement(boring_id)
        total_settlement = sum(layer['settlement'] for layer in settlement_profile)
        return total_settlement

class FootingSettlementSand:
    """
    Settlement of shallow spread and continuous footings bearing on sand.

    Two methods are evaluated per the 1996 revised Peck & Terzaghi practice
    manual:
      - Schmertmann (1978, revised 1996): strain-influence factor method
        with depth correction C1 and creep correction C2.
      - Burland and Burbridge (1985, revised 1996): empirical compressibility
        index Ic correlated to mean N60 in the depth of influence, with shape
        factor f_s, layer-thickness factor f_l, and time correction f_t.

    Soil data is consumed from the borings_data dict produced by SPT, N60,
    and DrainedModulus. Layer unit weights are derived through
    Stratums_and_SoilProps from each boring's N-values and soil types.

    Each method runs for every boring; worst/best/average borings are
    identified and differential settlement is reported as (max - min) and
    (max - avg). Settlement is reported at every user-specified time, with
    creep extension via Schmertmann's C2 and Burland-Burbridge's f_t.

    Footing shapes: square, rectangular, strip/continuous, circular.
    Load is supplied as gross applied pressure q (psf); effective overburden
    is subtracted internally using unit weights and the groundwater table.
    For Burland-Burbridge OC sand, supply the preconsolidation pressure
    sigma_p (psf); otherwise the sand is treated as NC.

    Can be invoked programmatically (full parameters via __init__) or
    interactively via run(), which prompts for footing geometry and load.

    References:
    - Strain-influence factor method, Iz profile, peak Iz, depth correction
      C1, creep correction C2 : Schmertmann (1970); modified 2B-0.6 method
      Schmertmann, Hartman & Brown (1978)
    - Compressibility index Ic, shape factor f_s, layer-thickness factor f_l,
      time correction f_t, OC 2/3 split : Burland & Burbridge (1985)
    """

    # Burland-Burbridge static-loading time-correction constants
    BB_R3 = 0.3
    BB_RT = 0.2

    # Unit conversions
    KPA_PER_PSF = 0.04788
    M_PER_FT = 0.3048

    def __init__(self,
                 borings_data: dict,
                 footing_width: Optional[float] = None,
                 footing_length: Optional[float] = None,
                 footing_shape: str = 'rectangular',
                 footing_depth: float = 0.0,
                 gross_pressure: float = 0.0,
                 gwt_depth: float = float('inf'),
                 sigma_p_psf: Optional[float] = None,
                 times_years: Tuple[float, ...] = (0.1, 1.0, 10.0, 50.0)):
        self.borings_data = borings_data
        self.B = footing_width
        self.L = footing_length if footing_length is not None else footing_width
        self.shape = (footing_shape or 'rectangular').lower()
        self.D = footing_depth
        self.q = gross_pressure
        self.gwt_depth = gwt_depth
        self.sigma_p_psf = sigma_p_psf
        self.times_years = tuple(times_years)
        self._normalize_shape()

        self.stratums = {}
        for bid, data in borings_data.items():
            self.stratums[bid] = self._build_stratums(data)

    def _normalize_shape(self):
        if self.B is None:
            return
        if self.shape in ('square', 'circular'):
            self.L = self.B
        elif self.shape in ('strip', 'continuous'):
            self.L = 1e6 * self.B   # plane-strain proxy: L/B >> 10

    def _build_stratums(self, data):
        depths = data.get('depths', [])
        n_for_corr = data.get('n_values') or data.get('n60_values') or []
        soil_types = data.get('soil types') or data.get('soil_types') or []
        if not (depths and n_for_corr and soil_types):
            return []
        layers = []
        for i, depth in enumerate(depths):
            thickness = depth if i == 0 else depths[i] - depths[i - 1]
            layers.append(Stratums_and_SoilProps(
                thickness=thickness,
                n_value=n_for_corr[i],
                soil_type=soil_types[i]
            ))
        return layers

    def _effective_overburden(self, boring_id: str, depth_ft: float) -> float:
        """Effective vertical stress (psf) at the given depth below ground surface."""
        if depth_ft <= 0:
            return 0.0
        layers = self.stratums.get(boring_id, [])
        if not layers:
            return 0.0
        sigma = 0.0
        cum = 0.0
        for layer in layers:
            top = cum
            bot = cum + layer.thickness
            slice_top = top
            slice_bot = min(depth_ft, bot)
            if slice_bot <= slice_top:
                break
            if slice_bot <= self.gwt_depth:
                sigma += layer.unit_weight * (slice_bot - slice_top)
            elif slice_top >= self.gwt_depth:
                sigma += (layer.unit_weight - 62.4) * (slice_bot - slice_top)
            else:
                above = self.gwt_depth - slice_top
                below = slice_bot - self.gwt_depth
                sigma += layer.unit_weight * above + (layer.unit_weight - 62.4) * below
            cum = bot
            if cum >= depth_ft:
                break
        return sigma

    def _schmertmann_iz_profile(self) -> Tuple[float, float, float]:
        """Return (Iz_top, z_peak_ft, z_zero_ft) interpolated by L/B."""
        ratio = self.L / self.B if self.B else 1.0
        if ratio < 1.0:
            ratio = 1.0
        # Schmertmann's linear interpolation: L/B=1 (axisym) -> L/B>=10 (plane strain)
        # -- Schmertmann, Hartman & Brown (1978)
        Iz_top = min(0.2, 0.1 + 0.0111 * (ratio - 1.0))
        z_peak = min(self.B, self.B * (0.5 + 0.0555 * (ratio - 1.0)))
        z_zero = min(4.0 * self.B, self.B * (2.0 + 0.222 * (ratio - 1.0)))
        return Iz_top, z_peak, z_zero

    def calculate_schmertmann(self, boring_id: str) -> dict:
        """Schmertmann settlement for one boring. Settlement reported in inches per time."""
        if boring_id not in self.borings_data:
            raise ValueError(f"Boring '{boring_id}' not found in borings_data")
        data = self.borings_data[boring_id]
        E_vals = data.get('E')
        if not E_vals:
            raise ValueError(f"Boring '{boring_id}' has no E values; run DrainedModulus first.")
        depths = data['depths']

        sigma_at_D = self._effective_overburden(boring_id, self.D)
        q_net = self.q - sigma_at_D

        Iz_top, z_peak, z_zero = self._schmertmann_iz_profile()

        if q_net <= 0:
            return {
                'boring_id': boring_id,
                'q_gross_psf': self.q,
                'sigma_v_at_D_psf': sigma_at_D,
                'q_net_psf': q_net,
                'note': 'q_net <= 0; no settlement.',
                'settlement_by_time_in': {t: 0.0 for t in self.times_years},
            }

        sigma_at_zpeak = self._effective_overburden(boring_id, self.D + z_peak)
        # Peak strain-influence factor Iz_p -- Schmertmann, Hartman & Brown (1978)
        Iz_p = 0.5 + 0.1 * math.sqrt(q_net / max(sigma_at_zpeak, 1e-3))

        n = len(depths)
        bounds = []
        for i in range(n):
            top = 0.0 if i == 0 else 0.5 * (depths[i - 1] + depths[i])
            bot = (depths[i] + (depths[i] - top)) if i == n - 1 else 0.5 * (depths[i] + depths[i + 1])
            bounds.append((top, bot))

        sum_term = 0.0
        layer_breakdown = []
        for i in range(n):
            layer_top, layer_bot = bounds[i]
            z_t = layer_top - self.D
            z_b = layer_bot - self.D
            if z_b <= 0:
                continue
            if z_t >= z_zero:
                break
            z_t = max(0.0, z_t)
            z_b = min(z_zero, z_b)
            if z_b <= z_t:
                continue
            z_mid = 0.5 * (z_t + z_b)
            dz = z_b - z_t
            if z_mid <= z_peak:
                Iz = Iz_top + (Iz_p - Iz_top) * (z_mid / z_peak if z_peak > 0 else 0.0)
            else:
                Iz = Iz_p * (1.0 - (z_mid - z_peak) / (z_zero - z_peak)) if z_zero > z_peak else 0.0
            E_ksf = E_vals[i]
            if E_ksf is None or E_ksf <= 0:
                continue
            E_psf = E_ksf * 1000.0
            contribution = Iz * dz / E_psf
            sum_term += contribution
            layer_breakdown.append({
                'z_below_footing_ft': z_mid,
                'dz_ft': dz,
                'Iz': Iz,
                'E_ksf': E_ksf,
                'contribution': contribution,
            })

        # Depth correction C1 -- Schmertmann, Hartman & Brown (1978)
        C1 = max(0.5, 1.0 - 0.5 * sigma_at_D / q_net)
        settlement_by_time_in = {}
        for t in self.times_years:
            # Creep correction C2 -- Schmertmann, Hartman & Brown (1978)
            C2 = 1.0 + 0.2 * math.log10(t / 0.1)
            settlement_by_time_in[t] = C1 * C2 * q_net * sum_term * 12.0  # ft -> in

        return {
            'boring_id': boring_id,
            'q_gross_psf': self.q,
            'sigma_v_at_D_psf': sigma_at_D,
            'q_net_psf': q_net,
            'Iz_top': Iz_top,
            'Iz_peak': Iz_p,
            'z_peak_ft': z_peak,
            'z_zero_ft': z_zero,
            'C1': C1,
            'sum_Iz_dz_over_E': sum_term,
            'layer_breakdown': layer_breakdown,
            'settlement_by_time_in': settlement_by_time_in,
        }

    def calculate_burland_burbridge(self, boring_id: str) -> dict:
        """Burland-Burbridge settlement for one boring. Settlement reported in inches per time."""
        if boring_id not in self.borings_data:
            raise ValueError(f"Boring '{boring_id}' not found in borings_data")
        data = self.borings_data[boring_id]
        n60 = data.get('n60_values')
        if not n60:
            raise ValueError(f"Boring '{boring_id}' has no n60_values; run N60 first.")
        depths = data['depths']

        sigma_at_D = self._effective_overburden(boring_id, self.D)
        q_net_psf = self.q - sigma_at_D
        if q_net_psf <= 0:
            return {
                'boring_id': boring_id,
                'q_gross_psf': self.q,
                'sigma_v_at_D_psf': sigma_at_D,
                'q_net_psf': q_net_psf,
                'note': 'q_net <= 0; no settlement.',
                'settlement_by_time_in': {t: 0.0 for t in self.times_years},
            }

        q_net_kpa = q_net_psf * self.KPA_PER_PSF
        B_m = self.B * self.M_PER_FT
        # Depth of influence zI = B^0.75 (m) -- Burland & Burbridge (1985)
        zI_m = B_m ** 0.75
        zI_ft = zI_m / self.M_PER_FT

        samples = [n for d, n in zip(depths, n60) if self.D < d <= self.D + zI_ft]
        if not samples:
            below = [(d, n) for d, n in zip(depths, n60) if d >= self.D]
            if not below:
                raise ValueError(
                    f"No N60 data below footing depth {self.D} ft in boring '{boring_id}'"
                )
            samples = [below[0][1]]
        N_avg = sum(samples) / len(samples)

        sigma_p_kpa = (self.sigma_p_psf * self.KPA_PER_PSF) if self.sigma_p_psf is not None else None

        # Compressibility index Ic (NC and OC) -- Burland & Burbridge (1985)
        Ic_NC = 1.71 / (N_avg ** 1.4)
        Ic_OC = 0.57 / (N_avg ** 1.4)

        if sigma_p_kpa is None:
            Ic_reported = Ic_NC
            condition = 'NC'
            oc_split = False
        elif q_net_kpa <= sigma_p_kpa:
            Ic_reported = Ic_OC
            condition = 'OC, q_net <= sigma_p'
            oc_split = False
        else:
            Ic_reported = None
            condition = 'OC, q_net > sigma_p (split)'
            oc_split = True

        ratio = (self.L / self.B) if self.B else 1.0
        if ratio < 1.0:
            ratio = 1.0
        # Shape factor f_s -- Burland & Burbridge (1985)
        f_s = (1.25 * ratio / (ratio + 0.25)) ** 2

        depth_to_bottom = depths[-1] - self.D
        Hs_ft = max(0.0, min(depth_to_bottom, zI_ft))
        # Layer-thickness factor f_l -- Burland & Burbridge (1985)
        if Hs_ft >= zI_ft - 1e-9:
            f_l = 1.0
        else:
            f_l = (Hs_ft / zI_ft) * (2.0 - Hs_ft / zI_ft)

        settlement_by_time_in = {}
        for t in self.times_years:
            # Time (creep) correction f_t -- Burland & Burbridge (1985)
            f_t = 1.0 + self.BB_R3 if t <= 3.0 else 1.0 + self.BB_R3 + self.BB_RT * math.log10(t / 3.0)
            # Settlement S (mm); OC case uses the 2/3·sigma_p split -- Burland & Burbridge (1985)
            if oc_split:
                S_mm = ((q_net_kpa - (2.0 / 3.0) * sigma_p_kpa) * Ic_NC
                        + (2.0 / 3.0) * sigma_p_kpa * Ic_OC) * (B_m ** 0.7) * f_s * f_l * f_t
            else:
                S_mm = q_net_kpa * (B_m ** 0.7) * Ic_reported * f_s * f_l * f_t
            settlement_by_time_in[t] = S_mm / 25.4

        return {
            'boring_id': boring_id,
            'q_gross_psf': self.q,
            'sigma_v_at_D_psf': sigma_at_D,
            'q_net_psf': q_net_psf,
            'q_net_kpa': q_net_kpa,
            'B_m': B_m,
            'zI_m': zI_m,
            'zI_ft': zI_ft,
            'N_avg': N_avg,
            'Ic': Ic_reported,
            'Ic_NC': Ic_NC,
            'Ic_OC': Ic_OC,
            'condition': condition,
            'f_s': f_s,
            'f_l': f_l,
            'Hs_ft': Hs_ft,
            'settlement_by_time_in': settlement_by_time_in,
        }

    def calculate_all(self) -> dict:
        out = {'schmertmann': {}, 'burland_burbridge': {}}
        for bid in self.borings_data:
            try:
                out['schmertmann'][bid] = self.calculate_schmertmann(bid)
            except (ValueError, KeyError, TypeError) as e:
                out['schmertmann'][bid] = {'error': str(e)}
            try:
                out['burland_burbridge'][bid] = self.calculate_burland_burbridge(bid)
            except (ValueError, KeyError, TypeError) as e:
                out['burland_burbridge'][bid] = {'error': str(e)}
        return out

    def calculate_differential(self) -> dict:
        all_results = self.calculate_all()
        differential = {}
        for method in ('schmertmann', 'burland_burbridge'):
            per_time = {}
            method_results = all_results[method]
            for t in self.times_years:
                settlements = {
                    bid: r['settlement_by_time_in'][t]
                    for bid, r in method_results.items()
                    if isinstance(r, dict) and 'settlement_by_time_in' in r
                }
                if not settlements:
                    continue
                worst_bid = max(settlements, key=settlements.get)
                best_bid = min(settlements, key=settlements.get)
                avg = sum(settlements.values()) / len(settlements)
                per_time[t] = {
                    'settlements_in': settlements,
                    'worst_boring': worst_bid,
                    'best_boring': best_bid,
                    'worst_settlement_in': settlements[worst_bid],
                    'best_settlement_in': settlements[best_bid],
                    'avg_settlement_in': avg,
                    'differential_max_minus_min_in': settlements[worst_bid] - settlements[best_bid],
                    'differential_max_minus_avg_in': settlements[worst_bid] - avg,
                }
            differential[method] = per_time
        return {'per_boring': all_results, 'differential': differential}

    def print_report(self) -> dict:
        results = self.calculate_differential()
        print("\n" + "=" * 92)
        print("FOOTING SETTLEMENT ON SAND")
        print("=" * 92)
        print(f"  Footing shape       : {self.shape}")
        print(f"  B = {self.B:.2f} ft, L = {self.L:.2f} ft, D = {self.D:.2f} ft")
        print(f"  Gross pressure q    : {self.q:.1f} psf")
        gwt_str = 'below influence zone' if self.gwt_depth == float('inf') else f"{self.gwt_depth:.1f} ft"
        print(f"  Groundwater table   : {gwt_str}")
        if self.sigma_p_psf is not None:
            print(f"  Preconsolidation    : sigma_p = {self.sigma_p_psf:.1f} psf (OC sand)")
        else:
            print(f"  Preconsolidation    : NC sand assumed")
        print(f"  Evaluation times    : {self.times_years} years")

        method_titles = {
            'schmertmann': "SCHMERTMANN (1978, revised 1996)",
            'burland_burbridge': "BURLAND-BURBRIDGE (1985, revised 1996)",
        }
        for method in ('schmertmann', 'burland_burbridge'):
            print("\n" + "-" * 92)
            print(method_titles[method])
            print("-" * 92)
            print(f"  {'Boring':<10}", end='')
            for t in self.times_years:
                print(f"  {('S('+str(t)+'yr) [in]'):<14}", end='')
            print()
            for bid, r in results['per_boring'][method].items():
                if 'error' in r:
                    print(f"  {bid:<10}  ERROR: {r['error']}")
                    continue
                print(f"  {bid:<10}", end='')
                for t in self.times_years:
                    val = r['settlement_by_time_in'].get(t, float('nan'))
                    print(f"  {val:<14.4f}", end='')
                print()

            diff = results['differential'].get(method, {})
            if diff:
                print(f"\n  Differential settlement across borings:")
                for t in self.times_years:
                    d = diff.get(t)
                    if not d:
                        continue
                    print(f"    t = {t} yr:")
                    print(f"      worst boring  : {d['worst_boring']:<6}  S = {d['worst_settlement_in']:.4f} in")
                    print(f"      best  boring  : {d['best_boring']:<6}  S = {d['best_settlement_in']:.4f} in")
                    print(f"      average across borings : {d['avg_settlement_in']:.4f} in")
                    print(f"      diff (max - min)       : {d['differential_max_minus_min_in']:.4f} in")
                    print(f"      diff (max - avg)       : {d['differential_max_minus_avg_in']:.4f} in")
        return results

    def run(self):
        """Interactive terminal flow. Expects borings_data already populated by SPT/N60/DrainedModulus."""
        if not self.borings_data:
            print("Error: no borings data. Run SPT -> N60 -> DrainedModulus first.")
            return
        missing = []
        for bid, data in self.borings_data.items():
            if not data.get('n60_values'):
                missing.append(f"{bid}: missing n60_values (run N60)")
            if not data.get('E'):
                missing.append(f"{bid}: missing E (run DrainedModulus)")
        if missing:
            print("Error: borings missing required data:")
            for m in missing:
                print(f"  {m}")
            return

        print_header("Footing Settlement on Sand")
        try:
            shape_in = (input("Footing shape (1=square, 2=rectangular, 3=strip, 4=circular) [1]: ").strip()
                        or '1')
            shape_map = {'1': 'square', '2': 'rectangular', '3': 'strip', '4': 'circular'}
            if shape_in not in shape_map:
                print("Invalid shape.")
                return
            self.shape = shape_map[shape_in]

            self.B = prompt_float("Footing width B (ft) [5]: ", '5')
            if self.shape == 'rectangular':
                self.L = prompt_float(f"Footing length L (ft) [{self.B}]: ", self.B)
            else:
                self._normalize_shape()

            self.D = prompt_float("Footing depth D below ground (ft) [2]: ", '2')
            self.q = prompt_float("Gross applied pressure q (psf) [3000]: ", '3000')

            gwt_in = input("Groundwater table depth (ft) [blank for none]: ").strip()
            self.gwt_depth = float(gwt_in) if gwt_in else float('inf')

            oc_in = (input("Sand condition (n=NC, o=OC) [n]: ").strip().lower() or 'n')
            if oc_in.startswith('o'):
                self.sigma_p_psf = float(input("Preconsolidation pressure sigma_p (psf): ").strip())
            else:
                self.sigma_p_psf = None

            times_in = input("Evaluation times in years (comma-separated) [0.1,1,10,50]: ").strip() or "0.1,1,10,50"
            self.times_years = tuple(parse_number_list(times_in))
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        self.print_report()

