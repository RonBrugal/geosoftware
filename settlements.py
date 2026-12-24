"""Foundation settlement calculators.

Mat foundations via Boussinesq elastic theory, and shallow footings on sand
via the Schmertmann and Burland-Burbridge methods.
"""
import math
from typing import List, Optional, Tuple

from cli import print_header, prompt_float, parse_number_list
from soil_properties import Stratums_and_SoilProps
from rigid_foundation import RigidFoundationSettlement

__all__ = ["MatFoundationSettlement", "RigidFoundationSettlement", "FootingSettlementSand",
           "ConsolidationSettlement"]


class MatFoundationSettlement:
    """Centerline response beneath a flexible rectangular mat.

    Depths in ft are measured from grade. For settlement, depths are layer
    bottoms and E is Young's modulus in ksf for the interval ending there.
    Compression stops at the last logged depth. Net pressure acts at the base,
    treated as the surface of an elastic half-space. Results are in ft.

    Settle3 Settlement and Consolidation Theory Manual §3.1, eqs. 12–17:
    'constrained' converts E to the 1-D modulus M and integrates sigma_z/M.
    'elastic' includes lateral strains via Boussinesq vertical displacement.
    Both use the homogeneous half-space influence functions in each layer;
    stiffness contrasts do not redistribute stress across interfaces.
    """

    def __init__(self, width, length, depth, borings_data, *,
                 poisson_ratio=0.30, method='constrained'):
        if not all(math.isfinite(v) and v > 0 for v in (width, length)):
            raise ValueError("Mat dimensions must be positive and finite.")
        if not math.isfinite(depth) or depth < 0:
            raise ValueError("Foundation depth must be nonnegative and finite.")
        if method not in ('constrained', 'elastic'):
            raise ValueError("Choose 'constrained' or 'elastic'.")
        if not 0 <= poisson_ratio <= 0.5 or (poisson_ratio == 0.5 and method == 'constrained'):
            raise ValueError("Use 0 <= Poisson ratio < 0.5 (0.5 allowed for elastic only).")
        self.width = width
        self.length = length
        self.depth = depth
        self.borings_data = borings_data
        self.poisson_ratio = poisson_ratio
        self.method = method
        self.uniform_load = 2000.0  # net psf
        self.point_load = 0.0      # lb
        self.contact = None

    def add_point_load(self, p, *, contact_width=None, contact_length=None):
        """Set additional central force P (lb), optionally on a uniform patch (ft).

        An ideal point has finite axial stress only below the loaded plane.
        For settlement specify both contact dimensions, using the mat dimensions
        if the additional force is distributed over the entire mat.
        """
        if not math.isfinite(p) or p < 0:
            raise ValueError("Force must be nonnegative and finite.")
        contact = None
        if contact_width is not None or contact_length is not None:
            if (contact_width is None or contact_length is None
                    or not 0 < contact_width <= self.width
                    or not 0 < contact_length <= self.length):
                raise ValueError("Specify both contact dimensions within the mat.")
            contact = (contact_width, contact_length)
        self.contact = contact
        self.point_load = p

    def set_uniform_load(self, q):
        """Set net uniform pressure (psf) over the whole mat."""
        if not math.isfinite(q):
            raise ValueError("Pressure must be finite.")
        self.uniform_load = q

    def _areas(self):
        yield self.uniform_load, self.width, self.length
        if self.point_load and self.contact:
            B, L = self.contact
            yield self.point_load / (B * L), B, L

    @staticmethod
    def _rectangle_stress(q, B, L, z):
        """Integrated Boussinesq stress at center, four identical quadrants."""
        if z == 0:
            return q
        a, b = B / 2, L / 2
        r = math.hypot(a, b, z)
        angle = math.atan2(a * b, z * r)
        radial = a * b * z / r * (1 / (a**2 + z**2) + 1 / (b**2 + z**2))
        return q * (2 / math.pi) * (angle + radial)

    def _stress_at(self, z):
        if z < 0:
            return 0.0
        stress = sum(self._rectangle_stress(q, B, L, z) for q, B, L in self._areas())
        if self.point_load and not self.contact:
            if z == 0:
                raise ValueError("Point stress is singular at the base. Supply a contact area.")
            stress += 3 * self.point_load / (2 * math.pi * z**2)
        return stress

    def _boring(self, boring_id):
        if boring_id not in self.borings_data:
            raise ValueError(f"Boring ID '{boring_id}' not found in borings_data")
        return self.borings_data[boring_id]

    def calculate_stress_under_footing(self, boring_id):
        """Vertical stress increase (psf) at each requested depth from grade."""
        return [self._stress_at(d - self.depth) for d in self._boring(boring_id)['depths']]

    def _displacement_factor(self, z, nu):
        """Return E*w(z) in psf ft for the stress field beneath all rectangles.

        Integrate the point-load displacement kernel (1+nu)/(2*pi) times
        [2(1-nu)/R + z²/R³] over the plan area. At nu=0 the result is also
        the integral of vertical stress from z to infinity. Differences at
        layer boundaries avoid a depth-step approximation to the strain.
        """
        result = 0.0
        for q, B, L in self._areas():
            a, b = B / 2, L / 2
            angle = math.atan2(a * b, z * math.hypot(a, b, z))
            edges = (a * math.asinh(b / math.hypot(a, z))
                     + b * math.asinh(a / math.hypot(b, z)))
            result += q * (2 * (1 - nu) * edges - (1 - 2 * nu) * z * angle)
        return 2 * (1 + nu) / math.pi * result

    def calculate_settlement(self, boring_id):
        """Return contributions (ft) for logged intervals below the base."""
        data = self._boring(boring_id)
        depths, moduli = data['depths'], data['E']
        n60 = data.get('n60_values', [None] * len(depths))
        if not depths or len(moduli) != len(depths) or len(n60) != len(depths):
            raise ValueError("Supply one E and, if provided, one N60 per depth.")
        if self.point_load and not self.contact:
            raise ValueError("Point displacement is singular. Supply a finite contact area.")
        nu = self.poisson_ratio
        constrained = self.method == 'constrained'
        kernel_nu = 0.0 if constrained else nu
        # M/E for isotropic uniaxial strain. The elastic kernel already
        # includes Poisson effects and uses Young's modulus directly.
        multiplier = (1 - nu) / ((1 + nu) * (1 - 2 * nu)) if constrained else 1.0
        top_factor = self._displacement_factor(0.0, kernel_nu)
        profile = []
        previous = 0.0
        for i, (bottom, E, n) in enumerate(zip(depths, moduli, n60)):
            if not math.isfinite(bottom) or bottom < 0 or (i and bottom <= previous):
                raise ValueError("Depths must be finite, nonnegative and strictly increasing.")
            top = max(previous, self.depth)
            previous = bottom
            if bottom <= self.depth:
                continue
            if E is None or not math.isfinite(E) or E <= 0:
                raise ValueError(f"Positive finite Young's modulus required at {bottom:g} ft.")
            z = bottom - self.depth
            bottom_factor = self._displacement_factor(z, kernel_nu)
            settlement = (top_factor - bottom_factor) / (1000 * E * multiplier)
            profile.append(dict(top_depth=top, depth=bottom, thickness=bottom - top,
                                stress=self._stress_at(z), n60=n, E=E,
                                settlement=settlement))
            top_factor = bottom_factor
        if not profile:
            raise ValueError("Extend the boring below the mat base.")
        return profile

    def get_total_settlement(self, boring_id):
        """Center settlement (ft) relative to the bottom of the logged profile."""
        return math.fsum(row['settlement'] for row in self.calculate_settlement(boring_id))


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
                 times_years: Tuple[float, ...] = (0.1, 1.0, 10.0, 50.0),
                 *, stress_column=None):
        self.stress_column = stress_column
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
        if self.stress_column is not None:
            return self.stress_column.stresses(depth_ft)[1]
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


class ConsolidationSettlement:
    """Primary (Terzaghi 1-D) and secondary (creep) consolidation settlement of clay.

    A saturated clay layer settles in two stages under an applied stress:

      1. PRIMARY consolidation  - pore water is slowly squeezed out and the
         effective stress rises. The magnitude is read off the e-log(sigma')
         curve (compression index Cc on the virgin line, recompression index Cr
         on the reload line); its rate is governed by Terzaghi's 1-D theory
         through the coefficient of consolidation Cv.
      2. SECONDARY consolidation (creep) - the clay continues to compress at
         essentially constant effective stress after primary is complete,
         proportional to the secondary compression index C_alpha and the
         logarithm of elapsed time.

    The clay layer is divided into n_sublayers; for each sublayer the initial
    effective overburden sigma'0 and the stress increase delta-sigma' are taken
    at the sublayer mid-depth. The NC/OC state is set by the preconsolidation
    pressure sigma'c (None => normally consolidated):

      NC (sigma'c <= sigma'0):
          Sc = Cc/(1+e0) * H * log10((sigma'0 + d_sigma)/sigma'0)
      OC, final stress stays below sigma'c:
          Sc = Cr/(1+e0) * H * log10((sigma'0 + d_sigma)/sigma'0)
      OC, final stress exceeds sigma'c (recompression + virgin):
          Sc = Cr/(1+e0) * H * log10(sigma'c/sigma'0)
             + Cc/(1+e0) * H * log10((sigma'0 + d_sigma)/sigma'c)

    Secondary settlement uses the void ratio at the end of primary
    ep = e0 - delta_e:
          Ss = C_alpha/(1+ep) * H * log10(t_service / t_primary)

    where t_primary ("end of primary") is the time to reach a chosen degree of
    consolidation (default U = 95%) from the Terzaghi time-rate solution.

    Units: lengths/depths ft, stresses psf, unit weight pcf, Cv ft^2/day, time
    years; settlement reported in inches.

    References (analysis methods, author and year):
    - One-dimensional consolidation theory, time factor Tv and U(Tv) :
        Terzaghi, K. (1943), "Theoretical Soil Mechanics", Wiley.
    - Primary settlement from Cc / Cr on the e-log(sigma') curve :
        Terzaghi, K. & Peck, R.B. (1967), "Soil Mechanics in Engineering
        Practice", 2nd ed., Wiley; Das, B.M. (2016), 8th ed.
    - Secondary compression S = C_alpha/(1+ep)*H*log10(t2/t1) :
        Buisman, A.S.K. (1936); Mesri, G. & Godlewski, P.M. (1977),
        "Time- and stress-compressibility interrelationship", JGED, ASCE,
        103(GT5), pp. 417-430 (C_alpha/Cc ~ 0.04 for inorganic clays).
    """

    GAMMA_W = 62.4   # unit weight of water (pcf)

    def __init__(self, clay_top_depth, clay_thickness, e0, Cc,
                 Cr: Optional[float] = None, Calpha: Optional[float] = None,
                 gamma_clay: float = 110.0, gamma_above: float = 120.0,
                 sigma_p_psf: Optional[float] = None, gwt_depth: float = 0.0,
                 delta_sigma: Optional[float] = None,
                 applied_pressure: Optional[float] = None,
                 footing_B: Optional[float] = None,
                 footing_L: Optional[float] = None,
                 footing_depth: float = 0.0,
                 Cv: Optional[float] = None, drainage: str = 'double',
                 service_time_years: float = 50.0,
                 t_primary_years: Optional[float] = None,
                 primary_done_U: float = 0.95, n_sublayers: int = 10):
        """Initialize a clay consolidation settlement calculation.

        Parameters
        ----------
        clay_top_depth : float
            Depth to the top of the clay layer below ground surface (ft).
        clay_thickness : float
            Total thickness H of the compressible clay layer (ft).
        e0 : float
            Initial (in-situ) void ratio of the clay.
        Cc : float
            Compression index (virgin line slope on the e-log sigma' plot).
        Cr : float, optional
            Recompression/swell index. Defaults to Cc/6 (typical 1/5-1/10 of Cc).
        Calpha : float, optional
            Secondary compression index. Defaults to 0.04*Cc (Mesri & Godlewski).
        gamma_clay, gamma_above : float
            Total unit weights of the clay and of the soil above it (pcf).
        sigma_p_psf : float, optional
            Preconsolidation pressure (psf). None => normally consolidated.
        gwt_depth : float
            Depth to the water table (ft); buoyant unit weight applies below it.
        delta_sigma : float, optional
            Uniform applied stress increase (psf) across the clay (e.g. a wide
            fill). Overrides the footing 2:1 distribution if given.
        applied_pressure, footing_B, footing_L, footing_depth : float, optional
            Net footing pressure (psf) and geometry; the stress increase at each
            sublayer is then computed by the 2:1 (2V:1H) method. footing_L=None
            with footing_B set is treated as a strip footing.
        Cv : float, optional
            Coefficient of consolidation (ft^2/day) for the time-rate solution.
            Required for time-rate output and for computing t_primary.
        drainage : str
            'double' (drains both faces, H_dr = H/2) or 'single' (H_dr = H).
        service_time_years : float
            Time after loading for primary and secondary settlement (t2).
        t_primary_years : float, optional
            Override for the end-of-primary time t1. If None, computed from Cv
            and primary_done_U.
        primary_done_U : float
            Degree of consolidation defining "end of primary" (default 0.95).
        n_sublayers : int
            Number of sublayers the clay is divided into (>= 1).
        """
        if clay_thickness <= 0:
            raise ValueError("clay_thickness must be > 0")
        if e0 <= 0:
            raise ValueError("e0 must be > 0")
        if n_sublayers < 1:
            raise ValueError("n_sublayers must be >= 1")
        if delta_sigma is None and applied_pressure is None:
            raise ValueError("Provide either delta_sigma or applied_pressure "
                             "with footing geometry.")
        if not math.isfinite(service_time_years) or service_time_years < 0:
            raise ValueError("Service time must be finite and nonnegative.")
        if Cv is not None and (not math.isfinite(Cv) or Cv < 0):
            raise ValueError("Cv must be finite and nonnegative.")
        if t_primary_years is not None and (not math.isfinite(t_primary_years) or t_primary_years <= 0):
            raise ValueError("Creep start time must be finite and positive.")
        if not 0 < primary_done_U < 1:
            raise ValueError("primary_done_U must lie between 0 and 1.")
        drainage = drainage.lower()
        if drainage not in ('double', 'single'):
            raise ValueError("drainage must be 'double' or 'single'")

        self.clay_top = clay_top_depth
        self.H = clay_thickness
        self.e0 = e0
        self.Cc = Cc
        self.Cr = Cr if Cr is not None else Cc / 6.0
        self.Calpha = Calpha if Calpha is not None else 0.04 * Cc
        self.gamma_clay = gamma_clay
        self.gamma_above = gamma_above
        self.sigma_p = sigma_p_psf
        self.gwt_depth = gwt_depth
        self.delta_sigma = delta_sigma
        self.q = applied_pressure
        self.B = footing_B
        self.Lf = footing_L
        self.footing_depth = footing_depth
        self.Cv = Cv
        self.drainage = drainage
        self.t_service = service_time_years
        self.t_primary_override = t_primary_years
        self.primary_done_U = primary_done_U
        self.n_sublayers = n_sublayers

        self.H_dr = self.H / 2.0 if drainage == 'double' else self.H

    # ------------------------------------------------------------------ #
    # Stress state
    # ------------------------------------------------------------------ #
    def _sigma0_at(self, z):
        """Initial effective vertical stress sigma'0 (psf) at depth z (ft)."""
        gw = self.gwt_depth
        sigma = 0.0
        # soil above the clay
        top_seg = min(z, self.clay_top)
        if top_seg > 0:
            a = min(top_seg, gw)
            if a > 0:
                sigma += self.gamma_above * a
            b = top_seg - max(gw, 0.0)
            if b > 0:
                sigma += (self.gamma_above - self.GAMMA_W) * b
        # clay
        if z > self.clay_top:
            seg_top = self.clay_top
            seg_bot = z
            a_top, a_bot = seg_top, min(seg_bot, gw)
            if a_bot > a_top:
                sigma += self.gamma_clay * (a_bot - a_top)
            b_top, b_bot = max(seg_top, gw), seg_bot
            if b_bot > b_top:
                sigma += (self.gamma_clay - self.GAMMA_W) * (b_bot - b_top)
        return sigma

    def _delta_sigma_at(self, z):
        """Applied stress increase delta-sigma' (psf) at depth z (ft)."""
        if self.delta_sigma is not None:
            return self.delta_sigma
        # 2:1 (2V:1H) stress distribution below the footing base
        zp = z - self.footing_depth
        if zp <= 0:
            return self.q
        if self.Lf is None:           # strip footing (plane strain)
            return self.q * self.B / (self.B + zp)
        return self.q * (self.B * self.Lf) / ((self.B + zp) * (self.Lf + zp))

    # ------------------------------------------------------------------ #
    # Primary consolidation settlement
    # ------------------------------------------------------------------ #
    def primary_settlement(self):
        """Primary consolidation settlement, summed over sublayers."""
        dz = self.H / self.n_sublayers
        sublayers = []
        S_total = 0.0
        de_weighted = 0.0   # for an average end-of-primary void ratio
        for i in range(self.n_sublayers):
            z_mid = self.clay_top + (i + 0.5) * dz
            s0 = self._sigma0_at(z_mid)
            d_sig = self._delta_sigma_at(z_mid)
            sf = s0 + d_sig
            sigma_c = self.sigma_p if self.sigma_p is not None else s0

            if sigma_c <= s0 * (1.0 + 1e-9):
                # Normally consolidated (virgin compression only)
                de = self.Cc * math.log10(sf / s0)
                state = 'NC'
            elif sf <= sigma_c:
                # Overconsolidated, stays on the recompression line
                de = self.Cr * math.log10(sf / s0)
                state = 'OC (recompression)'
            else:
                # Overconsolidated, recompression then virgin
                de = (self.Cr * math.log10(sigma_c / s0)
                      + self.Cc * math.log10(sf / sigma_c))
                state = 'OC (recompression + virgin)'

            s_layer = de / (1.0 + self.e0) * dz   # settlement of this sublayer (ft)
            S_total += s_layer
            de_weighted += de * dz
            sublayers.append({
                'z_mid_ft': z_mid, 'dz_ft': dz, 'sigma0_psf': s0,
                'delta_sigma_psf': d_sig, 'sigma_f_psf': sf,
                'state': state, 'delta_e': de, 'settlement_ft': s_layer,
            })

        de_avg = de_weighted / self.H
        ep = self.e0 - de_avg                     # average void ratio after primary
        return {
            'S_primary_ft': S_total,
            'S_primary_in': S_total * 12.0,
            'sublayers': sublayers,
            'delta_e_avg': de_avg,
            'ep': ep,
        }

    # ------------------------------------------------------------------ #
    # Terzaghi time-rate of consolidation
    # ------------------------------------------------------------------ #
    @staticmethod
    def time_factor_for_U(U):
        """Time factor Tv for a degree of consolidation U (0-1) -- Terzaghi (1943)."""
        if U >= 1.0:
            return math.inf
        U = max(U, 0.0)
        if U <= 0.60:
            return math.pi / 4.0 * U ** 2
        return 1.781 - 0.933 * math.log10(100.0 * (1.0 - U))

    @staticmethod
    def U_for_time_factor(Tv):
        """Degree of consolidation U (0-1) for a time factor Tv -- Terzaghi (1943)."""
        if Tv <= 0.0:
            return 0.0
        if Tv < 0.2827:                # U <= 0.60 branch
            return math.sqrt(4.0 * Tv / math.pi)
        U = 1.0 - 10.0 ** ((1.781 - Tv) / 0.933) / 100.0
        return min(U, 1.0)

    def time_for_U(self, U):
        """Time (years) to reach degree of consolidation U; needs Cv."""
        if self.Cv is None or self.Cv <= 0:
            return None
        Tv = self.time_factor_for_U(U)
        t_days = Tv * self.H_dr ** 2 / self.Cv
        return t_days / 365.25

    def t_primary_years(self):
        """End-of-primary time t1 (years): override, or from Cv and primary_done_U."""
        if self.t_primary_override is not None:
            return self.t_primary_override
        return self.time_for_U(self.primary_done_U)

    # ------------------------------------------------------------------ #
    # Secondary consolidation settlement
    # ------------------------------------------------------------------ #
    def secondary_settlement(self, t_service=None, ep=None):
        """Secondary (creep) settlement from end-of-primary to t_service."""
        t2 = t_service if t_service is not None else self.t_service
        t1 = self.t_primary_years()
        if ep is None:
            ep = self.primary_settlement()['ep']
        if t1 is None:
            return {'S_secondary_in': None, 't_primary_years': None,
                    'note': 'Cv (or t_primary) required for secondary settlement.'}
        if t2 <= t1:
            S = 0.0
        else:
            S = self.Calpha / (1.0 + ep) * self.H * math.log10(t2 / t1)
        return {
            'S_secondary_ft': S, 'S_secondary_in': S * 12.0,
            't_primary_years': t1, 't_service_years': t2, 'ep': ep,
        }

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def _history(self, prim, times_years):
        if not self.Cv:
            return []
        if times_years is None:
            times_years = [t for t in (0.1, 1.0, 5.0, 10.0, 25.0) if t < self.t_service]
            times_years.append(self.t_service)
        rows = []
        for t in times_years:
            if not math.isfinite(t) or t < 0:
                raise ValueError("History times must be finite and nonnegative.")
            Tv = self.Cv * (t * 365.25) / self.H_dr ** 2
            U = self.U_for_time_factor(Tv)
            primary_in = U * prim['S_primary_in']
            secondary_in = self.secondary_settlement(t, prim['ep'])['S_secondary_in']
            rows.append({
                'time_years': t, 'Tv': Tv, 'U': U,
                'S_primary_in': primary_in,
                'S_secondary_in': secondary_in,
                'S_total_in': primary_in + secondary_in,
            })
        return rows

    def settlement_vs_time(self, times_years=None):
        """Settlement in inches. Default history ends at the requested service time."""
        return self._history(self.primary_settlement(), times_years)

    def calculate(self):
        """Keep S_primary_in as ultimate. S_total_in is the service-time total.

        Without Cv the degree of consolidation and service total are unknown,
        even if an explicit creep start time allows secondary settlement alone.
        """
        prim = self.primary_settlement()
        sec = self.secondary_settlement(ep=prim['ep'])
        history = self._history(prim, None)
        service = history[-1] if history else {}
        return {
            'primary': prim,
            'secondary': sec,
            'time_history': history,
            'service_time_years': self.t_service,
            'U_service': service.get('U'),
            'S_primary_in': prim['S_primary_in'],
            'S_primary_ultimate_in': prim['S_primary_in'],
            'S_primary_service_in': service.get('S_primary_in'),
            'S_secondary_in': sec['S_secondary_in'],
            'S_total_in': service.get('S_total_in'),
            't_primary_years': sec['t_primary_years'],
            'H_dr_ft': self.H_dr, 'drainage': self.drainage,
        }

    @staticmethod
    def summary_lines(result):
        """Shared service-time labels for the CLI and desktop panel."""
        lines = [f"Ultimate primary = {result['S_primary_ultimate_in']:.3f} in"]
        if result['t_primary_years'] is not None:
            lines.append(f"Creep starts at {result['t_primary_years']:.4g} yr")
        lines.append(f"At {result['service_time_years']:g} yr:")
        if result['U_service'] is not None:
            lines.append(f"  Primary = {result['S_primary_service_in']:.3f} in "
                         f"(U = {result['U_service']:.2%})")
        if result['S_secondary_in'] is not None:
            lines.append(f"  Secondary = {result['S_secondary_in']:.3f} in")
        if result['S_total_in'] is None:
            lines.append("  Service total unavailable (supply Cv)")
        else:
            lines.append(f"  Service total = {result['S_total_in']:.3f} in")
        return lines

    def print_results(self):
        r = self.calculate()
        prim = r['primary']
        print("=" * 70)
        print("CONSOLIDATION SETTLEMENT OF CLAY  (primary + secondary, Imperial)")
        print("=" * 70)
        print("\nClay layer & soil state:")
        print(f"  Depth to clay top:          {self.clay_top:.2f} ft")
        print(f"  Clay thickness (H):         {self.H:.2f} ft")
        print(f"  Initial void ratio (e0):    {self.e0:.3f}")
        print(f"  Cc / Cr / C_alpha:          {self.Cc:.3f} / {self.Cr:.3f} / {self.Calpha:.4f}")
        state = "NC" if self.sigma_p is None else f"OC (sigma_p = {self.sigma_p:,.0f} psf)"
        print(f"  Consolidation state:        {state}")
        gwt = "at surface" if self.gwt_depth == 0 else f"{self.gwt_depth:.1f} ft"
        print(f"  Groundwater table:          {gwt}")
        print(f"  Drainage / H_dr:            {self.drainage} / {self.H_dr:.2f} ft")

        print("\nUltimate primary by sublayer (mid-depth):")
        print(f"  {'z(ft)':>7} {'sig0':>9} {'dsig':>9} {'sigf':>9}  {'state':<28} {'S(in)':>8}")
        for s in prim['sublayers']:
            print(f"  {s['z_mid_ft']:7.2f} {s['sigma0_psf']:9.0f} "
                  f"{s['delta_sigma_psf']:9.0f} {s['sigma_f_psf']:9.0f}  "
                  f"{s['state']:<28} {s['settlement_ft'] * 12.0:8.3f}")

        print("\nResults:")
        for line in self.summary_lines(r):
            print("  " + line)

        if r['time_history']:
            print("\nSettlement vs time:")
            print(f"  {'t(yr)':>8} {'U':>7} {'S_prim(in)':>12} {'S_sec(in)':>11} "
                  f"{'S_tot(in)':>11}")
            for h in r['time_history']:
                print(f"  {h['time_years']:8.2f} {h['U'] * 100:6.1f}% "
                      f"{h['S_primary_in']:12.3f} {h['S_secondary_in']:11.3f} "
                      f"{h['S_total_in']:11.3f}")
        print("=" * 70)

    def run(self):
        """Interactive terminal flow for a single clay layer."""
        print_header("Consolidation Settlement of Clay")
        try:
            clay_top = prompt_float("Depth to top of clay (ft) [10]: ", '10')
            H = prompt_float("Clay thickness H (ft) [20]: ", '20')
            e0 = prompt_float("Initial void ratio e0 [0.9]: ", '0.9')
            Cc = prompt_float("Compression index Cc [0.30]: ", '0.30')
            Cr_in = input("Recompression index Cr [blank = Cc/6]: ").strip()
            Cr = float(Cr_in) if Cr_in else None
            Ca_in = input("Secondary index C_alpha [blank = 0.04*Cc]: ").strip()
            Calpha = float(Ca_in) if Ca_in else None
            gamma_clay = prompt_float("Clay unit weight (pcf) [110]: ", '110')
            gamma_above = prompt_float("Unit weight above clay (pcf) [120]: ", '120')
            gwt = prompt_float("Groundwater depth (ft) [0]: ", '0')

            oc_in = (input("State (n=NC, o=OC) [n]: ").strip().lower() or 'n')
            sigma_p = None
            if oc_in.startswith('o'):
                sigma_p = float(input("Preconsolidation pressure sigma_p (psf): ").strip())

            load_in = (input("Load input (1=uniform d_sigma, 2=footing 2:1) [1]: ").strip() or '1')
            delta_sigma = applied_pressure = footing_B = footing_L = None
            footing_depth = 0.0
            if load_in == '2':
                applied_pressure = prompt_float("  Net footing pressure q (psf) [2000]: ", '2000')
                footing_B = prompt_float("  Footing width B (ft) [10]: ", '10')
                L_in = input("  Footing length L (ft) [blank = strip]: ").strip()
                footing_L = float(L_in) if L_in else None
                footing_depth = prompt_float("  Footing depth (ft) [0]: ", '0')
            else:
                delta_sigma = prompt_float("  Uniform stress increase d_sigma (psf) [1500]: ", '1500')

            cv_in = input("Coeff. of consolidation Cv (ft^2/day) [blank = skip time-rate]: ").strip()
            Cv = float(cv_in) if cv_in else None
            drainage = (input("Drainage (d=double, s=single) [d]: ").strip().lower() or 'd')
            drainage = 'single' if drainage.startswith('s') else 'double'
            t_service = prompt_float("Service time after loading (yr) [50]: ", '50')
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        self.__init__(clay_top_depth=clay_top, clay_thickness=H, e0=e0, Cc=Cc,
                      Cr=Cr, Calpha=Calpha, gamma_clay=gamma_clay,
                      gamma_above=gamma_above, sigma_p_psf=sigma_p, gwt_depth=gwt,
                      delta_sigma=delta_sigma, applied_pressure=applied_pressure,
                      footing_B=footing_B, footing_L=footing_L,
                      footing_depth=footing_depth, Cv=Cv, drainage=drainage,
                      service_time_years=t_service)
        self.print_results()

