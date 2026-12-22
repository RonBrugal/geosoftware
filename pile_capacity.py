"""Axial geotechnical capacity of single piles (alpha/beta methods, Imperial).

Computes the ultimate and allowable axial capacity of a single driven or
drilled/bored pile in a layered soil profile, in both compression and tension
(uplift). The pile is "marched" down its embedded length, summing skin friction
contributed by every layer it crosses and adding end (point) bearing at the tip:

    Compression:  Q_ult = Q_s + Q_p - W_pile      ->  Q_allow = Q_ult / FS
    Tension:      Q_up  = Q_s + W_pile            ->  Q_allow = Q_up  / FS

Skin friction is the sum of an alpha-method (cohesive) and a beta/K-method
(cohesionless) contribution per layer:

    f_s = alpha * c  +  K * sigma_v' * tan(delta)

and end bearing follows the soil behavior of the tip layer:

    cohesionless:  q_p = sigma_v' * Nq*   (capped by Meyerhof's limiting value)
    cohesive:      q_p = Nc* * c_u        (Nc* = 9)

Units (Imperial, consistent with bearing_capacity.py / slope_stability.py):
    lengths     ft
    diameters   ft
    stresses    psf  (cohesion c and undrained strength c_u are in psf)
    unit weight pcf
    forces      reported in kips (1 kip = 1000 lb)

References (analysis methods, author and year):
- alpha-method skin friction f_s = alpha*c_u :
    Tomlinson, M.J. (1957), "The adhesion of piles driven in clay soils", Proc.
    4th ICSMFE, Vol. 2, pp. 66-71; with the alpha-vs-c_u correlation of API RP
    2A-WSD (2000), 21st ed.
- beta/K-method skin friction f_s = K*sigma_v'*tan(delta) :
    Burland, J.B. (1973), "Shaft friction of piles in clay - a simple
    fundamental approach", Ground Engineering, 6(3), pp. 30-42.
- Earth-pressure coefficient K (driven vs drilled) and delta/phi interface ratio :
    Meyerhof, G.G. (1976), "Bearing capacity and settlement of pile foundations"
    (11th Terzaghi Lecture), J. Geotech. Eng. Div., ASCE, 102(GT3), pp. 197-228;
    summarized in Das, B.M. (2016), "Principles of Foundation Engineering", 8th ed.
- Point-bearing factor Nq* and limiting unit end bearing q_l = 0.5*pa*Nq**tan(phi) :
    Meyerhof, G.G. (1976), as above.
- Point bearing in clay q_p = Nc**c_u with Nc* = 9 :
    Skempton, A.W. (1951), "The bearing capacity of clays", Proc. Building
    Research Congress, Vol. 1, pp. 180-189.

Simplifications (documented, not applied): the critical-depth limit on sigma_v'
and a limiting unit skin friction are NOT imposed; only the Meyerhof limiting
unit end bearing is applied. Mixed c-phi layers contribute both an alpha*c and a
K*sigma_v'*tan(delta) term.
"""
import math
from typing import List, Optional

from cli import print_header, prompt_float
from soil_properties import Stratums_and_SoilProps

__all__ = ["PileGeotechnicalCapacity"]


class PileGeotechnicalCapacity:
    """Single-pile axial capacity by the alpha (clay) / beta-K (sand) methods."""

    GAMMA_W = 62.4          # unit weight of water (pcf)
    PA = 2116.0             # atmospheric pressure (psf) for Meyerhof's q_l limit
    NC_STAR = 9.0           # point-bearing factor for clay (Skempton 1951)
    GAMMA_CONCRETE = 150.0  # pile self-weight unit weight (pcf)
    COHESIVE_PHI = 1.0      # phi below this (deg) => treat layer as cohesive (clay)

    # Default earth-pressure coefficient K by installation type. Driven displacement
    # piles densify and laterally stress the soil (K ~ 1.0-1.8); drilled/bored piles
    # relax it toward at-rest K0 = 1 - sin(phi). These are conservative defaults and
    # are overridable via the K argument.
    K_DRIVEN = 1.0

    def __init__(self, pile_diameter, embedded_length,
                 layers: Optional[List[dict]] = None,
                 pile_type: str = 'driven', shape: str = 'circular',
                 gamma: float = 120.0, phi: float = 30.0, cohesion: float = 0.0,
                 gamma_sat: Optional[float] = None, gwt_depth: Optional[float] = None,
                 K: Optional[float] = None, delta_ratio: float = 0.8,
                 alpha: Optional[float] = None, Nq_star: Optional[float] = None,
                 fs: float = 3.0):
        """Initialize a single-pile axial capacity check.

        Parameters
        ----------
        pile_diameter : float
            Pile diameter (circular) or side width (square), D (ft).
        embedded_length : float
            Embedded length of the pile below ground, L (ft). The tip is at z = L.
        layers : list of dict, optional
            Soil profile from the ground surface down. Each dict may give
            'thickness' (ft) and 'gamma' (pcf), 'phi' (deg), 'c' (psf), and an
            optional 'gamma_sat' (pcf). When omitted, a single homogeneous layer
            is built from gamma/phi/cohesion (same idiom as slope_stability).
        pile_type : str
            'driven' or 'drilled' (a.k.a. bored). Sets the default K and slightly
            different behavior in interpretation only.
        shape : str
            'circular' or 'square' -- controls perimeter and tip area.
        gamma, phi, cohesion : float
            Homogeneous-layer fallback properties when `layers` is None.
        gamma_sat : float, optional
            Saturated unit weight used below the water table (defaults to gamma).
        gwt_depth : float, optional
            Depth to the groundwater table (ft); None => dry profile.
        K : float, optional
            Override earth-pressure coefficient for skin friction. Default depends
            on pile_type (driven => K_DRIVEN; drilled => K0 = 1 - sin phi per layer).
        delta_ratio : float
            Soil-pile interface friction ratio delta/phi (default 0.8).
        alpha : float, optional
            Override adhesion factor for cohesive layers. Default from c_u
            (Tomlinson/API piecewise).
        Nq_star : float, optional
            Override point-bearing factor for cohesionless tip. Default Meyerhof.
        fs : float
            Factor of safety on ultimate capacity (default 3.0).
        """
        if pile_diameter <= 0:
            raise ValueError("pile_diameter must be > 0")
        if embedded_length <= 0:
            raise ValueError("embedded_length must be > 0")
        shape = shape.lower()
        if shape not in ('circular', 'square'):
            raise ValueError("shape must be 'circular' or 'square'")
        pile_type = pile_type.lower()
        if pile_type not in ('driven', 'drilled', 'bored'):
            raise ValueError("pile_type must be 'driven' or 'drilled'/'bored'")

        self.D = pile_diameter
        self.L = embedded_length
        self.shape = shape
        self.pile_type = pile_type
        self.gwt_depth = gwt_depth
        self.K = K
        self.delta_ratio = delta_ratio
        self.alpha = alpha
        self.Nq_star = Nq_star
        self.fs = fs

        # Cross-section geometry (ft and ft^2)
        if shape == 'circular':
            self.perimeter = math.pi * self.D
            self.tip_area = math.pi / 4.0 * self.D ** 2
        else:  # square
            self.perimeter = 4.0 * self.D
            self.tip_area = self.D ** 2

        self.layers = self._normalize_layers(
            layers, gamma, phi, cohesion, gamma_sat)

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    def _normalize_layers(self, layers, gamma, phi, cohesion, gamma_sat):
        """Return layers as ordered dicts with cumulative top/bot depths (ft).

        If the defined profile is shallower than the embedded length, the deepest
        stratum is assumed to continue to the pile tip (common convention) so the
        full embedded length contributes to capacity.
        """
        if not layers:
            layers = [{'thickness': self.L, 'gamma': gamma, 'phi': phi,
                       'c': cohesion, 'gamma_sat': gamma_sat}]

        out = []
        top = 0.0
        for lay in layers:
            thickness = float(lay['thickness'])
            if thickness <= 0:
                raise ValueError("layer thickness must be > 0")
            g = float(lay.get('gamma', gamma))
            out.append({
                'top': top,
                'bot': top + thickness,
                'thickness': thickness,
                'gamma': g,
                'phi': float(lay.get('phi', phi)),
                'c': float(lay.get('c', cohesion)),
                'gamma_sat': float(lay['gamma_sat']) if lay.get('gamma_sat') else g,
            })
            top += thickness

        # Extend the deepest stratum to the tip if the profile is shorter than L.
        if out[-1]['bot'] < self.L:
            out[-1]['bot'] = self.L
            out[-1]['thickness'] = out[-1]['bot'] - out[-1]['top']
        return out

    @classmethod
    def from_borings_data(cls, borings_data, boring_id, pile_diameter,
                          embedded_length, **kwargs):
        """Build a pile check from the shared SPT `borings_data` profile.

        Consumes the same dict shape the SPT panel / CLI produce
        ({boring_id: {'depths', 'n_values'|'n160_values', 'soil types'}}),
        deriving each layer's thickness from successive depths and its
        gamma/phi/cohesion from Stratums_and_SoilProps soil-type correlations.
        Cohesion is converted from ksf (Stratums) to psf (this module).
        """
        if boring_id not in borings_data:
            raise ValueError(f"Boring '{boring_id}' not found in borings_data")
        data = borings_data[boring_id]
        depths = data.get('depths') or []
        soil_types = data.get('soil types') or data.get('soil_types') or []
        n_for_corr = (data.get('n160_values') or data.get('n60_values')
                      or data.get('n_values') or [])
        if not (depths and soil_types):
            raise ValueError(f"Boring '{boring_id}' has no depth/soil-type profile.")

        layers = []
        for i, depth in enumerate(depths):
            thickness = depth if i == 0 else depths[i] - depths[i - 1]
            if thickness <= 0:
                continue
            n_val = n_for_corr[i] if i < len(n_for_corr) else 0.0
            strat = Stratums_and_SoilProps(
                thickness=thickness, n_value=n_val, soil_type=int(soil_types[i]))
            layers.append({
                'thickness': thickness,
                'gamma': strat.unit_weight,
                'phi': strat.phi,
                'c': strat.cohesion * 1000.0,  # ksf -> psf
            })
        if not layers:
            raise ValueError(f"Boring '{boring_id}' produced no usable layers.")
        return cls(pile_diameter, embedded_length, layers=layers, **kwargs)

    # ------------------------------------------------------------------ #
    # Soil mechanics helpers
    # ------------------------------------------------------------------ #
    def _effective_stress_at(self, z):
        """Vertical effective stress sigma_v' (psf) at depth z (ft).

        Moist unit weight above the water table; buoyant (gamma_sat - gamma_w)
        below it.
        """
        gw = self.gwt_depth if self.gwt_depth is not None else float('inf')
        sigma = 0.0
        for lay in self.layers:
            top, bot = lay['top'], lay['bot']
            if z <= top:
                break
            seg_bot = min(z, bot)
            # portion above the water table
            a_top, a_bot = top, min(seg_bot, gw)
            if a_bot > a_top:
                sigma += lay['gamma'] * (a_bot - a_top)
            # buoyant portion below the water table
            b_top, b_bot = max(top, gw), seg_bot
            if b_bot > b_top:
                sigma += (lay['gamma_sat'] - self.GAMMA_W) * (b_bot - b_top)
        return sigma

    def _is_cohesive(self, lay):
        return lay['phi'] < self.COHESIVE_PHI

    def _alpha_from_cu(self, cu):
        """Adhesion factor alpha from undrained strength c_u (psf).

        Simple piecewise alpha-vs-c_u correlation -- Tomlinson (1957); API RP
        2A-WSD (2000): 1.0 for soft clay (<=500 psf), falling linearly to 0.5 for
        stiff clay (>=2000 psf).
        """
        if cu <= 500.0:
            return 1.0
        if cu >= 2000.0:
            return 0.5
        return 1.0 + (0.5 - 1.0) * (cu - 500.0) / (2000.0 - 500.0)

    def _K_for(self, phi_deg):
        """Earth-pressure coefficient K for a cohesionless layer.

        Driven displacement piles take K ~ K_DRIVEN; drilled/bored piles relax to
        the at-rest K0 = 1 - sin(phi) -- Jaky (1944); driven/drilled distinction
        after Meyerhof (1976) and Das (2016).
        """
        if self.K is not None:
            return self.K
        k0 = 1.0 - math.sin(math.radians(phi_deg))  # Jaky (1944)
        return self.K_DRIVEN if self.pile_type == 'driven' else k0

    def _Nq_star(self, phi_deg):
        """Point-bearing factor Nq* -- Meyerhof (1976); same form as the bearing Nq
        of Reissner (1924)."""
        if self.Nq_star is not None:
            return self.Nq_star
        phi = math.radians(phi_deg)
        return math.tan(math.radians(45) + phi / 2.0) ** 2 * math.exp(math.pi * math.tan(phi))

    # ------------------------------------------------------------------ #
    # Capacity components
    # ------------------------------------------------------------------ #
    def skin_friction_capacity(self):
        """Shaft (skin) friction capacity Q_s (lb), with per-layer breakdown."""
        rows = []
        Q_s = 0.0
        for lay in self.layers:
            top = lay['top']
            bot = min(lay['bot'], self.L)
            if bot <= top:
                continue  # layer is entirely below the pile tip
            thickness = bot - top
            z_mid = 0.5 * (top + bot)
            sv = self._effective_stress_at(z_mid)

            if self._is_cohesive(lay):
                # alpha-method -- Tomlinson (1957); API RP 2A-WSD (2000)
                alpha = self.alpha if self.alpha is not None else self._alpha_from_cu(lay['c'])
                f_s = alpha * lay['c']
                method = 'alpha (clay)'
            else:
                # beta/K-method f_s = K*sigma_v'*tan(delta) -- Burland (1973)
                K = self._K_for(lay['phi'])
                delta = math.radians(self.delta_ratio * lay['phi'])
                f_s = K * sv * math.tan(delta)
                method = 'beta/K (sand)'

            area = self.perimeter * thickness
            q = f_s * area
            Q_s += q
            rows.append({
                'top': top, 'bot': bot, 'thickness': thickness,
                'sigma_v': sv, 'f_s': f_s, 'area': area, 'Q': q,
                'method': method,
            })
        return {'Q_s': Q_s, 'layers': rows}

    def _tip_layer(self):
        for lay in self.layers:
            if lay['top'] <= self.L <= lay['bot']:
                return lay
        return self.layers[-1]

    def end_bearing_capacity(self):
        """End (point) bearing capacity Q_p (lb) at the pile tip."""
        lay = self._tip_layer()
        sv_tip = self._effective_stress_at(self.L)

        if self._is_cohesive(lay):
            # clay point bearing q_p = Nc**c_u, Nc* = 9 -- Skempton (1951)
            q_p = self.NC_STAR * lay['c']
            Nq = None
            mode = 'cohesive (9*c_u)'
        else:
            # sand point bearing q_p = sigma_v'*Nq*, capped by the limiting unit
            # end bearing q_l = 0.5*pa*Nq**tan(phi) -- Meyerhof (1976)
            Nq = self._Nq_star(lay['phi'])
            q_l = 0.5 * self.PA * Nq * math.tan(math.radians(lay['phi']))
            q_p = min(sv_tip * Nq, q_l)
            mode = 'cohesionless (sigma_v*Nq*, capped)'

        Q_p = q_p * self.tip_area
        return {'Q_p': Q_p, 'q_p': q_p, 'Nq_star': Nq, 'sigma_v_tip': sv_tip,
                'tip_area': self.tip_area, 'mode': mode}

    def pile_weight(self):
        """Pile self-weight W (lb) from shaft volume * GAMMA_CONCRETE."""
        return self.tip_area * self.L * self.GAMMA_CONCRETE

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def calculate_capacity(self, fs=None):
        """Full axial capacity (lb), compression and tension, with breakdown."""
        fs = self.fs if fs is None else fs
        skin = self.skin_friction_capacity()
        bearing = self.end_bearing_capacity()
        Q_s = skin['Q_s']
        Q_p = bearing['Q_p']
        W = self.pile_weight()

        Q_ult_comp = Q_s + Q_p - W
        Q_ult_tension = Q_s + W

        return {
            'Q_s': Q_s,
            'Q_p': Q_p,
            'W': W,
            'Q_ult_comp': Q_ult_comp,
            'Q_allow_comp': Q_ult_comp / fs,
            'Q_ult_tension': Q_ult_tension,
            'Q_allow_tension': Q_ult_tension / fs,
            'fs': fs,
            'skin_friction': skin,
            'end_bearing': bearing,
        }

    def compression_capacity(self, fs=None):
        """Allowable axial compression capacity (lb)."""
        return self.calculate_capacity(fs)['Q_allow_comp']

    def tension_capacity(self, fs=None):
        """Allowable axial tension (uplift) capacity (lb)."""
        return self.calculate_capacity(fs)['Q_allow_tension']

    def print_results(self, fs=None):
        """Print a formatted summary of the pile capacity calculation."""
        r = self.calculate_capacity(fs)
        K = 1000.0  # lb -> kips for display

        print("=" * 70)
        print("PILE GEOTECHNICAL CAPACITY  (alpha/beta methods, Imperial)")
        print("=" * 70)
        print("\nGeometry & Inputs:")
        print(f"  Pile type / shape:          {self.pile_type} / {self.shape}")
        print(f"  Diameter / width (D):       {self.D:.2f} ft")
        print(f"  Embedded length (L):        {self.L:.2f} ft")
        print(f"  Perimeter / tip area:       {self.perimeter:.2f} ft / {self.tip_area:.3f} ft^2")
        gwt = "dry" if self.gwt_depth is None else f"{self.gwt_depth:.1f} ft"
        print(f"  Groundwater table:          {gwt}")
        print(f"  delta/phi ratio:            {self.delta_ratio:.2f}")
        print(f"  Factor of safety:           {r['fs']:.2f}")

        print("\nSkin Friction (per layer):")
        print(f"  {'top':>6} {'bot':>6} {'sv(psf)':>9} {'fs(psf)':>9} "
              f"{'Q(kip)':>8}  method")
        for ly in r['skin_friction']['layers']:
            print(f"  {ly['top']:6.1f} {ly['bot']:6.1f} {ly['sigma_v']:9.0f} "
                  f"{ly['f_s']:9.1f} {ly['Q'] / K:8.1f}  {ly['method']}")
        print(f"  Q_s (total skin friction):  {r['Q_s'] / K:8.1f} kips")

        b = r['end_bearing']
        print("\nEnd Bearing:")
        print(f"  Mode:                       {b['mode']}")
        if b['Nq_star'] is not None:
            print(f"  Nq*:                        {b['Nq_star']:.2f}")
        print(f"  sigma_v' at tip:            {b['sigma_v_tip']:.0f} psf")
        print(f"  q_p:                        {b['q_p']:.0f} psf")
        print(f"  Q_p (end bearing):          {r['Q_p'] / K:8.1f} kips")

        print("\nPile self-weight:")
        print(f"  W:                          {r['W'] / K:8.1f} kips")

        print("\nGoverning Allowable Capacity:")
        print(f"  COMPRESSION  Q_ult = Q_s + Q_p - W = {r['Q_ult_comp'] / K:8.1f} kips")
        print(f"               Q_allow (FS={r['fs']:.1f})       = {r['Q_allow_comp'] / K:8.1f} kips")
        print(f"  TENSION      Q_ult = Q_s + W       = {r['Q_ult_tension'] / K:8.1f} kips")
        print(f"               Q_allow (FS={r['fs']:.1f})       = {r['Q_allow_tension'] / K:8.1f} kips")
        print("=" * 70)

    # ------------------------------------------------------------------ #
    # Interactive CLI
    # ------------------------------------------------------------------ #
    def run(self):
        """Interactive terminal flow: prompt geometry + layers, then report."""
        print_header("Pile Geotechnical Capacity Calculator")
        try:
            D = prompt_float(f"Pile diameter/width D (ft) [{self.D}]: ", self.D)
            L = prompt_float(f"Embedded length L (ft) [{self.L}]: ", self.L)
            pile_type = input("Pile type (driven/drilled) [driven]: ").strip() or 'driven'
            shape = input("Shape (circular/square) [circular]: ").strip() or 'circular'
            gwt_raw = input("Groundwater depth (ft, blank = dry): ").strip()
            gwt = float(gwt_raw) if gwt_raw else None
            fs = prompt_float(f"Factor of safety [{self.fs}]: ", self.fs)

            n_layers = int(prompt_float("Number of soil layers [1]: ", 1))
            layers = []
            for i in range(max(1, n_layers)):
                print(f"\n-- Layer {i + 1} --")
                thickness = prompt_float("  Thickness (ft) [10]: ", 10.0)
                gamma = prompt_float("  Unit weight gamma (pcf) [120]: ", 120.0)
                phi = prompt_float("  Friction angle phi (deg; 0 = clay) [30]: ", 30.0)
                c = prompt_float("  Cohesion / c_u (psf) [0]: ", 0.0)
                layers.append({'thickness': thickness, 'gamma': gamma,
                               'phi': phi, 'c': c})
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        self.__init__(pile_diameter=D, embedded_length=L, layers=layers,
                      pile_type=pile_type, shape=shape, gwt_depth=gwt, fs=fs)
        self.print_results()
