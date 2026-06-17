"""Slope stability factor-of-safety methods.

Ordinary Method of Slices and its refinements: Bishop, Janbu, Spencer,
Morgenstern-Price, and the Modified Swedish (USACE) method.
"""
import math
import numpy as np
from typing import List, Dict, Tuple, Optional

from cli import print_header, prompt_float, prompt_int

__all__ = [
    "OrdinaryMethodOfSlices",
    "BishopSimplifiedMethod",
    "JanbuSimplifiedMethod",
    "SpencerMethod",
    "MorgensternPriceMethod",
    "ModifiedSwedishMethod",
]


class OrdinaryMethodOfSlices:
    """
    Slope stability analysis by the Ordinary Method of Slices
    (Fellenius / Swedish circle method).

    Geometry (x to the right, y up, units consistent — ft/pcf/psf shown):
      - Slope toe at the origin (0, 0).
      - Ground is horizontal at y = 0 for x <= 0 (in front of the toe).
      - Slope face rises at slope_angle_deg from the toe to the crest at
        (H / tan(beta), H).
      - Ground is horizontal at y = H beyond the crest.

    A trial failure surface is a circular arc of center (xc, yc) and radius R.
    The arc's two intersections with the ground surface bound the sliding
    mass, which is divided into num_slices vertical slices. For slice i:

        b_i     : slice width
        h_i     : mid-slice height of soil column
        W_i     : total slice weight (moist above the water table,
                  saturated below it)
        alpha_i : inclination of the slice base, sin(alpha_i) = (x_i - xc)/R
                  (positive on the downslope side of the circle center)
        l_i     : base length = b_i / cos(alpha_i)
        u_i     : pore pressure at the base, gamma_w * (head above base),
                  from a phreatic surface at constant depth gwt_depth below
                  ground (or u_i = ru * gamma * h_i if ru is given)

    The Ordinary Method resolves forces normal and tangential to each slice
    base and IGNORES interslice forces, so the factor of safety against
    rotation about the circle center is the closed form:

        FS = sum[ c'_i * l_i + (W_i cos(alpha_i) - u_i * l_i) tan(phi'_i) ]
             ------------------------------------------------------------
                          sum[ W_i sin(alpha_i) ]

    Effective base normal forces that come out negative are clamped to zero
    (no tension on the base). Slices on the upslope side of the center have
    negative alpha and therefore subtract from the driving sum, as they
    should. OMS is conservative relative to Bishop's simplified method
    (typically 5-20% lower FS, more for high pore pressures), and for
    phi = 0 the two coincide.

    Soil profile: either a single homogeneous soil (gamma, phi, cohesion,
    optional gamma_sat) or horizontal strata via `layers`, a top-down list of
    dicts {'bottom_elev', 'gamma', 'phi', 'c', optional 'gamma_sat'} where
    bottom_elev is the layer's bottom ELEVATION (toe = 0, crest = H; the
    last layer extends to -infinity regardless of its bottom_elev).

    Use analyze_circle() for a single trial surface, or
    search_critical_circle() to grid-search centers and radii for the
    minimum factor of safety. print_report() runs the search and prints the
    trial summary plus the slice table for the critical circle.

    References:
    - Ordinary Method of Slices (Swedish circle) : Fellenius (1936)
    """

    GAMMA_W = 62.4   # unit weight of water, pcf (use 9.81 for SI)

    METHOD_TITLE = "Slope Stability - Ordinary Method of Slices (Fellenius)"
    REPORT_TITLE = "SLOPE STABILITY - ORDINARY METHOD OF SLICES (Fellenius)"
    REPORT_NOTES = (
        "Note: OMS neglects interslice forces and is conservative relative to",
        "      Bishop's simplified method, especially with high pore pressures.",
    )

    def __init__(self,
                 slope_height: float,
                 slope_angle_deg: float,
                 gamma: float = 120.0,
                 phi: float = 30.0,
                 cohesion: float = 0.0,
                 gamma_sat: Optional[float] = None,
                 gwt_depth: Optional[float] = None,
                 ru: Optional[float] = None,
                 num_slices: int = 30,
                 layers: Optional[List[dict]] = None,
                 gamma_w: float = 62.4):
        """
        Args:
            slope_height: H, vertical height of slope (ft)
            slope_angle_deg: beta, slope face angle from horizontal (degrees)
            gamma: moist unit weight above the water table (pcf)
            phi: effective friction angle phi' (degrees)
            cohesion: effective cohesion c' (psf)
            gamma_sat: saturated unit weight below the water table (pcf);
                defaults to gamma if not given
            gwt_depth: phreatic surface depth below the ground surface (ft),
                assumed parallel to the ground; None = dry slope
            ru: pore pressure ratio u = ru * gamma * h; overrides gwt_depth
                for pore pressure if given (weights still use gwt_depth)
            num_slices: number of vertical slices (default 30)
            layers: optional horizontal strata, top-down list of dicts
                {'bottom_elev': ft, 'gamma': pcf, 'phi': deg, 'c': psf,
                 'gamma_sat': pcf (optional)}; overrides gamma/phi/cohesion
            gamma_w: unit weight of water (default 62.4 pcf)
        """
        if slope_height <= 0:
            raise ValueError("slope_height must be > 0")
        if not (0 < slope_angle_deg < 90):
            raise ValueError("slope_angle_deg must be between 0 and 90")

        self.H = slope_height
        self.beta_deg = slope_angle_deg
        self.beta_rad = math.radians(slope_angle_deg)
        self.tan_beta = math.tan(self.beta_rad)
        self.L_slope = slope_height / self.tan_beta   # horizontal run of face

        self.gwt_depth = gwt_depth
        self.ru = ru
        self.num_slices = num_slices
        self.gamma_w = gamma_w

        if layers:
            self.layers = []
            for lay in layers:
                self.layers.append({
                    'bottom_elev': float(lay['bottom_elev']),
                    'gamma': float(lay['gamma']),
                    'phi': float(lay['phi']),
                    'c': float(lay.get('c', 0.0)),
                    'gamma_sat': float(lay['gamma_sat']) if lay.get('gamma_sat') is not None
                                 else float(lay['gamma']),
                })
            self.layers.sort(key=lambda l: l['bottom_elev'], reverse=True)
        else:
            self.layers = [{
                'bottom_elev': -float('inf'),
                'gamma': gamma,
                'phi': phi,
                'c': cohesion,
                'gamma_sat': gamma_sat if gamma_sat is not None else gamma,
            }]

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #

    def surface_y(self, x: float) -> float:
        """Ground surface elevation at x (toe at origin, crest at y = H)."""
        if x <= 0.0:
            return 0.0
        if x >= self.L_slope:
            return self.H
        return x * self.tan_beta

    def _water_elev(self, x: float) -> float:
        """Phreatic surface elevation at x; -inf when the slope is dry."""
        if self.gwt_depth is None:
            return -float('inf')
        return self.surface_y(x) - self.gwt_depth

    def _layer_at(self, y: float) -> dict:
        """Stratum containing elevation y (layers are horizontal)."""
        for lay in self.layers:
            if y >= lay['bottom_elev']:
                return lay
        return self.layers[-1]

    def _column_weight(self, x: float, y_base: float, y_top: float, b: float) -> float:
        """
        Weight of a slice column of width b from y_base up to y_top,
        using moist unit weight above the water table and saturated below,
        split at layer boundaries.
        """
        if y_top <= y_base:
            return 0.0
        breaks = {y_base, y_top}
        y_w = self._water_elev(x)
        if y_base < y_w < y_top:
            breaks.add(y_w)
        for lay in self.layers:
            if y_base < lay['bottom_elev'] < y_top:
                breaks.add(lay['bottom_elev'])
        pts = sorted(breaks)
        weight = 0.0
        for lo, hi in zip(pts[:-1], pts[1:]):
            y_mid = 0.5 * (lo + hi)
            lay = self._layer_at(y_mid)
            g = lay['gamma_sat'] if y_mid < y_w else lay['gamma']
            weight += g * (hi - lo) * b
        return weight

    def _circle_surface_intersections(self, xc: float, yc: float, R: float,
                                      scan_points: int = 400) -> List[float]:
        """
        x-coordinates where the LOWER arc of the trial circle crosses the
        ground surface, found by sign-change scan + bisection of
        f(x) = surface_y(x) - arc_y(x). Sorted ascending.
        """
        if R <= 0:
            raise ValueError("Radius must be > 0")

        def f(x):
            disc = R * R - (x - xc) ** 2
            if disc < 0:
                return None
            return self.surface_y(x) - (yc - math.sqrt(disc))

        eps = 1e-6 * R
        xs = np.linspace(xc - R + eps, xc + R - eps, scan_points)
        roots = []
        prev_x, prev_f = None, None
        for x in xs:
            fx = f(x)
            if fx is None:
                prev_x, prev_f = None, None
                continue
            if prev_f is not None and prev_f * fx < 0:
                lo, hi = prev_x, x
                flo = prev_f
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    fm = f(mid)
                    if fm == 0:
                        lo = hi = mid
                        break
                    if flo * fm < 0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                roots.append(0.5 * (lo + hi))
            elif fx == 0:
                roots.append(float(x))
            prev_x, prev_f = x, fx
        return sorted(roots)

    # ------------------------------------------------------------------ #
    # Analysis
    # ------------------------------------------------------------------ #

    def analyze_circle(self, xc: float, yc: float, R: float,
                       num_slices: Optional[int] = None) -> dict:
        """
        Compute the OMS factor of safety for one trial circle.

        Args:
            xc, yc: circle center (ft); yc must sit above the slip surface
            R: circle radius (ft)
            num_slices: override the instance slice count

        Returns:
            Dict with 'FS', entry/exit x, resisting and driving sums, and a
            per-slice breakdown. 'FS' is None (with a 'note') when the circle
            does not produce a valid sliding mass.
        """
        n = num_slices if num_slices is not None else self.num_slices
        roots = self._circle_surface_intersections(xc, yc, R)
        base = {'xc': xc, 'yc': yc, 'R': R}
        if len(roots) < 2:
            return {**base, 'FS': None,
                    'note': 'circle does not intersect the ground surface twice'}

        x1, x2 = roots[0], roots[-1]
        dx = (x2 - x1) / n

        slices = []
        sum_resist = 0.0
        sum_drive = 0.0
        for i in range(n):
            x_mid = x1 + (i + 0.5) * dx
            disc = R * R - (x_mid - xc) ** 2
            if disc <= 0:
                continue
            y_base = yc - math.sqrt(disc)
            y_top = self.surface_y(x_mid)
            h = y_top - y_base
            if h <= 1e-9:
                continue

            sin_a = (x_mid - xc) / R
            cos_a = math.sqrt(max(1e-12, 1.0 - sin_a * sin_a))
            alpha = math.asin(max(-1.0, min(1.0, sin_a)))
            l = dx / cos_a

            W = self._column_weight(x_mid, y_base, y_top, dx)

            if self.ru is not None:
                u = self.ru * W / dx   # ru * gamma * h, using the actual column weight
            else:
                head = max(0.0, self._water_elev(x_mid) - y_base)
                u = self.gamma_w * head

            lay = self._layer_at(y_base)
            phi_rad = math.radians(lay['phi'])
            # OMS slice resisting/driving terms -- Fellenius (1936)
            N_eff = W * cos_a - u * l
            resist = lay['c'] * l + max(0.0, N_eff) * math.tan(phi_rad)
            drive = W * sin_a

            sum_resist += resist
            sum_drive += drive
            slices.append({
                'x_mid': x_mid, 'width': dx, 'height': h,
                'alpha_deg': math.degrees(alpha), 'base_length': l,
                'W': W, 'u': u, 'N_eff': N_eff,
                'c_base': lay['c'], 'phi_base': lay['phi'],
                'resisting': resist, 'driving': drive,
            })

        if not slices or sum_drive <= 1e-9:
            return {**base, 'FS': None, 'x_entry': x1, 'x_exit': x2,
                    'note': 'no net driving force (circle is not a failure mechanism)'}

        return {**base, 'FS': sum_resist / sum_drive,
                'x_entry': x1, 'x_exit': x2,
                'sum_resisting': sum_resist, 'sum_driving': sum_drive,
                'num_slices': len(slices), 'slices': slices}

    def search_critical_circle(self,
                               xc_range: Optional[Tuple[float, float]] = None,
                               yc_range: Optional[Tuple[float, float]] = None,
                               n_centers: int = 10,
                               n_radii: int = 8,
                               max_depth_below_toe: Optional[float] = None) -> dict:
        """
        Grid search over circle centers and radii for the minimum FS.

        For each center on the (n_centers x n_centers) grid, radii run from
        just engaging the slope to the radius whose arc bottoms out
        max_depth_below_toe below the toe.

        Defaults (in terms of H and the slope run L = H/tan(beta)):
            xc_range            : (0, 1.5 * L)
            yc_range            : (1.05 * H, 3 * H)
            max_depth_below_toe : 0.5 * H

        Returns:
            {'critical': full analyze_circle() dict for the minimum-FS trial,
             'trials': summary list of every valid trial,
             'n_trials', 'n_valid'}
        """
        if xc_range is None:
            xc_range = (0.0, 1.5 * self.L_slope)
        if yc_range is None:
            yc_range = (1.05 * self.H, 3.0 * self.H)
        if max_depth_below_toe is None:
            max_depth_below_toe = 0.5 * self.H

        best = None
        trials = []
        n_total = 0
        for xc in np.linspace(xc_range[0], xc_range[1], n_centers):
            for yc in np.linspace(yc_range[0], yc_range[1], n_centers):
                # Smallest useful radius reaches just below the slope face;
                # largest bottoms out max_depth_below_toe under the toe.
                R_max = yc + max_depth_below_toe
                R_min = max(0.05 * self.H,
                            min(math.hypot(xc, yc),
                                math.hypot(xc - self.L_slope, yc - self.H)))
                if R_min >= R_max:
                    continue
                for R in np.linspace(R_min * 1.02, R_max, n_radii):
                    n_total += 1
                    result = self.analyze_circle(float(xc), float(yc), float(R))
                    if result['FS'] is None:
                        continue
                    trials.append({k: result[k] for k in
                                   ('xc', 'yc', 'R', 'FS', 'x_entry', 'x_exit')})
                    if best is None or result['FS'] < best['FS']:
                        best = result

        return {'critical': best, 'trials': trials,
                'n_trials': n_total, 'n_valid': len(trials)}

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    def run(self):
        """Interactive terminal flow for the OMS slope stability calculator."""
        print_header(self.METHOD_TITLE)
        try:
            H = prompt_float(f"Slope height H (ft) [{self.H}]: ", self.H)
            beta = prompt_float(f"Slope angle (deg from horizontal) [{self.beta_deg}]: ", self.beta_deg)

            n_strata = prompt_int("Number of soil strata [1]: ", 1)
            if n_strata <= 1:
                lay = self.layers[0]
                gamma = prompt_float(f"Moist unit weight gamma (pcf) [{lay['gamma']}]: ", lay['gamma'])
                phi = prompt_float(f"Friction angle phi' (deg) [{lay['phi']}]: ", lay['phi'])
                c = prompt_float(f"Cohesion c' (psf) [{lay['c']}]: ", lay['c'])
                gs_raw = input("Saturated unit weight (pcf, blank = same as gamma): ").strip()
                gamma_sat = float(gs_raw) if gs_raw else None
                layers = None
            else:
                gamma, phi, c, gamma_sat = 120.0, 30.0, 0.0, None
                layers = []
                print("Enter strata top-down (elevations: toe = 0, crest = H; the")
                print("last stratum extends downward regardless of its bottom elev).")
                for i in range(n_strata):
                    print(f"  Stratum {i + 1}:")
                    bot = prompt_float("    Bottom elevation (ft) [0]: ", 0.0)
                    g = prompt_float("    gamma (pcf) [120]: ", 120.0)
                    p = prompt_float("    phi' (deg) [30]: ", 30.0)
                    cc = prompt_float("    c' (psf) [0]: ", 0.0)
                    gs = input("    gamma_sat (pcf, blank = same as gamma): ").strip()
                    layers.append({'bottom_elev': bot, 'gamma': g, 'phi': p, 'c': cc,
                                   'gamma_sat': float(gs) if gs else None})

            gwt_raw = input("Phreatic surface depth below ground (ft, blank = dry): ").strip()
            gwt = float(gwt_raw) if gwt_raw else None
            ru_raw = input("Pore pressure ratio ru (blank = use phreatic surface): ").strip()
            ru = float(ru_raw) if ru_raw else None
            n_slices = prompt_int(f"Slices per trial circle [{self.num_slices}]: ", self.num_slices)
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        self.__init__(slope_height=H, slope_angle_deg=beta, gamma=gamma, phi=phi,
                      cohesion=c, gamma_sat=gamma_sat, gwt_depth=gwt, ru=ru,
                      num_slices=n_slices, layers=layers, gamma_w=self.gamma_w)
        self.print_report()

    def print_report(self, search_kwargs: Optional[dict] = None) -> dict:
        """Run the critical-circle search and print a formatted summary."""
        results = self.search_critical_circle(**(search_kwargs or {}))

        print("\n" + "=" * 100)
        print(self.REPORT_TITLE)
        print("=" * 100)
        print(f"  Slope height H        : {self.H:.2f} ft")
        print(f"  Slope angle beta      : {self.beta_deg:.2f} deg "
              f"({1/self.tan_beta:.2f}H : 1V)")
        if len(self.layers) == 1:
            lay = self.layers[0]
            print(f"  Soil                  : gamma = {lay['gamma']:.1f} pcf, "
                  f"phi = {lay['phi']:.1f} deg, c = {lay['c']:.1f} psf")
        else:
            print("  Strata (top-down):")
            for lay in self.layers:
                bot = ('-inf' if math.isinf(lay['bottom_elev'])
                       else f"{lay['bottom_elev']:.1f}")
                print(f"    bottom elev {bot:>7} ft : gamma = {lay['gamma']:.1f} pcf, "
                      f"phi = {lay['phi']:.1f} deg, c = {lay['c']:.1f} psf")
        if self.ru is not None:
            print(f"  Pore pressure         : ru = {self.ru:.3f}")
        elif self.gwt_depth is not None:
            print(f"  Phreatic surface      : {self.gwt_depth:.2f} ft below ground")
        else:
            print("  Pore pressure         : dry slope (u = 0)")
        print(f"  Slices per circle     : {self.num_slices}")
        print(f"  Trials                : {results['n_trials']} attempted, "
              f"{results['n_valid']} valid")

        crit = results['critical']
        if crit is None:
            print("\n  No valid trial circle found — widen the search ranges.")
            print("=" * 100)
            return results

        print("-" * 100)
        print(f"  CRITICAL CIRCLE: center = ({crit['xc']:.2f}, {crit['yc']:.2f}) ft, "
              f"R = {crit['R']:.2f} ft")
        print(f"  Slip surface from x = {crit['x_entry']:.2f} to x = {crit['x_exit']:.2f} ft")
        print(f"  Sum resisting = {crit['sum_resisting']:.1f}   "
              f"Sum driving = {crit['sum_driving']:.1f}   (lb per ft of slope)")
        print(f"  FACTOR OF SAFETY = {crit['FS']:.3f}")
        print("-" * 100)
        print(f"  {'#':<4} {'x_mid':<8} {'h (ft)':<8} {'alpha':<8} {'l (ft)':<8} "
              f"{'W (lb)':<11} {'u (psf)':<9} {'N_eff':<11} {'Resist':<11} {'Drive':<11}")
        for i, s in enumerate(crit['slices'], start=1):
            print(f"  {i:<4} {s['x_mid']:<8.2f} {s['height']:<8.2f} "
                  f"{s['alpha_deg']:<8.2f} {s['base_length']:<8.2f} "
                  f"{s['W']:<11.1f} {s['u']:<9.1f} {s['N_eff']:<11.1f} "
                  f"{s['resisting']:<11.1f} {s['driving']:<11.1f}")
        print("=" * 100)
        for line in self.REPORT_NOTES:
            print(line)
        return results


class BishopSimplifiedMethod(OrdinaryMethodOfSlices):
    """
    Slope stability analysis by Bishop's Simplified Method (Bishop, 1955).

    Inherits all geometry, slice generation, layered soil profile, pore
    pressure handling, and the critical-circle grid search from
    OrdinaryMethodOfSlices; only the factor-of-safety formulation differs.
    Bishop's simplified method satisfies vertical force equilibrium on each
    slice and overall moment equilibrium about the circle center, assuming
    the interslice forces are horizontal (interslice shear = 0):

        FS = sum[ (c'_i * b_i + (W_i - u_i * b_i) * tan(phi'_i)) / m_a,i ]
             ------------------------------------------------------------
                            sum[ W_i * sin(alpha_i) ]

        m_a,i = cos(alpha_i) + sin(alpha_i) * tan(phi'_i) / FS

    FS appears on both sides, so the equation is solved by fixed-point
    iteration seeded with the OMS factor of safety for the same circle;
    convergence typically takes fewer than 10 iterations. Bishop's FS is
    usually 5-20% higher than OMS (more with high pore pressures), and the
    two coincide exactly for phi = 0.

    m_alpha can approach zero for steeply inclined slice bases near the toe
    of deep circles (strongly negative alpha with high phi'/FS); it is
    floored at M_ALPHA_MIN to keep individual slice terms bounded, which is
    standard practice in slope stability software.

    References:
    - Simplified circular-arc method with moment equilibrium : Bishop (1955)
    """

    METHOD_TITLE = "Slope Stability - Bishop's Simplified Method"
    REPORT_TITLE = "SLOPE STABILITY - BISHOP'S SIMPLIFIED METHOD (1955)"
    REPORT_NOTES = (
        "Note: Bishop's simplified method assumes horizontal interslice forces and",
        "      satisfies moment equilibrium; FS is typically 5-20% above OMS.",
    )

    MAX_ITERATIONS = 100
    FS_TOLERANCE = 1e-4
    M_ALPHA_MIN = 0.05

    def analyze_circle(self, xc: float, yc: float, R: float,
                       num_slices: Optional[int] = None) -> dict:
        """
        Compute the Bishop simplified factor of safety for one trial circle.

        Builds the slices with the parent OMS analysis (which also supplies
        the iteration seed), then iterates the implicit Bishop equation.

        Returns the parent dict with 'FS' replaced by the Bishop value plus
        'FS_oms', 'iterations', and 'converged'; per-slice 'resisting' and
        'm_alpha' reflect the converged solution.
        """
        result = super().analyze_circle(xc, yc, R, num_slices)
        if result['FS'] is None:
            return result

        slices = result['slices']
        sum_drive = result['sum_driving']
        FS_oms = result['FS']

        FS = FS_oms
        converged = False
        iterations = 0
        # Bishop's simplified FS fixed-point iteration -- Bishop (1955)
        for iterations in range(1, self.MAX_ITERATIONS + 1):
            num = 0.0
            for s in slices:
                alpha = math.radians(s['alpha_deg'])
                tan_phi = math.tan(math.radians(s['phi_base']))
                b = s['width']
                # m_alpha = cos(a) + sin(a)·tanφ'/FS -- Bishop (1955)
                m_alpha = max(self.M_ALPHA_MIN,
                              math.cos(alpha) + math.sin(alpha) * tan_phi / FS)
                N_eff = s['W'] - s['u'] * b
                num += (s['c_base'] * b + max(0.0, N_eff) * tan_phi) / m_alpha
            FS_new = num / sum_drive
            if abs(FS_new - FS) < self.FS_TOLERANCE:
                FS = FS_new
                converged = True
                break
            FS = FS_new

        # Rewrite per-slice values with the converged FS
        sum_resist = 0.0
        for s in slices:
            alpha = math.radians(s['alpha_deg'])
            tan_phi = math.tan(math.radians(s['phi_base']))
            b = s['width']
            m_alpha = max(self.M_ALPHA_MIN,
                          math.cos(alpha) + math.sin(alpha) * tan_phi / FS)
            N_eff = s['W'] - s['u'] * b
            resist = (s['c_base'] * b + max(0.0, N_eff) * tan_phi) / m_alpha
            s['m_alpha'] = m_alpha
            s['N_eff'] = N_eff
            s['resisting'] = resist
            sum_resist += resist

        result.update({
            'FS': FS,
            'FS_oms': FS_oms,
            'sum_resisting': sum_resist,
            'iterations': iterations,
            'converged': converged,
        })
        return result

    def print_report(self, search_kwargs: Optional[dict] = None) -> dict:
        results = super().print_report(search_kwargs)
        crit = results.get('critical')
        if crit and crit.get('FS') is not None:
            status = "" if crit['converged'] else "  ** NOT CONVERGED **"
            print(f"Bishop iteration: seeded with FS_OMS = {crit['FS_oms']:.3f}, "
                  f"converged to FS = {crit['FS']:.3f} "
                  f"in {crit['iterations']} iterations{status}")
        return results


class JanbuSimplifiedMethod(OrdinaryMethodOfSlices):
    """
    Slope stability analysis by Janbu's Simplified Method (Janbu, 1954/1973).

    Inherits all geometry, slice generation, layered soil profile, pore
    pressure handling, and the critical-circle grid search from
    OrdinaryMethodOfSlices; only the factor-of-safety formulation differs.
    Janbu's simplified method satisfies vertical force equilibrium on each
    slice and OVERALL HORIZONTAL FORCE equilibrium (not moment equilibrium),
    assuming horizontal interslice forces:

        FS_unc = sum[ (c'_i * b_i + (W_i - u_i * b_i) * tan(phi'_i)) / n_a,i ]
                 ---------------------------------------------------------------
                                sum[ W_i * tan(alpha_i) ]

        n_a,i = cos(alpha_i) * m_a,i
        m_a,i = cos(alpha_i) + sin(alpha_i) * tan(phi'_i) / FS

    Because force equilibrium without interslice shear underestimates FS,
    Janbu applies an empirical correction factor based on the slip surface
    depth-to-length ratio d/L (d = max depth of the surface below the
    entry-exit chord, L = chord length):

        f0 = 1 + b1 * [ d/L - 1.4 * (d/L)^2 ]
        b1 = 0.69 (c-only soil), 0.31 (phi-only), 0.50 (c-phi)

        FS = f0 * FS_unc

    Like Bishop, FS appears on both sides and is found by fixed-point
    iteration seeded with the OMS factor of safety. Because it satisfies
    force rather than moment equilibrium, Janbu's method also applies to
    non-circular surfaces; here it is evaluated on the same circular trial
    surfaces as OMS/Bishop, where the corrected FS typically falls within a
    few percent of (usually slightly below) Bishop's simplified value.

    References:
    - Simplified force-equilibrium method and the f0 correction : Janbu
      (1954/1973)
    """

    METHOD_TITLE = "Slope Stability - Janbu's Simplified Method"
    REPORT_TITLE = "SLOPE STABILITY - JANBU'S SIMPLIFIED METHOD"
    REPORT_NOTES = (
        "Note: Janbu's simplified method satisfies horizontal force equilibrium with",
        "      horizontal interslice forces; FS includes the empirical correction f0.",
    )

    MAX_ITERATIONS = 100
    FS_TOLERANCE = 1e-4
    M_ALPHA_MIN = 0.05

    def _janbu_b1(self, slices: List[dict]) -> float:
        """Correction coefficient b1 from the soil type along the slip surface."""
        has_c = any(s['c_base'] > 1e-9 for s in slices)
        has_phi = any(s['phi_base'] > 1e-9 for s in slices)
        if has_c and has_phi:
            return 0.50
        if has_c:
            return 0.69
        return 0.31

    def _depth_to_length_ratio(self, xc: float, yc: float, R: float,
                               x1: float, x2: float) -> float:
        """
        d/L for the correction factor: L is the chord between the surface
        entry/exit points, d is the max depth of the circular slip surface
        below that chord (R minus the center-to-chord distance).
        """
        y1, y2 = self.surface_y(x1), self.surface_y(x2)
        L = math.hypot(x2 - x1, y2 - y1)
        if L <= 1e-9:
            return 0.0
        # Perpendicular distance from circle center to the chord line
        dist = abs((y2 - y1) * xc - (x2 - x1) * yc + x2 * y1 - y2 * x1) / L
        d = R - dist
        return max(0.0, d) / L

    def analyze_circle(self, xc: float, yc: float, R: float,
                       num_slices: Optional[int] = None) -> dict:
        """
        Compute the Janbu simplified factor of safety for one trial circle.

        Builds the slices with the parent OMS analysis (which also supplies
        the iteration seed), then iterates the implicit force-equilibrium
        equation and applies the f0 correction.

        Returns the parent dict with 'FS' replaced by the corrected Janbu
        value plus 'FS_oms', 'FS_uncorrected', 'f0', 'd_over_L',
        'iterations', and 'converged'; per-slice 'resisting' and 'driving'
        reflect the converged force-equilibrium solution.
        """
        result = super().analyze_circle(xc, yc, R, num_slices)
        if result['FS'] is None:
            return result

        slices = result['slices']
        FS_oms = result['FS']

        # Driving term is horizontal: sum of W * tan(alpha)
        sum_drive = sum(s['W'] * math.tan(math.radians(s['alpha_deg']))
                        for s in slices)
        if sum_drive <= 1e-9:
            return {**{k: result[k] for k in ('xc', 'yc', 'R', 'x_entry', 'x_exit')},
                    'FS': None,
                    'note': 'no net horizontal driving force (not a failure mechanism)'}

        FS = FS_oms
        converged = False
        iterations = 0
        # Janbu uncorrected FS fixed-point iteration -- Janbu (1954/1973)
        for iterations in range(1, self.MAX_ITERATIONS + 1):
            num = 0.0
            for s in slices:
                alpha = math.radians(s['alpha_deg'])
                tan_phi = math.tan(math.radians(s['phi_base']))
                b = s['width']
                # n_a = cos(a)·m_a ; m_a = cos(a) + sin(a)·tanφ'/FS -- Janbu (1954/1973)
                m_alpha = max(self.M_ALPHA_MIN,
                              math.cos(alpha) + math.sin(alpha) * tan_phi / FS)
                n_alpha = math.cos(alpha) * m_alpha
                N_eff = s['W'] - s['u'] * b
                num += (s['c_base'] * b + max(0.0, N_eff) * tan_phi) / n_alpha
            FS_new = num / sum_drive
            if abs(FS_new - FS) < self.FS_TOLERANCE:
                FS = FS_new
                converged = True
                break
            FS = FS_new

        d_over_L = self._depth_to_length_ratio(xc, yc, R,
                                               result['x_entry'], result['x_exit'])
        b1 = self._janbu_b1(slices)
        # Empirical correction factor f0 = 1 + b1·[d/L - 1.4·(d/L)²] -- Janbu (1954/1973)
        f0 = 1.0 + b1 * (d_over_L - 1.4 * d_over_L ** 2)

        # Rewrite per-slice values with the converged FS
        sum_resist = 0.0
        for s in slices:
            alpha = math.radians(s['alpha_deg'])
            tan_phi = math.tan(math.radians(s['phi_base']))
            b = s['width']
            m_alpha = max(self.M_ALPHA_MIN,
                          math.cos(alpha) + math.sin(alpha) * tan_phi / FS)
            n_alpha = math.cos(alpha) * m_alpha
            N_eff = s['W'] - s['u'] * b
            resist = (s['c_base'] * b + max(0.0, N_eff) * tan_phi) / n_alpha
            s['n_alpha'] = n_alpha
            s['N_eff'] = N_eff
            s['resisting'] = resist
            s['driving'] = s['W'] * math.tan(alpha)
            sum_resist += resist

        result.update({
            'FS': f0 * FS,
            'FS_uncorrected': FS,
            'FS_oms': FS_oms,
            'f0': f0,
            'd_over_L': d_over_L,
            'sum_resisting': sum_resist,
            'sum_driving': sum_drive,
            'iterations': iterations,
            'converged': converged,
        })
        return result

    def print_report(self, search_kwargs: Optional[dict] = None) -> dict:
        results = super().print_report(search_kwargs)
        crit = results.get('critical')
        if crit and crit.get('FS') is not None:
            status = "" if crit['converged'] else "  ** NOT CONVERGED **"
            print(f"Janbu iteration: seeded with FS_OMS = {crit['FS_oms']:.3f}, "
                  f"converged to FS_unc = {crit['FS_uncorrected']:.3f} "
                  f"in {crit['iterations']} iterations{status}")
            print(f"Correction: d/L = {crit['d_over_L']:.3f}, f0 = {crit['f0']:.3f}  "
                  f"->  FS = f0 * FS_unc = {crit['FS']:.3f}")
        return results


class SpencerMethod(OrdinaryMethodOfSlices):
    """
    Slope stability analysis by Spencer's Method (Spencer, 1967).

    Inherits all geometry, slice generation, layered soil profile, pore
    pressure handling, and the critical-circle grid search from
    OrdinaryMethodOfSlices; only the factor-of-safety formulation differs.
    Spencer's method is a "rigorous" limit equilibrium procedure: it
    satisfies BOTH overall force equilibrium and overall moment equilibrium
    by assuming all interslice forces are parallel, inclined at a constant
    (unknown) angle theta from horizontal.

    For each slice, combining base force equilibrium with the Mohr-Coulomb
    criterion gives the interslice force resultant:

        Q_i = [ W_i sin(a_i) - (c'_i l_i + (W_i cos(a_i) - u_i l_i) tan(phi'_i)) / F ]
              -----------------------------------------------------------------------
                     cos(a_i - theta) * [ 1 + tan(phi'_i) tan(a_i - theta) / F ]

    With theta constant, overall equilibrium of the sliding mass reduces to
    two scalar equations in the two unknowns (F, theta):

        force equilibrium  :  sum[ Q_i ] = 0                    ->  F_f(theta)
        moment equilibrium :  sum[ Q_i cos(a_i - theta) ] = 0   ->  F_m(theta)
        (moments about the circle center; each Q_i is assumed to act
         through the midpoint of the slice base)

    F_f and F_m are each found by bisection in F; theta is then found by
    bisection on F_m(theta) - F_f(theta) = 0. F_m(0) is essentially
    Bishop's simplified FS and F_f(0) is essentially Janbu's uncorrected
    FS, so the Spencer solution lies between them, usually within ~1% of
    Bishop for circular surfaces. theta at the solution is typically a
    third to half of the slope angle.

    References:
    - Rigorous parallel-interslice-force method : Spencer (1967)
    """

    METHOD_TITLE = "Slope Stability - Spencer's Method"
    REPORT_TITLE = "SLOPE STABILITY - SPENCER'S METHOD (1967)"
    REPORT_NOTES = (
        "Note: Spencer's method satisfies both force and moment equilibrium with",
        "      parallel interslice forces at inclination theta; it is a rigorous",
        "      method, typically within ~1% of Bishop for circular surfaces.",
    )

    FS_TOLERANCE = 1e-4
    F_BRACKET = (0.2, 20.0)     # search range for the factor of safety
    THETA_MAX_DEG = 45.0        # search range for interslice inclination
    THETA_SCAN_POINTS = 10
    DENOM_MIN = 0.05            # floor on the Q denominator (akin to m_alpha)

    def analyze_circle(self, xc: float, yc: float, R: float,
                       num_slices: Optional[int] = None) -> dict:
        """
        Compute the Spencer factor of safety for one trial circle.

        Builds the slices with the parent OMS analysis, then solves the
        coupled (F, theta) system: bisection in F for each equilibrium
        equation, bisection in theta for their crossing.

        Returns the parent dict with 'FS' replaced by the Spencer value
        plus 'theta_deg', 'FS_force', 'FS_moment', 'FS_oms', and
        'converged'; per-slice 'Q' and 'N_eff' reflect the solution. If
        the two equilibrium curves do not cross within the theta search
        range, the moment-equilibrium FS at the closest theta is reported
        with 'converged': False.
        """
        result = super().analyze_circle(xc, yc, R, num_slices)
        if result['FS'] is None:
            return result

        slices = result['slices']
        FS_oms = result['FS']

        alpha = np.array([math.radians(s['alpha_deg']) for s in slices])
        W = np.array([s['W'] for s in slices])
        u = np.array([s['u'] for s in slices])
        b = np.array([s['width'] for s in slices])
        l = np.array([s['base_length'] for s in slices])
        c = np.array([s['c_base'] for s in slices])
        tan_phi = np.array([math.tan(math.radians(s['phi_base'])) for s in slices])

        shear_cap = c * l + np.maximum(0.0, W * np.cos(alpha) - u * l) * tan_phi

        def Q(F, theta):
            # Interslice force resultant Q_i for constant theta -- Spencer (1967)
            denom = np.cos(alpha - theta) * (1.0 + tan_phi * np.tan(alpha - theta) / F)
            # Negative/near-zero denominators are the low-F analog of the
            # m_alpha breakdown; floor them positive like Bishop's m_alpha.
            denom = np.maximum(denom, self.DENOM_MIN)
            return (W * np.sin(alpha) - shear_cap / F) / denom

        def solve_F(residual, theta):
            """Bisect residual(F, theta) = 0; residual increases with F."""
            lo, hi = self.F_BRACKET
            r_lo, r_hi = residual(lo, theta), residual(hi, theta)
            if r_lo >= 0:
                return lo      # fails even at the bracket floor
            if r_hi <= 0:
                return hi      # stable beyond the bracket ceiling
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if residual(mid, theta) < 0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < self.FS_TOLERANCE:
                    break
            return 0.5 * (lo + hi)

        def F_force(theta):
            return solve_F(lambda F, t: float(np.sum(Q(F, t))), theta)

        def F_moment(theta):
            return solve_F(lambda F, t: float(np.sum(Q(F, t) * np.cos(alpha - t))),
                           theta)

        def h(theta):
            return F_moment(theta) - F_force(theta)

        # Scan theta for a sign change of F_m - F_f, then bisect.
        thetas = np.linspace(0.0, math.radians(self.THETA_MAX_DEG),
                             self.THETA_SCAN_POINTS)
        h_vals = [h(t) for t in thetas]
        converged = False
        theta_sol = 0.0
        bracket = None
        for i in range(len(thetas) - 1):
            if h_vals[i] == 0.0:
                bracket = (thetas[i], thetas[i])
                break
            if h_vals[i] * h_vals[i + 1] < 0:
                bracket = (thetas[i], thetas[i + 1])
                break

        if bracket is not None:
            lo, hi = bracket
            h_lo = h(lo)
            for _ in range(40):
                if hi - lo < 1e-4:
                    break
                mid = 0.5 * (lo + hi)
                h_mid = h(mid)
                if h_lo * h_mid <= 0:
                    hi = mid
                else:
                    lo, h_lo = mid, h_mid
            theta_sol = 0.5 * (lo + hi)
            converged = True
        else:
            # No crossing: report moment equilibrium at the closest approach.
            theta_sol = float(thetas[int(np.argmin(np.abs(h_vals)))])

        FS_m = F_moment(theta_sol)
        FS_f = F_force(theta_sol)
        FS = FS_m   # equals FS_f at the solution; moment value if not converged

        # Per-slice values at the solution
        Q_sol = Q(FS, theta_sol)
        N_eff = W * np.cos(alpha) + Q_sol * np.sin(alpha - theta_sol) - u * l
        for i, s in enumerate(slices):
            s['Q'] = float(Q_sol[i])
            s['N_eff'] = float(N_eff[i])
            s['resisting'] = float(c[i] * l[i]
                                   + max(0.0, N_eff[i]) * tan_phi[i])
            s['driving'] = float(s['resisting'] / FS) if FS > 0 else 0.0

        result.update({
            'FS': FS,
            'FS_force': FS_f,
            'FS_moment': FS_m,
            'theta_deg': math.degrees(theta_sol),
            'FS_oms': FS_oms,
            'converged': converged,
            'sum_resisting': float(sum(s['resisting'] for s in slices)),
            'sum_driving': float(sum(s['driving'] for s in slices)),
        })
        return result

    def print_report(self, search_kwargs: Optional[dict] = None) -> dict:
        results = super().print_report(search_kwargs)
        crit = results.get('critical')
        if crit and crit.get('FS') is not None:
            status = "" if crit['converged'] else "  ** NO F_m = F_f CROSSING — MOMENT FS REPORTED **"
            print(f"Spencer solution: theta = {crit['theta_deg']:.2f} deg, "
                  f"F_moment = {crit['FS_moment']:.3f}, F_force = {crit['FS_force']:.3f}"
                  f"{status}")
            print(f"(seeded slice geometry from OMS, FS_OMS = {crit['FS_oms']:.3f})")
        return results


class MorgensternPriceMethod(OrdinaryMethodOfSlices):
    """
    Slope stability analysis by the Morgenstern-Price Method (Morgenstern &
    Price, 1965), implemented through the General Limit Equilibrium (GLE)
    scheme of Fredlund & Krahn (1977).

    Inherits all geometry, slice generation, layered soil profile, pore
    pressure handling, and the critical-circle grid search from
    OrdinaryMethodOfSlices; only the factor-of-safety formulation differs.
    Like Spencer's method it satisfies BOTH overall force and moment
    equilibrium, but instead of a constant interslice inclination it
    assumes the ratio of interslice shear X to interslice normal E varies
    along the surface according to a chosen function:

        X = lambda * f(x) * E

    where x is normalized position along the slip surface (0 at entry, 1
    at exit) and f(x) is the interslice force function:
        'half-sine' : f = sin(pi * x)   (the classic default; zero
                      interslice shear at the ends, max at mid-surface)
        'constant'  : f = 1             (reduces M-P to Spencer's method,
                      with lambda = tan(theta))

    For trial (F, lambda) the slice base normal comes from vertical
    equilibrium:

        N_i = [ W_i + dX_i - (c'_i l_i - u_i l_i tan(phi'_i)) sin(a_i) / F ] / m_a,i
        m_a,i = cos(a_i) + sin(a_i) tan(phi'_i) / F

    where dX_i = X_right - X_left, with X positive when the toe-side
    material shears the crest-side material upward (the slope rises to
    the right and the mass slides toward the toe).

    giving the two factor-of-safety equations (S_i = c'_i l_i +
    (N_i - u_i l_i) tan(phi'_i) is the available base shear):

        moment :  F_m = sum[ S_i ] / sum[ W_i sin(a_i) ]
        force  :  F_f = sum[ S_i cos(a_i) ] / sum[ N_i sin(a_i) ]

    The interslice normals E follow from slice-by-slice horizontal
    equilibrium, X from the assumed function, and the whole set is
    iterated to convergence for each lambda; lambda is then found by
    bisection on F_m(lambda) = F_f(lambda). At lambda = 0, F_m is
    Bishop's simplified FS and F_f is (uncorrected) Janbu's. For circular
    surfaces the converged FS is typically within ~1% of Spencer/Bishop
    and insensitive to the choice of f(x).

    References:
    - Variable interslice-force-function method : Morgenstern & Price (1965)
    - General Limit Equilibrium (GLE) solution  : Fredlund & Krahn (1977)
    """

    METHOD_TITLE = "Slope Stability - Morgenstern-Price Method"
    REPORT_TITLE = "SLOPE STABILITY - MORGENSTERN-PRICE METHOD (1965, GLE form)"
    REPORT_NOTES = (
        "Note: Morgenstern-Price satisfies both force and moment equilibrium with",
        "      interslice shear X = lambda * f(x) * E; for circular surfaces the",
        "      result is typically within ~1% of Spencer's and Bishop's methods.",
    )

    FS_TOLERANCE = 1e-4
    M_ALPHA_MIN = 0.05
    MAX_INNER_ITER = 50         # fixed-point iterations for F_m or F_f
    MAX_OUTER_ITER = 30         # interslice-force update iterations
    LAMBDA_MAX = 1.2            # search range for lambda
    LAMBDA_SCAN_POINTS = 9

    def __init__(self, *args, force_function: str = 'half-sine', **kwargs):
        """Accepts OrdinaryMethodOfSlices arguments plus force_function
        ('half-sine' or 'constant'). Note: the interactive run() re-prompts
        slope data and keeps the default force function."""
        super().__init__(*args, **kwargs)
        if force_function not in ('half-sine', 'constant'):
            raise ValueError("force_function must be 'half-sine' or 'constant'")
        self.force_function = force_function

    def _f_boundary(self, x_norm: np.ndarray) -> np.ndarray:
        """Interslice force function f(x) at normalized boundary positions [0, 1].
        X = lambda·f(x)·E -- Morgenstern & Price (1965)."""
        if self.force_function == 'constant':
            return np.ones_like(x_norm)
        return np.sin(np.pi * np.clip(x_norm, 0.0, 1.0))

    def analyze_circle(self, xc: float, yc: float, R: float,
                       num_slices: Optional[int] = None) -> dict:
        """
        Compute the Morgenstern-Price factor of safety for one trial circle.

        Builds the slices with the parent OMS analysis, then runs the GLE
        solve: for each lambda, iterate base normals, interslice forces,
        F_m, and F_f to convergence; bisect lambda for F_m = F_f.

        Returns the parent dict with 'FS' replaced by the M-P value plus
        'lambda', 'FS_force', 'FS_moment', 'FS_oms', 'force_function', and
        'converged'; per-slice 'N_eff', 'E_right', and 'X_right' reflect
        the solution. If F_m and F_f never cross within the lambda range,
        the moment FS at the closest lambda is reported with
        'converged': False.
        """
        result = super().analyze_circle(xc, yc, R, num_slices)
        if result['FS'] is None:
            return result

        slices = result['slices']
        FS_oms = result['FS']

        alpha = np.array([math.radians(s['alpha_deg']) for s in slices])
        W = np.array([s['W'] for s in slices])
        u = np.array([s['u'] for s in slices])
        l = np.array([s['base_length'] for s in slices])
        c = np.array([s['c_base'] for s in slices])
        tan_phi = np.array([math.tan(math.radians(s['phi_base'])) for s in slices])
        sin_a, cos_a = np.sin(alpha), np.cos(alpha)
        sum_drive = float(np.sum(W * sin_a))

        # f(x) at the n+1 slice boundaries, normalized along the surface
        x_left = np.array([s['x_mid'] - 0.5 * s['width'] for s in slices])
        x_right = np.array([s['x_mid'] + 0.5 * s['width'] for s in slices])
        x_bound = np.append(x_left, x_right[-1])
        span = max(x_bound[-1] - x_bound[0], 1e-9)
        f_bound = self._f_boundary((x_bound - x_bound[0]) / span)

        def base_normal(F, dX):
            # Base normal N_i from vertical equilibrium (GLE) -- Fredlund & Krahn (1977)
            # Vertical equilibrium: N cos(a) + S_m sin(a) = W + dX, where
            # dX = X_right - X_left and X is positive when the toe-side
            # material shears the crest-side material upward (this slope
            # rises to the right, so the mass slides toward -x).
            m_alpha = np.maximum(self.M_ALPHA_MIN, cos_a + sin_a * tan_phi / F)
            return (W + dX - (c * l - u * l * tan_phi) * sin_a / F) / m_alpha

        def shear_capacity(N):
            return c * l + np.maximum(0.0, N - u * l) * tan_phi

        def iterate_Fm(dX, F_seed):
            # Moment-equilibrium FS: F_m = sum[S_i] / sum[W_i sin a_i] -- Morgenstern & Price (1965)
            F = F_seed
            for _ in range(self.MAX_INNER_ITER):
                F_new = float(np.sum(shear_capacity(base_normal(F, dX)))) / sum_drive
                if abs(F_new - F) < self.FS_TOLERANCE:
                    return F_new
                F = F_new
            return F

        def iterate_Ff(dX, F_seed):
            # Force-equilibrium FS: F_f = sum[S_i cos a_i] / sum[N_i sin a_i] -- Morgenstern & Price (1965)
            F = F_seed
            for _ in range(self.MAX_INNER_ITER):
                N = base_normal(F, dX)
                denom = float(np.sum(N * sin_a))
                if denom <= 1e-9:
                    return 20.0   # no net horizontal driving force
                F_new = float(np.sum(shear_capacity(N) * cos_a)) / denom
                if abs(F_new - F) < self.FS_TOLERANCE:
                    return F_new
                F = F_new
            return F

        def solve_lambda(lam):
            """Converged (F_m, F_f, E, X) for one lambda."""
            dX = np.zeros_like(W)
            F_m, F_f = FS_oms, FS_oms
            E = np.zeros(len(W) + 1)
            X = np.zeros(len(W) + 1)
            for _ in range(self.MAX_OUTER_ITER):
                F_m_new = iterate_Fm(dX, F_m)
                F_f_new = iterate_Ff(dX, F_f)
                # Interslice normals from horizontal equilibrium at F_f
                N = base_normal(F_f_new, dX)
                S_m = shear_capacity(N) / F_f_new
                dE = S_m * cos_a - N * sin_a
                E = np.concatenate(([0.0], np.cumsum(dE)))
                X = lam * f_bound * E
                dX_new = X[1:] - X[:-1]
                done = (abs(F_m_new - F_m) < self.FS_TOLERANCE
                        and abs(F_f_new - F_f) < self.FS_TOLERANCE)
                F_m, F_f, dX = F_m_new, F_f_new, dX_new
                if done:
                    break
            return F_m, F_f, E, X, dX

        # Scan lambda for a sign change of F_m - F_f, then bisect.
        lambdas = np.linspace(0.0, self.LAMBDA_MAX, self.LAMBDA_SCAN_POINTS)
        h_vals = []
        for lam in lambdas:
            F_m, F_f, _, _, _ = solve_lambda(lam)
            h_vals.append(F_m - F_f)
        converged = False
        bracket = None
        for i in range(len(lambdas) - 1):
            if h_vals[i] == 0.0:
                bracket = (lambdas[i], lambdas[i])
                break
            if h_vals[i] * h_vals[i + 1] < 0:
                bracket = (lambdas[i], lambdas[i + 1])
                break

        if bracket is not None:
            lo, hi = bracket
            res = solve_lambda(lo)
            h_lo = res[0] - res[1]
            for _ in range(40):
                if hi - lo < 1e-4:
                    break
                mid = 0.5 * (lo + hi)
                res = solve_lambda(mid)
                h_mid = res[0] - res[1]
                if h_lo * h_mid <= 0:
                    hi = mid
                else:
                    lo, h_lo = mid, h_mid
            lam_sol = 0.5 * (lo + hi)
            converged = True
        else:
            lam_sol = float(lambdas[int(np.argmin(np.abs(h_vals)))])

        F_m, F_f, E, X, dX = solve_lambda(lam_sol)
        FS = F_m   # equals F_f at the solution; moment value if not converged

        # Per-slice values at the solution
        N = base_normal(FS, dX)
        N_eff = N - u * l
        cap = shear_capacity(N)
        for i, s in enumerate(slices):
            s['N_eff'] = float(N_eff[i])
            s['E_right'] = float(E[i + 1])
            s['X_right'] = float(X[i + 1])
            s['resisting'] = float(cap[i])
            s['driving'] = float(cap[i] / FS) if FS > 0 else 0.0

        result.update({
            'FS': FS,
            'FS_force': F_f,
            'FS_moment': F_m,
            'lambda': lam_sol,
            'force_function': self.force_function,
            'FS_oms': FS_oms,
            'converged': converged,
            'sum_resisting': float(np.sum(cap)),
            'sum_driving': float(np.sum(cap / FS)) if FS > 0 else 0.0,
        })
        return result

    def print_report(self, search_kwargs: Optional[dict] = None) -> dict:
        results = super().print_report(search_kwargs)
        crit = results.get('critical')
        if crit and crit.get('FS') is not None:
            status = "" if crit['converged'] else "  ** NO F_m = F_f CROSSING — MOMENT FS REPORTED **"
            print(f"Morgenstern-Price solution: f(x) = {crit['force_function']}, "
                  f"lambda = {crit['lambda']:.3f}, "
                  f"F_moment = {crit['FS_moment']:.3f}, F_force = {crit['FS_force']:.3f}"
                  f"{status}")
            print(f"(seeded slice geometry from OMS, FS_OMS = {crit['FS_oms']:.3f})")
        return results


class ModifiedSwedishMethod(OrdinaryMethodOfSlices):
    """
    Slope stability analysis by the Modified Swedish Method as practiced by
    the U.S. Army Corps of Engineers (EM 1110-2-1902, 'Slope Stability').

    Inherits all geometry, slice generation, layered soil profile, pore
    pressure handling, and the critical-circle grid search from
    OrdinaryMethodOfSlices; only the factor-of-safety formulation differs.
    The Modified Swedish Method is a FORCE-EQUILIBRIUM procedure: it
    satisfies horizontal and vertical force equilibrium for every slice
    but does NOT satisfy moment equilibrium. All interslice forces are
    assumed parallel, inclined at a prescribed angle theta; per Corps
    practice the default is the average slope of the embankment face
    (theta = beta). This is the same slice resultant as Spencer's method:

        Q_i = [ W_i sin(a_i) - (c'_i l_i + (W_i cos(a_i) - u_i l_i) tan(phi'_i)) / F ]
              -----------------------------------------------------------------------
                     cos(a_i - theta) * [ 1 + tan(phi'_i) tan(a_i - theta) / F ]

    but with theta FIXED rather than solved for, leaving the single
    force-equilibrium equation sum[ Q_i ] = 0 to be solved for F by
    bisection. (Spencer's method is this procedure plus the requirement
    that moment equilibrium select theta.)

    Because the result depends directly on the assumed theta, EM
    1110-2-1902 notes the method can overestimate FS when the interslice
    forces are taken parallel to a steep outer slope, and recommends
    Spencer's method when a rigorous answer is needed. theta = 0 reduces
    to the (uncorrected) Janbu force-equilibrium solution.

    References:
    - Modified Swedish (fixed-theta force equilibrium) : USACE EM 1110-2-1902;
      slice resultant after Spencer (1967)
    """

    METHOD_TITLE = "Slope Stability - Modified Swedish Method (USACE)"
    REPORT_TITLE = "SLOPE STABILITY - MODIFIED SWEDISH METHOD (USACE EM 1110-2-1902)"
    REPORT_NOTES = (
        "Note: The Modified Swedish Method satisfies force equilibrium only, with",
        "      interslice forces at a prescribed inclination (Corps default: parallel",
        "      to the slope face). FS is sensitive to that assumption and can exceed",
        "      rigorous (Spencer/Morgenstern-Price) values; EM 1110-2-1902 recommends",
        "      Spencer's method where a complete equilibrium solution is required.",
    )

    FS_TOLERANCE = 1e-4
    F_BRACKET = (0.2, 20.0)
    DENOM_MIN = 0.05

    def __init__(self, *args, interslice_angle_deg: Optional[float] = None, **kwargs):
        """Accepts OrdinaryMethodOfSlices arguments plus interslice_angle_deg,
        the assumed interslice force inclination from horizontal (degrees).
        None (default) uses the slope face angle beta, per Corps practice.
        Note: the interactive run() re-prompts slope data and keeps the
        default slope-parallel assumption."""
        super().__init__(*args, **kwargs)
        self.interslice_angle_deg = interslice_angle_deg

    def analyze_circle(self, xc: float, yc: float, R: float,
                       num_slices: Optional[int] = None) -> dict:
        """
        Compute the Modified Swedish factor of safety for one trial circle.

        Builds the slices with the parent OMS analysis, then bisects the
        single force-equilibrium equation sum[Q_i(F, theta)] = 0 in F with
        theta fixed at the prescribed interslice inclination.

        Returns the parent dict with 'FS' replaced by the Modified Swedish
        value plus 'theta_deg', 'FS_oms', and 'converged' ('converged' is
        False when the root lies outside the F bracket and the bracket
        limit is reported); per-slice 'Q' and 'N_eff' reflect the solution.
        """
        result = super().analyze_circle(xc, yc, R, num_slices)
        if result['FS'] is None:
            return result

        slices = result['slices']
        FS_oms = result['FS']
        theta = math.radians(self.interslice_angle_deg
                             if self.interslice_angle_deg is not None
                             else self.beta_deg)

        alpha = np.array([math.radians(s['alpha_deg']) for s in slices])
        W = np.array([s['W'] for s in slices])
        u = np.array([s['u'] for s in slices])
        l = np.array([s['base_length'] for s in slices])
        c = np.array([s['c_base'] for s in slices])
        tan_phi = np.array([math.tan(math.radians(s['phi_base'])) for s in slices])

        shear_cap = c * l + np.maximum(0.0, W * np.cos(alpha) - u * l) * tan_phi

        def Q(F):
            # Slice interslice resultant Q_i at fixed theta -- USACE EM 1110-2-1902
            # (same resultant as Spencer 1967, but theta is prescribed not solved)
            denom = np.cos(alpha - theta) * (1.0 + tan_phi * np.tan(alpha - theta) / F)
            denom = np.maximum(denom, self.DENOM_MIN)
            return (W * np.sin(alpha) - shear_cap / F) / denom

        def residual(F):
            return float(np.sum(Q(F)))

        # residual increases with F: bisect for sum(Q) = 0
        lo, hi = self.F_BRACKET
        converged = True
        if residual(lo) >= 0:
            FS, converged = lo, False     # fails even at the bracket floor
        elif residual(hi) <= 0:
            FS, converged = hi, False     # stable beyond the bracket ceiling
        else:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if residual(mid) < 0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < self.FS_TOLERANCE:
                    break
            FS = 0.5 * (lo + hi)

        # Per-slice values at the solution
        Q_sol = Q(FS)
        N_eff = W * np.cos(alpha) + Q_sol * np.sin(alpha - theta) - u * l
        for i, s in enumerate(slices):
            s['Q'] = float(Q_sol[i])
            s['N_eff'] = float(N_eff[i])
            s['resisting'] = float(c[i] * l[i] + max(0.0, N_eff[i]) * tan_phi[i])
            s['driving'] = float(s['resisting'] / FS) if FS > 0 else 0.0

        result.update({
            'FS': FS,
            'theta_deg': math.degrees(theta),
            'FS_oms': FS_oms,
            'converged': converged,
            'sum_resisting': float(sum(s['resisting'] for s in slices)),
            'sum_driving': float(sum(s['driving'] for s in slices)),
        })
        return result

    def print_report(self, search_kwargs: Optional[dict] = None) -> dict:
        results = super().print_report(search_kwargs)
        crit = results.get('critical')
        if crit and crit.get('FS') is not None:
            status = "" if crit['converged'] else "  ** F OUTSIDE BRACKET — LIMIT REPORTED **"
            print(f"Modified Swedish solution: interslice inclination theta = "
                  f"{crit['theta_deg']:.2f} deg (slope-parallel default), "
                  f"FS = {crit['FS']:.3f}{status}")
            print(f"(seeded slice geometry from OMS, FS_OMS = {crit['FS_oms']:.3f})")
        return results


