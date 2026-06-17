"""Lateral earth pressure on walls and excavations.

Rankine/Coulomb active and passive pressures, surcharge line/distributed loads,
braced-excavation struts, log-spiral passive pressure, and tieback anchor
capacity.
"""
import math
import numpy as np
from typing import List, Dict, Tuple, Optional

from cli import print_header
from soil_properties import Stratums_and_SoilProps

__all__ = [
    "LineLoad",
    "DistributedLoad",
    "Strut",
    "LateralEarthPressure",
    "LogSpiralEarthPressure",
    "TiebackAnchorCapacity",
]


class LineLoad:
    def __init__(self, magnitude: float, distance: float):
        """
        Line load (point load).

        Args:
            magnitude: Load magnitude (kN/m)
            distance: Horizontal distance from wall (m)
        """
        self.magnitude = magnitude
        self.distance = distance

class DistributedLoad:
    def __init__(self, magnitude: float, start_distance: float, end_distance: float):
        """
        Distributed surcharge load.

        Args:
            magnitude: Load magnitude (kPa)
            start_distance: Start distance from wall (m)
            end_distance: End distance from wall (m)
        """
        self.magnitude = magnitude
        self.start_distance = start_distance
        self.end_distance = end_distance

class Strut:
    def __init__(self, depth: float, spacing: float = 1.0):
        """
        Strut/brace support.

        Args:
            depth: Depth from top of wall (m)
            spacing: Tributary spacing (m)
        """
        self.depth = depth
        self.spacing = spacing

class LateralEarthPressure:
    """Lateral earth pressure on walls and braced excavations.

    References:
    - Simple Ka/Kp = tan²(45∓φ/2)                : Rankine (1857)
    - c-φ inclined-backfill closed-form Ka/Kp     : Mazindrani & Ganjale (1997)
    - Coulomb trial-wedge active/passive thrust   : Coulomb (1776)
    - Surcharge line/strip horizontal stress      : Boussinesq (1885)
    - FHWA apparent-pressure envelope             : Sabatini, Pass & Bachus
      (1999), FHWA-IF-99-015
    - Braced-excavation apparent-pressure envelope: Peck (1969)
    """

    def __init__(self, soil_layers: List[Stratums_and_SoilProps], wall_height: float,
                 theory: str = 'rankine', line_loads: List[LineLoad] = None,
                 distributed_loads: List[DistributedLoad] = None,
                 struts: List[Strut] = None, wall_type: str = 'retaining'):
        """
        Initialize lateral earth pressure calculator.

        Args:
            soil_layers: List of soil layers from top to bottom
            wall_height: Total wall height (m)
            theory: 'rankine', 'coulomb', 'fhwa', or 'peck'
            line_loads: List of line loads
            distributed_loads: List of distributed loads
            struts: List of struts/braces
            wall_type: 'retaining' or 'braced'
        """
        self.soil_layers = soil_layers
        self.wall_height = wall_height
        self.theory = theory.lower()
        self.line_loads = line_loads if line_loads else []
        self.distributed_loads = distributed_loads if distributed_loads else []
        self.struts = struts if struts else []
        self.wall_type = wall_type
        self.excavation_depth = wall_height

    def calculate_rankine_ka_profile(self, boring_id: str, boring_data: dict, gamma: float, phi: float,
                                     alpha: float = 0) -> dict:
        """
        Calculate K_a (active earth pressure coefficient) for all depths in a boring
        for c-phi soil with vertical backface

        Parameters:
        boring_id: ID of the boring to analyze
        boring_data: Dictionary containing boring information
        gamma: unit weight of soil
        phi: internal friction angle (in radians)
        alpha: slope angle (in radians)

        Returns:
        Dictionary with depths and corresponding K_a values
        """
        if boring_id not in boring_data:
            raise ValueError(f"Boring ID {boring_id} not found in boring_data")

        boring = boring_data[boring_id]
        depths = boring['depths']
        cohesion_values = boring['cohesion']

        ka_values = []
        z_crit_values = []

        for i, depth in enumerate(depths):
            c = cohesion_values[i]
            gamma_z = gamma * depth

            # Handle case where depth is 0 or very small
            if gamma_z < 1e-6:
                ka_values.append(None)  # or use a default value
                continue

            cos_phi = np.cos(phi)
            cos_alpha = np.cos(alpha)
            sin_phi = np.sin(phi)

            # Term inside the square root
            sqrt_term = np.sqrt(
                4 * cos_alpha ** 2 * (cos_alpha ** 2 - cos_phi ** 2) +
                4 * (c / gamma_z) ** 2 * cos_phi ** 2 +
                8 * (c / gamma_z) * cos_alpha ** 2 * sin_phi * cos_phi
            )

            # Main calculation (Mazindrani & Ganjale, 1997): the trailing -1 is
            # applied outside the 1/cos^2(phi) factor.
            K_a = (1 / cos_phi ** 2) * (
                    2 * cos_alpha ** 2 + 2 * (c / gamma_z) * cos_phi * sin_phi -
                    sqrt_term
            ) - 1

            # Tension-zone clamp: above the critical depth z_crit the Rankine
            # active pressure is negative (tensile). Soil cannot sustain tension
            # across the wall interface, so a tension crack forms and the active
            # pressure is taken as zero. Clamp the coefficient to >= 0 to reflect
            # this rather than reporting a non-physical negative Ka.
            K_a = max(0.0, float(K_a))

            z_crit = ((2 * c) / gamma) * (np.sqrt((1 + np.sin(phi)) / (1 - np.sin(phi))))

            z_crit_values.append(z_crit)
            ka_values.append(K_a)

        return {
            'boring_id': boring_id,
            'depths': depths,
            'ka_values': ka_values,
            'cohesion': cohesion_values,
            'critical depth': z_crit_values
        }

    def calculate_rankine_ka_all_borings(self, boring_data: dict, gamma: float, phi: float, alpha: float = 0) -> dict:
        """
        Calculate K_a for all borings in the dataset

        Parameters:
        boring_data: Dictionary containing all boring information
        gamma: unit weight of soil
        phi: internal friction angle (in radians)
        alpha: slope angle (in radians)

        Returns:
        Dictionary with boring_id as keys and Ka profiles as values
        """
        results = {}

        for boring_id in boring_data.keys():
            results[boring_id] = self.calculate_rankine_ka_profile(
                boring_id, boring_data, gamma, phi, alpha
            )

        return results
    
    def calculate_rankine_kp_profile(self, boring_id: str, boring_data: dict, gamma: float, phi: float,
                                     alpha: float = 0) -> dict:
        """
        Calculate K_p (passive earth pressure coefficient) for all depths in a boring
        for c-phi soil with vertical backface

        Parameters:
        boring_id: ID of the boring to analyze
        boring_data: Dictionary containing boring information
        gamma: unit weight of soil
        phi: internal friction angle (in radians)
        alpha: slope angle (in radians)

        Returns:
        Dictionary with depths and corresponding K_p values (under the 'kp_values' key)
        """
        if boring_id not in boring_data:
            raise ValueError(f"Boring ID {boring_id} not found in boring_data")

        boring = boring_data[boring_id]
        depths = boring['depths']
        cohesion_values = boring['cohesion']

        kp_values = []
        z_crit_values = []

        for i, depth in enumerate(depths):
            c = cohesion_values[i]
            gamma_z = gamma * depth

            # Handle case where depth is 0 or very small
            if gamma_z < 1e-6:
                kp_values.append(None)  # or use a default value
                continue

            cos_phi = np.cos(phi)
            cos_alpha = np.cos(alpha)
            sin_phi = np.sin(phi)

            # Term inside the square root
            sqrt_term = np.sqrt(
                4 * cos_alpha ** 2 * (cos_alpha ** 2 - cos_phi ** 2) +
                4 * (c / gamma_z) ** 2 * cos_phi ** 2 +
                8 * (c / gamma_z) * cos_alpha ** 2 * sin_phi * cos_phi
            )

            # Rankine passive coefficient (Mazindrani & Ganjale, 1997, closed form
            # for a c-phi soil with inclined backfill). It is identical to the active
            # Ka expression except the square-root term is ADDED rather than
            # subtracted -- it is NOT 1/Ka, which only holds for c = 0. With
            # c = 0, alpha = 0 this reduces to the classic Kp = (1+sinphi)/(1-sinphi).
            K_p = (1 / cos_phi ** 2) * (
                    2 * cos_alpha ** 2 + 2 * (c / gamma_z) * cos_phi * sin_phi +
                    sqrt_term
            ) - 1

            z_crit = ((2 * c) / gamma) * (np.sqrt((1 + np.sin(phi)) / (1 - np.sin(phi))))

            z_crit_values.append(z_crit)
            kp_values.append(K_p)

        return {
            'boring_id': boring_id,
            'depths': depths,
            'kp_values': kp_values,
            'cohesion': cohesion_values,
            'critical depth': z_crit_values
        }
    def calculate_rankine_kp_all_borings(self, boring_data: dict, gamma: float, phi: float, alpha: float = 0) -> dict:
        """
        Calculate K_p for all borings in the dataset

        Parameters:
        boring_data: Dictionary containing all boring information
        gamma: unit weight of soil
        phi: internal friction angle (in radians)
        alpha: slope angle (in radians)

        Returns:
        Dictionary with boring_id as keys and Kp profiles as values
        """
        results = {}

        for boring_id in boring_data.keys():
            results[boring_id] = self.calculate_rankine_kp_profile(
                boring_id, boring_data, gamma, phi, alpha
            )

        return results

    @staticmethod
    def calculate_rankine_ka(phi_deg: float) -> float:
        """
        Cohesionless Rankine active earth pressure coefficient for a vertical
        wall with horizontal backfill: Ka = tan²(45 - phi/2). -- Rankine (1857)

        Args:
            phi_deg: internal friction angle (degrees)
        """
        return math.tan(math.radians(45.0 - phi_deg / 2.0)) ** 2  # Rankine (1857)

    @staticmethod
    def calculate_rankine_kp(phi_deg: float) -> float:
        """
        Cohesionless Rankine passive earth pressure coefficient for a vertical
        wall with horizontal backfill: Kp = tan²(45 + phi/2) = 1 / Ka. -- Rankine (1857)

        Args:
            phi_deg: internal friction angle (degrees)
        """
        return math.tan(math.radians(45.0 + phi_deg / 2.0)) ** 2  # Rankine (1857)

    @staticmethod
    def _interpolate_critical_wedge(trials: List[dict], force_key: str,
                                    kind: str) -> Tuple[float, float, dict, List[str]]:
        """
        Find the critical trial wedge by quadratic interpolation across trials.

        kind='max' selects the wedge with the largest force (active case);
        kind='min' selects the smallest (passive case). Trials with a near-zero
        denominator or non-physical force (negative or non-finite) are dropped
        before fitting. If the interpolated vertex falls outside the surviving
        trial theta range, or the parabola has the wrong concavity, the result
        falls back to the trial extreme.

        Returns (theta_crit_deg, force_crit, quadratic_fit_dict, warnings).
        """
        assert kind in ('max', 'min')
        warnings: List[str] = []

        valid = [t for t in trials
                 if math.isfinite(t[force_key]) and t[force_key] > 0
                 and t[force_key] < 1e12]
        if len(valid) < len(trials):
            warnings.append(
                f"Dropped {len(trials) - len(valid)} trial(s) with non-physical "
                f"{force_key} (singular denominator or out of range)."
            )

        thetas_valid = np.array([t['theta_deg'] for t in valid])
        forces_valid = np.array([t[force_key] for t in valid])

        extreme_idx = (int(np.argmax(forces_valid)) if kind == 'max'
                       else int(np.argmin(forces_valid)))
        extreme_theta = float(thetas_valid[extreme_idx])
        extreme_force = float(forces_valid[extreme_idx])

        if len(valid) < 3:
            warnings.append("Fewer than 3 valid trials — skipping quadratic fit; "
                            "reporting the extreme trial directly.")
            fit = {'a': float('nan'), 'b': float('nan'), 'c': float('nan')}
            return extreme_theta, extreme_force, fit, warnings

        a, b, c_const = np.polyfit(thetas_valid, forces_valid, 2)
        fit = {'a': float(a), 'b': float(b), 'c': float(c_const)}

        concavity_ok = (a < 0) if kind == 'max' else (a > 0)
        if not concavity_ok:
            warnings.append(
                "Quadratic concavity does not bracket a true "
                f"{'maximum' if kind == 'max' else 'minimum'}; "
                "falling back to the extreme trial."
            )
            return extreme_theta, extreme_force, fit, warnings

        theta_crit = float(-b / (2.0 * a))
        if not (thetas_valid.min() <= theta_crit <= thetas_valid.max()):
            warnings.append(
                f"Interpolated vertex theta={theta_crit:.2f} deg falls outside the "
                f"valid trial range [{thetas_valid.min():.2f}, {thetas_valid.max():.2f}]; "
                "falling back to the extreme trial."
            )
            return extreme_theta, extreme_force, fit, warnings

        force_crit = float(a * theta_crit ** 2 + b * theta_crit + c_const)
        return theta_crit, force_crit, fit, warnings

    def _wedge_geometry(self, H: float, theta_rad: float,
                        alpha_rad: float, beta_rad: float) -> Tuple[float, float, float, float]:
        """
        Compute trial-wedge geometry for a battered wall with sloped backfill.

        Coordinate frame: wall heel at origin; +x into backfill; +y up.
        Wall back runs from (0, 0) to (-H * tan alpha, H), so positive alpha
        leans the wall AWAY from the backfill at the top. Backfill rises from
        the top of the wall at angle beta from horizontal. The failure plane
        leaves the heel at angle theta from horizontal.

        Returns (x_top, y_top, area, L_failure) where (x_top, y_top) is the
        intersection of the failure plane with the backfill surface.
        """
        tan_a = math.tan(alpha_rad)
        tan_b = math.tan(beta_rad)
        tan_t = math.tan(theta_rad)

        denom = tan_t - tan_b
        if denom <= 0:
            raise ValueError(
                f"Failure plane angle theta={math.degrees(theta_rad):.2f} deg must exceed "
                f"backfill slope beta={math.degrees(beta_rad):.2f} deg"
            )

        x_top = H * (1.0 + tan_a * tan_b) / denom
        y_top = x_top * tan_t

        # Shoelace area for vertices (0,0), (-H*tan_a, H), (x_top, y_top).
        area = 0.5 * abs(H * (x_top + tan_a * y_top))
        L_failure = math.hypot(x_top, y_top)

        return x_top, y_top, area, L_failure

    def calculate_coulomb_active_wedge(self, wall_height: float, gamma: float,
                                       phi: float, c: float = 0.0,
                                       delta: Optional[float] = None,
                                       wall_batter_deg: float = 0.0,
                                       backfill_slope_deg: float = 0.0,
                                       gwt_depth: Optional[float] = None,
                                       gamma_sat: Optional[float] = None,
                                       gamma_w: float = 62.4) -> dict:
        """
        Compute the active earth thrust using a trial-wedge force-polygon method.

        Geometry (see _wedge_geometry for the full coordinate convention):
          - Vertical retained height H.
          - wall_batter_deg (alpha): wall-back angle from vertical;
              positive => wall leans away from backfill at the top.
          - backfill_slope_deg (beta): backfill angle from horizontal;
              positive => rising backfill.

        Five trial failure surfaces are rotated through the soil starting from
        the Rankine angle theta0 = 45 + phi/2 (measured CCW from horizontal at
        the heel) at offsets -10, -5, 0, +5, +10 degrees.

        Forces on the wedge (per linear foot of wall):
            W   : self-weight; below the water table the soil contributes
                  gamma_sat (TOTAL unit weight, not buoyant), so
                  W = gamma * A_above_wt + gamma_sat * A_below_wt        [down]
            C   : cohesion along failure plane, c * L                    [up-slope]
            R   : effective reaction on failure plane, inclined phi from the
                  failure-plane normal on the up-slope side
                  (direction known, magnitude unknown)
            Pa  : effective reaction from wall on wedge, inclined delta above the
                  wall's outward normal (so at angle alpha + delta from horizontal)
                  (direction known, magnitude unknown)
            U_w : hydrostatic water force on the wall-face boundary of the wedge,
                  perpendicular to the wall, pointing INTO the wedge,
                  magnitude 0.5 * gamma_w * h_w^2 / cos(alpha)
            U_f : hydrostatic water force on the failure-plane boundary of the
                  wedge, perpendicular to that plane, pointing INTO the wedge,
                  magnitude 0.5 * gamma_w * h_w^2 / sin(theta)
          where h_w = max(0, H - gwt_depth) is the water column at the heel.

        Closing the polygon (x- and y-equilibrium) yields, in closed form:
            Pa = [W sin(theta - phi) - C cos(phi)
                  + U_f sin(phi) - U_w cos(theta - phi - alpha)]
                 / cos(theta - phi - delta - alpha)

        As theta varies, Pa(theta) traces a curve whose peak is the critical
        active wedge (largest force the wall must resist). A quadratic is fit
        through the 5 trial points and the vertex (dPa/dtheta = 0) is taken as
        the interpolated critical wedge.

        Pa is the EFFECTIVE soil thrust on the wall. The hydrostatic water
        thrust on the wall, 0.5 * gamma_w * h_w^2 (horizontal component), is
        reported separately and must be added to Pa for total design force.

        Args:
            wall_height:        H, vertical retained height
            gamma:              moist soil unit weight (above water table)
            phi:                internal friction angle (degrees)
            c:                  cohesion on failure plane
            delta:              wall friction angle (degrees); default (2/3)*phi
            wall_batter_deg:    alpha (degrees), default 0 (vertical wall)
            backfill_slope_deg: beta (degrees), default 0 (horizontal backfill)
            gwt_depth:          depth from top of wall to water table.
                                None or >= wall_height disables groundwater effects.
            gamma_sat:          saturated unit weight (required if water table is
                                within the wall, i.e. gwt_depth < wall_height)
            gamma_w:            unit weight of water; default 62.4 pcf
                                (use 9.81 kN/m^3 for SI)

        Returns:
            Dict with each trial's geometry/forces, the initial Rankine angle,
            the interpolated critical wedge angle and Pa, plus the input geometry
            and groundwater terms for traceability.
        """
        H = wall_height
        phi_rad = math.radians(phi)
        if delta is None:
            delta = (2.0 / 3.0) * phi
        delta_rad = math.radians(delta)
        alpha_rad = math.radians(wall_batter_deg)
        beta_rad = math.radians(backfill_slope_deg)

        has_water = gwt_depth is not None and gwt_depth < H
        if has_water:
            if gwt_depth < 0:
                raise ValueError("gwt_depth must be >= 0 (water table above top of wall not supported)")
            if gamma_sat is None:
                raise ValueError("gamma_sat is required when gwt_depth < wall_height")
            h_w = H - gwt_depth
        else:
            h_w = 0.0

        theta0_rad = math.radians(45.0) + phi_rad / 2.0

        trials = []
        for offset_deg in (-10, -5, 0, 5, 10):
            theta_rad = theta0_rad + math.radians(offset_deg)
            x_top, y_top, area, L = self._wedge_geometry(H, theta_rad, alpha_rad, beta_rad)

            if has_water:
                # Below-WT sub-triangle vertices: heel (0,0), wall@WT (-h_w tan a, h_w),
                # failure@WT (h_w / tan theta, h_w). Independent of backfill slope.
                area_below = 0.5 * h_w ** 2 * (math.tan(alpha_rad) + 1.0 / math.tan(theta_rad))
                area_above = area - area_below
                W = gamma * area_above + gamma_sat * area_below
                U_w = 0.5 * gamma_w * h_w ** 2 / math.cos(alpha_rad)
                U_f = 0.5 * gamma_w * h_w ** 2 / math.sin(theta_rad)
            else:
                area_below = 0.0
                area_above = area
                W = gamma * area
                U_w = 0.0
                U_f = 0.0

            Cf = c * L

            # Active thrust Pa from force-polygon closure -- Coulomb (1776)
            num = (W * math.sin(theta_rad - phi_rad)
                   - Cf * math.cos(phi_rad)
                   + U_f * math.sin(phi_rad)
                   - U_w * math.cos(theta_rad - phi_rad - alpha_rad))
            den = math.cos(theta_rad - phi_rad - delta_rad - alpha_rad)
            Pa = num / den if abs(den) > 1e-9 else float('inf')

            # R from x-equilibrium:
            # R sin(theta - phi) = Pa cos(alpha + delta) + Cf cos(theta)
            #                      + U_w cos(alpha) - U_f sin(theta)
            sin_tp = math.sin(theta_rad - phi_rad)
            R = ((Pa * math.cos(alpha_rad + delta_rad)
                  + Cf * math.cos(theta_rad)
                  + U_w * math.cos(alpha_rad)
                  - U_f * math.sin(theta_rad)) / sin_tp
                 if sin_tp != 0 and math.isfinite(Pa) else float('inf'))

            trials.append({
                'offset_deg': offset_deg,
                'theta_deg': math.degrees(theta_rad),
                'L_failure': L,
                'wedge_area': area,
                'wedge_area_below_wt': area_below,
                'wedge_weight': W,
                'cohesion_force': Cf,
                'U_wall': U_w,
                'U_failure': U_f,
                'R': R,
                'Pa': Pa,
            })

        theta_crit_deg, pa_crit, fit, warns = self._interpolate_critical_wedge(
            trials, force_key='Pa', kind='max')

        # Horizontal water thrust on wall is independent of the trial wedge.
        P_water_horizontal = 0.5 * gamma_w * h_w ** 2 if has_water else 0.0
        Pa_h_effective = (pa_crit * math.cos(alpha_rad + delta_rad)
                          if pa_crit is not None and math.isfinite(pa_crit) else None)
        Pa_h_total = (Pa_h_effective + P_water_horizontal
                      if Pa_h_effective is not None else None)

        return {
            'trials': trials,
            'theta0_deg': math.degrees(theta0_rad),
            'theta_critical_deg': theta_crit_deg,
            'Pa_critical': pa_crit,
            'Pa_h_effective': Pa_h_effective,
            'P_water_on_wall_horizontal': P_water_horizontal,
            'Pa_h_total': Pa_h_total,
            'delta_deg': delta,
            'wall_batter_deg': wall_batter_deg,
            'backfill_slope_deg': backfill_slope_deg,
            'gwt_depth': gwt_depth,
            'gamma_sat': gamma_sat,
            'gamma_w': gamma_w,
            'h_w': h_w,
            'quadratic_fit': fit,
            'warnings': warns,
        }

    def calculate_coulomb_passive_wedge(self, wall_height: float, gamma: float,
                                        phi: float, c: float = 0.0,
                                        delta: Optional[float] = None,
                                        wall_batter_deg: float = 0.0,
                                        backfill_slope_deg: float = 0.0,
                                        gwt_depth: Optional[float] = None,
                                        gamma_sat: Optional[float] = None,
                                        gamma_w: float = 62.4) -> dict:
        """
        Compute the passive earth thrust using a trial-wedge force-polygon method.

        Geometry conventions match calculate_coulomb_active_wedge.

        For passive failure the wedge slides UP the failure plane (away from the
        wall), so friction on the failure plane and on the wall both reverse
        direction relative to the active case. The reaction R is now inclined phi
        from the failure-plane normal on the DOWN-slope side, and Pp is inclined
        delta BELOW the wall's outward normal (at angle alpha - delta from
        horizontal). Cohesion still opposes wedge motion, so it now points
        down-slope (and adds to the resisting force).

        Trial failure surfaces are rotated through the soil starting from the
        Rankine passive angle theta0 = 45 - phi/2, at offsets -10, -5, 0, +5, +10
        degrees.

        Groundwater (see calculate_coulomb_active_wedge for the geometry of the
        wedge force system):
            W   = gamma * A_above_wt + gamma_sat * A_below_wt (total weight)
            U_w = 0.5 * gamma_w * h_w^2 / cos(alpha), perpendicular to wall
            U_f = 0.5 * gamma_w * h_w^2 / sin(theta), perpendicular to failure
                  plane (both pointing INTO the wedge)
        with h_w = max(0, H - gwt_depth). The polygon then closes for:
            Pp = [W sin(theta + phi) + C cos(phi)
                  - U_f sin(phi) - U_w cos(theta + phi - alpha)]
                 / cos(theta + phi + delta - alpha)

        The critical passive wedge MINIMISES Pp (smallest force the wall can
        mobilise to resist motion). A quadratic is fit through the 5 trial
        points; the vertex of the upward-opening parabola is the interpolated
        critical wedge.

        Pp is the EFFECTIVE soil reaction. The horizontal water thrust on the
        wall, 0.5 * gamma_w * h_w^2, is reported separately and adds to the
        total resistance.

        Returns:
            Dict with each trial's geometry/forces, theta0, theta_critical, the
            critical (effective) Pp, the horizontal water thrust, and the input
            geometry for traceability.
        """
        H = wall_height
        phi_rad = math.radians(phi)
        if delta is None:
            delta = (2.0 / 3.0) * phi
        delta_rad = math.radians(delta)
        alpha_rad = math.radians(wall_batter_deg)
        beta_rad = math.radians(backfill_slope_deg)

        has_water = gwt_depth is not None and gwt_depth < H
        if has_water:
            if gwt_depth < 0:
                raise ValueError("gwt_depth must be >= 0 (water table above top of wall not supported)")
            if gamma_sat is None:
                raise ValueError("gamma_sat is required when gwt_depth < wall_height")
            h_w = H - gwt_depth
        else:
            h_w = 0.0

        theta0_rad = math.radians(45.0) - phi_rad / 2.0

        trials = []
        for offset_deg in (-10, -5, 0, 5, 10):
            theta_rad = theta0_rad + math.radians(offset_deg)
            x_top, y_top, area, L = self._wedge_geometry(H, theta_rad, alpha_rad, beta_rad)

            if has_water:
                area_below = 0.5 * h_w ** 2 * (math.tan(alpha_rad) + 1.0 / math.tan(theta_rad))
                area_above = area - area_below
                W = gamma * area_above + gamma_sat * area_below
                U_w = 0.5 * gamma_w * h_w ** 2 / math.cos(alpha_rad)
                U_f = 0.5 * gamma_w * h_w ** 2 / math.sin(theta_rad)
            else:
                area_below = 0.0
                area_above = area
                W = gamma * area
                U_w = 0.0
                U_f = 0.0

            Cf = c * L

            # Passive thrust Pp from force-polygon closure -- Coulomb (1776)
            num = (W * math.sin(theta_rad + phi_rad)
                   + Cf * math.cos(phi_rad)
                   - U_f * math.sin(phi_rad)
                   - U_w * math.cos(theta_rad + phi_rad - alpha_rad))
            den = math.cos(theta_rad + phi_rad + delta_rad - alpha_rad)
            Pp = num / den if abs(den) > 1e-9 else float('inf')

            # R from x-equilibrium:
            # R sin(theta + phi) = Pp cos(alpha - delta) - Cf cos(theta)
            #                      + U_w cos(alpha) - U_f sin(theta)
            sin_tp = math.sin(theta_rad + phi_rad)
            R = ((Pp * math.cos(alpha_rad - delta_rad)
                  - Cf * math.cos(theta_rad)
                  + U_w * math.cos(alpha_rad)
                  - U_f * math.sin(theta_rad)) / sin_tp
                 if sin_tp != 0 and math.isfinite(Pp) else float('inf'))

            trials.append({
                'offset_deg': offset_deg,
                'theta_deg': math.degrees(theta_rad),
                'L_failure': L,
                'wedge_area': area,
                'wedge_area_below_wt': area_below,
                'wedge_weight': W,
                'cohesion_force': Cf,
                'U_wall': U_w,
                'U_failure': U_f,
                'R': R,
                'Pp': Pp,
            })

        theta_crit_deg, pp_crit, fit, warns = self._interpolate_critical_wedge(
            trials, force_key='Pp', kind='min')

        P_water_horizontal = 0.5 * gamma_w * h_w ** 2 if has_water else 0.0
        Pp_h_effective = (pp_crit * math.cos(alpha_rad - delta_rad)
                          if pp_crit is not None and math.isfinite(pp_crit) else None)
        Pp_h_total = (Pp_h_effective + P_water_horizontal
                      if Pp_h_effective is not None else None)

        return {
            'trials': trials,
            'theta0_deg': math.degrees(theta0_rad),
            'theta_critical_deg': theta_crit_deg,
            'Pp_critical': pp_crit,
            'Pp_h_effective': Pp_h_effective,
            'P_water_on_wall_horizontal': P_water_horizontal,
            'Pp_h_total': Pp_h_total,
            'delta_deg': delta,
            'wall_batter_deg': wall_batter_deg,
            'backfill_slope_deg': backfill_slope_deg,
            'gwt_depth': gwt_depth,
            'gamma_sat': gamma_sat,
            'gamma_w': gamma_w,
            'h_w': h_w,
            'quadratic_fit': fit,
            'warnings': warns,
        }

    def calculate_fhwa_envelope(self, depth: float, soil_type: str = 'sand') -> float:
        """Calculate FHWA apparent earth pressure envelope.
        -- Sabatini, Pass & Bachus (1999), FHWA-IF-99-015."""
        H = self.excavation_depth

        if soil_type == 'sand':
            gamma = self.get_average_unit_weight()
            phi = self.get_average_friction_angle()
            Ka = self.calculate_rankine_ka(phi)

            if depth <= 0.25 * H:
                pressure = 0.65 * Ka * gamma * H * (depth / (0.25 * H))
            else:
                pressure = 0.65 * Ka * gamma * H
        else:  # clay
            gamma = self.get_average_unit_weight()
            c = self.get_average_cohesion()
            pressure = max(0, gamma * H - 4 * c)

        return pressure

    def calculate_peck_envelope(self, depth: float, soil_type: str = 'sand') -> float:
        """Calculate Peck's apparent earth pressure envelope. -- Peck (1969)."""
        H = self.excavation_depth
        gamma = self.get_average_unit_weight()

        if soil_type == 'sand':
            Ka = 0.65 * self.calculate_rankine_ka(self.get_average_friction_angle())
            pressure = Ka * gamma * H
        else:  # clay
            c = self.get_average_cohesion()
            m = min(1.0, 4 / (self.excavation_depth / (2 * c / gamma)))
            pressure = gamma * H * m

        return pressure

    def get_average_unit_weight(self) -> float:
        """Get weighted average unit weight."""
        if not self.soil_layers:
            return 18.0
        total_depth = sum(layer.thickness for layer in self.soil_layers)
        weighted_sum = sum(layer.unit_weight * layer.thickness
                           for layer in self.soil_layers)
        return weighted_sum / total_depth

    def get_average_friction_angle(self) -> float:
        """Get weighted average friction angle."""
        if not self.soil_layers:
            return 30.0
        total_depth = sum(layer.thickness for layer in self.soil_layers)
        weighted_sum = sum(layer.phi * layer.thickness
                           for layer in self.soil_layers)
        return weighted_sum / total_depth

    def get_average_cohesion(self) -> float:
        """Get weighted average cohesion."""
        if not self.soil_layers:
            return 0.0
        total_depth = sum(layer.thickness for layer in self.soil_layers)
        weighted_sum = sum(layer.cohesion * layer.thickness
                           for layer in self.soil_layers)
        return weighted_sum / total_depth

    def boussinesq_line_load(self, load: float, distance: float, depth: float) -> float:
        """Calculate horizontal stress from line load using Boussinesq theory.
        -- Boussinesq (1885)."""
        if depth <= 0:
            return 0

        Q = load
        x = distance
        z = depth

        r_squared = x ** 2 + z ** 2
        sigma_h = (2 * Q * x ** 2 * z) / (np.pi * r_squared ** 2)

        return sigma_h

    def boussinesq_distributed_load(self, load: float, start_dist: float,
                                    end_dist: float, depth: float) -> float:
        """Calculate horizontal stress from distributed load using Boussinesq theory.
        -- Boussinesq (1885)."""
        if depth <= 0:
            return 0

        q = load
        z = depth

        beta1 = np.arctan2(start_dist, z)
        beta2 = np.arctan2(end_dist, z)

        sigma_h = (q / np.pi) * (beta2 - beta1 +
                                 0.5 * (np.sin(2 * beta2) - np.sin(2 * beta1)))

        return sigma_h

    def calculate_pressure_profile(self, side: str = 'active',
                                   num_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate lateral earth pressure profile.

        Args:
            side: 'active' or 'passive'
            num_points: Number of points in profile

        Returns:
            Tuple of (depths, pressures) arrays
        """
        depths = np.linspace(0, self.wall_height, num_points)
        pressures = np.zeros(num_points)

        for i, depth in enumerate(depths):
            pressure = 0

            if self.theory == 'fhwa':
                pressure = self.calculate_fhwa_envelope(depth, 'sand')
            elif self.theory == 'peck':
                pressure = self.calculate_peck_envelope(depth, 'sand')
            else:
                # Rankine or Coulomb
                cumulative_depth = 0
                sigma_v = 0

                for layer in self.soil_layers:
                    if depth > cumulative_depth and depth <= cumulative_depth + layer.thickness:
                        depth_in_layer = depth - cumulative_depth
                        sigma_v += layer.unit_weight * depth_in_layer

                        # Coulomb is now computed as a total-thrust trial-wedge analysis
                        # via calculate_coulomb_active_wedge(); the per-layer K profile
                        # uses Rankine.
                        if side == 'active':
                            K = self.calculate_rankine_ka(layer.phi)
                        else:
                            K = self.calculate_rankine_kp(layer.phi)

                        pressure = K * sigma_v - 2 * layer.cohesion * np.sqrt(K)
                        break
                    elif depth > cumulative_depth + layer.thickness:
                        sigma_v += layer.unit_weight * layer.thickness
                        cumulative_depth += layer.thickness

            # Add surcharge from line loads
            for line_load in self.line_loads:
                pressure += self.boussinesq_line_load(
                    line_load.magnitude, line_load.distance, depth)

            # Add surcharge from distributed loads
            for dist_load in self.distributed_loads:
                pressure += self.boussinesq_distributed_load(
                    dist_load.magnitude, dist_load.start_distance,
                    dist_load.end_distance, depth)

            pressures[i] = max(0, pressure)

        return depths, pressures

    def calculate_strut_reactions(self, depths: np.ndarray,
                                  pressures: np.ndarray) -> List[Dict]:
        """
        Calculate reactions at strut locations.

        Args:
            depths: Depth array from pressure profile
            pressures: Pressure array from pressure profile

        Returns:
            List of dicts with 'depth' and 'reaction' keys
        """
        reactions = []

        sorted_struts = sorted(self.struts, key=lambda s: s.depth)

        for i, strut in enumerate(sorted_struts):
            strut_depth = strut.depth
            spacing = strut.spacing

            # Interpolate pressure at strut depth
            pressure_at_strut = np.interp(strut_depth, depths, pressures)

            # Calculate tributary height
            if i == 0:
                if len(sorted_struts) > 1:
                    tributary_height = ((sorted_struts[1].depth - strut_depth) / 2 +
                                        strut_depth)
                else:
                    tributary_height = self.wall_height
            elif i == len(sorted_struts) - 1:
                tributary_height = ((strut_depth - sorted_struts[i - 1].depth) / 2 +
                                    (self.wall_height - strut_depth))
            else:
                tributary_height = ((strut_depth - sorted_struts[i - 1].depth) / 2 +
                                    (sorted_struts[i + 1].depth - strut_depth) / 2)

            # Calculate average pressure over tributary area
            start_depth = max(0, strut_depth - tributary_height / 2)
            end_depth = min(self.wall_height, strut_depth + tributary_height / 2)

            mask = (depths >= start_depth) & (depths <= end_depth)
            avg_pressure = np.mean(pressures[mask]) if np.any(mask) else 0

            reaction = avg_pressure * tributary_height * spacing

            reactions.append({
                'depth': strut_depth,
                'reaction': reaction
            })

        return reactions

    def calculate_shear_moment(self, depths: np.ndarray, pressures: np.ndarray,
                               strut_reactions: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate shear and moment diagrams.

        Args:
            depths: Depth array from pressure profile
            pressures: Pressure array from pressure profile
            strut_reactions: List of strut reactions

        Returns:
            Tuple of (shear, moment) arrays
        """
        num_points = len(depths)
        shear = np.zeros(num_points)
        moment = np.zeros(num_points)

        dz = self.wall_height / (num_points - 1)

        for i in range(num_points):
            depth = depths[i]
            pressure = pressures[i]

            # Check for strut at this depth
            strut_at_depth = None
            for strut_reaction in strut_reactions:
                if abs(strut_reaction['depth'] - depth) < dz / 2:
                    strut_at_depth = strut_reaction
                    break

            # Calculate incremental load
            if i > 0:
                avg_pressure = (pressures[i - 1] + pressure) / 2
                incremental_load = avg_pressure * dz

                shear[i] = shear[i - 1] + incremental_load
                moment[i] = moment[i - 1] + shear[i - 1] * dz + incremental_load * dz / 2

            # Apply strut reaction
            if strut_at_depth:
                shear[i] -= strut_at_depth['reaction']

        return shear, moment

class LogSpiralEarthPressure:

    """
    Passive earth pressure via a log-spiral failure surface.

    Geometry (passive case, vertical wall, horizontal ground):
      - Top of wall at A=(0, 0) (ground level); bottom at B=(0, -H).
      - Soil in +x. The Rankine line through A is rotated (45 - phi/2)
        clockwise from horizontal — into the soil it has direction
        (cos α, -sin α), α = 45° - phi/2. The trial spiral centers are
        placed on the OPPOSITE side of A (above ground, behind the wall),
        i.e. at parameter d along direction (-cos α, sin α):
            O = (-d cos α, d sin α),  d >= 0.
      - Trials start at d = 0.10*H and step outward by 0.05*H per trial,
        moving O further away from the wall along that line, out to a
        maximum of d = 3.0*H (default num_trials = 59).
      - The spiral passes through B and is extended CCW until it intersects
        the Rankine line at R, on the soil side of O. The wedge is closed by
        the vertical line from R up to the ground at D=(x_R, 0), then back
        along the ground to A.

    Forces on the wedge (per unit wall length):
      Pp : passive thrust on the wall face, inclined δ BELOW horizontal,
           resultant applied H/3 above the wall bottom (triangular soil
           pressure assumption).
      W  : self-weight γ * Area, applied at the wedge centroid.
      PR : Rankine ACTIVE thrust on the vertical RD line (height h = |y_R|):
             PR = 0.5 γ h² Ka + q h Ka - 2 c h sqrt(Ka),
             Ka = (1-sinφ)/(1+sinφ);
           horizontal, acting on the wedge toward the wall, at the centroid
           of the active pressure distribution.
      C  : cohesion along the spiral surface (closed-form moment about O:
           M_c = -c (r_R² - r_B²) / (2 tan φ); degenerates to -c r² Δθ for
           φ → 0).
      Q  : surcharge q on the ground surface from x=0 to x=x_R, at midspan.
      Normal + Mohr-Coulomb friction on the spiral surface have a resultant
      passing through O (log-spiral property), contributing zero moment.

    Moment equilibrium about O (CCW positive) solves Pp directly. The
    critical wedge MINIMISES Pp across trials; a quadratic fit interpolates
    the minimum (falling back to the smallest trial Pp if the fit isn't
    upward-opening or the vertex falls outside the trial range).

    References:
    - Log-spiral passive failure surface  : Terzaghi (1943)
    - Passive pressure coefficients basis : Caquot & Kérisel (1948)
    - Rankine active thrust PR on the RD boundary, Ka = (1-sinφ)/(1+sinφ)
                                           : Rankine (1857)
    """


    def __init__(self,
                 wall_height: float,
                 gamma: float,
                 phi: float,
                 cohesion: float = 0.0,
                 wall_friction_delta: Optional[float] = None,
                 surcharge: float = 0.0,
                 num_trials: int = 59,
                 d_init_frac: float = 0.10,
                 d_step_frac: float = 0.05,
                 spiral_segments: int = 60):
        """
        Args:
            wall_height: H (ft or m)
            gamma: soil unit weight (pcf or kN/m³)
            phi: internal friction angle (degrees)
            cohesion: c (psf or kPa)
            wall_friction_delta: δ (degrees); default = (2/3) phi
            surcharge: q on ground surface (psf or kPa)
            num_trials: number of trial wedges
            d_init_frac: first trial d as fraction of H (default 0.10).
                d is measured along the Rankine line in the direction
                opposite the soil (above ground, behind the wall).
            d_step_frac: increment between trials as fraction of H (default 0.05).
                Each step moves O further away from the wall along that line.
            spiral_segments: spiral discretisation for area/centroid
        """
        self.H = wall_height
        self.gamma = gamma
        self.phi = phi
        self.c = cohesion
        self.delta = wall_friction_delta if wall_friction_delta is not None else (2.0/3.0) * phi
        self.q = surcharge
        self.num_trials = num_trials
        self.d_init = d_init_frac * wall_height
        self.d_step = d_step_frac * wall_height
        self.spiral_segments = spiral_segments

        self.phi_rad = math.radians(phi)
        self.delta_rad = math.radians(self.delta)
        self.alpha_rad = math.radians(45.0) - self.phi_rad / 2.0
        self.Ka = (1.0 - math.sin(self.phi_rad)) / (1.0 + math.sin(self.phi_rad))

    def _passive_trial(self, d: float) -> dict:
        """Compute Pp for one trial wedge with spiral center O at parameter d on Rankine line."""
        H = self.H
        phi_rad = self.phi_rad
        delta_rad = self.delta_rad
        alpha = self.alpha_rad
        gamma = self.gamma
        c = self.c
        q = self.q

        cos_a = math.cos(alpha)
        sin_a = math.sin(alpha)

        # Spiral center on Rankine line, OPPOSITE direction from the soil
        # (above ground, behind the wall). Each trial steps O further away.
        Ox = -d * cos_a
        Oy = d * sin_a

        # Radius and angle from O to wall bottom B = (0, -H)
        dx0 = -Ox
        dy0 = -H - Oy
        r_start = math.hypot(dx0, dy0)
        theta_start = math.atan2(dy0, dx0)

        # Rankine line crosses A and continues into the soil on the far side
        # of O at polar angle theta = -alpha (from O). Reach it CCW from B.
        theta_R = -alpha
        delta_theta = theta_R - theta_start
        if delta_theta <= 0:
            delta_theta += 2.0 * math.pi

        # Intersection point R lies along the Rankine direction at parameter
        # t_R = r_R - d from A (since O is at -d along the Rankine line).

        # Log-spiral radius growth r = r0·e^(Δθ·tanφ) -- Terzaghi (1943)
        tan_phi = math.tan(phi_rad)
        if abs(tan_phi) < 1e-9:
            r_R = r_start
        else:
            r_R = r_start * math.exp(delta_theta * tan_phi)

        # With O at -d along the Rankine line, R = O + r_R*(cos α, -sin α),
        # which lies at parameter t_R = r_R - d from A along the soil side.
        t_R = r_R - d
        x_R = t_R * cos_a
        y_R = -t_R * sin_a
        h = -y_R   # height of Rankine zone (y_R is negative below ground)

        # Discretise spiral from B to R; build closed wedge polygon CCW:
        #   A=(0,0) -> B=(0,-H) -> spiral arc -> R=(x_R,y_R) -> D=(x_R,0) -> A
        N = self.spiral_segments
        spiral_pts = []
        for i in range(N + 1):
            th = theta_start + delta_theta * (i / N)
            r_i = r_start if abs(tan_phi) < 1e-9 else r_start * math.exp((th - theta_start) * tan_phi)
            spiral_pts.append((Ox + r_i * math.cos(th), Oy + r_i * math.sin(th)))

        poly = [(0.0, 0.0)]
        poly.extend(spiral_pts)   # spiral_pts[0] ≈ B, spiral_pts[-1] = R
        poly.append((x_R, 0.0))   # D

        # Shoelace area + centroid
        cross_sum = 0.0
        cx_num = 0.0
        cy_num = 0.0
        n_poly = len(poly)
        for i in range(n_poly):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n_poly]
            cross = x1 * y2 - x2 * y1
            cross_sum += cross
            cx_num += (x1 + x2) * cross
            cy_num += (y1 + y2) * cross
        area_signed = cross_sum / 2.0
        if abs(area_signed) < 1e-12:
            raise ValueError(f"Degenerate wedge at d={d}")
        Cx = cx_num / (6.0 * area_signed)
        Cy = cy_num / (6.0 * area_signed)
        area = abs(area_signed)

        W = gamma * area

        # Rankine active force on vertical line RD (height h) -- Rankine (1857)
        Ka = self.Ka
        sqrt_Ka = math.sqrt(Ka)
        PR = 0.5 * gamma * h * h * Ka + q * h * Ka - 2.0 * c * h * sqrt_Ka

        # Centroid of active pressure distribution (depth below ground = positive)
        M_about_top = (0.5 * q * Ka * h * h
                       + gamma * Ka * h * h * h / 3.0
                       - c * sqrt_Ka * h * h)
        depth_PR = M_about_top / PR if abs(PR) > 1e-9 else h / 2.0
        y_PR = -depth_PR

        # Moments about O, CCW positive
        # Pp at (0, -2H/3), F = (Pp cos δ, -Pp sin δ)
        Pp_arm = Ox * math.sin(delta_rad) + (2.0 * H / 3.0 + Oy) * math.cos(delta_rad)
        M_W = -W * (Cx - Ox)
        M_PR = PR * (y_PR - Oy)
        # Closed-form cohesion moment about O along the spiral -- Terzaghi (1943)
        if abs(tan_phi) < 1e-9:
            M_c = -c * r_start * r_start * delta_theta
        else:
            M_c = -c * (r_R * r_R - r_start * r_start) / (2.0 * tan_phi)
        M_q = -q * x_R * (x_R / 2.0 - Ox)

        if abs(Pp_arm) < 1e-9:
            Pp = float('inf')
        else:
            Pp = -(M_W + M_PR + M_c + M_q) / Pp_arm

        return {
            'd': d,
            'O': (Ox, Oy),
            'r_B': r_start,
            'r_R': r_R,
            'theta_B_deg': math.degrees(theta_start),
            'theta_R_deg': math.degrees(theta_R),
            'spiral_sweep_deg': math.degrees(delta_theta),
            'intersection': (x_R, y_R),
            'rankine_height': h,
            'wedge_area': area,
            'centroid': (Cx, Cy),
            'W': W,
            'PR': PR,
            'PR_depth': depth_PR,
            'M_W': M_W,
            'M_PR': M_PR,
            'M_c': M_c,
            'M_q': M_q,
            'Pp_arm': Pp_arm,
            'Pp': Pp,
        }

    def calculate_critical_passive(self) -> dict:
        """Run trial wedges and interpolate the critical (minimum-Pp) wedge."""
        trials = []
        for i in range(self.num_trials):
            d = self.d_init + i * self.d_step
            try:
                trials.append(self._passive_trial(d))
            except (ValueError, ZeroDivisionError) as e:
                trials.append({'d': d, 'error': str(e), 'Pp': float('inf')})

        valid = [t for t in trials
                 if 'error' not in t and math.isfinite(t['Pp']) and t['Pp'] > 0]
        warnings: List[str] = []
        if not valid:
            return {
                'trials': trials,
                'critical_d': None,
                'Pp_critical': None,
                'quadratic_fit': None,
                'warnings': ['No valid trials produced a finite, positive Pp.'],
            }

        d_arr = np.array([t['d'] for t in valid])
        Pp_arr = np.array([t['Pp'] for t in valid])
        idx = int(np.argmin(Pp_arr))
        d_min = float(d_arr[idx])
        Pp_min = float(Pp_arr[idx])

        if len(valid) < 3:
            warnings.append("Fewer than 3 valid trials; reporting the minimum trial Pp.")
            return {'trials': trials, 'critical_d': d_min, 'Pp_critical': Pp_min,
                    'quadratic_fit': None, 'warnings': warnings}

        a, b, c_fit = np.polyfit(d_arr, Pp_arr, 2)
        fit = {'a': float(a), 'b': float(b), 'c': float(c_fit)}

        if a <= 0:
            warnings.append("Quadratic fit is not upward-opening; falling back to minimum trial.")
            return {'trials': trials, 'critical_d': d_min, 'Pp_critical': Pp_min,
                    'quadratic_fit': fit, 'warnings': warnings}

        d_crit = -b / (2.0 * a)
        if not (d_arr.min() <= d_crit <= d_arr.max()):
            warnings.append(
                f"Interpolated vertex d={d_crit:.3f} outside trial range "
                f"[{d_arr.min():.3f}, {d_arr.max():.3f}]; using minimum trial.")
            return {'trials': trials, 'critical_d': d_min, 'Pp_critical': Pp_min,
                    'quadratic_fit': fit, 'warnings': warnings}

        Pp_crit = float(a * d_crit * d_crit + b * d_crit + c_fit)
        if Pp_crit <= 0 or Pp_crit < 0.5 * Pp_min:
            warnings.append(
                f"Interpolated vertex Pp={Pp_crit:.2f} is below the data envelope "
                f"(min trial Pp={Pp_min:.2f}); trial range likely doesn't bracket a "
                "minimum (Pp(d) appears monotonic). Falling back to minimum trial.")
            return {'trials': trials, 'critical_d': d_min, 'Pp_critical': Pp_min,
                    'quadratic_fit': fit, 'warnings': warnings}
        return {'trials': trials, 'critical_d': float(d_crit),
                'Pp_critical': Pp_crit, 'quadratic_fit': fit, 'warnings': warnings}

    def print_report(self) -> dict:
        result = self.calculate_critical_passive()
        print("\n" + "=" * 110)
        print("LOG-SPIRAL PASSIVE EARTH PRESSURE")
        print("=" * 110)
        print(f"  Wall height H            : {self.H:.3f}")
        print(f"  Soil unit weight gamma   : {self.gamma:.2f}")
        print(f"  Friction angle phi       : {self.phi:.2f} deg")
        print(f"  Cohesion c               : {self.c:.2f}")
        print(f"  Wall friction delta      : {self.delta:.2f} deg")
        print(f"  Surcharge q              : {self.q:.2f}")
        print(f"  Rankine angle 45 - phi/2 : {math.degrees(self.alpha_rad):.2f} deg")
        print(f"  Ka                       : {self.Ka:.4f}")
        print(f"  Trials                   : {self.num_trials}, d_start={self.d_init:.3f}, "
              f"step={self.d_step:.3f}")
        print("-" * 110)
        print(f"  {'d':<8} {'Ox':<8} {'Oy':<9} {'x_R':<8} {'y_R':<9} {'h':<8} "
              f"{'Area':<10} {'W':<10} {'PR':<10} {'Pp':<12}")
        for t in result['trials']:
            if 'error' in t:
                print(f"  {t['d']:<8.3f} ERROR: {t['error']}")
                continue
            Ox, Oy = t['O']
            xR, yR = t['intersection']
            print(f"  {t['d']:<8.3f} {Ox:<8.3f} {Oy:<9.3f} {xR:<8.3f} {yR:<9.3f} "
                  f"{t['rankine_height']:<8.3f} {t['wedge_area']:<10.2f} "
                  f"{t['W']:<10.2f} {t['PR']:<10.2f} {t['Pp']:<12.2f}")
        print("-" * 110)
        if result.get('Pp_critical') is not None:
            print(f"  Critical wedge: d = {result['critical_d']:.4f}")
            print(f"  Critical passive force Pp = {result['Pp_critical']:.2f} per unit wall length")
        for w in result.get('warnings', []):
            print(f"  WARNING: {w}")
        print("=" * 110)
        return result


class TiebackAnchorCapacity:
    """
    Capacity of a grouted tieback (ground) anchor in Imperial units, per US practice
    (FHWA-IF-99-015 "Ground Anchors and Anchored Systems" and PTI DC35).

    A tieback is the inclined sibling of the braced-excavation ``Strut``: the anchor
    force is carried through an unbonded (free) length and developed in a grouted bond
    zone in the soil. The usable capacity is governed by the MINIMUM of three
    independent failure modes:

      1. Geotechnical  - soil-grout bond (pullout of the grout body from the ground)
      2. Structural steel - tension (and nominal shear) of the prestressing tendon
      3. Grout column  - grout-to-tendon bond and grout body tension/shear

    Units: lengths bond_length in ft, diameters in inches, areas in in^2, stresses in
    psi (grout/bond) or ksi (steel), capacities returned in kips.

    References:
    - Soil-grout bond capacity, anchor design method : Sabatini, Pass & Bachus
      (1999), FHWA-IF-99-015
    - Tendon lock-off / test-load limits             : PTI DC35
    - Grout tension f_t = 7.5√f'c and shear v_c = 2√f'c : ACI 318
    """

    # Presumptive ULTIMATE soil-grout bond stress (psi) for small-diameter,
    # pressure-grouted anchors, keyed to the same soil-type codes used elsewhere in
    # this file (see Stratums_and_SoilProps.SOIL_PROPERTIES). These are typical FHWA
    # values for preliminary design ONLY and must be confirmed by load testing;
    # always overridable via the bond_stress_ult argument.
    SOIL_GROUT_BOND_ULT = {
        1: 100.0,  # Sand (NC)
        2: 75.0,   # Sand (saturated)
        3: 120.0,  # Sand (OC)
        4: 140.0,  # Gravelly Sand
        5: 60.0,   # Clayey Sand
        6: 40.0,   # Silts, sandy silts or clayey silt
    }

    # Area per prestressing strand (in^2) by nominal diameter (in)
    STRAND_AREA = {0.5: 0.153, 0.6: 0.217}

    # Default ultimate tensile strength f_pu (ksi) by tendon type
    TENDON_FPU = {'strand': 270.0, 'bar': 150.0}

    def __init__(self, bond_length, bond_diameter, soil_type=None, bond_stress_ult=None,
                 fs_geo=2.0, inclination_deg=15.0, tendon_type='strand',
                 num_strands=4, strand_dia=0.6, steel_area=None, f_pu=None, f_py=None,
                 grout_fc=4000.0, tendon_perimeter=None, grout_steel_bond=None,
                 applied_load=None):
        """
        Initialize a tieback anchor capacity check.

        Parameters
        ----------
        bond_length : float
            Length of the grouted bond zone, L_b (ft).
        bond_diameter : float
            Diameter of the grouted bond zone / drill hole, D (in).
        soil_type : int, optional
            Soil-type code 1-6 used to look up a presumptive bond stress. Ignored if
            bond_stress_ult is supplied.
        bond_stress_ult : float, optional
            User-supplied ULTIMATE soil-grout bond stress (psi). Overrides soil_type.
        fs_geo : float
            Factor of safety on the geotechnical bond capacity (default 2.0).
        inclination_deg : float
            Anchor inclination below horizontal (deg). Used to convert a horizontal
            wall load into axial anchor force.
        tendon_type : str
            'strand' or 'bar'.
        num_strands : int
            Number of strands (used with strand_dia when steel_area is not given).
        strand_dia : float
            Nominal strand diameter (in): 0.5 or 0.6.
        steel_area : float, optional
            Total prestressing steel area A_ps (in^2). Overrides num_strands/strand_dia.
        f_pu : float, optional
            Ultimate tensile strength of the tendon (ksi). Defaults per tendon_type.
        f_py : float, optional
            Yield strength of the tendon (ksi). Defaults to 0.9*f_pu (strand) or
            0.8*f_pu (bar).
        grout_fc : float
            Grout 28-day compressive strength f'c (psi, default 4000).
        tendon_perimeter : float, optional
            Total bonded perimeter of the tendon steel (in). Defaults to the strand
            count times the nominal strand circumference.
        grout_steel_bond : float, optional
            Allowable grout-to-steel bond stress (psi). Defaults to 0.1*f'c.
        applied_load : float, optional
            Axial design/working anchor load (kips) for a demand-capacity check. If a
            horizontal wall load is more natural, divide by cos(inclination) first.
        """
        # Geometry
        self.L = bond_length
        self.D = bond_diameter
        self.inclination_deg = inclination_deg

        # Geotechnical bond stress (ultimate, psi)
        if bond_stress_ult is not None:
            self.bond_stress_ult = bond_stress_ult
        elif soil_type in self.SOIL_GROUT_BOND_ULT:
            self.bond_stress_ult = self.SOIL_GROUT_BOND_ULT[soil_type]
        else:
            raise ValueError("Provide either a valid soil_type (1-6) or bond_stress_ult.")
        self.soil_type = soil_type
        self.fs_geo = fs_geo

        # Steel tendon
        self.tendon_type = tendon_type.lower()
        self.num_strands = num_strands
        self.strand_dia = strand_dia
        if steel_area is not None:
            self.A_ps = steel_area
        elif self.tendon_type == 'strand':
            if strand_dia not in self.STRAND_AREA:
                raise ValueError("strand_dia must be 0.5 or 0.6, or supply steel_area.")
            self.A_ps = num_strands * self.STRAND_AREA[strand_dia]
        else:
            raise ValueError("For bar tendons supply steel_area (in^2) explicitly.")
        self.f_pu = f_pu if f_pu is not None else self.TENDON_FPU[self.tendon_type]
        if f_py is not None:
            self.f_py = f_py
        else:
            self.f_py = 0.9 * self.f_pu if self.tendon_type == 'strand' else 0.8 * self.f_pu

        # Grout column
        self.grout_fc = grout_fc
        if tendon_perimeter is not None:
            self.tendon_perimeter = tendon_perimeter
        elif self.tendon_type == 'strand':
            self.tendon_perimeter = num_strands * math.pi * strand_dia
        else:
            self.tendon_perimeter = None  # required for grout-tendon bond on bars
        self.grout_steel_bond = grout_steel_bond if grout_steel_bond is not None else 0.1 * grout_fc

        self.applied_load = applied_load

    def soil_grout_bond_capacity(self):
        """
        Geotechnical pullout: Q_ult = pi * D * L * tau_ult.

        D in inches, L in feet -> bond surface area = pi * D * (L*12) in^2;
        times tau_ult (psi) gives lbs; /1000 -> kips.
        -- Sabatini, Pass & Bachus (1999), FHWA-IF-99-015.
        """
        area_in2 = math.pi * self.D * (self.L * 12.0)
        Q_ult = area_in2 * self.bond_stress_ult / 1000.0
        Q_allow = Q_ult / self.fs_geo
        return {
            'bond_stress_ult': self.bond_stress_ult,
            'bond_area_in2': area_in2,
            'Q_ult': Q_ult,
            'fs_geo': self.fs_geo,
            'Q_allow': Q_allow,
        }

    def steel_tension_capacity(self):
        """
        Tendon tension. f_pu/f_py in ksi, A_ps in in^2 -> kips directly.

        Per PTI/FHWA the working (lock-off) load is limited to 0.60*f_pu*A_ps and the
        maximum test load to 0.80*f_pu*A_ps; the lock-off value is the governing
        allowable used in governing_capacity().
        """
        T_ult = self.f_pu * self.A_ps
        T_yield = self.f_py * self.A_ps
        # Lock-off 0.60·f_pu·A_ps, max test 0.80·f_pu·A_ps -- PTI DC35
        T_lockoff = 0.60 * self.f_pu * self.A_ps
        T_max_test = 0.80 * self.f_pu * self.A_ps
        return {
            'A_ps': self.A_ps,
            'f_pu': self.f_pu,
            'f_py': self.f_py,
            'T_ult': T_ult,
            'T_yield': T_yield,
            'T_lockoff': T_lockoff,
            'T_max_test': T_max_test,
            'T_allow': T_lockoff,
        }

    def steel_shear_capacity(self):
        """
        Nominal tendon shear V_n = 0.6 * f_py * A_ps (kips).

        NOTE: a tieback is an axial element; the tendon is not normally shear-loaded.
        This value is provided only for completeness / unusual load cases.
        """
        V_n = 0.6 * self.f_py * self.A_ps
        return {'V_n': V_n}

    def grout_tendon_bond_capacity(self):
        """
        Grout-to-tendon bond (pullout of the steel from the grout column):
        Q = perimeter * (L*12) * u, with perimeter in in, L in ft, u in psi -> /1000 kips.
        """
        if self.tendon_perimeter is None:
            raise ValueError("tendon_perimeter is required to compute grout-tendon bond.")
        area_in2 = self.tendon_perimeter * (self.L * 12.0)
        Q = area_in2 * self.grout_steel_bond / 1000.0
        return {
            'grout_steel_bond': self.grout_steel_bond,
            'steel_bond_area_in2': area_in2,
            'Q_bond': Q,
        }

    def grout_column_capacity(self):
        """
        Grout body net-section capacity (kips). Gross grout area minus steel area.

        Tension uses the modulus of rupture f_t = 7.5*sqrt(f'c) (psi) as a conservative
        proxy for direct tensile strength; shear uses 2*sqrt(f'c) (psi). Both psi*in^2
        -> /1000 kips.
        """
        A_gross = math.pi * (self.D / 2.0) ** 2
        A_net = max(A_gross - self.A_ps, 0.0)
        # Modulus of rupture f_t = 7.5√f'c and concrete shear v_c = 2√f'c -- ACI 318
        f_t = 7.5 * math.sqrt(self.grout_fc)
        v_c = 2.0 * math.sqrt(self.grout_fc)
        T_grout = A_net * f_t / 1000.0
        V_grout = A_gross * v_c / 1000.0
        return {
            'A_gross_in2': A_gross,
            'A_net_in2': A_net,
            'f_t': f_t,
            'T_grout': T_grout,
            'V_grout': V_grout,
        }

    def governing_capacity(self):
        """
        Assemble the allowable axial capacities from each mode and return the minimum
        along with the governing mode. If applied_load is set, also report the
        demand-capacity ratio and PASS/FAIL.
        """
        geo = self.soil_grout_bond_capacity()
        steel = self.steel_tension_capacity()
        gtb = self.grout_tendon_bond_capacity()

        modes = {
            'Soil-grout bond': geo['Q_allow'],
            'Steel tendon (lock-off)': steel['T_allow'],
            'Grout-tendon bond': gtb['Q_bond'],
        }
        governing_mode = min(modes, key=modes.get)
        governing = modes[governing_mode]

        result = {
            'modes': modes,
            'governing_mode': governing_mode,
            'governing_capacity': governing,
        }
        if self.applied_load is not None:
            dcr = self.applied_load / governing if governing > 0 else float('inf')
            result['applied_load'] = self.applied_load
            result['demand_capacity_ratio'] = dcr
            result['status'] = 'PASS' if dcr <= 1.0 else 'FAIL'
        return result

    def print_results(self):
        """Formatted summary of all capacity checks."""
        geo = self.soil_grout_bond_capacity()
        steel = self.steel_tension_capacity()
        shear = self.steel_shear_capacity()
        gtb = self.grout_tendon_bond_capacity()
        grout = self.grout_column_capacity()
        gov = self.governing_capacity()

        print("=" * 70)
        print("TIEBACK ANCHOR CAPACITY  (FHWA-IF-99-015 / PTI DC35, Imperial)")
        print("=" * 70)
        print("\nGeometry & Inputs:")
        print(f"  Bond length (L_b):          {self.L:.2f} ft")
        print(f"  Bond diameter (D):          {self.D:.2f} in")
        print(f"  Inclination below horiz.:   {self.inclination_deg:.1f} deg")
        if self.soil_type is not None:
            print(f"  Soil type code:             {self.soil_type}")
        print(f"  Tendon:                     {self.num_strands} x {self.strand_dia}\" "
              f"{self.tendon_type}  (A_ps = {self.A_ps:.3f} in^2)")
        print(f"  f_pu / f_py:                {self.f_pu:.1f} / {self.f_py:.1f} ksi")
        print(f"  Grout f'c:                  {self.grout_fc:.0f} psi")

        print("\n1) Geotechnical - Soil-Grout Bond:")
        print(f"  Ult. bond stress tau_ult:   {geo['bond_stress_ult']:.1f} psi")
        print(f"  Bond surface area:          {geo['bond_area_in2']:.1f} in^2")
        print(f"  Q_ult:                      {geo['Q_ult']:.1f} kips")
        print(f"  Q_allow (FS={geo['fs_geo']:.1f}):           {geo['Q_allow']:.1f} kips")

        print("\n2) Structural Steel - Tendon Tension:")
        print(f"  T_ult = f_pu*A_ps:          {steel['T_ult']:.1f} kips")
        print(f"  T_yield = f_py*A_ps:        {steel['T_yield']:.1f} kips")
        print(f"  Lock-off (0.60 f_pu A_ps):  {steel['T_lockoff']:.1f} kips  (allowable)")
        print(f"  Max test (0.80 f_pu A_ps):  {steel['T_max_test']:.1f} kips")
        print(f"  Nominal shear V_n:          {shear['V_n']:.1f} kips  (axial element; rarely governs)")

        print("\n3) Grout Column:")
        print(f"  Grout-tendon bond stress:   {gtb['grout_steel_bond']:.1f} psi")
        print(f"  Grout-tendon bond capacity: {gtb['Q_bond']:.1f} kips")
        print(f"  Grout net tension:          {grout['T_grout']:.1f} kips")
        print(f"  Grout shear:                {grout['V_grout']:.1f} kips")

        print("\nGoverning Allowable Capacity:")
        for mode, cap in gov['modes'].items():
            marker = " <== GOVERNS" if mode == gov['governing_mode'] else ""
            print(f"  {mode:<28} {cap:8.1f} kips{marker}")
        print(f"  Governing capacity:         {gov['governing_capacity']:.1f} kips")
        if 'demand_capacity_ratio' in gov:
            print(f"  Applied load:               {gov['applied_load']:.1f} kips")
            print(f"  Demand/Capacity ratio:      {gov['demand_capacity_ratio']:.2f}  ->  {gov['status']}")
        print("=" * 70)

    def show_bond_table(self):
        print("\nPresumptive ULTIMATE soil-grout bond stress (psi)")
        print("(FHWA-IF-99-015, preliminary design only - confirm by load testing):")
        names = {1: 'Sand (NC)', 2: 'Sand (saturated)', 3: 'Sand (OC)',
                 4: 'Gravelly Sand', 5: 'Clayey Sand', 6: 'Silts/clayey silt'}
        for code, val in self.SOIL_GROUT_BOND_ULT.items():
            print(f"  {code}: {names[code]:<22} {val:.0f} psi")

    def show_strand_table(self):
        print("\nPrestressing strand area (in^2) by nominal diameter (in):")
        for dia, area in self.STRAND_AREA.items():
            print(f"  {dia}\" strand: {area} in^2")
        print("\nDefault ultimate strength f_pu (ksi):")
        for t, f in self.TENDON_FPU.items():
            print(f"  {t}: {f:.0f} ksi")

    def _prompt(self, label, default):
        value = input(f"{label} [{default}]: ").strip()
        return value if value else default

    def _prompt_float(self, label, default):
        value = input(f"{label} [{default}]: ").strip()
        return float(value) if value else float(default)

    def run(self):
        print_header("Tieback Anchor Capacity Calculator")

        while True:
            print("\nOptions:")
            print("  1. Calculate Anchor Capacity")
            print("  2. View Soil-Grout Bond Stress Table")
            print("  3. View Strand / Tendon Data")
            print("  4. Back to Main Menu")
            choice = input("Enter choice: ").strip()

            if choice == '1':
                self._interactive_calculate()
            elif choice == '2':
                self.show_bond_table()
            elif choice == '3':
                self.show_strand_table()
            elif choice == '4':
                return
            else:
                print("Invalid choice")

    def _interactive_calculate(self):
        try:
            self.L = self._prompt_float("Bond length L_b (ft)", "25")
            self.D = self._prompt_float("Bond diameter D (in)", "6")
            self.inclination_deg = self._prompt_float("Inclination below horizontal (deg)", "15")

            self.show_bond_table()
            soil_type = int(self._prompt_float("Soil type code (1-6)", "4"))
            if soil_type not in self.SOIL_GROUT_BOND_ULT:
                print("Error: soil type must be 1-6")
                return
            self.soil_type = soil_type
            override = self._prompt("Override ult. bond stress (psi)? blank=use table", "")
            self.bond_stress_ult = float(override) if override else self.SOIL_GROUT_BOND_ULT[soil_type]
            self.fs_geo = self._prompt_float("Geotechnical factor of safety", "2.0")

            self.num_strands = int(self._prompt_float("Number of strands", "4"))
            self.strand_dia = self._prompt_float("Strand diameter (0.5 or 0.6 in)", "0.6")
            if self.strand_dia not in self.STRAND_AREA:
                print("Error: strand diameter must be 0.5 or 0.6")
                return
            self.A_ps = self.num_strands * self.STRAND_AREA[self.strand_dia]
            self.f_pu = self._prompt_float("Tendon f_pu (ksi)", str(self.TENDON_FPU['strand']))
            self.f_py = self._prompt_float("Tendon f_py (ksi)", f"{0.9 * self.f_pu:.1f}")

            self.grout_fc = self._prompt_float("Grout f'c (psi)", "4000")
            self.tendon_perimeter = self.num_strands * math.pi * self.strand_dia
            self.grout_steel_bond = self._prompt_float("Grout-steel bond stress (psi)",
                                                       f"{0.1 * self.grout_fc:.0f}")

            applied = self._prompt("Applied axial load (kips)? blank=skip", "")
            self.applied_load = float(applied) if applied else None

            print()
            self.print_results()
        except ValueError:
            print("Error: Invalid input values")


