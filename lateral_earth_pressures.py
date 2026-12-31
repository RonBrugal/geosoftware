"""Lateral earth pressure on walls and excavations.

Rankine/Coulomb active and passive pressures, surcharge line/distributed loads,
braced-excavation struts, log-spiral passive pressure, and tieback anchor
capacity.
"""
import math
import warnings
from typing import ClassVar

import numpy as np

from caquot_kerisel import CaquotKerisel, caquot_kerisel
from cli import print_header
from soil_properties import Stratums_and_SoilProps

__all__ = [
    "CaquotKerisel",
    "caquot_kerisel",
    "LineLoad",
    "DistributedLoad",
    "Strut",
    "integrate_pressure",
    "LateralEarthPressure",
    "LogSpiralEarthPressure",
    "TiebackAnchorCapacity",
]


def _check_soil(height, gamma, phi, delta=0., slope=0., cohesion=0., surcharge=0.):
    """Validate inputs in degrees and a consistent length/force system."""
    if not all(math.isfinite(x) for x in (height, gamma, phi, delta, slope, cohesion, surcharge)):
        raise ValueError("Soil and geometry inputs must be finite")
    if min(height, gamma) <= 0 or min(cohesion, surcharge) < 0:
        raise ValueError("Use positive height and unit weight, nonnegative cohesion and surcharge")
    if not 0 <= delta <= phi < 90:
        raise ValueError("Require 0 <= wall friction <= soil friction < 90 degrees")
    if abs(slope) > phi + 1e-10:
        raise ValueError("Backfill slope exceeds the soil friction angle. Check slope stability.")


def _refine(fn, left, right):
    """Minimize a bracketed function by evaluating real trials, with no extrapolation."""
    r = (math.sqrt(5) - 1) / 2
    a = right - r * (right - left)
    b = left + r * (right - left)
    fa, fb = fn(a), fn(b)
    for _ in range(54):
        if fa <= fb:
            right, b, fb = b, a, fa
            a = right - r * (right - left)
            fa = fn(a)
        else:
            left, a, fa = a, b, fb
            b = left + r * (right - left)
            fb = fn(b)
    return a if fa <= fb else b


def integrate_pressure(depths, pressures, start=None, end=None):
    """Integrate a piecewise linear profile. Return force and moment about z=0."""
    z, p = np.asarray(depths, float), np.asarray(pressures, float)
    if (z.ndim != 1 or z.shape != p.shape or len(z) < 2 or not np.all(np.isfinite(z))
            or not np.all(np.isfinite(p)) or np.any(np.diff(z) <= 0)):
        raise ValueError("Use finite pressure samples at strictly increasing depths")
    lo = z[0] if start is None else start
    hi = z[-1] if end is None else end
    if not z[0] <= lo <= hi <= z[-1]:
        raise ValueError("Integration limits outside the pressure profile")
    x = np.r_[lo, z[(z > lo) & (z < hi)], hi]
    y = np.interp(x, z, p)
    dz = np.diff(x)
    areas = dz * (y[:-1] + y[1:]) / 2
    moments = x[:-1] * areas + dz**2 * (y[:-1] + 2*y[1:]) / 6
    return float(np.sum(areas)), float(np.sum(moments))


def _coulomb_coefficient(phi, delta, passive=False):
    """Vertical wall and level ground. Inclined coefficient per Caltrans 4-3-22/24."""
    _check_soil(1, 1, phi, delta)
    p, d = map(math.radians, (phi, delta))
    root = math.sqrt(math.sin(p + d) * math.sin(p) / math.cos(d))
    if passive and (p + d >= math.pi / 2 or root >= 1):
        raise ValueError("No admissible planar passive wedge for this friction pair")
    return math.cos(p)**2 / (math.cos(d) * (1 + (-root if passive else root))**2)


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
    def __init__(self, magnitude: float, start_distance: float, end_distance: float, elevation: float = 0.):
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
        self.elevation = elevation  # load plane above the top of the wall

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
    - Line/strip loads on walls                  : Caltrans 5-1-2 to 5-1-4
    - FHWA apparent-pressure envelope             : Sabatini, Pass & Bachus
      (1999), FHWA-IF-99-015
    - Braced-excavation apparent-pressure envelope: Peck (1969)
    """

    def __init__(self, soil_layers: list[Stratums_and_SoilProps], wall_height: float,
                 theory: str = 'rankine', line_loads: list[LineLoad] | None = None,
                 distributed_loads: list[DistributedLoad] | None = None,
                 struts: list[Strut] | None = None, wall_type: str = 'retaining',
                 uniform_surcharge: float = 0., surcharge_method: str = 'caltrans',
                 layer_cohesion_in_ksf: bool = False):
        """
        Initialize lateral earth pressure calculator.

        Args:
            soil_layers: List of soil layers from top to bottom
            wall_height: Total wall height in the units of layer thickness
            theory: 'rankine', 'coulomb', 'fhwa', 'peck' or passive 'caquot_kerisel'
            line_loads: List of line loads
            distributed_loads: List of distributed loads
            struts: List of struts/braces
            wall_type: 'retaining' or 'braced'
            uniform_surcharge: additional vertical pressure over the full surface
            surcharge_method: caltrans wall loads or elastic free-field pressures
            layer_cohesion_in_ksf: convert ksf to psf for pcf and ft layers
        """
        _check_soil(wall_height, 1, 0, surcharge=uniform_surcharge)
        if theory.lower() not in ('rankine', 'coulomb', 'fhwa', 'peck', 'caquot_kerisel'):
            raise ValueError("Unrecognized earth pressure theory")
        if surcharge_method not in ('caltrans', 'elastic'):
            raise ValueError("Specify caltrans or elastic surcharge pressures")
        self._c_scale = 1000. if layer_cohesion_in_ksf else 1.
        self.uniform_surcharge = uniform_surcharge
        self.surcharge_method = surcharge_method
        self.soil_layers = soil_layers
        self.wall_height = wall_height
        self.theory = theory.lower()
        self.line_loads = line_loads if line_loads else []
        self.distributed_loads = distributed_loads if distributed_loads else []
        self.struts = struts if struts else []
        self.wall_type = wall_type
        self.excavation_depth = wall_height
        for line in self.line_loads:
            self.boussinesq_line_load(line.magnitude, line.distance, 0.)
        for strip in self.distributed_loads:
            self.boussinesq_distributed_load(strip.magnitude, strip.start_distance,
                                              strip.end_distance, strip.elevation)

    @staticmethod
    def _rankine_profile(boring_id, boring_data, gamma, phi, alpha, passive):
        """Mazindrani & Ganjale profiles. Angles in radians, resultant along slope."""
        if boring_id not in boring_data:
            raise ValueError(f"Boring ID {boring_id} not found in boring_data")
        depths = boring_data[boring_id]['depths']
        cohesion = boring_data[boring_id]['cohesion']
        if len(depths) != len(cohesion):
            raise ValueError("Depths and cohesion must have the same length")
        _check_soil(1, gamma, math.degrees(phi), slope=math.degrees(alpha))
        if passive and alpha:
            raise ValueError("Use a sloping-ground passive analysis instead of Rankine")
        cp, sp, cb = math.cos(phi), math.sin(phi), math.cos(alpha)
        coeffs, cracks = [], []
        for z, c in zip(depths, cohesion):
            if not math.isfinite(z) or not math.isfinite(c) or min(z, c) < 0:
                raise ValueError("Depth and cohesion must be finite and nonnegative")
            cracks.append(2 * c * (1 + sp) / (gamma * cp))
            if z == 0:
                coeffs.append(None)
                continue
            u = c / (gamma * z)
            rad = cb**2 * (cb**2 - cp**2) + (u * cp)**2 + 2*u*cb**2*sp*cp
            if rad < -1e-12 or not math.isfinite(rad):
                raise ValueError("No real Rankine coefficient for this backfill")
            root = math.sqrt(max(0., rad))
            k = cb * (2 * (cb**2 + u * cp * sp + (root if passive else -root)) / cp**2 - 1)
            if not math.isfinite(k):
                raise ValueError("Nonfinite pressure coefficient")
            coeffs.append(max(0., k))
        return {'boring_id': boring_id, 'depths': depths, 'cohesion': cohesion,
                'critical depth': cracks, ('kp_values' if passive else 'ka_values'): coeffs}

    def calculate_rankine_ka_profile(self, boring_id, boring_data, gamma, phi, alpha=0):
        return self._rankine_profile(boring_id, boring_data, gamma, phi, alpha, False)

    def calculate_rankine_kp_profile(self, boring_id, boring_data, gamma, phi, alpha=0):
        return self._rankine_profile(boring_id, boring_data, gamma, phi, alpha, True)

    def calculate_rankine_ka_all_borings(self, boring_data, gamma, phi, alpha=0):
        return {k: self.calculate_rankine_ka_profile(k, boring_data, gamma, phi, alpha)
                for k in boring_data}

    def calculate_rankine_kp_all_borings(self, boring_data, gamma, phi, alpha=0):
        return {k: self.calculate_rankine_kp_profile(k, boring_data, gamma, phi, alpha)
                for k in boring_data}

    @staticmethod
    def calculate_rankine_ka(phi_deg: float) -> float:
        """
        Cohesionless Rankine active earth pressure coefficient for a vertical
        wall with horizontal backfill: Ka = tan²(45 - phi/2). -- Rankine (1857)

        Args:
            phi_deg: internal friction angle (degrees)
        """
        _check_soil(1, 1, phi_deg)
        return math.tan(math.radians(45.0 - phi_deg / 2.0)) ** 2  # Rankine (1857)

    @staticmethod
    def calculate_rankine_kp(phi_deg: float) -> float:
        """
        Cohesionless Rankine passive earth pressure coefficient for a vertical
        wall with horizontal backfill: Kp = tan²(45 + phi/2) = 1 / Ka. -- Rankine (1857)

        Args:
            phi_deg: internal friction angle (degrees)
        """
        _check_soil(1, 1, phi_deg)
        return math.tan(math.radians(45.0 + phi_deg / 2.0)) ** 2  # Rankine (1857)

    def calculate_coulomb_active_wedge(self, wall_height, gamma, phi, c=0., delta=None,
                                       wall_batter_deg=0., backfill_slope_deg=0.,
                                       gwt_depth=None, gamma_sat=None, gamma_w=62.4,
                                       surcharge=0.):
        """Maximum active thrust. Angles in degrees, positive batter away from fill.

        Surcharge is vertical per horizontal area and adds to object surface loads.
        Use consistent units, e.g. ft, pcf, psf or m, kN/m³, kPa with gamma_w=9.81.
        """
        return self._wedge(False, wall_height, gamma, phi, c, delta, wall_batter_deg,
                           backfill_slope_deg, gwt_depth, gamma_sat, gamma_w, surcharge)

    def calculate_coulomb_passive_wedge(self, wall_height, gamma, phi, c=0., delta=None,
                                        wall_batter_deg=0., backfill_slope_deg=0.,
                                        gwt_depth=None, gamma_sat=None, gamma_w=62.4,
                                        surcharge=0.):
        """Minimum planar thrust. See active method for units and surcharge convention."""
        return self._wedge(True, wall_height, gamma, phi, c, delta, wall_batter_deg,
                           backfill_slope_deg, gwt_depth, gamma_sat, gamma_w, surcharge)

    def _wedge(self, passive, H, gamma, phi, c, delta, batter, slope,
               gwt_depth, gamma_sat, gamma_w, surcharge):
        delta = 2 * phi / 3 if delta is None else delta
        if surcharge < 0 or any(strip.elevation for strip in self.distributed_loads):
            raise ValueError("Use a nonnegative surcharge at the wedge surface")
        q = surcharge + self.uniform_surcharge
        _check_soil(H, gamma, phi, delta, slope, c, q)
        if not math.isfinite(batter) or abs(batter) >= 90 or abs(batter-slope) >= 90:
            raise ValueError("Wall and backfill must enclose a positive wedge")
        if gwt_depth is not None and (not math.isfinite(gwt_depth) or gwt_depth < 0):
            raise ValueError("Water table depth must be finite and nonnegative")
        hw = max(H - gwt_depth, 0.) if gwt_depth is not None else 0.
        if hw and (gamma_sat is None or not math.isfinite(gamma_sat)
                   or not 0 < gamma_w < gamma_sat or slope < 0):
            raise ValueError("Submerged wedge needs gamma_sat > gamma_w > 0 and non-descending fill")
        if not math.isfinite(gamma_w) or gamma_w <= 0:
            raise ValueError("Invalid water weight")
        if passive and self.line_loads:
            raise ValueError("Discrete line loads require a separate passive analysis")
        a, b, p, d = map(math.radians, (batter, slope, phi, delta))
        s = 1 if passive else -1
        wall_direction = a - s*d
        theta0 = math.pi/4 - s*p/2
        # Signed distances from heel to surface intersection. This remains regular
        # at theta=0 (possible for falling ground) and theta=90° (battered wall).
        ca = math.cos(a)
        scale = H * math.cos(a-b) / ca
        lo = b if passive else p
        hi = math.pi/2 + a - (p+d if passive else 0)
        if (abs(wall_direction) >= math.pi/2 or hi <= lo or
                (phi > 0 and abs(slope) >= phi)):
            raise ValueError("No interior critical wedge. Check slope, batter and friction angles")
        eps = 1.e-9
        lo += eps
        hi -= eps
        tag = 'Pp' if passive else 'Pa'
        water = .5 * gamma_w * hw**2

        def trial(theta):
            length = scale / math.sin(theta-b)
            area = .5 * H * length * math.cos(theta-a) / ca
            width = length * math.cos(theta) + H * math.tan(a)
            below = .5 * hw**2 * (math.tan(a) + 1/math.tan(theta)) if hw else 0.
            weight = gamma*(area-below) + (gamma_sat*below if hw else 0.)
            load = q*width
            for strip in self.distributed_loads:
                load += strip.magnitude * max(0., min(width, strip.end_distance) - strip.start_distance)
            load += sum(line.magnitude for line in self.line_loads if line.distance <= width)
            # Water on the two inclined faces is equivalent to buoyancy in the
            # effective force polygon. Resolve the wall's water force separately.
            effective = weight - gamma_w*below + load
            den = math.cos(theta + s*p - wall_direction)
            if min(length, area, den, effective) <= 0:
                raise ValueError("Trial outside the compressive wedge domain")
            force = (effective * math.sin(theta + s*p) + s*c*length*math.cos(p)) / den
            reaction = (effective * math.cos(wall_direction)
                        + s*c*length*math.sin(theta-wall_direction)) / den
            return {'theta_deg': math.degrees(theta), 'offset_deg': math.degrees(theta-theta0),
                    'L_failure': length, 'wedge_area': area, 'wedge_area_below_wt': below,
                    'wedge_weight': weight, 'cohesion_force': c*length, 'surcharge_load': load,
                    'U_wall': water/ca, 'U_failure': water/math.sin(theta) if hw else 0.,
                    'R': reaction, tag: force}

        def score(theta):
            t = trial(theta)
            if t['R'] < 0 or not math.isfinite(t[tag]):
                return math.inf
            return s * t[tag]

        # Split at load edges, including both sides of any line-load jump.
        angles = set(np.linspace(lo, hi, 65))
        edges = [x.distance for x in self.line_loads]
        for strip in self.distributed_loads:
            edges.extend((strip.start_distance, strip.end_distance))
        for x in edges:
            boundary = math.atan2(H+x*math.tan(b), x-H*math.tan(a))
            angles.update(v for v in (boundary-eps, boundary, boundary+eps) if lo < v < hi)
        grid = sorted(float(t) for t in angles)
        scores = [score(v) for v in grid]
        for i in range(1, len(grid)-1):
            if math.isfinite(scores[i]) and scores[i] <= min(scores[i-1], scores[i+1]):
                angles.add(_refine(score, grid[i-1], grid[i+1]))
        theta = min(angles, key=score)
        peak = trial(theta)
        force = peak[tag]
        if not math.isfinite(score(theta)) or force <= 0 or theta in (lo, hi):
            raise ValueError("No finite positive interior wedge thrust. Check tension and geometry.")
        warnings = []
        if passive and (delta > phi/3 or slope != 0):
            warnings.append("Planar passive resistance can be unsafe. Check a curved failure surface.")
        horizontal = force * math.cos(wall_direction)
        return {'trials': [trial(v) for v in sorted(angles)], 'theta0_deg': math.degrees(theta0),
                'theta_critical_deg': peak['theta_deg'], tag+'_critical': force,
                tag+'_h_effective': horizontal, tag+'_h_total': horizontal+water,
                tag+'_v_effective': force*math.sin(wall_direction),
                'P_water_on_wall_horizontal': water, 'delta_deg': delta,
                'wall_batter_deg': batter, 'backfill_slope_deg': slope,
                'gwt_depth': gwt_depth, 'gamma_sat': gamma_sat, 'gamma_w': gamma_w,
                'h_w': hw, 'quadratic_fit': None, 'warnings': warnings}

    def _supports(self):
        supports = sorted(self.struts, key=lambda s: s.depth)
        last = 0.
        for s in supports:
            if not last < s.depth < self.wall_height or not 0 < s.spacing < math.inf:
                raise ValueError("Use distinct support depths within the wall and positive spacing")
            last = s.depth
        return supports

    def _ramps(self):
        supports = self._supports()
        if not supports:
            raise ValueError("Specify anchor depths for the FHWA anchored-wall envelope")
        return 2*supports[0].depth/3, 2*(self.wall_height-supports[-1].depth)/3

    def calculate_fhwa_envelope(self, depth: float, soil_type: str = 'sand') -> float:
        """GEC 4 Fig. 24 sand diagram, normalized to 0.65 Ka gamma H²."""
        H = self.excavation_depth
        gamma = self.get_average_unit_weight()
        if not 0 <= depth <= H:
            raise ValueError("Depth outside excavation")
        if soil_type == 'clay':
            return max(0, gamma * H - 4 * self.get_average_cohesion())
        if soil_type != 'sand':
            raise ValueError("Unknown soil type")
        upper, lower = self._ramps()
        ka = self.calculate_rankine_ka(self.get_average_friction_angle())
        peak = 0.65 * ka * gamma * H**2 / (H - (upper + lower)/2)
        return peak * min(1., depth/upper, (H-depth)/lower)

    def calculate_peck_envelope(self, depth: float, soil_type: str = 'sand') -> float:
        """Calculate Peck's apparent earth pressure envelope. -- Peck (1969)."""
        H = self.excavation_depth
        gamma = self.get_average_unit_weight()

        if soil_type == 'sand':
            Ka = 0.65 * self.calculate_rankine_ka(self.get_average_friction_angle())
            pressure = Ka * gamma * H
        else:  # clay
            c = self.get_average_cohesion()
            m = min(1.0, 8*c/(gamma*H))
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
        return self._c_scale * weighted_sum / total_depth

    def boussinesq_line_load(self, load, distance, depth):
        """Caltrans 5-1-3/4 for a wall. Use surcharge_method='elastic' for free field."""
        if not all(math.isfinite(x) and x >= 0 for x in (load, distance, depth)):
            raise ValueError("Line load, offset and depth must be finite and nonnegative")
        if depth == 0:
            return 0.
        m, n = distance/self.wall_height, depth/self.wall_height
        if self.surcharge_method == 'caltrans' and m <= .4:
            return load/self.wall_height * .2*n / (.16+n*n)**2
        factor = 1.28 if self.surcharge_method == 'caltrans' else 2/math.pi
        return factor * load/self.wall_height * m*m*n / (m*m+n*n)**2

    def boussinesq_distributed_load(self, load, start_dist, end_dist, depth):
        """Horizontal strip pressure at depth below the load plane (Caltrans 5-1-2)."""
        if (not all(math.isfinite(x) and x >= 0 for x in (load, start_dist, end_dist, depth))
                or start_dist >= end_dist):
            raise ValueError("Use nonnegative load and depth, with 0 <= near edge < far edge")
        near, far = math.atan2(start_dist, depth), math.atan2(end_dist, depth)
        beta = far - near
        factor = 2 if self.surcharge_method == 'caltrans' else 1
        return factor * load / math.pi * (beta - math.sin(beta)*math.cos(near+far))

    def calculate_pressure_profile(self, side='active', num_points=100, soil_type='sand',
                                   *, construction_minimum=None):
        """Horizontal pressure, vertical wall and level layers. Use consistent units.

        Layer cohesion is a stress in the same units as gamma times depth.
        Uniform q uses Kq, line and strip pressures are separate wall increments.
        FHWA/Peck apparent diagrams apply only to the loaded face.
        """
        if side not in ('active', 'passive') or num_points < 2 or not self.soil_layers:
            raise ValueError("Specify active or passive, soil layers and at least two points")
        passive = side == 'passive'
        apparent = self.theory in ('fhwa', 'peck')
        if apparent and (passive or soil_type not in ('sand', 'clay')):
            raise ValueError("Select the loaded face and sand or clay for apparent pressure")
        if self.theory == 'caquot_kerisel':
            if (not passive or len(self.soil_layers) != 1 or self.soil_layers[0].cohesion
                    or self.uniform_surcharge or self.distributed_loads or self.line_loads):
                raise ValueError("Caquot–Kerisel needs a single passive granular layer without surcharge")
        if self.theory == 'fhwa' and soil_type == 'sand':
            self._ramps()
        depths = np.linspace(0, self.wall_height, num_points)
        pressures = np.zeros_like(depths)
        if apparent:
            for layer in self.soil_layers:
                _check_soil(layer.thickness, layer.unit_weight, layer.phi, cohesion=layer.cohesion)
            fn = self.calculate_fhwa_envelope if self.theory == 'fhwa' else self.calculate_peck_envelope
            k = self.calculate_rankine_ka(self.get_average_friction_angle()) if soil_type == 'sand' else 1.
            pressures[:] = [fn(z, soil_type) + k*self.uniform_surcharge for z in depths]
        else:
            top, overburden = 0., self.uniform_surcharge
            for layer in self.soil_layers:
                _check_soil(layer.thickness, layer.unit_weight, layer.phi, cohesion=layer.cohesion)
                bottom = top + layer.thickness
                mask = (depths >= top if top == 0 else depths > top) & (depths <= bottom)
                stress = overburden + layer.unit_weight*(depths[mask]-top)
                if self.theory == 'caquot_kerisel':
                    k = caquot_kerisel(layer.phi, layer.delta).kph
                elif self.theory == 'coulomb':
                    if layer.cohesion and layer.delta:
                        raise ValueError("Use the wedge method for frictional walls with cohesion")
                    if passive and layer.delta > layer.phi/3:
                        warnings.warn("High wall friction. Check passive pressure using a log spiral.",
                                      UserWarning, stacklevel=2)
                    k = _coulomb_coefficient(layer.phi, layer.delta, passive)
                    k *= math.cos(math.radians(layer.delta))
                else:
                    k = (self.calculate_rankine_kp if passive else self.calculate_rankine_ka)(layer.phi)
                sign = 1 if passive else -1
                pressures[mask] = np.maximum(0., k*stress + sign*2*self._c_scale*layer.cohesion*math.sqrt(k))
                overburden += layer.unit_weight * layer.thickness
                top = bottom
                if top >= self.wall_height:
                    break
            if top < self.wall_height:
                raise ValueError("Soil layers do not cover the wall")
        lateral = np.zeros_like(depths)
        for line in self.line_loads:
            lateral += [self.boussinesq_line_load(line.magnitude, line.distance, z) for z in depths]
        for strip in self.distributed_loads:
            lateral += [self.boussinesq_distributed_load(strip.magnitude, strip.start_distance,
                                                          strip.end_distance, z+strip.elevation)
                          for z in depths]
        if construction_minimum is not None:
            # Caltrans 5-1.01. The specified floor replaces smaller live load
            # increments. Uniform q is treated separately as a permanent load.
            minimum, extent = construction_minimum
            if passive or not (0 <= minimum < math.inf and 0 < extent < math.inf):
                raise ValueError("Specify an active construction minimum and positive depth")
            lateral = np.maximum(lateral, np.where(depths <= extent, minimum, 0.))
        return depths, pressures + lateral

    def calculate_strut_reactions(self, depths, pressures, *, toe_support=None):
        """FHWA Figs. 33–34 tributary integration, per support and per wall width.

        FHWA defaults to a toe support at the cut. Disable if the ground cannot
        carry this load. The separate toe row has unit spacing.
        """
        supports = self._supports()
        if not supports:
            return []
        if depths[0] != 0 or depths[-1] != self.wall_height:
            raise ValueError("Provide pressures over the full supported height")
        if toe_support is None:
            toe_support = self.theory == 'fhwa'
        if toe_support:
            supports.append(Strut(self.wall_height))
        result = []
        lo = 0.
        for i, support in enumerate(supports):
            hi = ((support.depth + supports[i+1].depth)/2
                  if i+1 < len(supports) else self.wall_height)
            force, _ = integrate_pressure(depths, pressures, lo, hi)
            result.append({'depth': support.depth, 'spacing': support.spacing,
                           'reaction': force * support.spacing, 'reaction_per_width': force,
                           'kind': 'toe' if support.depth == self.wall_height else 'strut',
                           'start_depth': lo, 'end_depth': hi})
            lo = hi
        return result

    def calculate_shear_moment(self, depths, pressures, strut_reactions):
        """Section resultants per unit width, including reactions at their exact depths."""
        integrate_pressure(depths, pressures)
        z, p = np.asarray(depths, float), np.asarray(pressures, float)
        dz = np.diff(z)
        load = dz * (p[:-1]+p[1:])/2
        shear = np.r_[0., np.cumsum(load)]
        moment = np.r_[0., np.cumsum(shear[:-1]*dz + dz**2*(2*p[:-1]+p[1:])/6)]
        for row in strut_reactions:
            depth = row['depth']
            if not z[0] <= depth <= z[-1]:
                raise ValueError("Reaction outside pressure diagram")
            force = row['reaction']/row.get('spacing', 1.)
            shear[z >= depth] -= force
            moment -= force*np.maximum(z-depth, 0.)
        return shear, moment


class LogSpiralEarthPressure:
    """Passive composite spiral and Rankine zone, moment equilibrium.

    Vertical wall. Caltrans Appendix A, Figs. A-3, A-4 and A-13. The center
    is on the radial line through the crest, normal to the Rankine failure
    plane after allowance for spiral pitch. Positive beta rises into the soil.
    Inclined surfaces are limited to homogeneous dry cohesionless ground.
    """

    def __init__(self, wall_height, gamma, phi, cohesion=0., wall_friction_delta=None,
                 surcharge=0., num_trials=59, d_init_frac=.10, d_step_frac=.05,
                 spiral_segments=60, backfill_slope_deg=0.):
        self.H, self.gamma, self.phi = wall_height, gamma, phi
        self.delta = 2*phi/3 if wall_friction_delta is None else wall_friction_delta
        self.c, self.q = cohesion, surcharge
        _check_soil(self.H, gamma, phi, self.delta, backfill_slope_deg, cohesion, surcharge)
        if backfill_slope_deg and (cohesion or surcharge or abs(backfill_slope_deg) >= phi):
            raise ValueError("Sloping spiral requires c=q=0 and absolute slope below phi")
        if (not isinstance(num_trials, int) or num_trials < 3 or
                not isinstance(spiral_segments, int) or spiral_segments < 10
                or not 0 < d_step_frac < math.inf or not 0 <= d_init_frac < math.inf):
            raise ValueError("Use at least 3 centers, 10 segments and a positive center step")
        self.num_trials, self.spiral_segments = num_trials, spiral_segments
        self.d_init, self.d_step = d_init_frac*self.H, d_step_frac*self.H
        p, b = math.radians(phi), math.radians(backfill_slope_deg)
        self.phi_rad, self.beta_rad, self.delta_rad = p, b, math.radians(self.delta)
        # Caltrans 4-3-19 and 4-3-21 for the closing zone only. The
        # tangent leaving the arc is at pi/2 - phi - alpha.
        cb = math.cos(b)
        root = math.sqrt(max(0., cb**2 - math.cos(p)**2))
        self.Kp = cb * ((cb+root)/math.cos(p))**2
        turn = math.asin(math.sin(b)/math.sin(p)) if b else 0.
        self.alpha_rad = (math.pi/2 - p - turn - b)/2

    def _passive_trial(self, d):
        """Balance the actual arc. A negative d gives reverse curvature on falling ground."""
        H, b, p = self.H, self.beta_rad, self.phi_rad
        ca, sa = math.cos(self.alpha_rad), math.sin(self.alpha_rad)
        ox, oy = -d*ca, d*sa
        direction = -1 if d < 0 else 1
        start = math.atan2(-H-oy, -ox)
        sweep = math.atan2(direction*H*ca, direction*(d+H*sa))
        radius = math.hypot(ox, H+oy)
        cd, sd = math.cos(self.delta_rad), math.sin(self.delta_rad)
        arm = (2*H/3+oy)*cd + ox*sd
        uniform_arm = (.5*H+oy)*cd + ox*sd
        if direction*arm <= 0 or ((self.c or self.q) and uniform_arm <= 0):
            raise ValueError("Non-resisting lever arm")
        # Polygon A, B, spiral, R, top of vertical Rankine section, A.
        # Accumulate twice area and first moments including the actual slope.
        pitch = math.tan(p)
        x, y = 0., -H
        twice_area = mx = my = 0.
        for i in range(1, self.spiral_segments+1):
            angle = sweep*i/self.spiral_segments
            r = radius*math.exp(angle*pitch)
            X, Y = ox+r*math.cos(start+angle), oy+r*math.sin(start+angle)
            if X < x - 1e-10*H or Y >= X*math.tan(b):
                raise ValueError("Spiral crosses the ground or folds back")
            cross = x*Y - X*y
            twice_area += cross
            mx += (x+X)*cross
            my += (y+Y)*cross
            x, y = X, Y
        top = x*math.tan(b)
        h = top-y
        twice_area += x*h
        if twice_area <= 0:
            raise ValueError("Nonpositive wedge area")
        cx = (mx+2*x*x*h)/(3*twice_area)
        cy = (my+(y+top)*x*h)/(3*twice_area)
        weight = .5*self.gamma*twice_area
        # Passive traction on RD is parallel to the surface and points
        # toward the wall. Triangular and uniform loads have different arms.
        soil = .5*self.gamma*h*h*self.Kp
        uniform = h*(self.q*self.Kp + 2*self.c*math.sqrt(self.Kp))
        depth = (soil*2*h/3 + uniform*h/2)/(soil+uniform)
        mw = -weight*(cx-ox)
        normal_offset = oy*math.cos(b)-ox*math.sin(b)
        mr = -soil*(normal_offset+2*h*math.cos(b)/3)
        mu = -uniform*(normal_offset+h*math.cos(b)/2)
        mc = -self.c * radius**2 * (math.expm1(2*sweep*pitch)/(2*pitch) if pitch else sweep)
        mq = -self.q*x*(x/2-ox)
        pp = -(mw+mr)/arm
        if self.q or self.c:
            pp -= (mc+mq+mu)/uniform_arm
        if not math.isfinite(pp) or pp <= 0:
            raise ValueError("Nonphysical spiral force")
        return {'d': d, 'O': (ox,oy), 'r_B': radius, 'r_R': r,
                'theta_B_deg': math.degrees(start), 'theta_R_deg': math.degrees(start+sweep),
                'spiral_sweep_deg': math.degrees(sweep), 'intersection': (x,y),
                'rankine_height': h, 'wedge_area': twice_area/2, 'centroid': (cx,cy),
                'W': weight, 'PR': soil+uniform, 'PR_depth': depth, 'M_W': mw,
                'M_PR': mr+mu, 'M_c': mc, 'M_q': mq, 'Pp_arm': arm,
                'uniform_arm': uniform_arm, 'Pp': pp}

    def calculate_critical_passive(self):
        """Bracket the minimum, extend the center range and refine by direct evaluation."""
        turn = self.beta_rad + self.delta_rad
        warnings = []
        if self.beta_rad:
            warnings.append("Inclined-ground composite solution. Check against the project chart.")
        if self.c or self.q:
            warnings.append("Cohesion and surcharge contributions require independent verification.")
        # With matching Rankine traction the spiral becomes a straight line
        # at infinite radius. Do not substitute a finite end-of-grid value.
        if abs(turn) < 1.e-12:
            pp = self.H * ((.5*self.gamma*self.H+self.q)*self.Kp+2*self.c*math.sqrt(self.Kp))
            trials = []
            critical = math.inf
        else:
            direction = -1 if turn < 0 else 1
            trials = []

            def score(distance):
                try:
                    return self._passive_trial(direction*distance)['Pp']
                except ValueError:
                    return math.inf

            # Include a complete normalized search even for a short user grid.
            grid = {self.d_init+i*self.d_step for i in range(self.num_trials)}
            grid.update(self.H*i/20 for i in range(41))
            grid = sorted(grid)
            values = [score(x) for x in grid]
            while (not math.isfinite(min(values)) or values[-1] == min(values)):
                if grid[-1] >= 1.e7*self.H:
                    raise ValueError("Could not bracket the spiral minimum. Check geometry.")
                grid.append(grid[-1]*1.6)
                values.append(score(grid[-1]))
            i = int(np.argmin(values))
            if i == 0:
                raise ValueError("Spiral minimum is on the search boundary")
            opt = _refine(score, grid[i-1], grid[i+1])
            if score(opt) > values[i]:
                opt = grid[i]
            critical = direction*opt
            pp = self._passive_trial(critical)['Pp']
            for x in sorted(set(grid + [opt])):
                try:
                    trials.append(self._passive_trial(direction*x))
                except ValueError as exc:
                    trials.append({'d': direction*x, 'error': str(exc), 'Pp': math.inf})
        horizontal = pp*math.cos(self.delta_rad)
        return {'trials': trials, 'critical_d': critical, 'Pp_critical': pp,
                'Pp_h_effective': horizontal, 'Kph': 2*horizontal/(self.gamma*self.H**2),
                'quadratic_fit': None, 'warnings': warnings}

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
        print(f"  Kp (closing section)    : {self.Kp:.4f}")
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
    SOIL_GROUT_BOND_ULT: ClassVar[dict[int, float]] = {
        1: 100.0,  # Sand (NC)
        2: 75.0,   # Sand (saturated)
        3: 120.0,  # Sand (OC)
        4: 140.0,  # Gravelly Sand
        5: 60.0,   # Clayey Sand
        6: 40.0,   # Silts, sandy silts or clayey silt
    }

    # Area per prestressing strand (in^2) by nominal diameter (in)
    STRAND_AREA: ClassVar[dict[float, float]] = {0.5: 0.153, 0.6: 0.217}

    # Default ultimate tensile strength f_pu (ksi) by tendon type
    TENDON_FPU: ClassVar[dict[str, float]] = {'strand': 270.0, 'bar': 150.0}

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


