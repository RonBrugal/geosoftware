"""Slope stability factor-of-safety methods.

Ordinary Method of Slices and its refinements: Bishop, Janbu, Spencer,
Morgenstern-Price, and the Modified Swedish (USACE) method.
"""

import itertools
import math
from bisect import bisect_right
from collections import Counter

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
from scipy.optimize import minimize

import slope_mechanics as mechanics
from cli import print_header, prompt_float, prompt_int
from slope_equilibrium import solve
from soil_regions import intervals, validate_polygon

__all__ = [
    "BishopSimplifiedMethod",
    "CorpsOneMethod",
    "CorpsTwoMethod",
    "JanbuSimplifiedMethod",
    "LoweKarafiathMethod",
    "ModifiedSwedishMethod",
    "MorgensternPriceMethod",
    "OrdinaryMethodOfSlices",
    "SarmaMethod",
    "SpencerMethod",
]


def profile(points):
    pts = [(float(x), float(y)) for x, y in points]
    if (
        len(pts) < 2
        or any(not math.isfinite(v) for pair in pts for v in pair)
        or any(a[0] >= b[0] for a, b in itertools.pairwise(pts))
    ):
        raise ValueError("Use finite profile coordinates with strictly increasing x")
    return pts


def interp(points, x):
    i = bisect_right(points, (x, math.inf))
    if i == 0 or i == len(points):
        return points[0 if i == 0 else -1][1]
    a, b = points[i - 1]
    c, d = points[i]
    return b + (x - a) * (d - b) / (c - a)


class OrdinaryMethodOfSlices:
    """Toe at (0,0), positive x uphill. See SLOPE.md for input conventions."""

    mode = "ordinary"
    METHOD_TITLE = "Ordinary (Fellenius)"

    def __init__(
        self,
        slope_height,
        slope_angle_deg,
        gamma=120.0,
        phi=30.0,
        cohesion=0.0,
        gamma_sat=None,
        gwt_depth=None,
        ru=None,
        num_slices=30,
        layers=None,
        gamma_w=62.4,
        *,
        ground=None,
        water_line=None,
        inclined_water=False,
        pressure_points=None,
        pressure_extrapolation="warn",
        pressure_interpolation="thin_plate",
        surcharges=(),
        kh=0.0,
        kv=0.0,
        crack_depth=0.0,
        crack_water=0.0,
        reinforcement=(),
        supports=(),
        ponds=(),
        regions=(),
        resolve_contacts=False,
        ordinary_pressure="base",
        janbu_corrected=True,
        force_function="half-sine",
        interslice_angle_deg=None,
    ):
        if not (
            math.isfinite(slope_height)
            and slope_height > 0
            and 0 < slope_angle_deg < 90
        ):
            raise ValueError("Require H > 0 and 0 < slope angle < 90")
        self.H = slope_height
        self.beta_deg = slope_angle_deg
        self.beta_rad = math.radians(slope_angle_deg)
        self.tan_beta = math.tan(self.beta_rad)
        self.L_slope = self.H / self.tan_beta
        self.ground = profile(ground) if ground is not None else None
        self.water_line = profile(water_line) if water_line is not None else None
        if inclined_water and (self.water_line is None or ru is not None):
            raise ValueError(
                "Inclination correction needs an explicit water line without ru"
            )
        self.inclined_water = inclined_water
        if pressure_extrapolation not in ("warn", "reject"):
            raise ValueError("Use warn or reject for pressure extrapolation")
        self.pressure_extrapolation = pressure_extrapolation
        self.pressure_domain = None
        self.pressure_field = None
        if pressure_points is not None:
            if ru is not None or self.water_line or gwt_depth is not None:
                raise ValueError("Use pressure points as the only pore pressure input")
            data = np.asarray(pressure_points, dtype=float)
            if (
                data.ndim != 2
                or data.shape[1] != 3
                or len(data) < 3
                or not np.isfinite(data).all()
            ):
                raise ValueError("Expected finite (x, elevation, pressure) samples")
            if pressure_interpolation == "linear":
                # Do not silently substitute a pressure outside the convex hull.
                self.pressure_field = LinearNDInterpolator(data[:, :2], data[:, 2])
            elif pressure_interpolation == "thin_plate":
                from scipy.spatial import Delaunay

                self.pressure_domain = Delaunay(data[:, :2])
                self.pressure_field = RBFInterpolator(
                    data[:, :2], data[:, 2], kernel="thin_plate_spline"
                )
            else:
                raise ValueError("Use linear or thin_plate pressure interpolation")
        if water_line is not None and gwt_depth is not None:
            raise ValueError("Specify a water line or a depth")
        if (
            gwt_depth is not None
            and not 0 <= gwt_depth < math.inf
            or ru is not None
            and not 0 <= ru <= 1
        ):
            raise ValueError("Require depth >= 0 and 0 <= ru <= 1")
        if not (
            0 < gamma_w < math.inf
            and -1 < kv < 1
            and math.isfinite(kh)
            and 0 <= crack_water <= crack_depth < math.inf
        ):
            raise ValueError("Invalid water, seismic or crack parameters")
        self.force_profile = None
        if not isinstance(force_function, str):
            self.force_profile = profile(force_function)
            if self.force_profile[0][0] != 0 or self.force_profile[-1][0] != 1:
                raise ValueError(
                    "Use normalized distance from 0 to 1 for the force function"
                )
            force_function = "custom"
        if ordinary_pressure not in ("base", "vertical") or (
            self.force_profile is None
            and force_function not in ("half-sine", "constant")
        ):
            raise ValueError("Unknown pressure convention or interslice function")
        self.ordinary_pressure = ordinary_pressure
        self.janbu_corrected = janbu_corrected
        self.force_function = force_function
        self.interslice_angle_deg = (
            self.beta_deg if interslice_angle_deg is None else interslice_angle_deg
        )
        if not -90 < self.interslice_angle_deg < 90:
            raise ValueError("Invalid interslice angle")
        self.gwt_depth, self.ru, self.gamma_w = gwt_depth, ru, gamma_w
        self.kh, self.kv = kh, kv
        self.crack_depth, self.crack_water = crack_depth, crack_water
        self.num_slices = self._count(num_slices)
        self.surcharges = list(surcharges)
        self.reinforcement = list(reinforcement)
        self.supports = list(supports)
        for d in self.supports:
            mechanics.validate_support(d)
        self.ponds = sorted(ponds)
        for a, b, z in self.ponds:
            if not (-math.inf < a < b < math.inf and math.isfinite(z)):
                raise ValueError("Invalid pond interval")
        if any(a[1] > b[0] for a, b in itertools.pairwise(self.ponds)):
            raise ValueError("Overlapping ponds")
        for a, b, *q in self.surcharges:
            if (
                len(q) not in (1, 2)
                or not -math.inf < a < b < math.inf
                or not all(0 <= v < math.inf for v in q)
            ):
                raise ValueError("Invalid loaded interval")
        for x, y, P, angle in self.reinforcement:
            if (
                not all(map(math.isfinite, (x, y, P, angle)))
                or P < 0
                or abs(angle) > 90
            ):
                raise ValueError("Invalid reinforcement point force")
        if layers is None:
            layers = [
                {
                    "bottom_elev": -math.inf,
                    "gamma": gamma,
                    "gamma_sat": gamma_sat,
                    "phi": phi,
                    "c": cohesion,
                }
            ]
        if not layers:
            raise ValueError("At least one soil layer required")
        self.layers = []
        for layer in layers:
            d = dict(layer)
            mechanics.validate_strength(d)
            d.setdefault("c", 0.0)
            if not (
                0 <= d.get("c_gradient", 0) < math.inf
                and math.isfinite(d.get("c_datum", 0))
            ):
                raise ValueError("Invalid strength gradient")
            if d.get("gamma_sat") is None:
                d["gamma_sat"] = d["gamma"]
            if not (
                0 < d["gamma"] < math.inf
                and 0 < d["gamma_sat"] < math.inf
                and 0 <= d["phi"] < 90
                and 0 <= d["c"] < math.inf
            ):
                raise ValueError("Invalid soil unit weight, friction or cohesion")
            if "boundary" in d:
                d["boundary"] = profile(d["boundary"])
            elif not -math.inf <= d["bottom_elev"] < math.inf:
                raise ValueError("Invalid layer elevation")
            self.layers.append(d)
        self.resolve_contacts = resolve_contacts
        self.regions = list(regions)
        for region in self.regions:
            validate_polygon(region["points"])
            m = region["soil"]
            if set(m) != {"c", "phi", "gamma", "gamma_sat"} or not (
                0 <= m["phi"] < 90
                and 0 <= m["c"] < math.inf
                and 0 < m["gamma"] < math.inf
                and 0 < m["gamma_sat"] < math.inf
            ):
                raise ValueError("Invalid region soil")
        if all("boundary" not in d for d in self.layers):
            self.layers.sort(key=lambda d: d["bottom_elev"], reverse=True)
        for x in {0.0, *(x for d in self.layers for x, y in d.get("boundary", []))}:
            levels = self._levels(x)
            if any(a < b for a, b in itertools.pairwise(levels)):
                raise ValueError("Layer boundaries cross")

    @staticmethod
    def _count(n):
        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("Use at least two slices")
        return n

    def surface_y(self, x):
        return (
            interp(self.ground, x)
            if self.ground
            else min(self.H, max(0.0, x * self.tan_beta))
        )

    def _water_elev(self, x):
        if self.water_line:
            return interp(self.water_line, x)
        return (
            -math.inf if self.gwt_depth is None else self.surface_y(x) - self.gwt_depth
        )

    def _pressure(self, x, y):
        head = max(0.0, self._water_elev(x) - y)
        if self.inclined_water:
            i = bisect_right(self.water_line, (x, math.inf))
            if 0 < i < len(self.water_line):
                a, b = self.water_line[i - 1]
                d, e = self.water_line[i]
                head /= 1 + ((e - b) / (d - a)) ** 2
        return self.gamma_w * head

    def interslice_factor(self, fraction):
        if self.force_profile:
            return interp(self.force_profile, fraction)
        return (
            math.sin(math.pi * fraction) if self.force_function == "half-sine" else 1.0
        )

    def _levels(self, x):
        return [
            interp(d["boundary"], x) if "boundary" in d else d["bottom_elev"]
            for d in self.layers[:-1]
        ]

    def _layer_at(self, y, x=0.0):
        for region in reversed(self.regions):
            if any(lo < y <= hi for lo, hi in intervals(region["points"], x)):
                return region["soil"]
        for d, z in zip(self.layers, self._levels(x)):
            if y >= z:
                return d
        return self.layers[-1]

    def _column_weight(self, x, y_base, y_top, b):
        wt = self._water_elev(x)
        cuts = self._levels(x)
        for region in self.regions:
            for pair in intervals(region["points"], x):
                cuts.extend(pair)
        levels = (
            [y_base] + sorted({z for z in [wt, *cuts] if y_base < z < y_top}) + [y_top]
        )
        return b * sum(
            (hi - lo)
            * self._layer_at((hi + lo) / 2, x)["gamma_sat" if hi <= wt else "gamma"]
            for lo, hi in itertools.pairwise(levels)
        )

    def _circle_surface_intersections(self, xc, yc, R, offset=0.0):
        """Exact line-circle intersections on the lower branch, including tangency."""
        pts = self.ground or [
            (min(0.0, xc - R), 0.0),
            (0.0, 0.0),
            (self.L_slope, self.H),
            (max(self.L_slope, xc + R), self.H),
        ]
        roots = []
        tol = self.H * 1e-9
        for (a, b), (d, e) in itertools.pairwise(pts):
            if d <= a:
                continue
            m = (e - b) / (d - a)
            h = yc - b + offset - m * (xc - a)
            l2 = 1 + m * m
            disc = R * R - h * h / l2
            if disc < -tol * R:
                continue
            dx = math.sqrt(max(0.0, disc) / l2)
            mid = xc + m * h / l2
            for x in (mid - dx, mid + dx):
                if (
                    a - tol <= x <= d + tol
                    and b - offset + m * (x - a) <= yc + tol
                    and (not roots or x - roots[-1] > tol)
                ):
                    roots.append(x)
        return roots

    def _slices(self, r, base, sine, edges):
        slices = []
        for a, b in itertools.pairwise(edges):
            x = (a + b) / 2
            y = base(x)
            top = self.surface_y(x)
            h = top - y
            sn = sine(x)
            if h <= 0 or abs(sn) >= 1:
                return dict(
                    r, FS=None, converged=False, note="Disconnected or vertical base"
                )
            cs = math.sqrt(1 - sn * sn)
            width = b - a
            W = self._column_weight(x, y, top, width)
            u = self.ru * W / width if self.ru is not None else self._pressure(x, y)
            V = W * (1 - self.kv)
            H = self.kh * W
            couple = H * h / 2
            for lo, hi, q, *end in self.surcharges:
                left, right = max(lo, a), min(hi, b)
                if left >= right:
                    continue
                grad = (end[0] - q) / (hi - lo) if end else 0.0
                load = (q + grad * ((left + right) / 2 - lo)) * (right - left)
                couple -= grad * (right - left) ** 3 / 12
                V += load
                couple -= load * ((left + right) / 2 - x)
            for px, py, P, angle in self.reinforcement:
                if a <= px < b and base(px) <= py <= self.surface_y(px):
                    horizontal = -P * math.cos(math.radians(angle))
                    vertical = P * math.sin(math.radians(angle))
                    H += horizontal
                    V += vertical
                    couple += (py - y) * horizontal - (px - x) * vertical
            if b == edges[-1]:
                water = self.crack_water
                over = 0.0
                if self.crack_depth and hasattr(self, "_pool_level"):
                    head = max(0.0, self._pool_level - base(b))
                    water = min(self.crack_depth, head)
                    over = head - water
                if water:
                    triangle = 0.5 * self.gamma_w * water**2
                    rectangle = self.gamma_w * over * water
                    H += triangle + rectangle
                    couple += triangle * (base(b) + water / 3 - y) + rectangle * (
                        base(b) + water / 2 - y
                    )
                    r["crack_thrust"] = triangle + rectangle
            soil = self._layer_at(y, x)
            slices.append(
                {
                    "x_mid": x,
                    "right": b,
                    "base_y": y,
                    "width": width,
                    "height": h,
                    "alpha_deg": math.degrees(math.asin(sn)),
                    "sin": sn,
                    "cos": cs,
                    "base_length": width / cs,
                    "W": W,
                    "u": u,
                    "c_base": soil["c"]
                    + soil.get("c_gradient", 0) * max(0.0, soil.get("c_datum", 0) - y),
                    "phi_base": soil["phi"],
                    "horizontal": H,
                    "vertical": V,
                    "couple": couple,
                }
            )
            if self.ponds:
                mechanics.reservoir(self, slices[-1], a, b)
            mechanics.strength_at(soil, slices[-1])
        if self.pressure_field is not None:
            points = [(s["x_mid"], s["base_y"]) for s in slices]
            if self.pressure_domain is not None:
                outside = int(
                    np.count_nonzero(self.pressure_domain.find_simplex(points) < 0)
                )
                if outside:
                    if self.pressure_extrapolation == "reject":
                        return dict(
                            r,
                            FS=None,
                            converged=False,
                            note="Slip base outside pressure grid",
                        )
                    r["extrapolated_slices"] = outside
            pressures = self.pressure_field(points)
            if not np.isfinite(pressures).all():
                return dict(
                    r, FS=None, converged=False, note="Slip base outside pressure grid"
                )
            for s, u in zip(slices, pressures):
                s["u"] = max(0.0, float(u))
                if u < 0:
                    soil = self._layer_at(s["base_y"], s["x_mid"])
                    s["suction"] = -float(u)
                    s["c_base"] += s["suction"] * math.tan(
                        math.radians(soil.get("phi_b", 0))
                    )
        r.update(
            slices=slices,
            num_slices=len(slices),
            x_entry=edges[0],
            x_exit=edges[-1],
            end_heights=(base(edges[0]), base(edges[-1])),
        )
        if self.supports:
            mechanics.apply_supports(self, base, r)
        if self.mode == "sarma":
            for s in slices[:-1]:
                x = s["right"]
                h = self.surface_y(x) - base(x)
                soil = self._layer_at(base(x) + h / 2, x)
                if any(
                    k in soil
                    for k in (
                        "directional",
                        "power",
                        "hoek_brown",
                        "joints",
                        "c_gradient",
                    )
                ):
                    raise ValueError(
                        "Sarma face requires constant Mohr-Coulomb parameters"
                    )
                if self.pressure_field is not None or self.ru is not None:
                    raise ValueError(
                        "Sarma face pressure requires a water line or dry model"
                    )
                level = self._water_elev(x)
                wet = max(0.0, level - base(x))
                s["side"] = {
                    "angle": 0.0,
                    "length": h,
                    "c": soil["c"],
                    "phi": soil["phi"],
                    "U": self.gamma_w * (wet**2 - max(0.0, wet - h) ** 2) / 2,
                }
        solved = solve(self, r)
        return self._review(solved)

    def _review(self, solved):
        slices = solved["slices"]
        warnings = solved["warnings"] = []
        if solved.get("extrapolated_slices"):
            warnings.append(
                f"Pressure extrapolated on {solved['extrapolated_slices']} slices"
            )
        if self.mode == "ordinary":
            solved["ordinary_pressure"] = self.ordinary_pressure
            if (
                solved.get("FS")
                and abs(solved["FS_other_pressure"] / solved["FS"] - 1) > 0.05
            ):
                warnings.append(
                    "Ordinary FS changes over 5% with the other pore-force convention. Repeat the search under both conventions."
                )
        if solved.get("converged"):
            # Separate tensile base contact from interslice thrust. Bishop
            # does not enforce horizontal closure and has no usable side test.
            weight = sum(s["W"] for s in slices)
            side = self.mode in (
                "mp",
                "spencer",
                "janbu",
                "swedish",
                "lowe",
                "corps1",
                "corps2",
            )
            tension = [i for i, s in enumerate(slices) if s["N_eff"] < 0]
            faces = [
                i
                for i, s in enumerate(slices[:-1])
                if side and s["E_right"] < -1e-7 * weight
            ]
            solved["contact_review"] = {
                "base_indices": tension,
                "side_indices": faces,
                "minimum_stress": min(s["N_eff"] / s["base_length"] for s in slices),
                "base_fraction": sum(slices[i]["base_length"] for i in tension)
                / sum(s["base_length"] for s in slices),
                "side_checked": side,
                "min_side_ratio": min(
                    (s["E_right"] / weight for s in slices[:-1] if side and weight > 0),
                    default=None,
                ),
                "crest_only": bool(tension)
                and tension == list(range(tension[0], len(slices))),
            }
            if self.mode == "sarma" and any(
                s["side_effective"] < -1e-7 for s in slices
            ):
                warnings.append("Tensile interslice force")
            if any(s["N_eff"] < 0 for s in slices):
                warnings.append(
                    "Tensile effective normal. Review cracking and pore pressures."
                )
            if self.mode in ("mp", "spencer") and min(
                s["E_right"] for s in slices
            ) < -1.0e-7 * sum(s["W"] for s in slices):
                warnings.append(
                    "Tensile interslice force. Check admissibility before using this result."
                )
        return solved

    def _contact_edges(self, edges, xc, yc, radius):
        """Cut circular slices at grade corners and intersections with soil contacts."""
        a, b = edges[0], edges[-1]
        cuts = [x for x, y in (self.ground or [(0, 0), (self.L_slope, self.H)])]
        lines = []
        for d in self.layers[:-1]:
            if "boundary" in d:
                pts = d["boundary"]
                lines.append(
                    [
                        (min(a, pts[0][0]), pts[0][1]),
                        *pts,
                        (max(b, pts[-1][0]), pts[-1][1]),
                    ]
                )
            elif math.isfinite(d["bottom_elev"]):
                lines.append([(a, d["bottom_elev"]), (b, d["bottom_elev"])])
        for region in self.regions:
            pts = region["points"]
            lines.append([*pts, pts[0]])
        for line in lines:
            cuts.extend(x for x, y in line)
            for (x, y), (u, v) in itertools.pairwise(line):
                dx, dy = u - x, v - y
                norm = dx * dx + dy * dy
                if norm == 0:
                    continue
                mid = ((xc - x) * dx + (yc - y) * dy) / norm
                disc = (
                    radius**2 - (x + mid * dx - xc) ** 2 - (y + mid * dy - yc) ** 2
                ) / norm
                if disc >= 0:
                    for t in (mid - math.sqrt(disc), mid + math.sqrt(disc)):
                        if 0 <= t <= 1 and y + t * dy <= yc:
                            cuts.append(x + t * dx)
        tol = self.H * 1e-9
        for x in cuts:
            if a < x < b and all(abs(x - z) > tol for z in edges):
                edges.append(x)
        return sorted(edges)

    def analyze_circle(
        self, xc, yc, R, num_slices=None, *, entry_range=None, exit_range=None
    ):
        """Solve each continuous sliding mass and return the lowest valid FS."""
        if not all(map(math.isfinite, (xc, yc, R))) or R <= 0:
            raise ValueError("Invalid circle")
        n = self._count(self.num_slices if num_slices is None else num_slices)
        base = lambda x: yc - math.sqrt(max(0.0, R**2 - (x - xc) ** 2))
        contacts = self._circle_surface_intersections(xc, yc, R)
        cracks = (
            self._circle_surface_intersections(xc, yc, R, self.crack_depth)
            if self.crack_depth
            else []
        )
        candidates = []
        spans = list(itertools.pairwise(contacts))
        # A crack can terminate an arc before it turns vertically under a high crest.
        if (
            cracks
            and contacts
            and cracks[-1] > contacts[-1]
            and self.surface_y(cracks[-1]) > yc
        ):
            spans.append((contacts[-1], cracks[-1]))
        for a, b in spans:
            mid = (a + b) / 2
            if self.surface_y(mid) <= base(mid) + 1e-10 * self.H or self.surface_y(
                b
            ) <= self.surface_y(a):
                continue
            if self.crack_depth:
                hits = [x for x in cracks if a < x <= b]
                if not hits:
                    continue
                b = hits[-1]
            if (
                entry_range
                and not entry_range[0] - self.H * 1e-8
                <= a
                <= entry_range[1] + self.H * 1e-8
            ):
                continue
            if (
                exit_range
                and not exit_range[0] - self.H * 1e-8
                <= b
                <= exit_range[1] + self.H * 1e-8
            ):
                continue
            edges = [a + (b - a) * i / n for i in range(n)] + [b]
            if self.resolve_contacts:
                edges = self._contact_edges(edges, xc, yc, R)
            rec = {"xc": xc, "yc": yc, "R": R, "lowest": base(min(b, max(a, xc)))}
            candidates.append(self._slices(rec, base, lambda x: (x - xc) / R, edges))
        if not candidates:
            return {
                "xc": xc,
                "yc": yc,
                "R": R,
                "FS": None,
                "converged": False,
                "note": "No connected uphill span",
            }
        best = min(
            candidates, key=lambda r: r["FS"] if r["FS"] is not None else math.inf
        )
        best["contact_count"] = len(contacts)
        return best

    def analyze_surface(self, points, num_slices=None, *, resolve_layers=False):
        """Specified piecewise-linear base. Both ends must daylight, or end at the crack."""
        pts = profile(points)
        a, b = pts[0][0], pts[-1][0]
        tol = self.H * 1e-7
        if self.ground and (a < self.ground[0][0] or b > self.ground[-1][0]):
            raise ValueError("Path extends beyond ground")
        if (
            abs(pts[0][1] - self.surface_y(a)) > tol
            or abs(pts[-1][1] + self.crack_depth - self.surface_y(b)) > tol
        ):
            raise ValueError(
                "Endpoints must meet grade or the specified crest crack base"
            )
        knots = sorted(
            {x for x, y in pts}
            | {
                x
                for x, y in (self.ground or [(0, 0), (self.L_slope, self.H)])
                if a < x < b
            }
        )
        if any(interp(pts, x) >= self.surface_y(x) - tol for x in knots[1:-1]):
            raise ValueError("Disconnected path")
        n = self._count(self.num_slices if num_slices is None else num_slices)
        if resolve_layers:
            # Preserve grade and path corners. A single midpoint must never
            # assign an entire slice to the wrong side of a material contact.
            splits = set()
            for layer in self.layers:
                splits.update(x for x, _ in layer.get("dip_profile", []) if a < x < b)
            for layer in self.layers[:-1]:
                boundary = layer.get("boundary")

                def difference(x, layer=layer, boundary=boundary):
                    return interp(pts, x) - (
                        interp(boundary, x) if boundary else layer["bottom_elev"]
                    )

                stations = sorted(
                    set(knots) | {x for x, y in (boundary or []) if a < x < b}
                )
                for x, z in itertools.pairwise(stations):
                    left, right = difference(x), difference(z)
                    if left * right < 0:
                        splits.add(x + (z - x) * left / (left - right))
                    if left == 0:
                        splits.add(x)
            for x in sorted(splits):
                if all(abs(x - u) > self.H * 1e-9 for u in knots):
                    knots.append(x)
            knots.sort()
        edges = []
        for x, z in itertools.pairwise(knots):
            count = max(1, round(n * (z - x) / (b - a)))
            edges.extend(x + (z - x) * i / count for i in range(count))
        edges.append(b)

        def sine(x):
            i = bisect_right(pts, (x, math.inf))
            dx = pts[i][0] - pts[i - 1][0]
            dy = pts[i][1] - pts[i - 1][1]
            return dy / math.hypot(dx, dy)

        return self._slices({"path": pts}, lambda x: interp(pts, x), sine, edges)

    def refine_surface(
        self,
        points,
        *,
        move_ends=True,
        iterations=150,
        resolve_layers=False,
        horizontal_only=False,
        confirm_slices=None,
        mesh_tolerance=0.01,
    ):
        """Local search on polyline vertices.

        horizontal_only keeps internal elevations fixed on irregular paths.
        resolve_layers splits every trial at material contacts, including
        the starting surface. Endpoints follow grade when free to move.
        With confirm_slices, reject branch changes before they can become
        the incumbent. The returned FS and residuals use the finer count.
        """
        if confirm_slices is not None and (
            self._count(confirm_slices) <= self.num_slices or not 0 < mesh_tolerance < 1
        ):
            raise ValueError("Check confirmation slices and relative tolerance")

        def evaluate(path):
            r = self.analyze_surface(path, resolve_layers=resolve_layers)
            if confirm_slices is None or not self._valid(r):
                return r
            fine = self.analyze_surface(
                path, confirm_slices, resolve_layers=resolve_layers
            )
            if self._valid(fine):
                fine["coarse_FS"] = r["FS"]
                fine["mesh_change"] = abs(r["FS"] / fine["FS"] - 1)
                if fine["mesh_change"] > mesh_tolerance:
                    fine.update(
                        FS=None,
                        converged=False,
                        note="Excessive change on slice refinement",
                    )
            return fine

        path = profile(points)
        initial = evaluate(path)
        if not self._valid(initial):
            return initial
        best = initial

        def objective(vec):
            nonlocal best
            a, b = vec[:2] if move_ends else (path[0][0], path[-1][0])
            coords = iter(vec[2:] if move_ends else vec)
            interior = (
                zip(coords, (y for _, y in path[1:-1]))
                if horizontal_only
                else zip(coords, coords)
            )
            trial = [
                (a, self.surface_y(a)),
                *interior,
                (b, self.surface_y(b) - self.crack_depth),
            ]
            try:
                res = evaluate(trial)
            except ValueError:
                return 1.0e6
            if not self._valid(res):
                return 1.0e6
            if res["FS"] < best["FS"]:
                best = res
            return res["FS"]

        seed = [path[0][0], path[-1][0]] if move_ends else []
        seed.extend(
            v for pair in path[1:-1] for v in (pair[:1] if horizontal_only else pair)
        )
        if seed:
            fit = minimize(
                objective, seed, method="Nelder-Mead", options={"maxiter": iterations}
            )
            best["refinement_converged"] = bool(fit.success)
        return best

    def search_surfaces(self, paths):
        """Compare specified noncircular paths, including weak-layer mechanisms."""
        results = [self.analyze_surface(p) for p in paths]
        valid = [r for r in results if self._valid(r)]
        best = min(valid, key=lambda r: r["FS"], default=None)
        return {
            "critical": best,
            "warnings": best["warnings"] if best else [],
            "n_trials": len(results),
            "n_valid": len(valid),
            "trials": valid,
        }

    @staticmethod
    def _valid(r):
        return (
            r.get("converged", False)
            and r.get("FS") is not None
            and 0 < r["FS"] < math.inf
            and all(
                abs(r.get(k, 0)) <= 1.0e-7
                for k in ("force_residual", "moment_residual")
            )
        )

    def search_critical_circle(
        self,
        xc_range=None,
        yc_range=None,
        n_centers=10,
        n_radii=8,
        max_depth_below_toe=None,
        *,
        entry_range=None,
        exit_range=None,
        min_depth=0.0,
        refine=True,
    ):
        """Search centers, exact toe/crest contacts and shallow face arcs, then refine."""
        H, L = self.H, self.L_slope
        depth = H if max_depth_below_toe is None else max_depth_below_toe
        xr = xc_range or (-0.5 * L, 1.5 * L)
        yr = yc_range or (1.01 * H, 4 * H)
        for bounds in (xr, yr, entry_range, exit_range):
            if bounds is not None and not -math.inf < bounds[0] <= bounds[1] < math.inf:
                raise ValueError("Invalid search range")
        if not (
            0 <= depth < math.inf
            and 0 <= min_depth < math.inf
            and n_centers >= 2
            and n_radii >= 2
        ):
            raise ValueError("Invalid search density or depth")
        trials = []
        rejected = Counter()
        best = None

        def trial(v):
            nonlocal best
            x, y, r = map(float, v)
            if entry_range and entry_range[0] == entry_range[1]:
                r = math.hypot(x - entry_range[0], y - self.surface_y(entry_range[0]))
            if not (xr[0] <= x <= xr[1] and yr[0] <= y <= yr[1] and 0 < r < math.inf):
                return 1e6
            res = self.analyze_circle(
                x, y, r, entry_range=entry_range, exit_range=exit_range
            )
            if not self._valid(res):
                rejected[res.get("note", "Invalid solution")] += 1
                return 1e6
            # The deepest point of the full circle may lie outside the sliding mass.
            if res["lowest"] < -depth - H * 1e-9:
                rejected["Below allowed base"] += 1
                return 1e6
            if max(s["height"] for s in res["slices"]) < min_depth:
                rejected["Too shallow"] += 1
                return 1e6
            trials.append(
                {k: res[k] for k in ("xc", "yc", "R", "FS", "x_entry", "x_exit")}
            )
            if best is None or res["FS"] < best["FS"]:
                best = res
            return res["FS"]

        # Include points whose projections lie on the face, even when
        # the trial circle is too small to reach either end of the slope.
        faces = self.ground or [(0.0, 0.0), (L, H)]
        for x in np.linspace(*xr, n_centers):
            for y in np.linspace(*yr, n_centers):
                radii = {math.hypot(x - a, y - b) for a, b in faces}
                low = min(radii)
                for (a, b), (u, v) in itertools.pairwise(faces):
                    t = ((x - a) * (u - a) + (y - b) * (v - b)) / (
                        (u - a) ** 2 + (v - b) ** 2
                    )
                    if 0 < t < 1:
                        low = min(
                            low, math.hypot(x - a - t * (u - a), y - b - t * (v - b))
                        )
                if low < y + depth:
                    radii.update(
                        np.linspace(
                            low + min(0.0001 * H, (y + depth - low) / 2),
                            y + depth,
                            n_radii,
                        )
                    )
                if entry_range and entry_range[0] == entry_range[1]:
                    radii = {low}
                for r in sorted(radii):
                    trial((x, y, r))
        for (a, b), (u, v) in itertools.pairwise(faces):
            if v <= b:
                continue
            length = math.hypot(u - a, v - b)
            for fraction in (0.25, 0.5, 0.75):
                for chord in (0.05, 0.2, 0.4):
                    r = 1.5 * H
                    if chord * length >= 2 * r:
                        continue
                    d = math.sqrt(r * r - (chord * length / 2) ** 2) / length
                    trial(
                        (
                            a + fraction * (u - a) - d * (v - b),
                            b + fraction * (v - b) + d * (u - a),
                            r,
                        )
                    )
        if best and refine:
            seeds = []
            for t in sorted(trials, key=lambda row: row["FS"]):
                seed = [t["xc"], t["yc"], t["R"]]
                if all(math.dist(seed, q) > 0.2 * H for q in seeds):
                    seeds.append(seed)
                if len(seeds) == 3:
                    break
            for seed in seeds:
                minimize(
                    trial,
                    seed,
                    method="Nelder-Mead",
                    options={"maxiter": 80, "xatol": 0.0001 * H, "fatol": 1.0e-6},
                )
        warnings = []
        if best:
            if (
                min(
                    best["xc"] - xr[0],
                    xr[1] - best["xc"],
                    best["yc"] - yr[0],
                    yr[1] - best["yc"],
                    best["lowest"] + depth,
                )
                < H * 0.001
            ):
                warnings.append("Minimum near search boundary. Check wider bounds.")
            if max(s["height"] for s in best["slices"]) < H * 0.01:
                warnings.append(
                    "Very shallow mechanism. Check surface strength and depth limits."
                )
            warnings.extend(best["warnings"])
        return {
            "critical": best,
            "trials": trials,
            "n_trials": len(trials) + sum(rejected.values()),
            "n_valid": len(trials),
            "rejected": dict(rejected),
            "warnings": warnings,
        }

    def run(self):
        """Interactive terminal flow for the OMS slope stability calculator."""
        print_header(self.METHOD_TITLE)
        try:
            H = prompt_float(f"Slope height H (ft) [{self.H}]: ", self.H)
            beta = prompt_float(
                f"Slope angle (deg from horizontal) [{self.beta_deg}]: ", self.beta_deg
            )

            n_strata = prompt_int("Number of soil strata [1]: ", 1)
            if n_strata <= 1:
                lay = self.layers[0]
                gamma = prompt_float(
                    f"Moist unit weight gamma (pcf) [{lay['gamma']}]: ", lay["gamma"]
                )
                phi = prompt_float(
                    f"Friction angle phi' (deg) [{lay['phi']}]: ", lay["phi"]
                )
                c = prompt_float(f"Cohesion c' (psf) [{lay['c']}]: ", lay["c"])
                gs_raw = input(
                    "Saturated unit weight (pcf, blank = same as gamma): "
                ).strip()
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
                    layers.append(
                        {
                            "bottom_elev": bot,
                            "gamma": g,
                            "phi": p,
                            "c": cc,
                            "gamma_sat": float(gs) if gs else None,
                        }
                    )

            gwt_raw = input(
                "Phreatic surface depth below ground (ft, blank = dry): "
            ).strip()
            gwt = float(gwt_raw) if gwt_raw else None
            ru_raw = input(
                "Pore pressure ratio ru (blank = use phreatic surface): "
            ).strip()
            ru = float(ru_raw) if ru_raw else None
            n_slices = prompt_int(
                f"Slices per trial circle [{self.num_slices}]: ", self.num_slices
            )
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        self.__init__(
            slope_height=H,
            slope_angle_deg=beta,
            gamma=gamma,
            phi=phi,
            cohesion=c,
            gamma_sat=gamma_sat,
            gwt_depth=gwt,
            ru=ru,
            num_slices=n_slices,
            layers=layers,
            gamma_w=self.gamma_w,
        )
        self.print_report()

    def print_report(self, search_kwargs: dict | None = None) -> dict:
        """Run the critical-circle search and print a formatted summary."""
        results = self.search_critical_circle(**(search_kwargs or {}))

        print("\n" + "=" * 100)
        print(self.METHOD_TITLE)
        print("=" * 100)
        print(f"  Slope height H        : {self.H:.2f} ft")
        print(
            f"  Slope angle beta      : {self.beta_deg:.2f} deg "
            f"({1 / self.tan_beta:.2f}H : 1V)"
        )
        if len(self.layers) == 1:
            lay = self.layers[0]
            print(
                f"  Soil                  : gamma = {lay['gamma']:.1f} pcf, "
                f"phi = {lay['phi']:.1f} deg, c = {lay['c']:.1f} psf"
            )
        else:
            print("  Strata (top-down):")
            for lay in self.layers:
                bot = (
                    "profile"
                    if "boundary" in lay
                    else (
                        "-inf"
                        if math.isinf(lay["bottom_elev"])
                        else f"{lay['bottom_elev']:.1f}"
                    )
                )
                print(
                    f"    bottom elev {bot:>7} ft : gamma = {lay['gamma']:.1f} pcf, "
                    f"phi = {lay['phi']:.1f} deg, c = {lay['c']:.1f} psf"
                )
        if self.ru is not None:
            print(f"  Pore pressure         : ru = {self.ru:.3f}")
        elif self.pressure_field is not None:
            print("  Pore pressures interpolated from samples")
        elif self.water_line:
            print("  Piecewise linear piezometric line")
        elif self.gwt_depth is not None:
            print(f"  Phreatic surface      : {self.gwt_depth:.2f} ft below ground")
        else:
            print("  Pore pressure         : dry slope (u = 0)")
        if self.mode == "janbu":
            print("  Corrected Janbu" if self.janbu_corrected else "  Raw Janbu")
        elif self.mode == "ordinary":
            print(f"  Pressure convention = {self.ordinary_pressure}")
        print(f"  Slices per circle     : {self.num_slices}")
        print(
            f"  Trials                : {results['n_trials']} attempted, "
            f"{results['n_valid']} valid"
        )

        crit = results["critical"]
        if crit is None:
            print("\n  No valid trial circle found — widen the search ranges.")
            print("=" * 100)
            return results

        print("-" * 100)
        print(
            f"  CRITICAL CIRCLE: center = ({crit['xc']:.2f}, {crit['yc']:.2f}) ft, "
            f"R = {crit['R']:.2f} ft"
        )
        print(
            f"  Slip surface from x = {crit['x_entry']:.2f} to x = {crit['x_exit']:.2f} ft"
        )
        print(
            f"  Sum resisting = {crit['sum_resisting']:.1f}   "
            f"Sum driving = {crit['sum_driving']:.1f}   (lb per ft of slope)"
        )
        for key in (
            "force_residual",
            "moment_residual",
            "FS_uncorrected",
            "FS_corrected",
        ):
            if key in crit:
                print(f"  {key} = {crit[key]:.6g}")
        print(f"  FACTOR OF SAFETY = {crit['FS']:.3f}")
        print("-" * 100)
        print(
            f"  {'#':<4} {'x_mid':<8} {'h (ft)':<8} {'alpha':<8} {'l (ft)':<8} "
            f"{'W (lb)':<11} {'u (psf)':<9} {'N_eff':<11} {'Resist':<11} {'Drive':<11}"
        )
        for i, s in enumerate(crit["slices"], start=1):
            print(
                f"  {i:<4} {s['x_mid']:<8.2f} {s['height']:<8.2f} "
                f"{s['alpha_deg']:<8.2f} {s['base_length']:<8.2f} "
                f"{s['W']:<11.1f} {s['u']:<9.1f} {s['N_eff']:<11.1f} "
                f"{s['resisting']:<11.1f} {s['driving']:<11.1f}"
            )
        print("=" * 100)
        for line in results["warnings"]:
            print(line)
        return results


class BishopSimplifiedMethod(OrdinaryMethodOfSlices):
    mode = "bishop"
    METHOD_TITLE = "Bishop simplified"


class JanbuSimplifiedMethod(OrdinaryMethodOfSlices):
    mode = "janbu"
    METHOD_TITLE = "Janbu (corrected by default)"


class SpencerMethod(OrdinaryMethodOfSlices):
    mode = "spencer"
    METHOD_TITLE = "Spencer"


class MorgensternPriceMethod(OrdinaryMethodOfSlices):
    mode = "mp"
    METHOD_TITLE = "Morgenstern-Price"


class ModifiedSwedishMethod(OrdinaryMethodOfSlices):
    mode = "swedish"
    METHOD_TITLE = "Modified Swedish"


class CorpsOneMethod(OrdinaryMethodOfSlices):
    mode = "corps1"
    METHOD_TITLE = "Corps #1"


class CorpsTwoMethod(OrdinaryMethodOfSlices):
    mode = "corps2"
    METHOD_TITLE = "Corps #2"


class LoweKarafiathMethod(OrdinaryMethodOfSlices):
    mode = "lowe"
    METHOD_TITLE = "Lowe–Karafiath"


class SarmaMethod(OrdinaryMethodOfSlices):
    mode = "sarma"
    METHOD_TITLE = "Sarma vertical"
