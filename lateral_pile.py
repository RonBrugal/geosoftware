"""Single-pile beam-column analysis with nonlinear Winkler springs, in ft and lb.

Positive shear and deflection point in the same direction. M = EI y''.
Positive axial thrust acts in compression. See LATERAL_PILES.md for the
discretization, scope of the design checks, sources and input conventions.
"""
import math
from copy import copy

import numpy as np
from scipy.linalg import solveh_banded
from scipy.optimize import brentq

from cli import print_header, prompt_float
from lateral_soil import Spring, equivalent_tops, normalize, positive_curve, spring
from soil_profile import SoilColumn, check_value, positive
from soil_properties import Stratums_and_SoilProps

__all__ = ['LateralPileCapacity', 'LateralPileGroup', 'LateralAnalysisError']


class LateralAnalysisError(ValueError):
    """A displacement field could not be certified as a stable equilibrium."""


def _profile(value, z, name):
    if callable(value):
        values = np.array([value(x) for x in z], dtype=float)
    else:
        values = np.asarray(value, dtype=float)
        if values.ndim == 2:
            if values.shape[1] != 2 or len(values) < 2 or np.any(np.diff(values[:, 0]) <= 0):
                raise ValueError(f"{name} needs increasing (depth, value) pairs.")
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {name}.")
            values = np.interp(z, *values.T)
        elif not values.ndim:
            values = np.full_like(z, float(values))
    if values.shape != z.shape or not np.isfinite(values).all():
        raise ValueError(f"Supply a finite {name} at every node.")
    return values


class LateralPileCapacity:
    """Calculate lateral response under head load or prescribed head displacement.

    Soil layers and water depths start at grade. Profiles use depth from pile
    head. Displacements, including soil movement and prescribed head displacement,
    are in feet. The capacity method accepts its service movement limit in inches.
    """
    E_CONCRETE = 5.184e8
    GAMMA_W = 62.4

    def __init__(self, pile_diameter, pile_length, lateral_load=0.,
                 head_fixity='free', applied_moment=0., EI=None, pile_modulus=None,
                 layers=None, gamma=120., phi=32., cohesion=0., epsilon50=.01,
                 k_py=None, gwt_depth=None, J=.5, n_nodes=101, max_iter=200,
                 tol=1.e-7, relax=.5, *, model=None, loading='static',
                 axial_load=0., free_length=0., head_displacement=None,
                 soil_movement=0., distributed_load=0., georgiadis=False,
                 moment_curvature=None, p_multiplier=1.):
        self.b = positive(pile_diameter, 'Pile width')
        self.L = positive(pile_length, 'Pile length')
        self.free_length = check_value(free_length, 'Free length')
        if free_length >= self.L:
            raise ValueError("Pile must extend below grade.")
        self.head_fixity = head_fixity.lower()
        if self.head_fixity not in ('free', 'fixed'):
            raise ValueError("head_fixity must be free or fixed.")
        if self.head_fixity == 'fixed' and applied_moment:
            raise ValueError("Specify a moment only for a free head.")
        if head_displacement is not None and lateral_load:
            raise ValueError("Specify either head displacement or head shear.")
        if not all(math.isfinite(x) for x in (lateral_load, applied_moment, axial_load,
                                               head_displacement or 0.)):
            raise ValueError("Loads and displacements must be finite.")
        self.P, self.M_top, self.axial_load = lateral_load, applied_moment, axial_load
        self.head_displacement = head_displacement
        self.pile_modulus = pile_modulus
        if EI is None:
            E = self.E_CONCRETE if pile_modulus is None else positive(pile_modulus, 'E')
            EI = E*math.pi*self.b**4/64
        self.EI = positive(EI, 'EI')
        self.mc = None
        if moment_curvature is not None:
            self.mc = positive_curve(moment_curvature, 'Moment-curvature', increasing=True)
            self.EI = self.mc[1, 1]/self.mc[0, 1]
            if abs(self.M_top) > self.mc[1, -1]:
                raise ValueError("Applied moment exceeds section curve.")
        if loading not in ('static', 'cyclic'):
            raise ValueError("Use static or cyclic loading.")
        self.loading = loading
        self.gwt_depth = None if gwt_depth is None else check_value(gwt_depth, 'Water depth')
        self.J = check_value(J, 'J')
        self.p_multiplier = positive(p_multiplier, 'Group multiplier')
        if not isinstance(n_nodes, int) or n_nodes < 11:
            raise ValueError("n_nodes must be an integer >= 11.")
        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be positive.")
        self.max_iter = max_iter
        self.tol = positive(tol, 'Movement tolerance')
        self.relax = check_value(positive(relax, 'Relaxation'), 'Relaxation', 0, 1.)
        self.n_nodes, self.n = n_nodes, n_nodes-1
        self.h = self.L/self.n
        self.z = np.linspace(0., self.L, n_nodes)
        self.weights = np.full(n_nodes, self.h)
        self.weights[[0, -1]] *= .5
        self.movement = _profile(soil_movement, self.z, 'ground displacement')
        self.q = _profile(distributed_load, self.z, 'distributed load')
        defaults = dict(gamma=gamma, phi=phi, c=cohesion, epsilon50=epsilon50,
                        model=model, k_py=k_py)
        self.layers = normalize(layers, self.L-free_length, defaults, loading)
        self.georgiadis = georgiadis
        self.equivalent_depths = (equivalent_tops(self.layers, self._homogeneous)
                                  if georgiadis else [a['top'] for a in self.layers])
        self.springs = [self._spring(z) for z in self.z]

    @classmethod
    def from_borings_data(cls, borings_data, boring_id, pile_diameter,
                          pile_length, lateral_load, **kwargs):
        """Use measured lateral_layers when supplied. Otherwise check the SPT profile."""
        data = borings_data.get(boring_id)
        if not data:
            raise ValueError(f"No boring {boring_id}.")
        settings = data.get('spt_settings', {})
        kwargs.setdefault('gwt_depth', settings.get('gwt_depth'))
        if 'lateral_layers' in data:
            return cls(pile_diameter, pile_length, lateral_load,
                       layers=data['lateral_layers'], **kwargs)
        depths = data.get('depths', [])
        codes = data.get('soil types') or data.get('soil_types', [])
        counts = data.get('n160_values') or data.get('n60_values') or data.get('n_values', [])
        if not depths or len(depths) != len(codes) or len(counts) != len(depths):
            raise ValueError("Provide a soil code and SPT count at every depth.")
        weights = data.get('unit_weight_layers') or []
        SoilColumn(0, layers=weights)  # also validates ordered weight boundaries
        layers = []
        top = 0.
        for i, (depth, code, count) in enumerate(zip(depths, codes, counts)):
            positive(depth-top, 'SPT depth increment')
            if code not in range(1, 7):
                raise ValueError("SPT soil codes must be 1 to 6.")
            check_value(count, 'SPT count for correlation (use measured layers outside range)', 0, 50)
            soil = Stratums_and_SoilProps(thickness=depth-top, n_value=count, soil_type=code)
            if soil.phi > 50:
                raise ValueError("Inferred friction angle exceeds 50 degrees. Use measured layers.")
            bottom = depth if i+1 < len(depths) else max(depth, pile_length)
            for boundary in [x for x, _ in weights if top < x < bottom] + [bottom]:
                gamma = next((w for x, w in reversed(weights) if x <= top),
                             settings.get('unit_weight', soil.unit_weight))
                layers.append(dict(thickness=boundary-top, gamma=gamma, phi=soil.phi,
                                   c=soil.cohesion*1000))
                top = boundary
        return cls(pile_diameter, pile_length, lateral_load, layers=layers, **kwargs)

    def _stress(self, lay, top, length):
        dry = length if self.gwt_depth is None else min(length, max(0., self.gwt_depth-top))
        wet = length-dry
        effective = lay.get('gamma_sat', lay['gamma']) - self.GAMMA_W
        if wet > 0 and effective <= 0:
            raise ValueError("Below groundwater use saturated weight above 62.4 pcf.")
        return dry*lay['gamma'] + wet*effective

    def _homogeneous(self, lay, z):
        return spring(lay, z, self._stress(lay, 0., z), self.b,
                      self.gwt_depth is not None and z >= self.gwt_depth, self.J, self.loading)

    def _spring(self, depth):
        z = depth-self.free_length
        if z < -1.e-10:
            return Spring('air', 0., 0.)
        z = max(z, 0.)
        stress = 0.
        for i, lay in enumerate(self.layers):
            inside = z <= lay['bot']+1.e-10 or i == len(self.layers)-1
            if inside and self.georgiadis:
                return self._homogeneous(lay, self.equivalent_depths[i]+z-lay['top'])
            stress += self._stress(lay, lay['top'], (z if inside else lay['bot'])-lay['top'])
            if inside:
                return spring(lay, z, stress, self.b,
                              self.gwt_depth is not None and z >= self.gwt_depth,
                              self.J, self.loading)

    def p_y_curves(self, depths=None, n_points=40, y_max=None):
        if depths is None:
            depths = [self.free_length + (self.L-self.free_length)*f for f in (.05, .2, .5)]
        ys = np.linspace(0., .1*self.b if y_max is None else positive(y_max, 'y_max'), n_points)
        out = {}
        for d in depths:
            nd = self._spring(check_value(d, 'Depth', 0, self.L))
            out[round(d, 2)] = dict(y=ys.tolist(), model=nd.model, effective_depth=nd.depth,
                                    p=[self.p_multiplier*nd.resistance(x) for x in ys])
        return out

    def _secants(self, movement):
        # Same linear continuation for the solve and the output in the tiny
        # neighborhood of zero where fractional power laws have infinite slope.
        d = np.maximum(np.abs(movement), 1.e-12)
        return self.p_multiplier*np.array([s.resistance(u) for s, u in zip(self.springs, d)])/d

    def _stiffness(self, curvature):
        if self.mc is None:
            return np.full(self.n_nodes, self.EI)
        k, m = self.mc
        x = np.maximum(abs(curvature), 1.e-16)
        return np.interp(x, k, m)/x

    def _bands(self, es, ei):
        """Lower bands of D2.T EI D2 - P D1.T D1 + springs, in lb/ft."""
        h = self.h
        a = np.zeros((3, self.n_nodes))
        a[0] = es*self.weights
        k = ei[1:-1]/h**3
        a[0, :-2] += k
        a[0, 1:-1] += 4*k
        a[0, 2:] += k
        a[1, :-2] -= 2*k
        a[1, 1:-1] -= 2*k
        a[2, :-2] = k
        if self.head_fixity == 'fixed':
            a[0, :2] += 2*ei[0]/h**3
            a[1, 0] -= 2*ei[0]/h**3
        a[0, :-1] -= self.axial_load/h
        a[0, 1:] -= self.axial_load/h
        a[1, :-1] += self.axial_load/h
        return a

    def _linear(self, es, ei):
        a = self._bands(es, ei)
        rhs = (self.q + es*self.movement)*self.weights
        rhs[0] += self.P + self.M_top/self.h
        rhs[1] -= self.M_top/self.h
        try:
            if self.head_displacement is None:
                return solveh_banded(a, rhs, lower=True)
            d = self.head_displacement
            rhs[1:3] -= a[1:, 0]*d
            return np.r_[d, solveh_banded(a[:, 1:], rhs[1:], lower=True)]
        except np.linalg.LinAlgError as exc:
            raise LateralAnalysisError("Unstable or singular pile stiffness. Check thrust and support.") from exc

    def _curvature(self, y):
        k = np.zeros_like(y)
        k[1:-1] = np.diff(y, 2)/self.h**2
        if self.head_fixity == 'fixed':
            k[0] = 2*(y[1]-y[0])/self.h**2
        elif self.mc is None:
            k[0] = self.M_top/self.EI
        else:
            k[0] = math.copysign(np.interp(abs(self.M_top), self.mc[1], self.mc[0]), self.M_top)
        return k

    def plastic_limit(self, eccentricity=0.):
        """Rigid-plastic soil collapse for monotone capped springs and M = H*e.
        Minimize resisting virtual work over translations and rotations around
        each possible neutral point. This excludes pile and service limits.
        """
        if (self.axial_load or np.any(self.movement) or np.any(self.q)
                or self.head_displacement is not None or self.loading != 'static'
                or any(s.model == 'wet_stiff_clay' or
                       (s.model == 'custom' and np.any(np.diff(s.params[1]) < 0))
                       for s in self.springs)):
            return None
        caps = self.weights*self.p_multiplier*np.array([s.multiplier*s.limit for s in self.springs])
        if not np.isfinite(caps).all():
            return None
        total = float(caps.sum())
        if self.head_fixity == 'fixed':
            return total
        return min([total] + [float(caps @ abs(self.z-depth))/abs(depth+eccentricity)
                              for depth in self.z if abs(depth+eccentricity) > 1.e-12])

    @staticmethod
    def section_moment(head_shear, head_moment, thrust, depth, y_head, y_section,
                       reaction_moment=0.):
        """Section moment in lb-ft. Reaction moment includes net soil above the cut."""
        return head_moment + head_shear*depth + thrust*(y_head-y_section) - reaction_moment

    def solve(self):
        """Return only equilibrated responses. Raise on overload or iteration failure."""
        # Work relative to the deep ground motion. A rigid translation of the
        # entire system must introduce exactly zero strain, even for stiff clay.
        offset = self.movement[-1]
        if offset:
            case = copy(self)
            case.movement = self.movement-offset
            if case.head_displacement is not None:
                case.head_displacement -= offset
            result = case.solve()
            result['y'] += offset
            result['y_in'] = result['y']*12
            result['y_head'] = float(result['y'][0])
            result['y_head_in'] = result['y_head']*12
            return result
        max_force = self.weights @ np.array([s.multiplier*s.limit for s in self.springs])
        if self.head_displacement is None:
            if abs(self.P + self.weights @ self.q) > self.p_multiplier*max_force:
                raise LateralAnalysisError("Applied shear exceeds the total soil resistance bound.")
            limit = self.plastic_limit(self.M_top/self.P) if self.P else None
            if limit is not None and abs(self.P) >= limit:
                raise LateralAnalysisError("Load reaches soil collapse under force and moment equilibrium.")
        es = self._secants(np.full_like(self.z, .001*self.b))
        ei = np.full_like(self.z, self.EI)
        previous = np.zeros_like(self.z)
        for step in range(1, self.max_iter+1):
            y = self._linear(es, ei)
            if not np.isfinite(y).all() or np.max(abs(y-self.movement)) > 10*self.L:
                raise LateralAnalysisError("Excessive or nonfinite displacement. Check stability.")
            relative = y-self.movement
            k = self._curvature(y)
            new_ei, new_es = self._stiffness(k), self._secants(relative)
            p = new_es*relative
            m = new_ei*k
            if self.head_fixity == 'free':
                m[0] = self.M_top
            net = self.weights*(p-self.q)
            # Total shear includes the axial component N*y'. Mid-interval
            # differences plus the half tributary load give the cap reaction.
            shear = self.P
            if self.head_displacement is not None:
                shear = (m[1]-m[0]+self.axial_load*(y[1]-y[0]))/self.h + net[0]
            scale = max(1., abs(shear), abs(m[0])/self.L, np.sum(abs(net)))
            force_error = net.sum()-shear
            moment_error = net @ self.z + m[0] + self.axial_load*(y[0]-y[-1])
            spring_error = self.weights @ abs((es-new_es)*relative)
            section_error = np.max(abs((ei-new_ei)*k))
            if (np.max(abs(y-previous)) <= self.tol and
                    max(abs(force_error), abs(moment_error)/self.L, spring_error,
                        section_error/self.L) <= 2.e-6*scale):
                break
            previous = y
            es += self.relax*(new_es-es)
            ei += self.relax*(new_ei-ei)
        else:
            raise LateralAnalysisError("No balanced response within the iteration limit.")
        if self.mc is not None and np.max(abs(k)) > self.mc[0, -1]*(1+1.e-8):
            raise LateralAnalysisError("Section curvature exceeds the supplied moment-curvature curve.")
        # Independently sum the forces above each cut. This also detects an
        # unbalanced local section update even when end residuals cancel.
        arm_sum = self.z*np.cumsum(net) - np.cumsum(self.z*net)
        check_m = self.section_moment(shear, m[0], self.axial_load, self.z,
                                      y[0], y, arm_sum)
        cut_error = float(np.max(abs(check_m-m)))
        if cut_error > 1.e-5*scale*self.L:
            raise LateralAnalysisError("Section moments do not balance applied loads.")
        self._check_stability(relative, k)
        slope = np.gradient(y, self.h)
        slope[0] = 0. if self.head_fixity == 'fixed' else slope[0]-k[0]*self.h/2
        v = shear - np.cumsum(net) + .5*net
        v[0], v[-1] = shear, 0.
        peak = int(np.argmax(abs(m)))
        return dict(z=self.z, y=y, y_in=y*12., moment=m, slope=slope, shear=v,
                    soil_reaction=p, relative_displacement=relative, curvature=k,
                    EI_profile=new_ei, head_fixity=self.head_fixity, converged=True,
                    iterations=step, y_head=float(y[0]), y_head_in=float(y[0]*12),
                    M_head=float(m[0]), M_max=float(m[peak]), M_max_depth=float(self.z[peak]),
                    V_max=float(max(abs(v))), EI=self.EI, b=self.b, L=self.L, P=float(shear),
                    M_top=self.M_top, axial_load=self.axial_load, p_y_curves=self.p_y_curves(),
                    max_cut_error_lb_ft=cut_error, force_error_lb=float(force_error), moment_error_lb_ft=float(moment_error))

    calculate_response = solve

    def _check_stability(self, relative, k):
        """Require positive tangent stiffness on the unconstrained degrees of freedom."""
        x = abs(relative)
        dx = 1.e-10 + 1.e-6*x
        hi, lo = x+dx, np.maximum(x-dx, 0.)
        tangent = (self._secants(hi)*hi-self._secants(lo)*lo)/(hi-lo)
        ei = np.full_like(k, self.EI)
        if self.mc is not None:
            curvature, moment = self.mc
            index = np.searchsorted(curvature[1:], abs(k)).clip(max=len(curvature)-2)
            ei = (np.diff(moment)/np.diff(curvature))[index]
        bands = self._bands(tangent, ei)
        if self.head_displacement is not None:
            bands = bands[:, 1:]
        try:
            solveh_banded(bands, np.ones(bands.shape[1]), lower=True)
        except np.linalg.LinAlgError as exc:
            raise LateralAnalysisError("Nonpositive tangent stiffness at equilibrium.") from exc

    def _at_load(self, load, eccentricity):
        case = copy(self)
        case.P = load
        case.head_displacement = None
        if self.head_fixity == 'fixed' and eccentricity:
            raise ValueError("A fixed head develops its own restraint moment.")
        if not math.isfinite(eccentricity):
            raise ValueError("Load eccentricity must be finite.")
        case.M_top = self.M_top + eccentricity*load
        if self.mc is not None and abs(case.M_top) > self.mc[1, -1]:
            raise LateralAnalysisError("Head moment exceeds the supplied section curve.")
        return case.solve()

    def load_deflection(self, loads, *, eccentricity=0.):
        """Independent force-controlled points. Constant input moment plus H*e."""
        return [self._at_load(check_value(h, 'Load'), eccentricity) for h in loads]

    def capacity(
        self,
        max_load,
        *,
        service_limit_in=None,
        rotation_limit=None,
        moment_limit=None,
        shear_limit=None,
        eccentricity=0.0,
        steps=20,
        safety_factor=1.0,
    ):
        """First limit crossings in a positive lateral load sweep, in lb.

        Capacities not reached are None. A numerical stop is never a limit state.
        Safety factor applies to the strength limits only.
        """
        positive(max_load, "Search load")
        check_value(safety_factor, "Strength safety factor", 1.0)
        if not isinstance(steps, int) or steps < 2:
            raise ValueError("Use at least two load steps.")
        if self.head_displacement is not None:
            raise ValueError("Start capacity analysis from a load-controlled pile.")
        checks = {
            "movement": (service_limit_in, lambda r: r["y_head_in"]),
            "rotation": (rotation_limit, lambda r: r["slope"][0]),
            "bending": (moment_limit, lambda r: r["M_max"]),
            "shear": (shear_limit, lambda r: r["V_max"]),
        }
        checks = {
            name: (positive(limit, name), get)
            for name, (limit, get) in checks.items()
            if limit is not None
        }
        soil = None if self.M_top else self.plastic_limit(eccentricity)
        if not checks and soil is None:
            raise ValueError("Supply a movement, rotation or structural limit.")
        end = min(max_load, soil * (1.0 - 1.0e-5)) if soil is not None else max_load
        crossings, curve, reason = {}, [], None

        def residual(load, get, limit):
            return abs(get(self._at_load(load, eccentricity))) - limit

        def advance(h):
            r = self._at_load(h, eccentricity)
            for name, (limit, get) in checks.items():
                if name not in crossings and abs(get(r)) >= limit:
                    crossings[name] = (
                        brentq(
                            residual,
                            curve[-1]["load_lb"],
                            h,
                            args=(get, limit),
                            xtol=0.001,
                        )
                        if curve
                        else 0.0
                    )
            curve.append(
                dict(
                    load_lb=float(h),
                    movement_in=r["y_head_in"],
                    rotation_rad=float(r["slope"][0]),
                    moment_lb_ft=r["M_max"],
                    shear_lb=r["V_max"],
                )
            )

        for h in np.linspace(0.0, end, steps + 1):
            try:
                advance(h)
            except LateralAnalysisError as exc:
                if not curve:
                    raise
                reason = str(exc)
                # Resolve a service or structural crossing near the last stable load.
                high = h
                for _ in range(10):
                    mid = (curve[-1]["load_lb"] + high) / 2
                    try:
                        advance(mid)
                    except LateralAnalysisError:
                        high = mid
                break
        if soil is not None:
            crossings["soil"] = soil
        strength = {
            k: v for k, v in crossings.items() if k in ("bending", "shear", "soil")
        }
        service = {k: v for k, v in crossings.items() if k in ("movement", "rotation")}
        ultimate = min(strength.values(), default=None)
        tested = curve[-1]["load_lb"]
        # A soil-only analytical value cannot resolve untested structural criteria.
        unresolved_strength = self.mc is not None or any(
            k in checks and k not in crossings for k in ("bending", "shear")
        )
        if ultimate is not None and ultimate > tested and unresolved_strength:
            ultimate = None
        candidates = {**service, **{k: v / safety_factor for k, v in strength.items()}}
        governing = min(candidates, key=candidates.get) if candidates else None
        if governing and (
            candidates[governing] > tested
            or (
                ultimate is None
                and unresolved_strength
                and candidates[governing] * safety_factor > tested
            )
        ):
            governing = None
        return dict(
            curve=curve,
            limits_lb=crossings,
            governing=governing,
            service_lb=min(service.values(), default=None),
            ultimate_lb=ultimate,
            allowable_lb=candidates.get(governing),
            stop_reason=reason,
            unreached=sorted(set(checks) - crossings.keys()),
        )

    def print_results(self):
        r = self.solve()
        print("=" * 70)
        print("LATERAL PILE CAPACITY  (p-y method, Imperial)")
        print("=" * 70)
        print("\nGeometry & Loading:")
        print(f"  Diameter (b):               {self.b:.2f} ft")
        print(f"  Length (L):                 {self.L:.2f} ft")
        print(f"  Flexural rigidity (EI):     {self.EI:,.0f} lb-ft^2")
        print(f"  Head fixity:                {self.head_fixity}")
        print(f"  Lateral load (P):           {r['P']:,.0f} lb")
        if self.head_fixity == 'free':
            print(f"  Applied head moment (M):    {self.M_top:,.0f} lb-ft")
        gwt = "dry" if self.gwt_depth is None else f"{self.gwt_depth:.1f} ft"
        print(f"  Groundwater table:          {gwt}")

        print("\nConvergence:")
        status = "converged" if r['converged'] else "** NOT CONVERGED **"
        print(f"  {status} in {r['iterations']} iterations")

        print("\nResponse summary:")
        print(f"  Head deflection y_top:      {r['y_head_in']:.3f} in "
              f"({r['y_head']:.5f} ft)")
        print(f"  Head moment M_top:          {r['M_head']:,.0f} lb-ft")
        print(f"  Max bending moment:         {r['M_max']:,.0f} lb-ft "
              f"at z = {r['M_max_depth']:.1f} ft")
        print(f"  Max shear:                  {r['V_max']:,.0f} lb")

        print("\nProfile (every ~1/10 of length):")
        print(f"  {'z(ft)':>7} {'y(in)':>9} {'M(lb-ft)':>12} {'V(lb)':>11} "
              f"{'p(lb/ft)':>11}")
        step = max(1, self.n_nodes // 10)
        for i in range(0, self.n_nodes, step):
            print(f"  {r['z'][i]:7.1f} {r['y_in'][i]:9.3f} {r['moment'][i]:12.0f} "
                  f"{r['shear'][i]:11.0f} {r['soil_reaction'][i]:11.1f}")
        print("=" * 70)

    def _prompt(self):
        """Interactive terminal flow: prompt geometry/loading + layers, report."""
        print_header("Lateral Pile Capacity Calculator (p-y method)")
        try:
            b = prompt_float(f"Pile diameter b (ft) [{self.b}]: ", self.b)
            L = prompt_float(f"Pile length L (ft) [{self.L}]: ", self.L)
            fixity = input("Head fixity (free/fixed) [free]: ").strip() or 'free'
            P = prompt_float(f"Lateral load P (lb) [{self.P}]: ", self.P)
            M = 0.0
            if fixity == 'free':
                M = prompt_float("Applied head moment M (lb-ft) [0]: ", 0.0)
            ei_raw = input("Flexural rigidity EI (lb-ft^2, blank = concrete): ").strip()
            EI = float(ei_raw) if ei_raw else None
            gwt_raw = input("Groundwater depth (ft, blank = dry): ").strip()
            gwt = float(gwt_raw) if gwt_raw else None

            n_layers = int(prompt_float("Number of soil layers [1]: ", 1))
            layers = []
            for i in range(max(1, n_layers)):
                print(f"\n-- Layer {i + 1} --")
                thickness = prompt_float("  Thickness (ft) [20]: ", 20.0)
                gamma = prompt_float("  Unit weight gamma (pcf) [120]: ", 120.0)
                phi = prompt_float("  Friction angle phi (deg; 0 = clay) [32]: ", 32.0)
                c = prompt_float("  Cohesion / c_u (psf) [0]: ", 0.0)
                eps = prompt_float("  Clay strain eps50 (clay only) [0.01]: ", 0.01)
                layers.append({'thickness': thickness, 'gamma': gamma,
                               'phi': phi, 'c': c, 'epsilon50': eps})
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        self.__init__(pile_diameter=b, pile_length=L, lateral_load=P,
                      head_fixity=fixity, applied_moment=M, EI=EI,
                      layers=layers, gwt_depth=gwt)
        self.print_results()

    def run(self):
        try:
            self._prompt()
        except ValueError as exc:
            print(f"Analysis stopped. {exc}")


class LateralPileGroup:
    """Translating common cap with pinned or rotationally restrained heads.

    Each row is (pile template, count, p-multiplier). Row-specific soil profiles,
    thrust and section laws may differ. Head loads follow displacement compatibility.
    """
    def __init__(self, rows):
        self.rows = []
        for pile, count, multiplier in rows:
            if not isinstance(count, int) or count < 1:
                raise ValueError("Each row needs at least one pile.")
            if pile.P or pile.head_displacement is not None:
                raise ValueError("Apply head shear or displacement to the group only.")
            p = copy(pile)
            p.p_multiplier *= positive(multiplier, 'Row p-multiplier')
            self.rows.append((p, count))
        if not self.rows:
            raise ValueError("Supply at least one row.")

    def _response(self, movement):
        results = []
        for template, count in self.rows:
            p = copy(template)
            p.head_displacement = movement
            result = p.solve()
            results.append(dict(count=count, multiplier=p.p_multiplier,
                                row_load_lb=count*result['P'], pile=result))
        return dict(rows=results, y_head=movement, y_head_in=12*movement,
                    P=sum(row['row_load_lb'] for row in results),
                    M_max=max((row['pile']['M_max'] for row in results), key=abs),
                    V_max=max(row['pile']['V_max'] for row in results))

    def solve(self, *, head_displacement=None, lateral_load=None, max_displacement=1.):
        if (head_displacement is None) == (lateral_load is None):
            raise ValueError("Choose one group loading mode.")
        if head_displacement is not None:
            if not math.isfinite(head_displacement):
                raise ValueError("Group movement must be finite.")
            return self._response(head_displacement)
        positive(max_displacement, 'Group displacement search limit')
        target = check_value(lateral_load, 'Group shear')
        def residual(y):
            return self._response(y)['P']-target
        start = residual(0.)
        if abs(start) < 1.e-7:
            return self._response(0.)
        last, y = 0., min(.001, max_displacement)
        while True:
            trial = math.copysign(y, -start)
            if start*residual(trial) <= 0:
                answer = self._response(brentq(residual, *sorted([last, trial]), xtol=1.e-11))
                if abs(answer['P']-target) > 1.e-4*max(1., target):
                    raise LateralAnalysisError("Group shear does not balance the requested load.")
                return answer
            if y >= max_displacement:
                raise LateralAnalysisError("No group load crossing within the displacement search.")
            last, y = trial, min(2*y, max_displacement)
