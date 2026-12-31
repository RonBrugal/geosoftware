"""Lateral soil backbones. US customary units throughout except inside Rollins.
Equations and chart sources are listed in LATERAL_PILES.md.
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from soil_profile import check_value, positive

SANDS = ('api_sand', 'reese_sand')
CLAYS = ('soft_clay', 'stiff_clay', 'modified_stiff_clay', 'wet_stiff_clay')
MODELS = SANDS + CLAYS + ('elastic', 'custom', 'liquefied')
# Approximate digitization of Reese & Van Impe chart, RSPile lateral theory fig. 5.6.
_RATIOS = (0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5)
_AB = {
    'static': ((2.8, 2.45, 2.10, 1.72, 1.45, 1.22, 1.04, .93, .89, .88),
               (2.25, 1.88, 1.58, 1.28, 1.04, .87, .71, .60, .53, .50)),
    'cyclic': ((.68, .90, 1.04, 1.08, 1.02, .96, .92, .89, .88, .88),
               (.50, .72, .83, .87, .85, .79, .70, .60, .56, .55)),
}


def sand_k(phi, submerged):
    """Interpolate typical loose/medium/dense moduli (pci) through transition zones."""
    values = (20, 60, 60, 125) if submerged else (25, 90, 90, 225)
    return float(np.interp(phi, (28, 32, 35, 39), values))


def positive_curve(points, name, *, increasing=False):
    a = np.asarray(points, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all()
            or np.any(a[0] != 0) or np.any(np.diff(a[:, 0]) <= 0)
            or np.any(a[1:, 1] <= 0) or (increasing and np.any(np.diff(a[:, 1]) <= 0))):
        raise ValueError(f"{name} needs (0, 0), increasing abscissas and positive ordinates"
                         + (" increasing strictly." if increasing else "."))
    return a.T.copy()


def normalize(layers, length, defaults, loading):
    out, top = [], 0.
    if layers is None:
        layers = [dict(thickness=length)]
    for raw in layers:
        lay = {**defaults, **raw}
        if 'c_u' in raw and 'c' not in raw:
            lay['c'] = raw['c_u']
        extra = set(lay) - set(defaults) - {'thickness', 'c_u', 'gamma_sat', 'py', 'ks',
                                            'ks_gradient', 'p_multiplier', 'ca'}
        if extra:
            raise ValueError(f"Unknown layer fields {sorted(extra)}")
        bot = top + positive(lay.get('thickness', 0.), 'Layer thickness')
        lay.update(top=top, bot=bot)
        positive(lay['gamma'], 'Soil weight')
        positive(lay.get('gamma_sat', lay['gamma']), 'Saturated weight')
        check_value(lay['phi'], 'Friction angle', 0, 55)
        check_value(lay['c'], 'Undrained strength')
        positive(lay['epsilon50'], 'Strain at half strength')
        if lay['k_py'] is not None:
            positive(lay['k_py'], 'Initial modulus (pci)')
        model = lay['model'] or ('soft_clay' if lay['phi'] < 1 else 'api_sand')
        if model not in MODELS:
            raise ValueError(f"Choose a supported p-y model from {MODELS}")
        if model in SANDS and lay['phi'] < 1:
            raise ValueError("Sand requires a positive friction angle of at least 1 degree.")
        if model in CLAYS:
            positive(lay['c'], 'Clay undrained strength (psf)')
            positive(lay.get('ca', lay['c']), 'Average undrained strength')
        if model in ('modified_stiff_clay', 'wet_stiff_clay') and lay['k_py'] is None:
            raise ValueError("Supply the initial modulus k_py in pci for this clay.")
        if model == 'elastic':
            if sum(check_value(lay.get(k, 0.), k) for k in ('ks', 'ks_gradient')) <= 0:
                raise ValueError("Elastic soil needs ks (lb/ft²) or ks_gradient (lb/ft³).")
        if model == 'custom':
            lay['py'] = positive_curve(lay.get('py'), 'User p-y curve')
        if loading == 'cyclic' and model in CLAYS and model != 'soft_clay':
            raise ValueError("Supply a custom cyclic curve for stiff clay.")
        positive(lay.get('p_multiplier', 1.), 'Layer multiplier')
        lay['model'] = model
        out.append(lay)
        top = bot
    if not out:
        raise ValueError("Provide at least one layer.")
    out[-1]['bot'] = max(top, length)
    return out


@dataclass(frozen=True)
class Spring:
    model: str
    depth: float
    limit: float
    params: tuple = ()
    multiplier: float = 1.

    def resistance(self, y):
        """Non-negative p at a non-negative relative movement, lb/ft."""
        if not y or not self.limit:
            return 0.
        if y < 1.e-12:
            return self.multiplier * self._backbone(1.e-12) * (y/1.e-12)
        return self.multiplier * self._backbone(y)

    def _backbone(self, y):
        p, args = self.limit, self.params
        if self.model == 'elastic':
            return args[0] * y
        if self.model == 'api_sand':
            return p * math.tanh(args[0] * y / p)
        if self.model == 'reese_sand':
            k, ym, yu, pm, exponent = args
            if y >= yu:
                return p
            if not exponent:
                return p * y / yu
            if exponent == 1.:
                return min(k*y, pm+(p-pm)*(y-ym)/(yu-ym))
            if y <= ym:
                return min(k*y, pm*(y/ym)**exponent)
            return pm + (p-pm)*(y-ym)/(yu-ym)
        if self.model == 'soft_clay':
            y50, degradation = args
            r = y/y50
            if degradation is None or r <= 3:
                return p * min(1., .5*r**(1/3))
            # Matlock cyclic envelope. The shallow branch reaches residual at 15 y50.
            return p * .5 * 3**(1/3) * (1 - (1-degradation)*min(1., (r-3)/12))
        if self.model in ('stiff_clay', 'modified_stiff_clay'):
            y50, k = args
            return min(p, .5*p*(y/y50)**.25, k*y)
        if self.model == 'wet_stiff_clay':
            y50, k, a = args
            r = min(18*a, y/y50)
            t = min(r, 6*a)
            parabola = .5*math.sqrt(t) - .055*max(0., t/a-1)**1.25
            return min(k*y, p*max(0., parabola-.0625*(r-t)))
        if self.model == 'liquefied':
            scale, exponent = args
            return min(p, scale*min(y*304.8, 150.)**exponent)
        return float(np.interp(y, *args))


def spring(lay, z, stress, b, submerged, J, loading):
    """Build a spring at actual or equivalent depth z below grade."""
    model = lay['model']
    factor = lay.get('p_multiplier', 1.)
    def make(limit, *args):
        return Spring(model, z, limit, args, factor)

    if model == 'elastic':
        k = lay.get('ks', 0.) + z*lay.get('ks_gradient', 0.)
        return make(math.inf if k else 0., k)
    if model == 'custom':
        return make(float(max(lay['py'][1])), *lay['py'])
    if model == 'liquefied':
        # Rollins et al. (2005), SI with y in mm. Cap the reference response
        # at 150 mm or 15 kN/m before applying the diameter correction.
        d = min(b*.3048, 2.6)
        if d < .3:
            raise ValueError("Rollins requires pile diameter >= 0.3 m.")
        pd = 3.81*math.log(d)+5.6
        x = z*.3048+1.
        exponent = 2.85*x**(-.41)
        a = 3e-7*x**6.05 * (2.8*x**.11)**exponent
        unit = pd*.3048/.0044482216152605
        return make(unit*min(15., a*150**exponent), unit*a, exponent)
    k = (lay['k_py'] or sand_k(lay['phi'], submerged))*1728*z
    if model in CLAYS:
        su, eps = lay['c'], lay['epsilon50']
        ca = lay.get('ca', su)
        if model == 'wet_stiff_clay':
            pc = min(2*ca*b + stress*b + 2.83*ca*z, 11*su*b)
            a = float(np.interp(z/b, [0, .5, 1, 2, 3, 4], [.2, .34, .44, .54, .59, .6]))
            return make(pc, eps*b, k, a)
        pu = min((3*ca+stress)*b+J*ca*z, 9*su*b)
        if model == 'soft_clay':
            reduction = None
            if loading == 'cyclic':
                reduction = min(1., (stress*b + J*su*z)/(6*su*b))
            return make(pu, 2.5*eps*b, reduction)
        return make(pu, 2.5*eps*b, k if model == 'modified_stiff_clay' else math.inf)

    # Wedge vs deep-flow resistance, RSPile lateral theory Eqs. 15–16 and 19–24.
    phi = math.radians(lay['phi'])
    a, beta = phi/2, math.pi/4+phi/2
    tb = math.tan(beta)
    kp = tb*tb
    c1 = tb*(kp*math.tan(a) + .4*(math.tan(phi)*math.sin(beta)*(1/math.cos(a)+1)-math.tan(a)))
    c2 = kp - 1/kp
    c3 = kp**2*(kp+.4*math.tan(phi))-1/kp
    ps = stress * min(c1*z+c2*b, c3*b)
    if model == 'api_sand':
        A = .9 if loading == 'cyclic' else max(3-.8*z/b, .9)
        return make(A*ps, k)
    A, B = (float(np.interp(z/b, _RATIOS, values)) for values in _AB[loading])
    ym, yu = b/60, 3*b/80
    pu, pm = A*ps, B*ps
    e = (A/B - 1)*ym/(yu-ym)
    if k*ym < pm or not 0 < e < 1:
        # The initial ray may intersect the final line instead of the parabola.
        if k*yu > pu and k*ym < pm:
            return make(pu, k, ym, yu, pm, 1.)  # handled by min with final line
        e = 0.
    return make(pu, k, ym, yu, pm, e)


def equivalent_tops(layers, build):
    """Georgiadis. Equate cumulative ultimate resistance at every interface.
    'build' evaluates the homogeneous profile of one material at virtual depth.
    """
    tops = [0.0]

    def integral(lay, depth):
        if depth == 0:
            return 0.0
        # Composite midpoint quadrature avoids sampling either side of a contact.
        return (
            depth
            / 256
            * sum(build(lay, (i + 0.5) * depth / 256).limit for i in range(256))
        )

    def residual(depth, layer, force):
        return integral(layer, depth) - force

    for above, below in itertools.pairwise(layers):
        if "elastic" in (above["model"], below["model"]):
            raise ValueError(
                "Georgiadis requires finite soil resistance in every layer."
            )
        end = tops[-1] + above["thickness"]
        force = integral(above, end)
        upper = end
        while integral(below, upper) < force:
            upper *= 2
            if upper > 1e6:
                raise ValueError(
                    "Cannot bracket the equivalent depth. Check layer strengths."
                )
        tops.append(brentq(residual, 0.0, upper, args=(below, force)))
    return tops
