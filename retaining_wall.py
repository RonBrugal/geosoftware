"""Static wall stability per unit length, on a horizontal strip base.

Distances are from the toe towards the heel, elevations above the underside.
Forces are positive towards the toe (H) and down (V). Use consistent units.
See RETAINING_WALL.md for load conventions, references and model limitations.
"""
from dataclasses import dataclass
from math import cos, exp, inf, isfinite, pi, radians, sin, tan

import numpy as np

from caquot_kerisel import caquot_kerisel
from lateral_earth_pressures import LateralEarthPressure, integrate_pressure

__all__ = ["Action", "Water", "Soil", "WallSection", "Foundation", "RetainingWall",
           "base_uplift", "check_base", "global_stability"]


def _positive(**values):
    for name, x in values.items():
        if not isfinite(x) or x <= 0:
            raise ValueError(f"{name} must be finite and positive")


def _nonnegative(**values):
    for name, x in values.items():
        if not isfinite(x) or x < 0:
            raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class Action:
    """Applied load. x is the vertical force arm, z the horizontal force arm."""
    name: str
    h: float = 0.
    v: float = 0.
    x: float = 0.
    z: float = 0.

    def __post_init__(self):
        if not self.name or not all(isfinite(v) for v in (self.h, self.v, self.x, self.z)):
            raise ValueError("Supply a named action with finite loads and coordinates")

    @property
    def moment(self):
        """Positive moment resists rotation towards the toe."""
        return self.v*self.x - self.h*self.z


def base_uplift(width, toe_head, heel_head, gamma_w=9.81, method="linear", *, profile=None):
    """Integrate nonnegative pressure heads. Profile is a series of (x, head) pairs."""
    _positive(width=width, gamma_w=gamma_w)
    _nonnegative(toe_head=toe_head, heel_head=heel_head)
    if profile is not None:
        if method != "linear":
            raise ValueError("A measured head profile requires piecewise linear integration")
        points = list(profile)
        if (len(points) < 2 or tuple(points[0]) != (0., toe_head)
                or tuple(points[-1]) != (width, heel_head)):
            raise ValueError("Profile must run from (0, toe head) to (B, heel head)")
    elif method == "linear":
        points = [(0., toe_head), (width, heel_head)]
    elif method == "average":
        avg = (toe_head+heel_head)/2
        points = [(0., avg), (width, avg)]
    else:
        raise ValueError("Use linear or average base pressure")
    x, heads = zip(*points)
    if min(heads) < 0:
        raise ValueError("Negative uplift heads are unsupported")
    u, m = integrate_pressure(x, [gamma_w*y for y in heads])
    return Action("Base uplift", v=-u, x=m/u if u else width/2)


@dataclass(frozen=True)
class Water:
    """Heads above the base. Omit the object entirely for a dry foundation."""
    toe: float
    heel: float
    gamma: float = 9.81
    method: str = "linear"
    profile: tuple | None = None

    def __post_init__(self):
        _nonnegative(toe=self.toe, heel=self.heel)
        _positive(water_weight=self.gamma)


@dataclass(frozen=True)
class Soil:
    gamma: float
    phi: float
    delta: float = 0.
    gamma_sat: float | None = None

    def __post_init__(self):
        _positive(unit_weight=self.gamma)
        if not 0 <= self.delta <= self.phi < 90:
            raise ValueError("Require 0 ≤ interface friction ≤ soil friction < 90°")
        if self.gamma_sat is not None:
            _positive(saturated_weight=self.gamma_sat)

    def saturated(self, water_weight):
        if self.gamma_sat is None or self.gamma_sat <= water_weight:
            raise ValueError("Wet soil requires saturated unit weight above water unit weight")
        return self.gamma_sat


@dataclass(frozen=True)
class WallSection:
    """Vertical rear stem face. Omit slab, toe and heel for a gravity block."""
    height: float
    width: float
    gamma: float
    slab: float = 0.
    toe: float = 0.
    heel: float = 0.
    top: float | None = None

    def __post_init__(self):
        _positive(height=self.height, width=self.width, concrete_weight=self.gamma)
        _nonnegative(slab=self.slab, toe=self.toe, heel=self.heel)
        if self.slab >= self.height or ((self.toe or self.heel) and not self.slab):
            raise ValueError("A projecting footing needs 0 < slab thickness < H")
        if not 0 < self.crest <= self.stem:
            raise ValueError("Require 0 < crest width ≤ base width minus toe and heel")

    @property
    def stem(self):
        return self.width-self.toe-self.heel

    @property
    def crest(self):
        return self.top if self.top is not None else self.stem

    def weights(self):
        b, h = self.width, self.height-self.slab
        if self.slab:
            yield Action("Footing", v=self.slab*b*self.gamma, x=b/2, z=self.slab/2)
        yield Action("Stem", v=self.crest*h*self.gamma,
                     x=b-self.heel-self.crest/2, z=self.slab+h/2)
        taper = self.stem-self.crest
        if taper:
            yield Action("Stem taper", v=.5*taper*h*self.gamma,
                         x=self.toe+2*taper/3, z=self.slab+h/3)


@dataclass(frozen=True)
class Foundation:
    """Effective strength and weight for the bearing zone, in consistent units."""
    phi: float
    gamma_eff: float
    base_delta: float
    cohesion: float = 0.
    adhesion: float = 0.
    overburden: float = 0.
    ultimate: float | None = None
    inclination: bool = True

    def __post_init__(self):
        _positive(foundation_effective_weight=self.gamma_eff)
        _nonnegative(cohesion=self.cohesion, adhesion=self.adhesion, overburden=self.overburden)
        if not 0 <= self.base_delta <= self.phi <= 55 or self.adhesion > self.cohesion:
            raise ValueError("Require 0 ≤ base friction ≤ φ ≤ 55° and adhesion ≤ cohesion")
        if self.ultimate is not None:
            _positive(ultimate=self.ultimate)

    def bearing(self, width, normal, shear):
        """Vesic strip, horizontal base and grade. Optional specified gross ultimate."""
        _positive(effective_width=width, normal=normal)
        _nonnegative(shear=shear)
        if self.ultimate is not None:
            return self.ultimate
        p, c = radians(self.phi), self.cohesion
        h = shear if self.inclination else 0.
        if p == 0:
            if h > width*c:
                return 0.
            return max(0., (pi+2)*c - 2*h/width + self.overburden)
        t = tan(p)
        nq = exp(pi*t)*tan(pi/4+p/2)**2
        nc, ng = (nq-1)/t, 2*(nq+1)*t
        # Strip normal to the horizontal load, m = 2.
        k = max(0., 1-h/(normal+width*c/t))
        iq, ig = k**2, k**3
        ic = max(0., iq-(1-iq)/(nq-1))
        return c*nc*ic + self.overburden*nq*iq + .5*self.gamma_eff*width*ng*ig


def _ratio(resistance, demand):
    return resistance/demand if demand > 0 else inf


def check_base(width, actions, foundation):
    """External stability for a supplied system of loads, including any base water.

    The contact solution uses a rigid base with no tensile soil reaction. Bearing
    capacity uses the effective width separately from the elastic contact width.
    """
    _positive(width=width)
    loads = tuple(actions)
    if not loads:
        raise ValueError("Provide the complete load case")
    down = sum(max(a.v, 0.) for a in loads)
    up = sum(max(-a.v, 0.) for a in loads)
    normal = down-up
    drive = sum(max(a.h, 0.) for a in loads)
    oppose = sum(max(-a.h, 0.) for a in loads)
    shear = drive-oppose
    # Split components of an inclined force, even when applied at the same point.
    toe = [m for a in loads for m in (a.x*a.v, -a.h*a.z)]
    heel = [m for a in loads for m in ((width-a.x)*a.v, a.h*a.z)]
    mr = sum(max(m, 0.) for m in toe)
    mo = sum(max(-m, 0.) for m in toe)
    fs_heel = _ratio(sum(max(m, 0.) for m in heel), sum(max(-m, 0.) for m in heel))
    r = dict(actions=loads, normal=normal, shear=shear, driving=drive, opposing=oppose,
             restoring_moment=mr, overturning_moment=mo, net_moment=mr-mo,
             fs_overturning=_ratio(mr, mo), fs_heel=fs_heel, fs_vertical=_ratio(down, up),
             resultant_x=None, eccentricity=None, full_contact=False, contact_width=0.,
             effective_width=0., q_toe=None, q_heel=None, q_max=None, q_effective=None,
             q_ultimate=None, fs_bearing=None, sliding_resistance=None, fs_sliding=None,
             fs_reverse=None, warnings=[])
    if normal <= 0:
        r["warnings"].append("Loss of vertical equilibrium. No compressive base reaction.")
        return r
    x = (mr-mo)/normal
    e = width/2-x
    r.update(resultant_x=x, eccentricity=e)
    if not 0 < x < width:
        r["warnings"].append("Resultant at or outside the base. No stable bearing contact.")
        return r
    be = 2*min(x, width-x)
    full = abs(e) <= width/6 + 1e-12*width
    if full:
        contact = width
        qt = max(0., normal/width*(1+6*e/width))
        qh = max(0., normal/width*(1-6*e/width))
    else:
        contact = 3*min(x, width-x)
        peak = 2*normal/contact
        qt, qh = (peak, 0.) if e > 0 else (0., peak)
        r["warnings"].append("Outside middle third. Partial compression only, review rotation.")
    friction = normal*tan(radians(foundation.base_delta)) + foundation.adhesion*be
    qult = foundation.bearing(be, normal, abs(shear))
    q = normal/be
    r.update(full_contact=full, contact_width=contact, effective_width=be,
             q_toe=qt, q_heel=qh, q_max=max(qt, qh), q_effective=q, q_ultimate=qult,
             fs_bearing=qult/q, sliding_resistance=friction+oppose,
             fs_sliding=_ratio(friction+oppose, drive), fs_reverse=_ratio(friction+drive, oppose))
    if min(r[k] for k in ("fs_sliding", "fs_reverse", "fs_overturning", "fs_heel", "fs_bearing")) < 1.:
        r["warnings"].append("At least one resistance is below demand.")
    return r


def _stress_integrals(height, soil, head, gw):
    """Integral and moment above base of the effective vertical stress profile."""
    if not height:
        return 0., 0.
    # Dry triangle plus a triangle of change in slope starting at the water table.
    change = soil.saturated(gw)-gw-soil.gamma if head else 0.
    f = (soil.gamma*height**2 + change*head**2)/2
    m = (soil.gamma*height**3 + change*head**3)/6
    return f, m/f


def _fill_weight(length, lower, upper, soil, head, gw):
    if not length or upper <= lower:
        return 0.
    wet = max(0., min(head, upper)-lower)
    total = (upper-lower)*soil.gamma
    if wet:
        total += wet*(soil.saturated(gw)-soil.gamma)
    return length*total


@dataclass(frozen=True)
class RetainingWall:
    section: WallSection
    retained: Soil
    foundation: Foundation
    embedment: float = 0.
    front: Soil | None = None
    water: Water | None = None
    surcharge: float = 0.
    surcharge_on_heel: bool = False
    passive_fraction: float = 0.
    front_slope: float = 0.
    back_slope: float = 0.

    def __post_init__(self):
        w = self.section
        _nonnegative(embedment=self.embedment, surcharge=self.surcharge)
        if self.embedment >= w.height or not 0 <= self.passive_fraction <= 1:
            raise ValueError("Require 0 ≤ embedment < H and passive fraction in [0, 1]")
        if self.passive_fraction and not self.embedment:
            raise ValueError("Passive resistance requires embedment")
        if self.water and (self.water.toe > self.embedment or self.water.heel > w.height):
            raise ValueError("Water must lie at or below grade on each side")
        for slope, soil, projection in ((self.back_slope, self.retained, w.heel),
                                        (self.front_slope, self.front or self.retained, w.toe)):
            if not isfinite(slope) or (slope and (abs(slope) >= soil.phi or self.water or projection)):
                raise ValueError("Inclined grade requires a dry vertical plane without a projecting slab on that side and |slope| < φ")
        if w.crest != w.stem and self.embedment > w.slab:
            raise ValueError("Tapered front stem requires front grade at or below slab top")

    def analyze(self, extra=()):
        """Static loads on the block bounded by vertical planes at toe and heel."""
        w, soil = self.section, self.retained
        front = self.front or soil
        H, B, D = w.height, w.width, self.embedment
        gw = self.water.gamma if self.water else 9.81
        ht, hh = (self.water.toe, self.water.heel) if self.water else (0., 0.)
        actions = list(w.weights())
        if w.heel:
            wt = _fill_weight(w.heel, w.slab, H, soil, hh, gw)
            actions.append(Action("Soil on heel", v=wt, x=B-w.heel/2))
            if self.surcharge_on_heel and self.surcharge:
                actions.append(Action("Surcharge on heel", v=w.heel*self.surcharge, x=B-w.heel/2))
        if w.toe and D > w.slab:
            wt = _fill_weight(w.toe, w.slab, D, front, ht, gw)
            actions.append(Action("Soil on toe", v=wt, x=w.toe/2))
        # Use independent triangular soil and rectangular surcharge arms.
        active = LateralEarthPressure([], H).calculate_coulomb_active_wedge(
            H, soil.gamma, soil.phi, delta=soil.delta, backfill_slope_deg=self.back_slope)
        ka = active["Pa_critical"]/(.5*soil.gamma*H**2)
        f, z = _stress_integrals(H, soil, hh, gw)
        delta = radians(soil.delta)
        for label, load, arm in (("Active soil", ka*f, z),
                                 ("Active surcharge", ka*self.surcharge*H, H/2)):
            if load:
                actions.append(Action(label, load*cos(delta), load*sin(delta), B, arm))
        uplift = None
        if self.water:
            uplift = base_uplift(B, ht, hh, gw, self.water.method, profile=self.water.profile)
            actions.extend((Action("Rear water", h=.5*gw*hh**2, z=hh/3),
                            Action("Front water", h=-.5*gw*ht**2, z=ht/3), uplift))
        actions.extend(extra)
        ck, passive, used = None, 0., 0.
        if self.passive_fraction:
            ck = caquot_kerisel(front.phi, front.delta, self.front_slope)
            f, z = _stress_integrals(D, front, ht, gw)
            passive = ck.kp*f
            # Passive reaction cannot create a reverse driving load.
            used = min(self.passive_fraction, max(0., sum(a.h for a in actions))/(f*ck.kph))
            actions.append(Action("Passive soil", -used*ck.kph*f, -used*ck.kpv*f, 0, z))
        result = check_base(B, actions, self.foundation)
        buoyancy = -uplift.v if uplift else 0.
        result.update(ka=ka, ck=ck, passive=passive, passive_used=used*passive,
                      fs_uplift=_ratio(result["normal"]+buoyancy, buoyancy),
                      uplift=buoyancy, uplift_x=uplift.x if uplift else None)
        if ck:
            result["warnings"].append("Passive credit requires permanent front cover and adequate movement.")
            if used < self.passive_fraction:
                result["warnings"].append("Passive credit limited to net horizontal demand.")
        if self.front_slope and self.foundation.ultimate is None:
            result["warnings"].append("Strip bearing assumes level grade. Supply a slope-adjusted ultimate resistance.")
            result.update(q_ultimate=None, fs_bearing=None)
        if self.water and not self.foundation.ultimate:
            result["warnings"].append("Verify the effective foundation weight and overburden for this water level.")
        return result


def _bishop_factors(numerator, drive, dx, ca, sa, t):
    """Solve a batch of circles on the positive-denominator branch of Bishop's equation."""
    # Divide Bishop's equation by FS. The RHS is monotone on the
    # positive-denominator branch, so bisection avoids iteration clipping.
    low = np.maximum(
        0.0, np.max(np.where(dx > 0, -sa * t / ca, 0.0), axis=1, keepdims=True)
    )
    high = (
        low
        + np.sum(numerator / ca, axis=1, keepdims=True)
        / np.where(drive > 0, drive, 1.0)
        + 1e-10
    )

    def residual(f):
        return (
            np.sum(
                numerator / np.maximum(ca * f + sa * t, 1e-15), axis=1, keepdims=True
            )
            - drive
        )

    zero = np.all(numerator == 0.0, axis=1, keepdims=True)
    valid = (drive > 0) & ((residual(low) > 0) | zero)
    for _ in range(45):
        mid = (low + high) / 2
        increase = residual(mid) > 0
        low, high = np.where(increase, mid, low), np.where(increase, high, mid)
    fs = np.where(valid, np.where(zero, 0.0, high), np.inf).ravel()
    return fs, int(np.sum(valid))


def global_stability(wall, *, slices=80, grid=10, circles=None):
    """Simplified Bishop screening of deep circles under the entire footprint.

    Level grades, homogeneous foundation, static self-weight and uniform q.
    Supply (xc, yc, radius) tuples for a specified search in project units.
    The grid minimum is an upper bound on the minimum over all slip surfaces.
    """

    if wall.back_slope or wall.front_slope:
        raise ValueError("The circular search requires level front and rear grades")
    if not isinstance(slices, int) or not 20 <= slices <= 1000:
        raise ValueError("Use 20 to 1000 slices")
    if not isinstance(grid, int) or not 3 <= grid <= 30:
        raise ValueError("Use 3 to 30 search divisions")
    w, base, water = wall.section, wall.foundation, wall.water
    B, H, D = w.width, w.height, wall.embedment
    front, back = wall.front or wall.retained, wall.retained
    gw = water.gamma if water else 0.
    ht, hh = (water.toe, water.heel) if water else (0., 0.)
    if water and water.profile is not None:
        base_uplift(B, ht, hh, gw, water.method, profile=water.profile)
        xs, heads = zip(*water.profile)
    else:
        xs, heads = (0., B), (ht, hh)
    gc = base.gamma_eff+gw  # gross foundation weight
    gf = front.saturated(gw) if ht else front.gamma
    gb = back.saturated(gw) if hh else back.gamma
    if circles is None:
        # Deep surfaces must pass below both corners. Sample the clearance
        # beneath the farther corner more closely near the footing.
        candidates = []
        for xc in np.linspace(-1.5*H, B, grid+1):
            for yc in H*(1+np.geomspace(.02, 3., grid)):
                for clearance in H*np.geomspace(.002, 1.25, grid):
                    r = np.hypot(max(abs(xc), abs(xc-B)), yc+clearance)
                    candidates.append((xc, yc, r))
    else:
        candidates = list(circles)
    best, n = None, 0
    # Keep memory bounded for finer grids. Slice boundaries include every
    # material discontinuity in the wall and soil over the footing.
    for start in range(0, len(candidates), 256):
        arr = np.asarray(candidates[start:start+256], float)
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
            raise ValueError("Specify finite (xc, yc, R) tuples")
        xc, yc, radius = arr.T[:, :, None]
        if np.any((yc <= H) | (radius <= np.hypot(np.maximum(abs(xc), abs(xc-B)), yc))):
            raise ValueError("Each center must lie above grade and the arc below both base corners")
        left = xc-np.sqrt(radius**2-(yc-D)**2)
        right = xc+np.sqrt(radius**2-(yc-H)**2)
        edges = left+(right-left)*np.linspace(0., 1., slices+1)
        split = np.array([0., w.toe, B-w.heel-w.crest, B-w.heel, B])
        edges = np.sort(np.hstack((edges, np.broadcast_to(split, (len(arr), 5)))), axis=1)
        dx = np.diff(edges)
        x = (edges[:, :-1]+edges[:, 1:])/2
        sa = (x-xc)/radius
        ca = np.sqrt(1-sa*sa)
        y = yc-radius*ca
        inside = (x >= 0) & (x <= B)
        front_zone = x < 0
        head = np.interp(x, xs, heads)
        pressure = gw*np.maximum(0., head-y)
        # Weight above the arc per unit horizontal area. The under-base
        # pressure is internal to the moving mass, so add no uplift action.
        available = np.where(front_zone, D, H)
        bulk = np.where(front_zone, front.gamma, back.gamma)
        saturated = np.where(front_zone, gf, gb)
        outside = bulk*(available-np.maximum(y, 0.)) + (saturated-bulk)*np.maximum(0., head-np.maximum(y, 0.))
        outside += np.where(x > B, wall.surcharge, 0.)
        taper = w.stem-w.crest
        height = H if taper == 0 else w.slab + (H-w.slab)*np.clip((x-w.toe)/taper, 0., 1.)
        toe = w.slab*w.gamma + _fill_weight(1., w.slab, D, front, ht, gw)
        heel = w.slab*w.gamma + _fill_weight(1., w.slab, H, back, hh, gw)
        if wall.surcharge_on_heel:
            heel += wall.surcharge
        block = np.where(x < w.toe, toe, np.where(x > B-w.heel, heel, height*w.gamma))
        wt = np.where(inside, block, outside) + gc*np.maximum(0., -y)
        friction = np.where(y < 0, base.phi, np.where(front_zone, front.phi, back.phi))
        t = np.tan(np.radians(friction))
        c = np.where(y < 0, base.cohesion, 0.)
        numerator = (c+np.maximum(wt-pressure, 0.)*t)*dx
        drive = np.sum(wt*dx*sa, axis=1, keepdims=True)
        fs, valid_count = _bishop_factors(numerator, drive, dx, ca, sa, t)
        n += valid_count
        j = int(np.argmin(fs))
        if isfinite(fs[j]) and (best is None or fs[j] < best["fs"]):
            best = dict(fs=float(fs[j]), circle=tuple(map(float, arr[j])),
                        left=float(left[j, 0]), right=float(right[j, 0]),
                        tension=bool(np.any((wt[j] < pressure[j]) & (dx[j] > 0))))
    if best is None:
        raise ValueError("No valid deep sliding arc with a positive driving moment")
    return dict(best, checked=n, attempted=len(candidates), slices=slices)


def run_wall():
    """Terminal entry point for horizontal grades and granular fill in SI units."""
    from cli import print_header, prompt_float

    def ask(label, default):
        return prompt_float(f"{label} [{default}]: ", default)

    print_header("Static wall stability | m, kN, kPa, degrees | level grades")
    try:
        w = WallSection(ask("Total height", 4), ask("Base width", 3), ask("Wall unit weight", 23),
                        ask("Slab thickness", 0), ask("Toe projection", 0), ask("Heel projection", 0))
        depth = ask("Embedment below front grade", .6)
        soil = Soil(ask("Both sides, unit weight", 19), ask("Soil friction", 35),
                    ask("Interface friction", 20), ask("Saturated unit weight", 20.81))
        surcharge = ask("Surcharge behind heel only", 0)
        fraction = ask("Passive fraction, 0 to 1", 0)
        water = None
        method = input("Base water (dry, linear, average) [dry]: ").strip().lower() or "dry"
        if method != "dry":
            water = Water(ask("Toe head", 0), ask("Heel head", 0), method=method)
        foundation = Foundation(ask("Foundation friction", 35),
                                ask("Foundation saturated weight", 20.5)-water.gamma if water
                                else ask("Foundation dry unit weight", 18.5),
                                ask("Base friction", 30), cohesion=ask("Foundation cohesion", 0))
        wall = RetainingWall(w, soil, foundation, depth, water=water,
                             surcharge=surcharge, passive_fraction=fraction)
        r = wall.analyze()
        print("Forces in kN/m, stresses in kPa. Check project-specific factors separately.")
        for name in ("uplift", "fs_uplift", "passive_used", "normal", "shear", "eccentricity",
                     "fs_sliding", "fs_reverse", "fs_overturning", "fs_heel", "fs_vertical",
                     "q_toe", "q_heel", "q_effective", "q_ultimate", "fs_bearing"):
            if r[name] is not None:
                print(f"{name:24} {r[name]:.4f}")
        for message in r["warnings"]:
            print("Warning —", message)
        print(f"Deep Bishop grid minimum (screening only) {global_stability(wall)['fs']:.3f}")
    except (TypeError, ValueError) as exc:
        print("Calculation stopped —", exc)
