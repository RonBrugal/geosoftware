"""Three-dimensional limit equilibrium by vertical columns (x,y horizontal, z up).

All fields use cell centres with shape (ny, nx). Strength units must match the
chosen force and length units. See LEM3D.md for conventions and limitations.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import label
from scipy.optimize import minimize, root
from scipy.stats import qmc

METHODS = ("Bishop", "Janbu", "Spencer", "GLE")


class InvalidSurface(ValueError):
    """Empty, inadmissible or non-equilibrating sliding mass."""


@dataclass(frozen=True)
class Soil:
    cohesion: float
    phi: float
    gamma: float
    saturated: float | None = None
    law: object = None

    def __post_init__(self):
        sat = self.gamma if self.saturated is None else self.saturated
        if not (
            0 <= self.phi < 90
            and self.cohesion >= 0
            and self.gamma > 0
            and sat > 0
            and np.isfinite([self.gamma, self.cohesion, sat]).all()
        ):
            raise ValueError("Invalid Mohr-Coulomb parameters")


@dataclass(frozen=True)
class Ellipsoid:
    center: tuple
    radii: tuple
    rotation: float = 0.0
    # Optional vertical cuts along x for a crack or a prescribed footprint.
    cuts: tuple = (-np.inf, np.inf)
    # Power two is the exact ellipse. Larger values flatten the centre.
    power: float = 2.0

    def __call__(self, x, y):
        a, b, c = self.radii
        if (
            not 1.5 <= self.power <= 8
            or min(a, b, c) <= 0
            or not np.isfinite([a, c, *self.center, self.rotation]).all()
            or np.isnan(b)
        ):
            raise ValueError("Invalid ellipsoid")
        u, v, w = self.center
        co, si = (
            math.cos(math.radians(self.rotation)),
            math.sin(math.radians(self.rotation)),
        )
        r = co * (x - u) + si * (y - v)
        s = co * (y - v) - si * (x - u)
        t = 1 - (r / a) ** 2 - np.abs(s / b) ** self.power
        f = np.sqrt(np.maximum(1e-14, t))
        inside = (t > 0) & (x >= self.cuts[0]) & (x <= self.cuts[1])
        dx = c * r / a**2 / f
        dy = (
            c
            * self.power
            * 0.5
            * np.sign(s / b)
            * np.abs(s / b) ** (self.power - 1)
            / b
            / f
        )
        return np.where(inside, w - c * f, np.inf), co * dx - si * dy, si * dx + co * dy


def _field(value, x, y):
    val = value(x, y) if callable(value) else value
    a = np.broadcast_to(np.asarray(val, float), x.shape)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite model data")
    return a


@dataclass
class Grid:
    """Top-down soils separated by elevation fields. Positive seismic coefficients
    act along +x, +y and downward. Surcharge is vertical pressure. 'head' is
    piezometric elevation, with optional external water above the surface.
    """

    x: np.ndarray
    y: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    layers: list
    head: np.ndarray
    surcharge: np.ndarray
    gamma_w: float
    seismic: tuple
    ru: np.ndarray
    pond: tuple
    dx: float
    dy: float
    pressure: object = None
    tension: str = "total"

    @classmethod
    def build(
        cls,
        bounds,
        shape,
        ground,
        soils,
        interfaces=(),
        bottom=0,
        head=None,
        surcharge=0,
        gamma_w=9.81,
        seismic=(0.0, 0.0, 0.0),
        ru=0,
        ponded=True,
    ):
        x0, x1, y0, y1 = bounds
        nx, ny = shape
        if not (
            isinstance(nx, (int, np.integer))
            and isinstance(ny, (int, np.integer))
            and x1 > x0
            and y1 > y0
            and nx >= 2
            and ny >= 1
            and gamma_w > 0
            and len(seismic) == 3
            and seismic[2] > -1
            and np.isfinite([*bounds, *seismic, gamma_w]).all()
        ):
            raise ValueError(
                "Invalid bounds, grid, water weight or seismic coefficients"
            )
        if len(soils) != len(interfaces) + 1:
            raise ValueError("Provide one soil per stratum")
        dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
        x, y = np.meshgrid(
            x0 + dx * (np.arange(nx) + 0.5), y0 + dy * (np.arange(ny) + 0.5)
        )

        def field(v):
            return _field(v, x, y)

        top, bot = field(ground), field(bottom)
        if (top < bot).any():
            raise ValueError("Ground falls below model base")
        hi = top
        layers = []
        for soil, base in zip(soils, [*interfaces, bot]):
            lo = np.clip(field(base), bot, hi)
            layers.append((soil if isinstance(soil, Soil) else Soil(*soil), hi, lo))
            hi = lo
        water = field(head) if head is not None else bot
        ratio = field(ru)
        if (ratio < 0).any() or (ratio > 1).any() or (head is not None and ratio.any()):
            raise ValueError(
                "Specify either a water elevation or a pore pressure ratio in [0,1]"
            )
        p = gamma_w * np.maximum(0, water - top) if ponded else np.zeros_like(top)
        hx = p * np.gradient(top, dx, axis=1)
        hy = p * np.gradient(top, dy, axis=0) if ny > 1 else p * 0
        return cls(
            x,
            y,
            top,
            bot,
            layers,
            water,
            field(surcharge),
            gamma_w,
            tuple(seismic),
            ratio,
            (p, hx, hy),
            dx,
            dy,
        )

    def columns(self, slip, center=None, *, strength=None, closed=False, supports=()):
        """Use an Ellipsoid, a callable returning (z,dz/dx,dz/dy), or a DEM.
        For prescribed surfaces +inf outside the footprint is allowed with
        analytical derivatives. A moment reference is required for moment methods.
        """
        if callable(slip):
            z, gx, gy = [
                np.broadcast_to(np.asarray(v, float), self.x.shape)
                for v in slip(self.x, self.y)
            ]
        else:
            z = _field(slip, self.x, self.y)
            gx = np.gradient(z, self.dx, axis=1)
            gy = np.gradient(z, self.dy, axis=0) if len(z) > 1 else z * 0
        if np.isnan(z).any() or (z < self.bottom - 1e-8).any():
            raise InvalidSurface("Base penetration or undefined slip elevation")
        m = z < self.top - 1e-9
        if not m.any() or label(m)[1] != 1:
            raise InvalidSurface("Require one connected sliding mass")
        if closed and (m[:, [0, -1]].any() or (len(z) > 1 and m[[0, -1]].any())):
            raise InvalidSurface("Search surface truncated at model boundary")
        gx, gy, z, x, y, top, water, ratio, q, p, hx, hy = [
            a[m]
            for a in (
                gx,
                gy,
                z,
                self.x,
                self.y,
                self.top,
                self.head,
                self.ru,
                self.surcharge,
                *self.pond,
            )
        ]
        if not (np.isfinite(gx).all() and np.isfinite(gy).all()):
            raise InvalidSurface("Invalid base normal")
        w = np.zeros_like(z)
        wm = w.copy()
        c = w.copy()
        tan = w.copy()
        laws = []
        tags = np.full(len(w), -1, int)
        for soil, hi, lo in self.layers:
            h, l = hi[m], lo[m]
            b = np.maximum(l, z)
            dry = np.maximum(0, h - np.maximum(b, water))
            wet = np.maximum(0, np.minimum(h, water) - b)
            wd = dry * soil.gamma
            ww = wet * (soil.saturated or soil.gamma)
            w += wd + ww
            wm += wd * (h - dry * 0.5 - z) + ww * (b + wet * 0.5 - z)
            at = (z >= l - 1e-8) & (z < h)
            tags[at] = -1
            if soil.law is not None and at.any():
                tags[at] = len(laws)
                laws.append(soil.law)
            c[at] = soil.cohesion
            tan[at] = math.tan(math.radians(soil.phi))
        if strength is not None:
            if laws:
                raise ValueError("Use a material law or a strength override")
            c, phi = strength(x, y, z, c, np.degrees(np.arctan(tan)))
            if (
                np.any(np.asarray(c) < 0)
                or np.any(np.asarray(phi) < 0)
                or np.any(np.asarray(phi) >= 90)
            ):
                raise ValueError("Invalid slip strength")
            tan = np.tan(np.radians(phi))
        area = self.dx * self.dy
        nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
        kx, ky, kv = self.seismic
        down = (w * (1 + kv) + p + q) * area
        if np.any(down <= 0):
            raise InvalidSurface("Nonpositive column loading")
        if center is None and hasattr(slip, "center"):
            center = slip.center
        moment_x = (kx * wm + hx * (top - z)) * area
        moment_y = (ky * wm + hy * (top - z)) * area
        crossings = None
        if hasattr(supports, "crossings"):
            if not callable(slip):
                raise ValueError("Use a callable slip field for reinforcement")
            crossings = supports.crossings(self, slip, m, gx, gy)
        elif supports:
            if not callable(slip):
                raise ValueError(
                    "Support intersections require a callable slip surface"
                )
            # A prescribed active force at a support crossing acts at the base.
            from scipy.optimize import brentq

            for start, end, force in supports:
                start, end = np.array(start, float), np.array(end, float)
                if not np.isfinite([start, end, force]).all():
                    raise ValueError("Invalid support")

                def gap(t, start=start, end=end):
                    u, v, h = start + (end - start) * t
                    return h - float(slip(u, v)[0])

                if gap(0) <= 0 or gap(1) >= 0:
                    continue
                t = brentq(gap, 0.0, 1.0)
                if abs(gap(t)) > 1.0e-5:
                    continue
                u, v, _ = start + t * (end - start)
                k = int(np.argmin((x - u) ** 2 + (y - v) ** 2))
                if abs(x[k] - u) > self.dx or abs(y[k] - v) > self.dy:
                    continue
                hx[k] += force[0] / area
                hy[k] += force[1] / area
                down[k] -= force[2]
                if down[k] <= 0:
                    raise InvalidSurface("Support causes uplift")

        u = (
            self.gamma_w * np.maximum(water - z, 0) + ratio * w
            if self.pressure is None
            else np.broadcast_to(np.asarray(self.pressure(x, y, z), float), z.shape)
        )
        if not np.isfinite(u).all() or np.any(u < 0):
            raise ValueError("Require a finite nonnegative pressure")
        pieces = [(tags == i, law) for i, law in enumerate(laws)]
        for sel, law in pieces:
            sigma = np.maximum(0, down[sel] / area * nz[sel] ** 2 - u[sel])
            c[sel], tan[sel] = law.tangent(sigma, gx[sel], gy[sel])
        return Columns(
            x,
            y,
            z,
            gx,
            gy,
            nz,
            c * area / nz,
            tan,
            u * area / nz,
            down,
            (kx * w + hx) * area,
            (ky * w + hy) * area,
            moment_x,
            moment_y,
            center,
            m,
            float((top - z).sum() * area),
            float(w.sum() * area),
            area / nz,
            pieces,
            crossings,
            self.tension,
        )


@dataclass
class Result:
    method: str
    fs: float
    azimuth: float
    lambdas: tuple
    residual: tuple
    columns: int
    volume: float
    weight: float
    tensile_fraction: float
    normal: np.ndarray
    shear: np.ndarray
    slip: object = None
    trials: int = 1
    support_forces: object = None
    contact_limited: float = 0.0
    strength_error: float = 0.0

    @property
    def error(self):
        return max(abs(v) for v in self.residual)


def _half_sine(mask, axis):
    # Difference of interface shears lambda*f*E. E is integrated along
    # each row (column) from the free edge. f vanishes at both ends.
    n = mask.sum(axis=axis, keepdims=True)
    a = np.pi / np.maximum(n, 1)
    i = mask.cumsum(axis=axis)
    f = np.sin(i * a)[mask]
    delta = f - np.sin((i - 1) * a)[mask]
    buf = np.zeros(mask.shape)

    def correction(h):
        buf[mask] = h
        return delta * (np.cumsum(buf, axis=axis)[mask] - h)

    return f, correction


@dataclass
class Columns:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    nz: np.ndarray
    C: np.ndarray
    tan: np.ndarray
    U: np.ndarray
    W: np.ndarray
    Hx: np.ndarray
    Hy: np.ndarray
    Mx: np.ndarray
    My: np.ndarray
    center: tuple | None
    mask: np.ndarray
    volume: float
    weight: float
    area: np.ndarray
    laws: list
    supports: object
    tension: str

    def _nonlinear(self, method, initial):
        trial = replace(self, laws=[])
        for _ in range(22):
            sol = trial.solve(method, initial)
            sigma = np.maximum(0.0, sol.normal) / self.area
            c, tan = trial.C.copy(), trial.tan.copy()
            for sel, law in self.laws:
                b, t = law.tangent(sigma[sel], self.gx[sel], self.gy[sel])
                c[sel], tan[sel] = b * self.area[sel], t
            actual = c + np.maximum(0.0, sol.normal) * tan
            linear = trial.C + np.maximum(0.0, sol.normal) * trial.tan
            err = np.max(abs(actual - linear) / np.maximum(1e-10, actual))
            if err < 1.0e-6:
                sol.strength_error = float(err)
                return sol
            trial = replace(trial, C=c, tan=tan)
            initial = sol
        raise InvalidSurface("Nonlinear basal strength failed to converge")

    def loads(self, d, e):
        if self.supports is None:
            return self.W, self.Hx, self.Hy
        forces, _, _ = self.supports.forces(d, e)
        k = self.supports.index
        x, y, z = [np.bincount(k, v, minlength=len(self.W)) for v in forces.T]
        return self.W - z, self.Hx + x, self.Hy + y

    def solve(self, method="Spencer", initial=None):
        """Solve two projected force and/or two overturning moment equations.
        Residuals are normalized by total vertical load and characteristic length.
        """
        if self.tension not in ("limited", "retain", "reject", "total"):
            raise ValueError("Unknown tension policy")
        if self.laws:
            return self._nonlinear(method, initial)
        if method not in METHODS:
            raise ValueError("Unknown equilibrium method")
        if self.center is None and method != "Janbu":
            raise ValueError("Specify moment centre")
        cx, cy, cz = self.center or (0, 0, 0)
        rx, ry, arm = self.x - cx, self.y - cy, cz - self.z
        gx, gy, nz = self.gx, self.gy, self.nz
        nx, ny = -gx * nz, -gy * nz
        W, Hx, Hy = self.W, self.Hx, self.Hy
        total = W.sum()
        scale = max(
            np.ptp(self.z), np.ptp(self.x), np.ptp(self.y), abs(arm).max(), 1e-9
        )
        dx, dy = (Hx - W * gx).sum(), (Hy - W * gy).sum()
        if math.hypot(dx, dy) < 1e-10 * total:
            raise InvalidSurface("No resultant driving force")
        full = method in ("Spencer", "GLE")
        gle = method == "GLE"
        if gle:
            fx, correct_x = _half_sine(self.mask, 1)
            fy, correct_y = _half_sine(self.mask, 0)
        angle = math.atan2(dy, dx)
        guess = (
            [math.log(initial.fs), math.radians(initial.azimuth)]
            if initial
            else [0.0, angle]
        )
        if full:
            guess.extend([0.0, 0.0])
        # For a symmetric section lambda_y is indeterminate when every base
        # is prismatic. Solve the independent pair and still verify all four.
        symmetric = (
            full
            and self.supports is None
            and abs(dy) < 1.0e-10 * total
            and np.array_equal(self.mask, self.mask[::-1])
        )
        if symmetric:

            def mirror(v):
                a = np.zeros_like(self.mask, float)
                a[self.mask] = v
                return a[::-1][self.mask]

            symmetric = (
                all(
                    np.allclose(u, mirror(u))
                    for u in (gx, W, self.C, self.tan, self.U, Hx)
                )
                and np.allclose(gy, -mirror(gy))
                and np.allclose(Hy, -mirror(Hy))
            )

        def balance(v, check=False):
            F = math.exp(float(np.clip(v[0], -12, 12)))
            a = v[1]
            d, e = math.cos(a), math.sin(a)
            W, Hx, Hy = self.loads(d, e)
            slope = gx * d + gy * e
            length = np.sqrt(1 + slope * slope)
            tx, ty, tz = -d / length, -e / length, -slope / length
            lx, ly = v[2:] if full else (0.0, 0.0)
            ax, ay = (lx * fx, ly * fy) if gle else (lx, ly)
            g = nz - ax * nx - ay * ny
            f = tz - ax * tx - ay * ty
            b = f / np.maximum(1e-8, g)
            denom = F + b * self.tan
            A = (W + ax * Hx + ay * Hy) / np.maximum(1e-8, g)
            extra = 0.0
            for _ in range(40 if gle else 1):
                normal0 = A + extra / np.maximum(1e-8, g)
                S = np.maximum(
                    self.C / F,
                    (self.C + (normal0 - self.U) * self.tan) / np.maximum(denom, 1e-9),
                )
                # Limit the upward component of shear if mobilizing the
                # cohesive intercept would pull the base into effective tension.
                if self.tension in ("limited", "total"):
                    cap = np.maximum(
                        normal0 - (self.U if self.tension == "limited" else 0), 0.0
                    ) / np.maximum(b, 1.0e-12)
                    S = np.where(b > 1.0e-12, np.minimum(S, cap), S)
                N = normal0 - b * S
                X = nx * N + tx * S + Hx
                Y = ny * N + ty * S + Hy
                if not gle:
                    break
                add = lx * correct_x(X) + ly * correct_y(Y)
                if np.abs(add - extra).sum() < 1e-9 * total:
                    break
                extra = add
                if np.abs(add).sum() > 1e5 * total:
                    break
            V = nz * N + tz * S - W
            h = [X.sum() / total, Y.sum() / total]
            m = [
                (arm * X + rx * V - self.Mx).sum() / (total * scale),
                (arm * Y + ry * V - self.My).sum() / (total * scale),
            ]
            residual = np.array(h + m if full else m if method == "Bishop" else h)
            if not check:
                return residual
            if (
                (self.tension == "reject" and np.min(N - self.U) < -1.0e-8)
                or min(g) <= 1e-6
                or min(denom) <= 1e-6
                or np.max(np.abs(residual)) > 1e-6
                or not np.isfinite(residual).all()
                or (gle and np.abs(V - ax * X - ay * Y - add).sum() > 1e-6 * total)
                or abs(V.sum()) > 2e-6 * total
                or d * dx + e * dy <= 0
                or not 1e-5 < F < 1e4
            ):
                raise InvalidSurface("No admissible equilibrium root")
            return Result(
                method,
                F,
                math.degrees(a) % 360,
                (float(lx), float(ly)),
                tuple(map(float, residual)),
                len(W),
                self.volume,
                self.weight,
                float(np.mean(N < self.U - 1.0e-9)),
                N - self.U,
                S,
                support_forces=(self.supports.members, *self.supports.forces(d, e))
                if self.supports is not None
                else None,
                contact_limited=float(np.mean(S * F < self.C - 1e-9)),
            )

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            seeds = [
                guess,
                [math.log(0.55), angle]
                + ([0.2 * math.cos(angle), 0.2 * math.sin(angle)] if full else []),
            ]
            if symmetric and full:
                seeds.extend([[0.0, angle, sign * 0.48, 0.0] for sign in (-1.0, 1.0)])
            for seed in seeds:
                if symmetric:

                    def expand(u):
                        return np.array([u[0], angle, u[1], 0.0])

                    sol = root(
                        lambda u: balance(expand(u))[[0, 2]],
                        np.array(seed)[[0, 2]],
                        options={"maxfev": 70, "xtol": 1e-8},
                    )
                    sol.x = expand(sol.x)
                else:
                    sol = root(balance, seed, options={"maxfev": 70, "xtol": 1e-8})
                if np.isfinite(sol.x).all():
                    try:
                        return balance(sol.x, True)
                    except InvalidSurface:
                        pass
        raise InvalidSurface("Equilibrium failed or singular")


@dataclass(frozen=True)
class Composite:
    """Truncate an ellipsoid against a weak horizon or bedrock."""

    shell: Ellipsoid
    floor: object

    @property
    def center(self):
        return self.shell.center

    def __call__(self, x, y):
        z, gx, gy = self.shell(x, y)
        b, dx, dy = self.floor(x, y)
        return np.maximum(z, b), np.where(z < b, dx, gx), np.where(z < b, dy, gy)


def line(points):
    xs, zs = np.asarray(points, float).T
    if (np.diff(xs) < 0).any():
        raise ValueError("Profile stations must increase")
    return lambda x, y: np.interp(x, xs, zs)


def section(
    surface,
    materials,
    width,
    *,
    shape=(100, 64),
    layers=(),
    base=0,
    water=None,
    gw=9.81,
    kh=0,
    ky=0,
    kv=0,
    load=None,
    shift=None,
    ru=0,
    ponded=True,
):
    """Sweep a vertical section in y, with optional x offset as a function of y."""

    def swept(points):
        f = line(points)
        if shift is None:
            return f
        return lambda x, y: f(x - shift(y), y)

    def pressure(x, y):
        if load is None:
            return 0
        if callable(load):
            return load(x, y)
        a, b, q = load
        return np.where((x >= a) & (x <= b), q, 0.0)

    return Grid.build(
        (surface[0][0], surface[-1][0], 0, width),
        shape,
        swept(surface),
        materials,
        [swept(i) for i in layers],
        base,
        swept(water) if water is not None else None,
        pressure,
        gw,
        (kh, ky, kv),
        ru,
        ponded,
    )


def _projected_factor(col, center_z, use_moment):
    """Approximate the factor for ranking only. Final equilibrium uses both axes."""
    d, e = (col.Hx - col.W * col.gx).sum(), (col.Hy - col.W * col.gy).sum()
    mag = math.hypot(d, e)
    if mag <= 1e-8 * col.W.sum():
        return None
    d, e = d / mag, e / mag
    W, Hx, Hy = col.loads(d, e)
    s = -(d * col.gx + e * col.gy)
    arm = center_z - col.z if use_moment else 1.0
    drive = ((W * s + d * Hx + e * Hy) * arm).sum()
    if use_moment:
        drive -= (d * col.Mx + e * col.My).sum()
    if drive <= 0:
        return None
    F = 1.0
    length = np.sqrt(1 + s * s)
    b = s * col.tan / (length * col.nz)
    A = col.C + (W / col.nz - col.U) * col.tan
    for _ in range(6):
        if np.min(F + b) < 1.0e-5:
            return None
        new = (np.maximum(col.C, A * F / (F + b)) * length * arm).sum() / drive
        F = 0.35 * F + 0.65 * new
    if not 0 < new < 1e4 or abs(F - new) > 0.12 * new:
        return None
    return new


class _SurfaceSearch:
    """Map normalized search coordinates to the grid and retain admissible trials."""

    def __init__(
        self,
        grid,
        methods,
        family,
        limits,
        min_span,
        crack,
        floor,
        free_y,
        supports,
        alter,
        rotate,
    ):
        self.grid = grid
        self.min_span = min_span
        self.crack, self.floor, self.supports = crack, floor, supports
        self.free_y, self.alter, self.rotate = free_y, alter, rotate
        left = grid.x.min() - grid.dx / 2
        right = grid.x.max() + grid.dx / 2
        start, end = limits or (left, right)
        tol = 1e-10 * (right - left)
        if not left - tol <= start < end <= right + tol:
            raise ValueError("Search outside model")
        self.left, self.right = left, right
        self.start, self.end, self.span = start, end, end - start
        self.width = grid.dy * len(grid.top)
        self.mid = grid.y.min() - grid.dy / 2 + self.width / 2
        self.zrange = np.ptp(grid.top)
        if self.zrange <= 0 and not any(grid.seismic[:2]):
            raise InvalidSurface("No slope or lateral loading")
        self.finite = family != "cylinder"
        self.ellipsoid = family == "ellipsoid"
        self.reverse = grid.top[:, 0].mean() > grid.top[:, -1].mean()
        self.pool = []
        self.tested = 0
        self.use_moment = "Janbu" not in methods

    def make(self, v):
        """Fit a lower shell through two daylight points in the selected cross-section."""
        grid, mid, width = self.grid, self.mid, self.width
        a, b, k = v[:3]
        if a < 0 or b > 1 or b - a < self.min_span or not 0.025 < k < 0.99:
            return
        if self.reverse:
            a, b = 1 - b, 1 - a
        cy = mid + (v[5] - 0.5) * width * 0.65 if self.free_y else mid
        j = int(np.argmin(abs(grid.y[:, 0] - cy)))
        x1, x2 = self.start + self.span * a, self.start + self.span * b
        h1, h2 = np.interp([x1, x2], grid.x[0], grid.top[j])
        if abs(h1 - h2) < 0.03 * self.zrange:
            return
        cuts = (-np.inf, np.inf)
        if self.crack:
            if h2 > h1:
                h2 -= self.crack
                cuts = (-np.inf, x2)
            else:
                h1 -= self.crack
                cuts = (x1, np.inf)
        stretch = np.exp((v[4] - 0.5) * 2.4) if self.ellipsoid else 1.0
        dx, dz = x2 - x1, (h2 - h1) / stretch
        factor = 0.25 * (1 / k - k)
        cx = (x1 + x2) * 0.5 - dz * factor
        cz = (h1 + h2) * 0.5 + dx * factor * stretch
        if cz < max(h1, h2):
            return
        r = math.hypot(dx, dz) * 0.25 * (k + 1 / k)
        ry = r if self.finite else np.inf
        power = 2.0
        yaw = 0.0
        if self.ellipsoid:
            if self.alter and v[6] > 0.3:
                power = 2 + 5 * (v[6] - 0.3)
            if self.rotate:
                yaw = (v[7] - 0.5) * 80
            # Convert the selected daylight width into a transverse radius.
            t = (
                1
                - ((grid.x[0] - cx) / r) ** 2
                - (np.maximum(0, cz - grid.top[j]) / (r * stretch)) ** 2
            )
            ry = (
                (width * 0.5 - abs(cy - mid))
                * (0.23 + 0.76 * v[3])
                / (max(1.0e-9, t.max()) ** (1 / power))
            )
            if ry <= 0:
                return
        shell = Ellipsoid(
            (cx, cy, cz), (r, ry, r * stretch), rotation=yaw, cuts=cuts, power=power
        )
        return Composite(shell, self.floor) if self.floor else shell

    def score(self, v, trial=None):
        grid, start, span = self.grid, self.start, self.span
        self.tested += 1
        if any(x < 0 or x > 1 for x in v):
            return 1e6
        shape = self.make(v) if trial is None else trial
        if shape is None:
            return 1e6
        try:
            col = grid.columns(shape, shape.center, supports=self.supports)
        except InvalidSurface:
            return 1e6
        rows, cols = np.nonzero(col.mask)
        if np.ptp(cols) < max(4, self.min_span * span / grid.dx * 0.75) or (
            self.finite
            and (np.ptp(rows) < 3 or rows.min() == 0 or rows.max() == len(grid.top) - 1)
        ):
            return 1e6
        a, b = (1 - v[1], 1 - v[0]) if self.reverse else v[:2]
        if (cols.min() == 0 and self.left < start + span * a - grid.dx) or (
            cols.max() == len(grid.x[0]) - 1 and self.right > start + span * b + grid.dx
        ):
            return 1e6
        estimate = _projected_factor(col, shape.center[2], self.use_moment)
        if estimate is None:
            return 1e6
        if trial is None:
            self.pool.append((float(estimate), v.copy(), shape))
        return estimate

    def sample(self, samples, seed):
        grid, start, end, span = self.grid, self.start, self.end, self.span
        draws = qmc.Sobol(6, seed=seed).random_base2(math.ceil(math.log2(samples)))[
            :samples
        ]
        extra = qmc.Sobol(2, seed=seed + 1).random_base2(math.ceil(math.log2(samples)))[
            :samples
        ]
        for v in np.column_stack([draws, extra]):
            v[:2] = np.sort(v[:2])
            v[2] = 0.07 + 0.67 * v[2]
            self.score(v)
        # Include breakpoints such as the toe and crest, often missed by random trials.
        z = grid.top[len(grid.top) // 2]
        if self.reverse:
            z = z[::-1]
        turns = np.argsort(-abs(np.diff(z, 2)))[:6] + 1
        for i in turns:
            x = (
                (grid.x[0, i] - start) / span
                if not self.reverse
                else (end - grid.x[0, -1 - i]) / span
            )
            if not 0 <= x <= 1:
                continue
            for offset in (0.2, 0.38, 0.55, 0.72, -0.2, -0.38, -0.55, -0.72):
                a, b = sorted([x, np.clip(x + offset, 0, 1)])
                for k in (0.18, 0.32, 0.49):
                    self.score(np.array([a, b, k, 0.90, 0.5, 0.5, 0.1, 0.5]))

    def distinct(self, limit):
        """Ignore coordinates for inactive shape parameters when comparing basins."""
        ell = self.ellipsoid
        seen = []
        for val, v, slip in sorted(self.pool, key=lambda t: t[0]):
            coords = np.array(
                [
                    v[0],
                    v[1],
                    v[2],
                    v[3] if ell else 0,
                    v[4] if ell else 0,
                    v[5] if self.free_y else 0,
                    v[6] if ell and self.alter else 0,
                    v[7] if ell and self.rotate else 0,
                ]
            )
            if all(np.linalg.norm(coords - w) > 0.055 for w in seen):
                seen.append(coords)
                yield val, v, slip
                if len(seen) >= limit:
                    break

    def solve(self, candidates, keep, methods, evaluator):
        """Check shortlisted surfaces with each requested equilibrium method."""
        results = {}
        for rank, (_, _, slip) in enumerate(candidates):
            if rank >= keep and len(results) == len(methods):
                break
            mass = self.grid.columns(slip, slip.center, supports=self.supports)
            initial = None
            for method in METHODS:
                if method not in methods or (rank >= keep and method in results):
                    continue
                try:
                    r = (
                        mass.solve(method, initial)
                        if evaluator is None
                        else evaluator(mass, slip, method)
                    )
                except InvalidSurface:
                    continue
                initial = r
                if method not in results or r.fs < results[method].fs:
                    r.slip = slip
                    r.trials = self.tested
                    results[method] = r
        if not results:
            raise InvalidSurface(
                "No admissible surface. Check the base, width and search limits."
            )
        return results


def search(
    grid,
    methods=METHODS,
    *,
    family="ellipsoid",
    samples=256,
    seed=42,
    keep=8,
    crack=0.0,
    floor=None,
    min_span=0.12,
    limits=None,
    refine=60,
    free_y=False,
    supports=(),
    alter=False,
    rotate=False,
    freeform=0,
    seams=(),
    evaluator=None,
):
    """Bounded Sobol search with local refinement of leading candidate basins.
    Returns the lowest admissible solution for each requested method among
    shortlisted surfaces. Optional limits bound the two x intersections.
    """
    if isinstance(methods, str):
        methods = (methods,)
    if (
        not methods
        or any(m not in METHODS for m in methods)
        or family not in ("ellipsoid", "sphere", "cylinder")
    ):
        raise ValueError("Unknown method or surface family")
    if samples < 1 or keep < 1 or not 0 < min_span < 1 or crack < 0:
        raise ValueError("Invalid search range")
    if grid.x.shape[0] < 3 and family != "cylinder":
        raise ValueError("Use at least 3 rows for finite width search")
    search_space = _SurfaceSearch(
        grid,
        methods,
        family,
        limits,
        min_span,
        crack,
        floor,
        free_y,
        supports,
        alter,
        rotate,
    )
    search_space.sample(samples, seed)
    if refine:
        for _, v, _ in list(search_space.distinct(3)):
            minimize(
                search_space.score,
                v,
                method="Nelder-Mead",
                options={"maxfev": refine, "xatol": 0.001, "fatol": 0.0001},
            )
    base = list(search_space.distinct(keep * 3))
    extra = []
    if freeform or seams:
        from lem3d_geometry import refine_surfaces

        extra = refine_surfaces(
            grid, base[: min(keep, 5)], search_space.score, seams, floor, freeform
        )
    return search_space.solve(extra + base, keep + len(extra), methods, evaluator)


def search_plan(grid, methods=METHODS, **kwargs):
    """Seed from both horizontal axes for terrain without a known section.
    Limits, support vectors, dry cracks and seam callbacks are axis dependent
    and must be supplied to a single-axis search instead.
    """
    if (
        any(k in kwargs for k in ("limits", "supports", "crack", "floor"))
        or kwargs.get("family") == "cylinder"
        or kwargs.get("evaluator") is not None
    ):
        raise ValueError("Use search() for section-specific controls")
    if isinstance(methods, str):
        methods = (methods,)
    kx, ky, kz = grid.seismic
    p, hx, hy = grid.pond
    from lem3d_materials import Bedding

    def interchange(soil):
        law = soil.law
        if not isinstance(law, Bedding):
            return soil
        return replace(
            soil,
            law=replace(
                law, joints=tuple((d, 90 - r, *rest) for d, r, *rest in law.joints)
            ),
        )

    other = Grid(
        grid.y.T,
        grid.x.T,
        grid.top.T,
        grid.bottom.T,
        [(interchange(s), h.T, l.T) for s, h, l in grid.layers],
        grid.head.T,
        grid.surcharge.T,
        grid.gamma_w,
        (ky, kx, kz),
        grid.ru.T,
        (p.T, hy.T, hx.T),
        grid.dy,
        grid.dx,
        None if grid.pressure is None else lambda x, y, z: grid.pressure(y, x, z),
        grid.tension,
    )
    solutions = {}
    trials = 0
    for domain in (grid, other):
        try:
            results = search(domain, methods, **kwargs)
        except InvalidSurface:
            continue
        trials += next(iter(results.values())).trials
        for method, r in results.items():
            if domain is other:
                s = r.slip
                from lem3d_geometry import Interchanged

                slip = Interchanged(s)
                # Resolve in the original coordinates so the column arrays and
                # equilibrium diagnostics have the same ordering for both axes.
                try:
                    r = grid.columns(slip).solve(method)
                except InvalidSurface:
                    continue
                r.slip = slip
            if method not in solutions or r.fs < solutions[method].fs:
                solutions[method] = r
    if not solutions:
        raise InvalidSurface("Neither plan direction yielded a solution")
    for r in solutions.values():
        r.trials = trials
    return solutions
