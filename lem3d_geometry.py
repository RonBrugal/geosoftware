"""Survey profiles, curved sweeps and noncircular trial surfaces."""

from dataclasses import dataclass

import numpy as np


def loft(profiles):
    """Loft ordered (transverse station, [(x,z),...]) profiles.
    Corresponding vertices follow normalized section distance, allowing the
    lateral limits to vary. Elevations beyond a profile use its edge value.
    """
    rows = sorted(profiles, key=lambda p: p[0])
    stations = np.array([y for y, _ in rows])
    if len(rows) < 2 or np.any(np.diff(stations) <= 0):
        raise ValueError("Provide at least two distinct loft stations")
    lines = [np.asarray(points, float) for _, points in rows]
    if any(
        len(p) < 2 or not np.isfinite(p).all() or np.any(np.diff(p[:, 0]) <= 0)
        for p in lines
    ):
        raise ValueError("Loft stations must increase along each section")
    starts = np.array([p[0, 0] for p in lines])
    ends = np.array([p[-1, 0] for p in lines])

    def field(x, y):
        x, y = np.broadcast_arrays(x, y)
        lo = np.interp(y, stations, starts)
        span = np.interp(y, stations, ends) - lo
        t = np.clip((x - lo) / span, 0, 1)
        index = np.clip(np.searchsorted(stations, y) - 1, 0, len(lines) - 2)
        z = np.empty_like(x, float)
        for j in np.unique(index):
            mask = index == j
            frac = np.clip(
                (y[mask] - stations[j]) / (stations[j + 1] - stations[j]), 0, 1
            )

            def evaluate(k, t=t, mask=mask):
                return np.interp(
                    t[mask],
                    (lines[k][:, 0] - starts[k]) / (ends[k] - starts[k]),
                    lines[k][:, 1],
                )

            z[mask] = (1 - frac) * evaluate(j) + frac * evaluate(j + 1)
        return z

    return field


def swept_section(
    bounds,
    shape,
    station,
    surface,
    materials,
    layers=(),
    water=None,
    base=0,
    kh=0,
    kv=0,
    ky=0,
    gw=9.81,
):
    """Map true normal distance from a plan alignment into section coordinates."""
    from lem3d import Grid

    def lift(points):
        x, z = np.array(points, float).T
        return lambda u, v: np.interp(station(u, v), x, z)

    return Grid.build(
        bounds,
        shape,
        lift(surface),
        materials,
        [lift(p) for p in layers],
        bottom=base,
        head=lift(water) if water is not None else None,
        gamma_w=gw,
        seismic=(kh, ky, kv),
    )


def corner(x, y, radius=0):
    """Signed distance to two orthogonal rays joined by a circular fillet.
    Positive outside the corner, zero on the fillet and its tangent rays.
    """
    if radius < 0:
        raise ValueError("Negative corner radius")
    a, b = x + radius, y + radius
    return (
        np.hypot(np.maximum(a, 0), np.maximum(b, 0))
        + np.minimum(0, np.maximum(a, b))
        - radius
    )


@dataclass(frozen=True)
class Horizon:
    """Bilinear gridded seam with consistent cellwise derivatives."""

    x: object
    y: object
    values: object

    @classmethod
    def layer(cls, grid, index, fraction=0.5):
        if not 0 <= index < len(grid.layers) or not 0 <= fraction <= 1:
            raise ValueError("Invalid seam or depth fraction")
        _, h, l = grid.layers[index]
        return cls(grid.x[0], grid.y[:, 0], h + (l - h) * fraction)

    def __call__(self, x, y):
        i = np.clip(np.searchsorted(self.x, x) - 1, 0, len(self.x) - 2)
        j = np.clip(np.searchsorted(self.y, y) - 1, 0, max(0, len(self.y) - 2))
        k = np.minimum(j + 1, len(self.y) - 1)
        dx = self.x[i + 1] - self.x[i]
        dy = np.where(k == j, 1.0, self.y[k] - self.y[j])
        r = np.clip((x - self.x[i]) / dx, 0, 1)
        t = np.clip((y - self.y[j]) / dy, 0, 1)
        a, b, c, d = (
            self.values[j, i],
            self.values[j, i + 1],
            self.values[k, i],
            self.values[k, i + 1],
        )
        return (
            (a * (1 - r) + b * r) * (1 - t) + (c * (1 - r) + d * r) * t,
            ((b - a) * (1 - t) + (d - c) * t) / dx,
            ((c - a) * (1 - r) + (d - b) * r) / dy,
        )


@dataclass(frozen=True)
class Adjusted:
    """Free-form perturbation of a trial base by smooth radial basis functions."""

    shell: object
    centers: tuple
    width: tuple
    amplitudes: tuple
    floor: object = None

    @property
    def center(self):
        return self.shell.center

    def __call__(self, x, y):
        z, gx, gy = self.shell(x, y)
        sx, sy = self.width
        for (cx, cy), amp in zip(self.centers, self.amplitudes, strict=True):
            if not amp:
                continue
            u, v = (x - cx) / sx, (y - cy) / sy
            diff = amp * np.exp(-(u * u + v * v))
            z = z + diff
            gx = gx - 2 * u * diff / sx
            gy = gy - 2 * v * diff / sy
        if self.floor is None:
            return z, gx, gy
        base, a, b = self.floor(x, y)
        return np.maximum(z, base), np.where(z < base, a, gx), np.where(z < base, b, gy)


@dataclass(frozen=True)
class Interchanged:
    surface: object

    @property
    def center(self):
        y, x, z = self.surface.center
        return x, y, z

    def __call__(self, x, y):
        z, b, a = self.surface(y, x)
        return z, a, b


def refine_surfaces(grid, starts, score, seams, floor, steps):
    """Coordinate descent in several independent basins with horizon projections.
    Keep one best trial per starting surface and one per candidate weak horizon.
    """
    horizons = [Horizon.layer(grid, i, f) for i in seams for f in (0.04, 0.5)]
    selected = {}
    for rank, (value, v, slip) in enumerate(starts):
        shape = getattr(slip, "shell", slip)
        z = slip(grid.x, grid.y)[0]
        mask = z < grid.top - 1e-9
        x, y = grid.x[mask], grid.y[mask]
        span = np.ptp(x) + grid.dx
        depth = (grid.top[mask] - z[mask]).max()
        cy = y.mean()
        width = (0.235 * span, max(np.ptp(y), grid.dy))
        centers = tuple((x.min() + span * r, cy) for r in (0.2, 0.5, 0.8))
        init = Adjusted(shape, centers, width, (0.0,) * 3, floor)
        best = value
        if horizons:
            for index, h in enumerate(horizons):
                trial = Adjusted(shape, centers, width, (0.0,) * 3, h)
                f = score(v, trial)
                if f < selected.get(index, (1e6,))[0]:
                    selected[index] = (f, v, trial)
                if f < best:
                    best, init = f, trial
        for pass_id in range(steps):
            step = 0.16 * depth * (0.6**pass_id)
            for j in range(3):
                original = init
                for delta in (-step, step):
                    a = list(original.amplitudes)
                    a[j] += delta
                    trial = Adjusted(shape, centers, width, tuple(a), original.floor)
                    f = score(v, trial)
                    if f < best:
                        best, init = f, trial
        if best < value:
            selected[-rank - 1] = (best, v, init)
    return sorted(selected.values(), key=lambda row: row[0])
