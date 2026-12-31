"""Transient pressure transfer, reservoir stages and three-stage strength checks."""

from dataclasses import replace

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from lem3d import InvalidSurface, _field, search


def pool(grid, elevation, *, internal=None, pressure=None):
    """Set external pool height independently of internal piezometric elevation.
    Use a scalar or a plan field. A custom pressure function receives X,Y,Z.
    """
    p = grid.gamma_w * np.maximum(0, _field(elevation, grid.x, grid.y) - grid.top)
    gx = np.gradient(grid.top, grid.dx, axis=1)
    gy = np.gradient(grid.top, grid.dy, axis=0) if len(p) > 1 else np.zeros_like(p)
    head = grid.head if internal is None else _field(internal, grid.x, grid.y)
    return replace(
        grid,
        head=head,
        pond=(p, p * gx, p * gy),
        pressure=pressure,
        ru=grid.ru if internal is None and pressure is None else grid.ru * 0,
    )


def bbar_drawdown(grid, elevation, coefficient=1.0):
    """Immediate response to removal of the surface water load, wet weights retained."""
    if not 0 <= coefficient <= 1 or grid.ru.any():
        raise ValueError("Require B-bar in [0,1] and a water head field")
    stage = pool(grid, elevation)
    loss = grid.pond[0] - stage.pond[0]
    if (loss < 0).any():
        raise ValueError("Drawdown cannot increase external water load")

    def pressure(x, y, z):
        i, j = indices(grid, x, y)
        before = (
            grid.gamma_w * (grid.head[i, j] - z)
            if grid.pressure is None
            else grid.pressure(x, y, z)
        )
        return np.maximum(0, before - coefficient * loss[i, j])

    return replace(stage, pressure=pressure)


def indices(grid, x, y):
    i = np.rint((y - grid.y[0, 0]) / grid.dy).astype(int)
    j = np.rint((x - grid.x[0, 0]) / grid.dx).astype(int)
    return i, j


def three_stage(before, after, slip, method, envelopes, *, supports=()):
    """Duncan–Wright–Wong per column. Use layer-indexed R-envelope (c, phi).
    Return the same mass at three stages. Unlisted layers drain immediately.
    """
    from slope_water import dww_strength

    if not envelopes or any(i < 0 or i >= len(before.layers) for i in envelopes):
        raise ValueError("Select at least one valid R-envelope layer")
    if (
        any(
            not np.array_equal(getattr(before, k), getattr(after, k))
            for k in ("x", "y", "top", "bottom")
        )
        or len(before.layers) != len(after.layers)
        or any(
            not np.array_equal(a, b)
            for old, new in zip(before.layers, after.layers)
            for a, b in zip(old[1:], new[1:])
        )
    ):
        raise ValueError("Use the same columns and layers in every phase")
    if np.any(before.pond[0] < after.pond[0]):
        raise ValueError("External pool must not rise")
    old = before.columns(slip, supports=supports)
    # Evaluate new pressure at the slip surface before restoring old wet weights.
    final = after.columns(slip, supports=supports)
    if old.laws or final.laws:
        raise ValueError("DWW requires linear drained and R envelopes")
    wet = replace(after, head=before.head).columns(slip, supports=supports)
    fresh = replace(wet, U=final.U)
    first = old.solve(method)
    su = np.full(len(old.x), np.inf)
    warnings = 0
    for i, (cr, pr) in envelopes.items():
        _, h, l = before.layers[i]
        mask = (old.z >= l[old.mask] - 1e-8) & (old.z < h[old.mask])
        for j in np.flatnonzero(mask):
            a = old.area[j]
            path = dww_strength(
                first.normal[j] / a,
                first.shear[j] / a,
                old.C[j] / a,
                np.degrees(np.arctan(old.tan[j])),
                cr,
                pr,
            )
            warnings += int(bool(path["warning"]))
            su[j] = path["su"] * a

    def undrained(mask):
        return replace(
            fresh,
            C=np.where(mask, su, fresh.C),
            tan=np.where(mask, 0, fresh.tan),
            U=np.where(mask, 0, fresh.U),
        )

    mask = np.isfinite(su)
    current = undrained(mask)
    second = sol = current.solve(method, first)
    seen = set()
    for _ in range(30):
        drained = fresh.C + np.maximum(0, sol.normal + current.U - fresh.U) * fresh.tan
        choose = su <= drained
        if np.array_equal(mask, choose):
            return {
                "initial": first,
                "undrained": second,
                "final": sol,
                "limited_paths": warnings,
                "undrained_columns": int(choose.sum()),
            }
        key = choose.tobytes()
        if key in seen:
            break
        seen.add(key)
        mask = choose
        current = undrained(mask)
        sol = current.solve(method, sol)
    raise InvalidSurface("Drawdown strength branch cycling")


def search_drawdown(before, after, envelopes, methods, **options):
    """Rank on the post-drawdown grid and run all three phases on each finalist."""

    def evaluate(mass, slip, method):
        return three_stage(
            before, after, slip, method, envelopes, supports=options.get("supports", ())
        )["final"]

    return search(after, methods, evaluator=evaluate, **options)


def richards_stages(
    grid,
    levels,
    times,
    conductivity,
    law,
    *,
    shape=(24, 6, 10),
    storage=0.0,
    boundaries=None,
    initial=None,
    source=None,
    **options,
):
    """3D transient unsaturated FE solve followed by one-way LEM pressure transfer.
    levels(t,x,y) supplies external head, including the side subject to inundation.
    boundaries(t,xyz) optionally prescribes additional nodal heads. Exposed top
    nodes are seepage faces. Use consistent conductivity, storage and time units.
    """
    from fem3d import Mesh, Solid
    from fem3d_water import seepage

    nx, ny, nz = shape
    if min(shape) < 1 or grid.ru.any():
        raise ValueError("Require a head field and positive flow grid divisions")

    def axis(values, step, n):
        return np.linspace(values.min() - step / 2, values.max() + step / 2, n + 1)

    xs = axis(grid.x, grid.dx, nx)
    ys = axis(grid.y, grid.dy, ny)
    depths = np.linspace(0, 1, nz + 1)
    base = Mesh.box(xs, ys, depths, 1)
    xyz = base.vertices.copy()
    x, y, t = xyz.T

    def sample(a):
        func = RegularGridInterpolator(
            (grid.y[:, 0], grid.x[0]), a, bounds_error=False, fill_value=None
        )
        return func(
            (
                np.clip(y, grid.y.min(), grid.y.max()),
                np.clip(x, grid.x.min(), grid.x.max()),
            )
        )

    hi, lo = sample(grid.top), sample(grid.bottom)
    if (hi <= lo).any():
        raise ValueError("Positive flow domain thickness required")
    face = t == 1
    xi = np.searchsorted(xs, x)
    yi = np.searchsorted(ys, y)
    zi = np.searchsorted(depths, t)
    t[:] = lo + (hi - lo) * t
    mesh = Mesh(xyz, base.corners, 1)
    solid = Solid(mesh, 1000, 0.25)
    old = (
        sample(grid.head)
        if initial is None
        else np.broadcast_to(initial, len(x)).astype(float)
    )

    def heads(time):
        wet = _field(lambda x, y: levels(time, x, y), x, y)
        select = face & (wet >= hi)
        result = dict(zip(np.flatnonzero(select), wet[select]))
        if boundaries:
            result.update(boundaries(time, xyz))
        return result

    for state in seepage(
        solid,
        conductivity,
        law,
        old,
        heads,
        times,
        face,
        source=source,
        storage=storage,
        gamma_w=grid.gamma_w,
        **options,
    ):
        values = np.empty((ny + 1, nx + 1, nz + 1))
        values[yi, xi, zi] = state["head"]
        interp = RegularGridInterpolator((ys, xs, depths), values)

        def pressure(x, y, z, interp=interp):
            i, j = indices(grid, x, y)
            b = grid.bottom[i, j]
            eta = np.clip((z - b) / (grid.top[i, j] - b), 0.0, 1.0)
            return grid.gamma_w * np.maximum(0, interp((y, x, eta)) - z)

        # Highest positive pressure region defines the wet weight split.
        # Full depth-varying FE pressures, not that split, act on the base.
        wet = grid.bottom.copy()
        for fraction in depths:
            z = grid.bottom + fraction * (grid.top - grid.bottom)
            h = interp((grid.y, grid.x, np.full_like(z, fraction)))
            wet = np.where(h >= z, np.maximum(wet, np.minimum(h, grid.top)), wet)
        level = levels(state["time"], grid.x, grid.y)
        stage = pool(grid, level, internal=wet, pressure=pressure)
        yield stage, state
