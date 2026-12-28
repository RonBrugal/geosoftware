"""Hydraulic functions and atmospheric seepage-face switching."""

import numpy as np


class Tabulated:
    """Suction head vs conductivity and water content. Piecewise log K and linear theta."""

    def __init__(self, conductivity, contents):
        k = np.asarray(conductivity, float)
        wc = np.asarray(contents, float)
        for table in [k, wc]:
            if (
                table.ndim != 2
                or table.shape[1] != 2
                or len(table) < 2
                or not np.isfinite(table).all()
                or table[0, 0] != 0
                or np.any(np.diff(table[:, 0]) <= 0)
                or np.any(np.diff(table[:, 1]) > 0)
            ):
                raise ValueError(
                    "Require increasing suctions from zero and nonincreasing hydraulic properties"
                )
        if min(k[:, 1]) <= 0 or wc[-1, 1] < 0 or not 0 < wc[0, 1] <= 1:
            raise ValueError("Invalid conductivity or water content")
        self.ks = k[0, 1]
        self.theta_s = wc[0, 1]
        self.theta_r = 0.0
        self.k = k[:, 0], np.log(k[:, 1] / self.ks)
        self.w = wc[:, 0], wc[:, 1]
        self.capacity = np.r_[0, -np.diff(wc[:, 1]) / np.diff(wc[:, 0]), 0]

    def __call__(self, psi):
        return (
            np.exp(np.interp(-psi, *self.k)),
            np.interp(-psi, *self.w),
            self.capacity[np.searchsorted(self.w[0], -psi)],
        )


def seepage(solid, k, law, initial, heads, times, face, *, max_switch=80, **options):
    """Atmospheric outflow only. Iterate each time level from the last accepted state.
    An inactive node has zero drainage and nonpositive pressure. A draining node
    has zero pressure and nonpositive external supply. Flux inputs use inflow positive.
    """
    z = solid.mesh.vertices[:, 2]
    mask = np.asarray(face, bool)
    if mask.shape != z.shape:
        raise ValueError("Use one seepage face flag per vertex")
    h = np.broadcast_to(initial, z.shape).astype(float)
    last = 0.0
    wet = mask & (h >= z)
    mechanics = options.pop("mechanics", None)
    source = options.pop("source", None)
    for time in times:
        bc = dict(heads(time) if callable(heads) else heads)
        allowed = mask.copy()
        allowed[list(bc)] = False
        wet &= allowed
        q = source(time) if callable(source) else source
        if mechanics is not None:
            fixed, loads, previous = mechanics
            options["mechanics"] = (
                fixed,
                loads(time) if callable(loads) else loads,
                previous,
            )
        for it in range(max_switch):
            active = np.flatnonzero(wet)
            trial = next(
                solid.richards(
                    k,
                    law,
                    h,
                    bc | dict(zip(active, z[active])),
                    [time - last],
                    source=q,
                    **options,
                )
            )
            change = allowed & np.where(
                wet,
                trial["reaction"] > options.get("tol", 1e-9),
                trial["head"] > z + 1e-7,
            )
            if not change.any():
                break
            wet ^= change
        else:
            raise ArithmeticError("Unresolved seepage surface")
        h = trial["head"]
        last = time
        if mechanics is not None:
            mechanics = (fixed, loads, trial["mechanics"])
        yield dict(trial, time=time, draining=wet.copy(), switches=it)
