"""Layer-conforming terrain, local refinement and displacement checks for solid slopes."""

from copy import copy

import numpy as np

from fem3d_limit import refine_tetrahedra, strength_reduction
from fem3d_mesh import Mesh


def terrain(x, y, horizons, divisions, order=2):
    """Loft grids of elevations from base to surface. Preserve every positive-thickness seam.
    Input shape (interfaces, y, x), return mesh and zero-based cell layer IDs from bottom.
    """
    h = np.asarray(horizons, float)
    d = np.asarray(divisions)
    if (
        h.shape != (len(d) + 1, len(y), len(x))
        or not len(d)
        or d.dtype.kind not in "iu"
        or np.any(d < 1)
        or not np.isfinite(h).all()
        or np.any(np.diff(h, axis=0) <= 0)
    ):
        raise ValueError(
            "Use ordered, finite nonintersecting grids and positive subdivisions"
        )
    layers = np.r_[0, d.cumsum()]
    flat = Mesh.box(x, y, np.arange(layers[-1] + 1), 1)
    v = flat.vertices.copy()
    ix = np.searchsorted(x, v[:, 0])
    iy = np.searchsorted(y, v[:, 1])
    q = v[:, 2].astype(int)
    a = np.searchsorted(layers[1:], q)
    r = (q - layers[a]) / d[a]
    v[:, 2] = (1 - r) * h[a, iy, ix] + r * h[a + 1, iy, ix]
    return Mesh(v, flat.corners, order), np.searchsorted(layers[1:], flat.points[:, 2])


def adaptive(mesh, setup, *, levels=4, fraction=0.18, tolerance=0.025, budget=10000):
    """setup(mesh, original_cell_ids) rebuilds strength_reduction kwargs including loads.
    Require two small successive bracket changes. Indicator is integrated shear rate.
    """
    if levels < 1 or not 0 < tolerance < 1 or budget < len(mesh.corners):
        raise ValueError("Check refinement controls")
    origins = np.arange(len(mesh.corners))
    old = None
    streak = 0
    history = []
    for level in range(levels):
        options = setup(mesh, origins)
        result = strength_reduction(mesh, **options)
        lo, hi = result["lower"], result["upper"]
        strain = result["unstable"]["strain"].reshape(len(origins), -1, 6)
        normal = strain[:, :, :3]
        rate = np.sqrt(
            ((normal - normal.mean(axis=2, keepdims=True)) ** 2).sum(2)
            + 0.5 * (strain[:, :, 3:] ** 2).sum(2)
        ).mean(1)
        change = np.inf if old is None else max(hi - old[0], old[1] - lo) / lo
        streak = streak + 1 if change < tolerance and not lo <= 1 <= hi else 0
        history.append(
            {
                "level": level,
                "cells": len(origins),
                "lower": lo,
                "upper": hi,
                "change": change,
                "peak": rate.max(),
            }
        )
        if streak >= 2:
            status = "mesh criterion met"
            break
        if level + 1 == levels:
            status = "level limit"
            break
        nxt, parent = refine_tetrahedra(mesh, rate * mesh.volume, fraction)
        if len(parent) > budget:
            status = "cell budget"
            break
        old = lo, hi
        origins = origins[parent]
        mesh = nxt
    return {
        "mesh": mesh,
        "parents": origins,
        "history": history,
        "status": status,
        "rate": rate,
        "result": result,
    }


def displacement_search(
    solid,
    load,
    fixed,
    threshold,
    low=0.5,
    high=3,
    tolerance=0.01,
    previous=None,
    **opts,
):
    """Bracket first displacement threshold under independently reduced strengths.
    Retains original dilation up to the reduced friction angle. An unresolved
    equilibrium is recorded separately from an observed displacement exceedance.
    """
    if (
        solid.law is None
        or not 0 < low < high < np.inf
        or not 0 < threshold < np.inf
        or not 0 < tolerance < high - low
    ):
        raise ValueError("Check plastic model, displacement criterion and factor range")
    base = 0 if previous is None else previous.displacement
    tests = []

    def evaluate(f):
        trial = copy(solid)
        trial.law = solid.law.reduced(f)
        try:
            r = trial.solve(load, fixed, previous=previous, **opts)
        except ArithmeticError as exc:
            tests.append((f, None, str(exc)))
            return "unresolved"
        movement = float(np.linalg.norm(r.displacement - base, axis=1).max())
        tests.append((f, movement, r.residual))
        return "threshold" if movement >= threshold else "below"

    left = evaluate(low)
    if left != "below":
        return {"lower": None, "upper": low, "status": left, "tests": tests}
    right = evaluate(high)
    if right == "below":
        return {"lower": high, "upper": None, "status": "below", "tests": tests}
    while high - low > tolerance:
        mid = (low + high) / 2
        if mid in (low, high):
            break
        state = evaluate(mid)
        if state == "below":
            low = mid
        else:
            high, right = mid, state
    return {"lower": low, "upper": high, "status": right, "tests": tests}
