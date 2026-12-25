"""Spherical arc-length continuation for a proportional static loading path."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.linalg import spsolve


@dataclass
class Point:
    u: np.ndarray
    load_factor: float
    residual: float
    iterations: int
    radius: float


def trace(
    response,
    initial,
    load,
    steps,
    radius,
    *,
    load_scale=0.0,
    initial_factor=0.0,
    accept=None,
    tolerance=1e-8
):
    """Continue R(u) = λ load. response returns internal force and sparse tangent.

    The constraint is ||Δu||² + (load_scale Δλ)² = radius². Start from an
    equilibrium point. Reverse the load direction when the oriented tangent
    passes a limit point. An optional accept callback commits only a converged
    state. Radius cutbacks never change the previous converged solution.
    """
    u = np.asarray(initial, float).copy()
    load = np.asarray(load, float)
    if (
        u.shape != load.shape
        or u.ndim != 1
        or not np.linalg.norm(load) > 0
        or radius <= 0
        or steps < 1
        or load_scale < 0
    ):
        raise ValueError(
            "Provide a nonzero proportional load, matching vector and positive radius and steps."
        )
    factor = initial_factor
    previous = None
    scale = np.linalg.norm(load)
    path = []
    for _ in range(steps):
        force, K = response(u)
        if np.linalg.norm(force - factor * load) > tolerance * scale * max(
            1.0, abs(factor)
        ):
            raise ValueError("Continuation needs a balanced starting state.")

        def bordered(matrix, row, corner):
            return bmat(
                [
                    [matrix, csr_matrix(-load[:, None])],
                    [csr_matrix(row[None, :]), csr_matrix([[corner]])],
                ],
                format="csr",
            )

        if previous is None:
            v = np.r_[spsolve(K, load), 1.0]
        else:
            v = spsolve(
                bordered(K, previous[:-1], load_scale**2 * previous[-1]),
                np.r_[np.zeros_like(u), 1.0],
            )
        norm = np.hypot(np.linalg.norm(v[:-1]), load_scale * v[-1])
        if not np.isfinite(norm) or norm <= 0:
            raise ArithmeticError("Indeterminate path tangent.")
        for cut in range(9):
            length = radius * 0.5**cut
            d = length * v / norm
            error = np.inf
            for iteration in range(21):
                trial = u + d[:-1]
                lam = factor + d[-1]
                try:
                    value, K = response(trial)
                except ArithmeticError:
                    break
                residual = value - lam * load
                constraint = (
                    d[:-1] @ d[:-1] + (d[-1] * load_scale) ** 2 - length**2
                ) / 2
                error = max(
                    np.linalg.norm(residual) / (scale * max(1.0, abs(lam))),
                    abs(constraint) / length**2,
                )
                if error < tolerance:
                    break
                correction = spsolve(
                    bordered(K, d[:-1], load_scale**2 * d[-1]),
                    np.r_[residual, constraint],
                )
                if not np.isfinite(correction).all():
                    break
                d -= correction
            else:
                continue
            if (
                iteration <= 20
                and np.isfinite(d).all()
                and error < tolerance
                and np.dot(d[:-1], v[:-1]) + load_scale**2 * d[-1] * v[-1] > 0
            ):
                break
        else:
            raise ArithmeticError(
                "Arc length cutbacks exhausted at a path discontinuity."
            )
        if accept:
            accept(trial)
        u, factor, previous = trial, lam, d
        path.append(Point(u.copy(), float(factor), float(error), iteration, length))
    return path


def finite_path(model, load, steps, radius, *, load_scale=0.0):
    """Trace a dry FiniteElastic or FiniteIncremental body from zero stress.

    Boundary displacements are fixed at zero. Only free DOFs enter the norm.
    The input load vector includes restrained components.
    """
    from fem_finite import FiniteIncremental

    free = model.body.free

    def expand(x):
        v = np.zeros(2 * model.body.n)
        v[free] = x
        return v

    def response(x):
        f, _, _, K = model.evaluate(expand(x), True)
        return f[free], K[free][:, free]

    def accept(x):
        if isinstance(model, FiniteIncremental):
            model.accept(expand(x))

    return trace(
        response,
        np.zeros(len(free)),
        np.asarray(load)[free],
        steps,
        radius,
        load_scale=load_scale,
        accept=accept,
    )
