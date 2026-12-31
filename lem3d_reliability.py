"""Latin hypercube overall-slope studies and quadratic log-FS response surfaces."""

import itertools
from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

from lem3d import InvalidSurface, search


@dataclass(frozen=True)
class Variable:
    layer: int
    field: str
    distribution: str
    mean: float
    sd: float
    lower: float
    upper: float

    def quantile(self, p):
        m, s = self.mean, self.sd
        if (
            self.field not in ("cohesion", "phi", "gamma", "saturated")
            or not 0 <= self.lower < m < self.upper < np.inf
            or (self.field == "phi" and self.upper >= 90)
        ):
            raise ValueError("Invalid variable or limits")
        if self.distribution == "uniform":
            return self.lower + (self.upper - self.lower) * p
        if not 0 < s < np.inf:
            raise ValueError("Require a positive standard deviation")
        if self.distribution == "normal":
            law = stats.norm(m, s)
        elif self.distribution == "lognormal":
            shape = np.sqrt(np.log1p((s / m) ** 2))
            law = stats.lognorm(shape, scale=m * np.exp(-(shape**2) / 2))
        elif self.distribution == "gamma":
            law = stats.gamma((m / s) ** 2, scale=s * s / m)
        else:
            raise ValueError("Unknown distribution")
        a, b = law.cdf([self.lower, self.upper])
        return law.ppf(a + (b - a) * p)


def sample_grid(grid, variables, values):
    layers = grid.layers.copy()
    for var, val in zip(variables, values, strict=True):
        if not 0 <= var.layer < len(layers):
            raise ValueError("Unknown soil layer")
        soil, hi, lo = layers[var.layer]
        if soil.law is not None and var.field in ("cohesion", "phi"):
            raise ValueError("Choose a Mohr-Coulomb layer for strength sampling")
        layers[var.layer] = replace(soil, **{var.field: float(val)}), hi, lo
    return replace(grid, layers=layers)


def design(variables, n, seed):
    if (
        not variables
        or len({(v.layer, v.field) for v in variables}) != len(variables)
        or n < 1
    ):
        raise ValueError(
            "Use one random variable per property and positive sample size"
        )
    p = stats.qmc.LatinHypercube(len(variables), seed=seed).random(n)
    return np.column_stack([v.quantile(q) for v, q in zip(variables, p.T)])


def summarize(fs):
    fs = np.asarray(fs, float)
    valid = np.isfinite(fs)
    if not valid.any():
        raise InvalidSurface("No reliability trials converged")
    fail = int((fs < 1).sum())
    return {
        "samples": len(fs),
        "solved": int(valid.sum()),
        "mean": float(fs[valid].mean()),
        "pf_lower": fail / len(fs),
        "pf_upper": (fail + (~valid).sum()) / len(fs),
    }


def reliability(grid, variables, method, n, *, seed=87, train=0, bank=None, **options):
    """Repeat search at each draw, or evaluate a fixed candidate bank. Optional
    independent training sample. Failures bracket PF and never count as safe.
    """
    if bank is not None and (not bank or set(options) - {"supports"}):
        raise ValueError("With preselected surfaces supply only supports")

    def evaluate(values):
        g = sample_grid(grid, variables, values)
        if bank is None:
            try:
                return search(g, method, **options)[method].fs
            except InvalidSurface:
                return np.nan
        solutions = []
        for slip in bank:
            try:
                solutions.append(g.columns(slip, **options).solve(method).fs)
            except InvalidSurface:
                pass
        return min(solutions, default=np.nan)

    x = design(variables, n, seed)
    fs = np.array([evaluate(row) for row in x])
    result = {"values": x, "fs": fs, "direct": summarize(fs), "bank": bank is not None}
    if train:
        means = np.array([v.mean for v in variables])
        scales = np.array([v.upper - v.lower for v in variables])

        def features(values):
            v = (values - means) / scales
            return np.column_stack(
                [
                    np.ones(len(v)),
                    v,
                    *[
                        a * b
                        for a, b in itertools.combinations_with_replacement(v.T, 2)
                    ],
                ]
            )

        xt = design(variables, train, seed + 1)
        ft = np.array([evaluate(row) for row in xt])
        valid = np.isfinite(ft)
        a = features(xt[valid])
        if len(a) < a.shape[1] or np.linalg.matrix_rank(a) < a.shape[1]:
            raise InvalidSurface("Insufficient independent response-surface solves")
        coeff = np.linalg.lstsq(a, np.log(ft[valid]), rcond=None)[0]
        pred = np.exp(features(x) @ coeff)
        result.update(
            predicted=pred,
            response=summarize(pred),
            trained=int(valid.sum()),
            validation_mae=float(np.nanmean(np.abs(fs - pred))),
        )
    return result
