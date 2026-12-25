"""Endpoint sensitivity scores and factorial parameter variation for FEM stages."""

from copy import deepcopy
from itertools import product

import numpy as np


def study(site, bounds, criteria, *, corners=False, threshold=0.0, solve=None):
    """Paths are tuples of keys/indices in a site. Criteria map names to
    functions of the returned stage records. Vertex ranges are sampled ranges,
    not guaranteed extrema when a response is nonmonotone.
    """
    if solve is None:
        from gui.stages import run as solve
    if not bounds or not criteria or not 0 <= threshold <= 100:
        raise ValueError("Specify parameters, criteria and a threshold in percent.")
    paths = list(bounds)
    for path, (lo, hi) in bounds.items():
        if not path or not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError(
                "Each input requires a path and increasing finite endpoints."
            )

    def evaluate(settings):
        model = deepcopy(site)
        for path, v in settings.items():
            node = model
            for k in path[:-1]:
                node = node[k]
            if not isinstance(node[path[-1]], (int, float)) or isinstance(
                node[path[-1]], bool
            ):
                raise TypeError("Vary numeric inputs only.")
            node[path[-1]] = v
        records = solve(model)
        y = np.asarray([measure(records) for measure in criteria.values()], float)
        if y.shape != (len(criteria),) or not np.isfinite(y).all():
            raise ArithmeticError(
                "A sensitivity criterion did not give a finite scalar."
            )
        return y

    baseline = evaluate({})
    results = np.array([[evaluate({path: x}) for x in bounds[path]] for path in paths])
    score = abs(results[:, 1] - results[:, 0])
    # Suppress relative rankings of solver roundoff in constant responses.
    active = score.sum(0) > 1e-10 * np.maximum(1, abs(baseline))
    percent = np.divide(
        100 * score, score.sum(0), out=np.zeros_like(score), where=active
    )
    overall = percent.sum(1) / max(1, int(active.sum()))
    selected = [path for path, total in zip(paths, overall) if total >= threshold]
    data = {"baseline": dict(zip(criteria, baseline.tolist())), "parameters": {}}
    for i, path in enumerate(paths):
        data["parameters"][path] = {
            "low": dict(zip(criteria, results[i, 0].tolist())),
            "high": dict(zip(criteria, results[i, 1].tolist())),
            "scores": dict(zip(criteria, percent[i].tolist())),
            "total": float(overall[i]),
        }
    if corners:
        vertices = []
        for v in product(*(bounds[p] for p in selected)):
            settings = dict(zip(selected, v))
            vertices.append(
                (settings, dict(zip(criteria, evaluate(settings).tolist())))
            )
        data["vertices"] = vertices
        data["ranges"] = {
            k: (min(d[k] for _, d in vertices), max(d[k] for _, d in vertices))
            for k in criteria
        }
    return data
