"""Embedded, tension-only axial elements. Units per foot out of plane."""

import numpy as np
from scipy.sparse import coo_matrix, diags, eye, kron

from section_fem import interpolation


class Reinforcement:
    """Each line segment connects two material points through displacement interpolation.

    Two points represent an end-anchored tie. Provide intermediate points for
    continuous reinforcement. Force is elastic up to tensile yield, then capped.
    """

    def __init__(self, mesh, items, previous):
        self.lines = {}
        points = []
        rows = []
        stiffness = []
        capacity = []
        prestress = []
        self.fraction = 0.0
        initial = []
        for item in items:
            key = item["name"]
            start = len(points)
            points.extend(item["points"])
            delta = np.diff(item["points"], axis=0)
            L = np.linalg.norm(delta, axis=1)
            direction = delta / L[:, None]
            sl = slice(len(rows), len(rows) + len(L))
            self.lines[key] = (item, sl, direction)
            for i, unit in enumerate(direction):
                rows.append((2 * (start + i), -unit[0], -unit[1], unit[0], unit[1]))
            old = previous.get(key)
            carry = old is not None and old["definition"] == item
            initial.extend(old["elastic"] if carry else np.zeros(len(L)))
            prestress.extend(np.full(len(L), 0.0 if carry else item["prestress"]))
            stiffness.extend(item["EA"] / L)
            capacity.extend(np.full(len(L), item["capacity"]))
        project = kron(interpolation(mesh, points), eye(2), format="csr")
        ids = np.array(rows)[:, 0].astype(int)
        op = coo_matrix(
            (
                np.array(rows)[:, 1:].ravel(),
                (
                    np.repeat(np.arange(len(rows)), 4),
                    (ids[:, None] + np.arange(4)).ravel(),
                ),
            ),
            shape=(len(rows), len(points) * 2),
        )
        self.B = (op @ project).tocsr()
        self.elastic = np.asarray(initial, float)
        self.prestress = np.asarray(prestress)
        self.capacity = np.asarray(capacity)
        self.k = np.asarray(stiffness)
        self.applied = 0.0

    def evaluate(self, u, accept=False):
        trial = (
            self.elastic
            + self.k * (self.B @ u)
            + (self.fraction - self.applied) * self.prestress
        )
        force = np.clip(trial, 0.0, self.capacity)
        active = (trial > 0) & (trial < self.capacity)
        if accept:
            # Compression is recoverable slack. Tensile yielding permanently
            # increases the unstressed length of the tie.
            self.elastic = np.minimum(trial, self.capacity)
            self.applied = self.fraction
        return self.B.T @ force, self.B.T @ diags(active * self.k) @ self.B

    def history(self):
        return {
            k: {"definition": item, "elastic": self.elastic[sl].copy()}
            for k, (item, sl, _) in self.lines.items()
        }

    def actions(self):
        out = {}
        for k, (item, sl, direction) in self.lines.items():
            f = np.maximum(0.0, self.elastic[sl])
            forces = np.zeros((len(f) + 1, 2))
            forces[:-1] -= direction * f[:, None]
            forces[1:] += direction * f[:, None]
            out["tie/" + k] = {
                "ends": [item["points"][0], item["points"][-1]],
                "forces": forces.tolist(),
                "tension": f.tolist(),
            }
        return out
