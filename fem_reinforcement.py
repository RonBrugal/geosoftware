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
        self.bonds = {}
        points = []
        rows = []
        stiffness = []
        capacity = []
        prestress = []
        self.fraction = 0.0
        initial = []
        for item in items:
            key = item["name"]
            if key in self.lines or len(item["points"]) < 2:
                raise ValueError("Require distinct bar names and two or more stations")
            if (
                not 0 <= item["prestress"] <= item["capacity"]
                or min(item["capacity"], item["EA"]) <= 0
                or not np.isfinite([item["EA"], item["capacity"]]).all()
            ):
                raise ValueError("Check bar stiffness, capacity and prestress")
            start = len(points)
            points.extend(item["points"])
            delta = np.diff(item["points"], axis=0)
            L = np.linalg.norm(delta, axis=1)
            if not np.isfinite(L).all() or np.any(L <= 0):
                raise ValueError("Check bar lengths")
            direction = delta / L[:, None]
            sl = slice(len(rows), len(rows) + len(L))
            self.lines[key] = (item, sl, direction)
            for i, unit in enumerate(direction):
                rows.append((2 * (start + i), -unit[0], -unit[1], unit[0], unit[1]))
            old = previous.get(key)
            carry = old is not None and old["definition"] == item
            if "bond_stiffness" in item or "bond_strength" in item:
                from fem_bond import Bond

                if not {"bond_strength", "bond_stiffness"} <= item.keys():
                    raise ValueError("Specify both bond stiffness and bond strength")
                self.bonds[key] = Bond(item, L, direction, old if carry else {})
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

    def _state(self, u, tangent):
        trial = (
            self.elastic
            + self.k * (self.B @ u)
            + (self.fraction - self.applied) * self.prestress
        )
        force = np.clip(trial, 0.0, self.capacity)
        blocks = []
        slip = {}
        for key, (_, sl, _) in self.lines.items():
            if key in self.bonds:
                f, actual, ds, block = self.bonds[key].solve(
                    trial[sl], self.elastic[sl], tangent
                )
                trial[sl] = actual
                force[sl] = f
                slip[key] = ds
            elif tangent:
                active = (trial[sl] > 0) & (trial[sl] < self.capacity[sl])
                block = diags(self.k[sl] * active)
            if tangent:
                blocks.append(block)
        return force, trial, slip, blocks

    def evaluate(self, u, accept=False, *, tangent=True):
        from scipy.sparse import block_diag

        force, trial, slip, blocks = self._state(u, tangent)
        if accept:
            self.elastic = np.minimum(trial, self.capacity)
            self.applied = self.fraction
            for key, ds in slip.items():
                self.bonds[key].slip = self.bonds[key].slip + ds
        jac = self.B.T @ block_diag(blocks, format="csr") @ self.B if tangent else None
        return self.B.T @ force, jac

    def response(self, u):
        """Read a strength trial without committing any of its internal variables."""
        force, _, slips, _ = self._state(u, False)
        elongation = self.B @ u
        out = {}
        for key, (item, sl, _) in self.lines.items():
            lengths = item["EA"] / self.k[sl]
            extension = elongation[sl].copy()
            values = {"tension": force[sl].tolist()}
            if key in slips:
                bond = self.bonds[key]
                extension -= bond.D @ slips[key]
                values.update(
                    slip=(bond.slip + slips[key]).tolist(),
                    transfer=(bond.D.T @ force[sl]).tolist(),
                )
            values["strain_increment"] = (extension / lengths).tolist()
            out[key] = values
        return out

    def history(self):
        return {
            k: {
                "definition": item,
                "elastic": self.elastic[sl].copy(),
                **({"slip": self.bonds[k].slip.copy()} if k in self.bonds else {}),
            }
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
                **({"slip": self.bonds[k].slip.tolist()} if k in self.bonds else {}),
            }
        return out
