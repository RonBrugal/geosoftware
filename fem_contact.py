"""Independent beam translations with distributed unilateral Coulomb springs."""

import numpy as np
from scipy.sparse import block_diag, csr_matrix, eye, hstack, kron


def traction(relative, slip, kn, kt, mu, adhesion, confinement=None):
    """Return (shear, normal), consistent tangent, permanent slip and opening.

    Positive normal separation opens a footing. An embedded line has two
    opposing faces initially clamped by equal effective pressure.
    """
    t, n = relative.T
    if confinement is None:
        pressure = np.maximum(-kn * n, 0)
        normal = -pressure
        dnormal = kn * (n <= 0)
        dp = -dnormal
        gap = np.maximum(n, 0)
    else:
        left = confinement + kn * n
        right = confinement - kn * n
        pressure = np.maximum(left, 0) + np.maximum(right, 0)
        normal = np.maximum(left, 0) - np.maximum(right, 0)
        dnormal = kn * ((left >= 0).astype(int) + (right > 0))
        dp = kn * ((left >= 0).astype(int) - (right > 0))
        gap = np.maximum(abs(n) - confinement / kn, 0)
    closed = gap == 0 if confinement is None else np.ones(len(t), bool)
    trial = kt * (t - slip)
    bound = mu * pressure + adhesion * closed
    shear = np.clip(trial, -bound, bound)
    sliding = abs(trial) > bound
    D = np.zeros((len(n), 2, 2))
    D[:, 0, 0] = np.where(sliding | ~closed, 0, kt)
    D[:, 0, 1] = np.where(sliding, mu * np.sign(trial) * dp, 0)
    D[:, 1, 1] = dnormal
    return np.column_stack([shear, normal]), D, t - shear / kt, gap


class Interfaces:
    """Member equilibrium assembled together with soil and pressure unknowns."""

    def __init__(self, mesh, members, stress):
        self.dt = None
        self.size = 2 * len(mesh.xy)
        self.beams = []
        self.ties = []
        self.ndof = self.size
        for key, m in members.items():
            if key.startswith("anchor"):
                continue
            start = self.ndof
            self.ndof += len(m["local"])
            m["slice"] = slice(start, self.ndof)
            if m["object"].get("moment_limit"):
                from fem_members import PlasticBeam

                m["beam"] = PlasticBeam(m)
            self.beams.append(m)
        for key, m in members.items():
            obj = m["object"]
            axis = np.subtract(*m["ends"][::-1])
            length = np.linalg.norm(axis)
            t = axis / length
            if key.startswith("anchor"):
                # Coupled directly to the wall head station and soil at the tail.
                wall = members[key.replace("anchor", "wall")]
                a = wall["slice"].start + 2 * 8
                T = csr_matrix(
                    (-t, ([0, 0], [a - self.size, a - self.size + 1])),
                    shape=(1, self.ndof - self.size),
                )
                m["A"] = hstack([csr_matrix(t[None, :]) @ m["P"][-2:], T], format="csr")
                m["unit"] = t
                m["spring"] = m["stiffness"][0] / length
                m["limit"] = obj["pullout"] / obj["spacing"]
                self.ties.append(m)
                continue
            n = np.array([-t[1], t[0]])
            count = len(m["local"]) // 2
            weights = np.full(count, length / (count - 1))
            weights[[0, -1]] *= 0.5
            if key.startswith("pile"):
                weights *= obj["diameter"] / obj["spacing"]
            m["weights"] = weights
            # A maps global displacements to beam minus soil in local axes.
            H = eye(self.ndof - self.size, format="csr")[
                m["slice"].start - self.size : m["slice"].stop - self.size
            ]
            m["A"] = kron(eye(count), np.array([t, n]), format="csr") @ hstack(
                [-m["P"], H], format="csr"
            )
            if not key.startswith("footing") and m["clamp"] is None:
                pts = np.linspace(*m["ends"], count)
                cells = mesh.mesh.get_trifinder()(*pts.T)
                m["clamp"] = np.maximum(
                    0.0,
                    -stress[cells]
                    @ np.array([n[0] ** 2, n[1] ** 2, 0, 2 * n[0] * n[1]]),
                )
        self.K = block_diag(
            [csr_matrix((self.size, self.size))] + [m["K"] for m in self.beams],
            format="csr",
        )

    def start(self):
        self.fraction = 0.0
        # Reaction on the soil carried from the start of the stage.
        return self.evaluate(np.zeros(self.ndof))[0][: self.size]

    def initialize_dynamics(self, dynamics):
        from scipy.sparse.linalg import spsolve

        internal = self.evaluate(np.zeros(self.ndof))[0]
        for m in self.beams:
            if m["mass"].nnz and m["mass"].data.any():
                a = spsolve(m["mass"], -internal[m["slice"]])
                if not dynamics.incident:
                    a[dynamics.axis :: 2] -= dynamics.motion[0]
                    a[1 - dynamics.axis :: 2] -= dynamics.secondary[0]
                m["acceleration"] = a.reshape(-1, 2)
        return internal[: self.size]

    def prepare(self, dynamics, j):
        self.dt = dynamics.dt
        for m in self.beams:
            inertia = (4 / self.dt * m["velocity"] + m["acceleration"]).ravel()
            if not dynamics.incident:
                inertia[dynamics.axis :: 2] -= dynamics.motion[j]
                inertia[1 - dynamics.axis :: 2] -= dynamics.secondary[j]
            m["inertia"] = m["mass"] @ inertia

    def evaluate(self, u, commit=False):
        force = self.K @ u
        tangent = self.K
        for m in self.beams:
            sl = m["slice"]
            f = m["load"] * self.fraction + m["previous_load"] * (1 - self.fraction)
            force[sl] += m["K"] @ m["local"] - f
            if "beam" in m or self.dt:
                extra = csr_matrix(m["K"].shape)
                if "beam" in m:
                    movement = m["local"] + u[sl]
                    action, K = m["beam"].evaluate(movement, commit)
                    force[sl] += action - m["K"] @ movement
                    extra += K - m["K"]
                    if commit:
                        m["rotation"] = m["beam"].rotation
                        m["action"] = action
                if self.dt:
                    inertia = 4 / self.dt**2 * m["mass"]
                    extra += inertia
                    force[sl] += inertia @ u[sl] - m["inertia"]
                    if commit:
                        v = m["velocity"]
                        vnew = 2 / self.dt * u[sl].reshape(-1, 2) - v
                        m["acceleration"] = 2 / self.dt * (vnew - v) - m["acceleration"]
                        m["velocity"] = vnew
                tangent = tangent + block_diag(
                    [
                        csr_matrix((sl.start,) * 2),
                        extra,
                        csr_matrix((self.ndof - sl.stop,) * 2),
                    ],
                    format="csr",
                )
            A = m["A"]
            rel = m["relative"] + (A @ u).reshape(-1, 2)
            obj = m["object"]
            tr, D, slip, gap = traction(
                rel,
                m["slip"],
                obj["kn"],
                obj["kt"],
                np.tan(np.radians(obj["friction"])),
                obj["adhesion"],
                m["clamp"],
            )
            w = m["weights"]
            if "toe_limit" in obj:
                from fem_members import transfer_pile

                factor, toe, stiff, permanent = transfer_pile(m, rel, tr, D, slip)
                integrated = w[:, None] * tr
                integrated[:, 0] *= factor
                integrated[-1, 0] += toe
                D[:, 0, :] *= factor
                D[-1, 0, 0] += stiff / w[-1]
                if commit:
                    m.update(toe=toe, toe_set=permanent)
            else:
                integrated = w[:, None] * tr
            force += A.T @ integrated.ravel()
            # A tiny tangent-only regularization pins unloaded rigid modes.
            # It supplies no artificial resisting force in the residual.
            D += np.eye(2) * min(obj["kn"], obj["kt"]) * 1e-10
            ids = np.arange(2 * len(w)).reshape(-1, 2)
            rows = np.repeat(ids, 2, axis=1).ravel()
            cols = np.tile(ids, (1, 2)).ravel()
            C = csr_matrix(
                ((w[:, None, None] * D).ravel(), (rows, cols)), shape=(2 * len(w),) * 2
            )
            tangent = tangent + A.T @ C @ A
            if commit:
                m["local"] += u[sl]
                m.update(relative=rel, slip=slip, gap=gap, traction=tr)
        for m in self.ties:
            A = m["A"]
            elong = m["elong"] + (A @ u)[0]
            trial = (elong - m["draw"]) * m["spring"]
            load = np.clip(trial, 0, m["limit"])
            force += A.T @ np.array([load])
            if 0 <= trial < m["limit"]:
                tangent = tangent + m["spring"] * (A.T @ A)
            if commit:
                m["elong"] = elong
                m["draw"] = max(m["draw"], elong - load / m["spring"])
                m["local"][2:] = m["unit"] * load / m["spring"]
        return force, tangent

    def accept(self, u):
        self.evaluate(u, True)
        for m in self.beams:
            if np.max(abs(m["relative"])) > np.linalg.norm(np.subtract(*m["ends"])):
                raise ArithmeticError(
                    "Unrestrained or excessive interface movement. Check contact and loads."
                )
