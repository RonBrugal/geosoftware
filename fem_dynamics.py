"""In-plane time history, modal and spectral calculations. Forces in lb, ft, seconds."""

import itertools

import numpy as np
from scipy.sparse import csr_matrix, eye, kron
from scipy.sparse.linalg import eigsh, spsolve

from fem_mesh import child_rule, lagrange, line_shape
from section_fem import assemble

G = 32.174


def consistent_mass(mesh, density):
    """Integrate density NᵀN per hydraulic child, including exact radial weighting."""
    cells = getattr(mesh, "parent", mesh.cells)
    degree = mesh.order
    count = degree**2
    coords = mesh.xy[mesh.cells].reshape(len(cells), count, 3, 2)
    if degree > 1:
        L = 1 / 3 + (coords[0] - mesh.xy[cells[0, :3]].mean(0)) @ mesh.parent_B[0]
        L = np.rint(L * degree) / degree
    else:
        L = np.eye(3)[None]
    # Shape products on all similar children are identical across parents.
    coeff = np.zeros((count, 3, cells.shape[1], cells.shape[1]))
    for p, w in child_rule(degree + 2):
        N = lagrange(p @ L, degree)[0]
        coeff += w * np.einsum("j,qi,qk->qjik", p, N, N)
    weights = (mesh.area * density).reshape(len(cells), count, 1)
    weights = weights * (coords[:, :, :, 0] if mesh.radial else np.ones(3))
    local = np.einsum("eqj,qjik->eik", weights, coeff, optimize=True)
    M = assemble(local, cells, cells, (len(mesh.xy),) * 2)
    return kron(M, eye(2), format="csr")


def edge_matrix(mesh, nodes, tensor):
    """Consistent line matrix. Tensor is called with location, normal and cell ID."""
    total = 2 * len(mesh.xy)
    if (len(nodes) - 1) % mesh.order:
        raise ValueError("Incomplete boundary element.")
    dofs = []
    matrices = []
    p, w = np.polynomial.legendre.leggauss(mesh.order + 2)
    finder = mesh.mesh.get_trifinder()
    for j in range(0, len(nodes) - 1, mesh.order):
        ids = nodes[j : j + mesh.order + 1]
        x0, x1 = mesh.xy[ids[[0, -1]]]
        d = x1 - x0
        length = np.linalg.norm(d)
        normal = np.array([-d[1], d[0]]) / length
        dofs.append((ids[:, None] * 2 + np.arange(2)).ravel())
        local = 0.0
        for t, wt in zip((p + 1) / 2, w / 2):
            x = x0 + t * d
            i = int(finder(*x))
            if i < 0:
                raise ValueError("Impedance edge outside soil.")
            N = line_shape(t, mesh.order)
            local += (
                wt
                * length
                * (x[0] if mesh.radial else 1)
                * np.kron(np.outer(N, N), tensor(x, normal, i))
            )
        matrices.append(local)
    dofs = np.array(dofs)
    return assemble(np.array(matrices), dofs, dofs, (total, total))


def reservoir_mass(mesh, nodes, level, height, inclination=0.0):
    """Zangar added mass on a straight wet face. Inclination from vertical, degrees."""
    if not (0 <= inclination <= 90 and height > 0 and np.isfinite(level)):
        raise ValueError("Invalid reservoir geometry.")

    def added(x, n, i):
        depth = np.clip((level - x[1]) / height, 0.0, 1.0)
        h = depth * (2 - depth)
        cm = 0.7412 - 0.0073 * inclination
        return 62.4 / G * height * cm * (h + np.sqrt(h)) / 2 * np.outer(n, n)

    return edge_matrix(mesh, nodes, added)


def impedance(body, rho, edges):
    mesh = body.mesh
    zp = np.sqrt(rho * (body.law.K + 4 * body.law.G / 3))
    zs = np.sqrt(rho * body.law.G)

    def damp(x, n, i):
        return zs[i] * np.eye(2) + (zp[i] - zs[i]) * np.outer(n, n)

    C = csr_matrix(body.members.shape)
    if edges in ("sides", "both", "free_field"):
        x, y = mesh.xy.T
        for r in (x.min(), x.max()):
            ids = np.flatnonzero(x == r)
            C += edge_matrix(mesh, ids[np.argsort(y[ids])], damp)
    if edges in ("base", "both"):
        C += edge_matrix(mesh, mesh.base, damp)
    return C


def modes(K, M, free, count=5):
    """Smallest eigenfrequencies (Hz), mass-normalized modes including support rows."""
    k = K[free][:, free]
    m = M[free][:, free]
    if not 0 < count < len(free):
        raise ValueError("Request fewer modes than free degrees of freedom.")
    values, v = eigsh(k, M=m, k=count, sigma=0.0, which="LM")
    if np.any(values <= 0):
        raise ValueError("Nonpositive eigenvalue. Check supports.")
    shapes = np.zeros((M.shape[0], count))
    shapes[free] = v
    return np.sqrt(values) / (2 * np.pi), shapes


class Newmark:
    """Average acceleration with constant reference Rayleigh damping."""

    def __init__(self, body, weight, a, added_mass=None):
        self.dt = a["seconds"] / a["steps"]
        self.M = consistent_mass(body.mesh, weight / G)
        if added_mass is not None:
            self.M += added_mass
        self.K = body.stiffness(body.law.D) + body.members
        self.C = (
            a["alpha_mass"] * self.M
            + a["beta_stiff"] * self.K
            + impedance(body, weight / G, a["viscous"])
        )
        self.far = FreeField(body, weight, a) if a["viscous"] == "free_field" else None
        self.axis = int(a["axis"] == "y")
        self.direction = np.tile(np.eye(2)[self.axis], body.n)
        self.rhs = self.M @ self.direction
        self.effective = 4 / self.dt**2 * self.M + 2 / self.dt * self.C
        self.motion = (
            np.array(a["motion"])
            if a["motion"]
            else a["accel"]
            * np.sin(2 * np.pi * a["frequency"] * self.dt * np.arange(a["steps"] + 1))
        ) * G
        self.incident = a["viscous"] in ("base", "both")
        if self.incident:
            # A compliant base takes the upward travelling component. The
            # absolute-coordinate forcing is twice the incident dashpot traction.
            self.rhs = 2 * (impedance(body, weight / G, "base") @ self.direction)
            self.speed = np.r_[
                0.0, np.cumsum((self.motion[1:] + self.motion[:-1]) * 0.5 * self.dt)
            ]
        self.secondary = G * np.array(
            a.get("motion_secondary") or np.zeros(a["steps"] + 1)
        )
        if np.any(self.secondary):
            direction = np.tile(np.eye(2)[1 - self.axis], body.n)
            self.rhs2 = (
                2 * impedance(body, weight / G, "base") if self.incident else self.M
            ) @ direction
            self.speed2 = np.r_[
                0.0,
                np.cumsum((self.secondary[1:] + self.secondary[:-1]) * 0.5 * self.dt),
            ]
        self.peak_other = np.zeros(body.n)
        self.probe = int(body.mesh.top[len(body.mesh.top) // 2])
        self.peak = np.zeros(body.n)
        self.trace = []

    def excitation(self, j):
        f = self.rhs * (self.speed[j] if self.incident else -self.motion[j])
        if hasattr(self, "rhs2"):
            f += self.rhs2 * (self.speed2[j] if self.incident else -self.secondary[j])
        return f

    def start(self, state, body, force):
        v = state["velocity"].ravel()
        residual = (
            force - body.internal(state["stress"]) - self.C @ v + self.excitation(0)
        )
        if self.far:
            residual += self.far.advance(self, 0)
        ids = body.free
        state["acceleration"].fill(0)
        state["acceleration"].ravel()[ids] = spsolve(self.M[ids][:, ids], residual[ids])
        self.observe(state, 0)

    def prepare(self, state, body, force, j):
        v = state["velocity"].ravel()
        a = state["acceleration"].ravel()
        if self.far:
            force = force + self.far.advance(self, j)
        body.members += self.effective
        return force + self.excitation(j) + self.M @ (4 / self.dt * v + a) + self.C @ v

    def accept(self, state, du, j):
        v = state["velocity"]
        old = state["acceleration"]
        vnew = 2 / self.dt * du.reshape(-1, 2) - v
        state["acceleration"] = 2 / self.dt * (vnew - v) - old
        state["velocity"] = vnew
        self.observe(state, j)

    def observe(self, state, j):
        acc = state["acceleration"][:, self.axis] + (
            0.0 if self.incident else self.motion[j]
        )
        self.peak = np.maximum(self.peak, abs(acc) / G)
        other = state["acceleration"][:, 1 - self.axis] + (
            0.0 if self.incident else self.secondary[j]
        )
        self.peak_other = np.maximum(self.peak_other, abs(other) / G)
        self.trace.append(
            [
                j * self.dt,
                float(self.motion[j] / G),
                float(acc[self.probe] / G),
                float(state["u"][self.probe, self.axis] * 12),
            ]
        )


def response_spectrum(accel_g, dt, periods, damping=0.05):
    """Elastic pseudo-spectral acceleration in g, including zero-period PGA."""
    acc, T = np.asarray(accel_g, float), np.asarray(periods, float)
    if (
        acc.ndim != 1
        or len(acc) < 2
        or T.ndim != 1
        or np.any(T < 0)
        or not np.isfinite(np.r_[acc, T, dt, damping]).all()
        or dt <= 0
        or damping < 0
    ):
        raise ValueError("Invalid accelerogram, sampling or periods.")
    psa = np.full_like(T, np.max(abs(acc)))
    om = 2 * np.pi / T[T > 0]
    if not len(om):
        return psa
    # Piecewise linear forcing. Resolve even the shortest requested period.
    sub = max(1, int(np.ceil(20 * dt / np.min(T[T > 0]))))
    h = dt / sub
    u = np.zeros_like(om)
    v = u.copy()
    a = u - acc[0]
    peak = u.copy()
    for x, y in itertools.pairwise(acc):
        for j in range(1, sub + 1):
            up = u + h * v + h * h / 4 * a
            vp = v + h / 2 * a
            a = (-x - (y - x) * j / sub - 2 * damping * om * vp - om**2 * up) / (
                1 + damping * om * h + om**2 * h * h / 4
            )
            v = vp + h / 2 * a
            u = up + h * h / 4 * a
            peak = np.maximum(peak, abs(u))
    psa[T > 0] = om**2 * peak
    return psa


class FreeField:
    """Two independent, fixed-base elastic side columns for a plane section.

    The section receives the far-field traction plus an impedance times
    (free-field velocity − local velocity). The minus term is already in C.
    Each side uses linear vertical segments connecting adjacent boundary nodes.
    """

    def __init__(self, body, weight, options):
        from scipy.sparse import diags
        from scipy.sparse.linalg import factorized

        m = body.mesh
        self.dt = options["seconds"] / options["steps"]
        x, y = m.xy.T
        self.columns = []
        for edge, sign in ((x.min(), -1), (x.max(), 1)):
            ids = np.flatnonzero(x == edge)
            ids = ids[np.argsort(y[ids])]
            h = np.diff(y[ids])
            mid = (y[ids][1:] + y[ids][:-1]) / 2
            cells = m.mesh.get_trifinder()(
                np.full_like(mid, edge - sign * np.ptp(x) * 1e-10), mid
            )
            if np.any(cells < 0):
                raise ValueError("Invalid boundary for free-field column.")
            shear = body.law.G[cells]
            lame = body.law.K[cells] - 2 * shear / 3
            rho = weight[cells] / G
            coeff = h * rho / 6

            def line(d, side):
                return diags(
                    (side, np.r_[d, 0.0] + np.r_[0.0, d], side),
                    (-1, 0, 1),
                    format="csr",
                )

            M = line(2 * coeff, coeff)
            systems = []
            for modulus in (shear, lame + 2 * shear):
                K = line(modulus / h, -modulus / h)
                C = options["alpha_mass"] * M + options["beta_stiff"] * K
                eff = 4 / self.dt**2 * M + 2 / self.dt * C + K
                solve = factorized(eff[1:, 1:].tocsc())
                systems.append((K, C, solve))
            self.columns.append(
                (ids, sign, h, lame, shear, M, systems, np.zeros((3, len(ids), 2)))
            )
        self.damping = impedance(body, weight / G, "sides")
        self.beta = options["beta_stiff"]

    def advance(self, record, j):
        velocity = np.zeros((len(record.peak), 2))
        force = np.zeros_like(velocity)
        motion = [record.motion[j], record.secondary[j]][
            :: 1 if record.axis == 0 else -1
        ]
        for ids, sign, h, lame, shear, M, systems, state in self.columns:
            u, v, a = state
            for axis, (K, C, solve) in enumerate(systems):
                rhs = -(M @ np.full(len(ids), motion[axis]))
                if j == 0:
                    a[1:, axis] = spsolve(M[1:, 1:], rhs[1:])
                    continue
                rhs += (
                    M @ (4 / self.dt * v[:, axis] + a[:, axis])
                    + C @ v[:, axis]
                    - K @ u[:, axis]
                )
                du = solve(rhs[1:])
                new = 2 / self.dt * du - v[1:, axis]
                a[1:, axis] = 2 / self.dt * (new - v[1:, axis]) - a[1:, axis]
                v[1:, axis] = new
                u[1:, axis] += du
            velocity[ids] = v
            jump = np.diff(u + self.beta * v, axis=0)
            traction = (
                sign * 0.5 * np.column_stack((lame * jump[:, 1], shear * jump[:, 0]))
            )
            force[ids[1:]] += traction
            force[ids[:-1]] += traction
        return force.ravel() + self.damping @ velocity.ravel()
