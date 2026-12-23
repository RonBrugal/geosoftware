"""Mixed-form Richards flow in a 2D section. Use consistent length and time units."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from slope_water import DarcyMesh


@dataclass(frozen=True)
class VanGenuchten:
    """van Genuchten retention and Mualem relative K. alpha is inverse length."""

    alpha: float
    n: float
    theta_r: float
    theta_s: float
    ell: float = 0.5

    def __post_init__(self):
        if not (
            0 < self.alpha < np.inf
            and 1 < self.n < np.inf
            and 0 <= self.theta_r < self.theta_s <= 1
            and 0 <= self.ell < np.inf
        ):
            raise ValueError("Invalid van Genuchten parameters")

    def __call__(self, psi):
        """Return relative K, volumetric water content and d(theta)/d(psi)."""
        m = 1 - 1 / self.n
        x = self.alpha * np.maximum(-np.asarray(psi, float), 0)
        a = 1 / (1 + x**self.n)
        se = a**m
        # Evaluate 1 - (1 - a)^m without cancellation near the dry limit.
        with np.errstate(divide="ignore"):
            kr = se**self.ell * np.expm1(m * np.log1p(-a)) ** 2
        mobile = (self.theta_s - self.theta_r) * se
        cap = mobile * (self.n - 1) * self.alpha * x ** (self.n - 1) * a
        return kr, self.theta_r + mobile, cap


@dataclass(frozen=True)
class Gardner:
    """Exponential relative conductivity and exponential retention."""

    alpha: float
    theta_r: float
    theta_s: float

    def __post_init__(self):
        if not (0 < self.alpha < np.inf and 0 <= self.theta_r < self.theta_s <= 1):
            raise ValueError("Invalid Gardner parameters")

    def __call__(self, psi):
        kr = np.exp(self.alpha * np.minimum(psi, 0))
        mobile = (self.theta_s - self.theta_r) * kr
        return (
            kr,
            self.theta_r + mobile,
            np.where(np.asarray(psi) < 0, self.alpha * mobile, 0.0),
        )


class Tabulated:
    """Piecewise linear theta and log-linear relative K vs positive suction head.
    End values are held constant. A missing retention curve allows only steady flow.
    """

    def __init__(self, suction, relative_k, theta=None):
        x, k = np.asarray(suction, float), np.asarray(relative_k, float)
        if (
            x.ndim != 1
            or len(x) < 2
            or k.shape != x.shape
            or not np.isfinite([x, k]).all()
            or x[0] != 0
            or k[0] != 1
            or (np.diff(x) <= 0).any()
            or (np.diff(k) > 0).any()
            or k[-1] <= 0
        ):
            raise ValueError("Invalid suction or conductivity curve")
        self.x, self.logk = x.copy(), np.log(k)
        self.theta = None if theta is None else np.array(theta, float)
        if theta is not None:
            t = self.theta
            if (
                t.shape != x.shape
                or not np.isfinite(t).all()
                or t[0] > 1
                or t[-1] < 0
                or (np.diff(t) > 0).any()
            ):
                raise ValueError("Invalid retention curve")
            self.cap = np.r_[0.0, -np.diff(t) / np.diff(x), 0.0]

    def __call__(self, psi):
        s = -np.asarray(psi, float)
        k = np.exp(np.interp(s, self.x, self.logk))
        if self.theta is None:
            return k, None, None
        return k, np.interp(s, self.x, self.theta), self.cap[np.searchsorted(self.x, s)]


class RichardsMesh(DarcyMesh):
    """Linear triangles with centroid K, lumped storage and modified Picard iteration."""

    def __init__(
        self,
        nodes,
        triangles,
        kx,
        law,
        ky=None,
        storage=0.0,
        *,
        material=None,
        saturated_storage_only=False,
    ):
        super().__init__(nodes, triangles, kx, ky, storage)
        if len(np.unique(self.cells)) != len(self.xy):
            raise ValueError("Mesh contains unused nodes")
        if material is None:
            self.groups = [(slice(None), law)]
        else:
            tags = np.asarray(material)
            if (
                tags.shape != self.area.shape
                or not np.issubdtype(tags.dtype, np.integer)
                or tags.min() < 0
                or tags.max() >= len(law)
            ):
                raise ValueError("Assign one valid material index per triangle")
            self.groups = [(np.flatnonzero(tags == j), law[j]) for j in np.unique(tags)]
        self.saturated_storage_only = saturated_storage_only
        self.local = np.einsum("eai,ea,eaj,e->eij", self.B, self.k, self.B, self.area)
        self.indices = (
            self.cells.repeat(3, axis=1).ravel(),
            np.tile(self.cells, (1, 3)).ravel(),
        )

    def _water(self, psi):
        theta, cap = np.empty(self.cells.shape), np.empty(self.cells.shape)
        for select, law in self.groups:
            _, t, c = law(psi[self.cells[select]])
            if t is None:
                raise ValueError("Transient flow requires retention data")
            theta[select], cap[select] = t, c

        def lump(values):
            return np.bincount(
                self.cells.ravel(), (values * self.area[:, None] / 3).ravel()
            )

        return lump(theta), lump(cap)

    def solve(
        self,
        heads,
        *,
        source=None,
        previous=None,
        dt=None,
        initial=None,
        seepage=(),
        relaxation=0.65,
        tol=1e-7,
        max_iter=300,
    ):
        """Solve steady flow or one implicit time step. Heads are total heads.
        Positive nodal sources inject flow per unit thickness. Seepage nodes allow
        discharge at zero pressure and stay closed under suction. Reactions are
        positive for inflow. The optional initial guess is independent of storage.
        """
        n = len(self.xy)
        z = self.xy[:, 1]
        face = list(seepage)
        if (
            not heads
            or not all(
                isinstance(i, (int, np.integer)) and 0 <= i < n for i in [*heads, *face]
            )
            or set(face).intersection(heads)
            or not np.isfinite(list(heads.values())).all()
            or not 0 < relaxation <= 1
            or not 0 < tol < 1
            or max_iter < 1
        ):
            raise ValueError("Invalid boundaries or iteration controls")
        b = np.zeros(n) if source is None else np.asarray(source, float)
        if b.shape != (n,) or not np.isfinite(b).all():
            raise ValueError("Invalid nodal flows")
        if previous is not None or dt is not None:
            prev = np.asarray(previous, float)
            if (
                dt is None
                or not 0 < dt < np.inf
                or prev.shape != (n,)
                or not np.isfinite(prev).all()
            ):
                raise ValueError(
                    "Provide previous total heads and a positive time step"
                )
            water0, _ = self._water(prev - z)
            if initial is None:
                initial = prev
        if initial is None:
            initial = super().solve(heads, source=b)["head"]
        h = np.array(initial, float)
        if h.shape != (n,) or not np.isfinite(h).all():
            raise ValueError("Invalid initial heads")
        fixed = np.zeros(n, bool)
        fixed[list(heads)] = True
        h[list(heads)] = list(heads.values())
        candidate = np.zeros(n, bool)
        candidate[face] = True
        active = candidate & (h >= z)
        kr = np.empty(len(self.area))
        for it in range(1, max_iter + 1):
            h[active] = z[active]
            psi = h - z
            centroid = psi[self.cells].mean(axis=1)
            for selection, law in self.groups:
                kr[selection] = law(centroid[selection])[0]
            if not np.isfinite(kr).all() or kr.min() <= 0:
                raise ArithmeticError("Conductivity vanished or became invalid")
            A = coo_matrix(
                ((self.local * kr[:, None, None]).ravel(), self.indices), shape=(n, n)
            ).tocsr()
            rate = np.zeros(n)
            if dt is not None:
                water, cap = self._water(psi)
                if self.saturated_storage_only:
                    compression = self.mass * (
                        np.maximum(psi, 0.0) - np.maximum(prev - z, 0.0)
                    )
                    cap += self.mass * (psi >= 0.0)
                else:
                    compression = self.mass * (h - prev)
                    cap += self.mass
                rate = (water - water0 + compression) / dt
            residual = A @ h + rate - b
            free = ~(fixed | active)
            scale = max(
                np.abs(residual[~free]).sum(),
                np.abs(b).sum(),
                np.abs(rate).sum(),
                np.finfo(float).eps
                * np.abs(A.diagonal()).sum()
                * max(1.0, abs(h).max()),
            )
            changed = (active & (residual > tol * scale)) | (
                candidate & free & (psi > 0)
            )
            if changed.any():
                active ^= changed
                continue
            J = A if dt is None else A + diags(cap / dt)
            delta = (
                spsolve(J[free][:, free], -residual[free])
                if free.any()
                else np.zeros(0)
            )
            error = np.max(np.abs(delta), initial=0.0)
            imbalance = np.abs(residual[free]).sum()
            # Include a roundoff allowance when there is no through-flow.
            roundoff = (
                50
                * np.finfo(float).eps
                * np.abs(A.diagonal()).sum()
                * max(1.0, abs(h).max())
            )
            if error <= tol and imbalance <= tol * scale + roundoff:
                reactions = np.where(free, 0.0, residual)
                return {
                    "head": h,
                    "pressure_head": psi,
                    "relative_k": kr,
                    "flux": -self.k
                    * kr[:, None]
                    * np.einsum("eai,ei->ea", self.B, h[self.cells]),
                    "reactions": reactions,
                    "seepage_nodes": np.flatnonzero(active),
                    "storage_rate": rate.sum(),
                    "balance": b.sum() + reactions.sum() - rate.sum(),
                    "residual_l1": imbalance,
                    "iterations": it,
                }
            if not np.isfinite(error):
                break
            h[free] += relaxation * delta
        raise ArithmeticError(f"Richards flow failed to converge after {it} iterations")


def solve_section(mesh, curves, steps, *, initial=None):
    """Build a section from JSON-compatible data and solve successive load steps."""
    laws = {"vg": VanGenuchten, "gardner": Gardner, "table": Tabulated}

    def build(kind, **params):
        if kind not in laws:
            raise ValueError("Choose vg, gardner or table for the hydraulic curve")
        return laws[kind](**params)

    if not curves or not steps:
        raise ValueError("Specify hydraulic curves and flow steps")
    materials = [build(**spec) for spec in curves]
    if "material" not in mesh and len(materials) != 1:
        raise ValueError("Assign a material to each triangle")
    section = RichardsMesh(
        **mesh, law=materials if "material" in mesh else materials[0]
    )
    h = initial
    history = []
    for step in steps:
        options = dict(step)
        heads = dict(options.pop("heads"))
        if "dt" in options:
            result = section.solve(heads, previous=h, **options)
        else:
            result = section.solve(heads, initial=h, **options)
        h = result["head"]
        history.append(result)
    return section, history
