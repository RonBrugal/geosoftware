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

    def advance(
        self, previous, dt, boundary, *, head_error, max_halvings=10, **controls
    ):
        """Advance one interval by adaptive backward Euler step doubling.

        boundary is a dict of solve inputs or a function of elapsed time returning
        that dict. Provide breakpoints as separate intervals. Return the final
        substep fields plus integrated water balance for the accepted steps.
        """
        if not (
            0 < dt < np.inf
            and 0 < head_error < np.inf
            and isinstance(max_halvings, int)
            and 0 <= max_halvings <= 24
        ):
            raise ValueError("Invalid time interval or adaptive controls")
        accepted = []

        def take(old, t, step):
            args = boundary(t) if callable(boundary) else boundary
            return self.solve(**args, previous=old, dt=step, **controls)

        def integrate(old, t, step, depth):
            mid = t + step / 2
            try:
                whole = take(old, t + step, step)
                first = take(old, mid, step / 2)
                last = take(first["head"], t + step, step / 2)
                err = float(np.max(np.abs(whole["head"] - last["head"])))
                if err <= head_error:
                    for end, flow in ((mid, first), (t + step, last)):
                        accepted.append(
                            {
                                "time": end,
                                "dt": step / 2,
                                "head_error": err,
                                "volume_error": flow["balance"] * step / 2,
                                "storage_change": flow["storage_rate"] * step / 2,
                            }
                        )
                    return last
            except ArithmeticError:
                if depth == max_halvings:
                    raise
            if depth == max_halvings:
                raise ArithmeticError("Requested transient head tolerance not reached")
            left = integrate(old, t, step / 2, depth + 1)
            return integrate(left["head"], mid, step / 2, depth + 1)

        result = integrate(previous, 0.0, dt, 0)
        result.update(
            substeps=accepted,
            volume_error=sum(row["volume_error"] for row in accepted),
            storage_change=sum(row["storage_change"] for row in accepted),
        )
        return result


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
        if "head_error" in options:
            dt = options.pop("dt")
            result = section.advance(h, dt, {"heads": heads}, **options)
        elif "dt" in options:
            result = section.solve(heads, previous=h, **options)
        else:
            result = section.solve(heads, initial=h, **options)
        h = result["head"]
        history.append(result)
    return section, history


def section_discharge(flow, nodes, *, model_time, report_time, width=1.0):
    """Signed external discharge through prescribed nodes, positive out of section.

    Input and output share length units. With width=1 the numerical value is
    discharge per unit width. Nodal sources are separate from head reactions.
    """
    seconds = {"s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0}
    if (
        model_time not in seconds
        or report_time not in seconds
        or not 0 < width < np.inf
    ):
        raise ValueError("Specify s, min, h or day and a positive width")
    r = np.asarray(flow["reactions"], float)
    ids = np.array(list(nodes))
    if (
        ids.ndim != 1
        or not ids.size
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.min() < 0
        or ids.max() >= len(r)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected unique boundary node indices")
    return -float(r[ids].sum()) * width * seconds[report_time] / seconds[model_time]


def fit_hydraulics(
    predict, measured, initial, bounds, *, uncertainty=1.0, max_evaluations=40
):
    """Fit positive hydraulic parameters using a forward flow simulation.

    predict(parameters) returns a vector in observation order. Input only training
    measurements. Evaluate withheld observations in a separate forward solve.
    """
    from scipy.optimize import least_squares

    y = np.asarray(measured, float)
    start = np.asarray(initial, float)
    lo, hi = np.asarray(bounds, float)
    scale = np.broadcast_to(uncertainty, y.shape)
    if (
        y.ndim != 1
        or start.ndim != 1
        or lo.shape != start.shape
        or hi.shape != start.shape
        or not 0 < len(start) < len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(scale).all()
        or not np.isfinite([start, lo, hi]).all()
        or (scale <= 0).any()
        or (lo <= 0).any()
        or (lo >= hi).any()
        or (start < lo).any()
        or (start > hi).any()
    ):
        raise ValueError(
            "Check observations, uncertainties and positive parameter bounds"
        )
    calls = 0

    def residual(logp):
        nonlocal calls
        calls += 1
        values = np.asarray(predict(np.exp(logp)), float)
        if values.shape != y.shape or not np.isfinite(values).all():
            raise ValueError("Missing or nonfinite predicted observations")
        return (values - y) / scale

    fit = least_squares(
        residual,
        np.log(start),
        bounds=(np.log(lo), np.log(hi)),
        max_nfev=max_evaluations,
        diff_step=1e-3,
        xtol=1e-4,
        ftol=1e-5,
    )
    params = np.exp(fit.x)
    return {
        "parameters": params,
        "converged": bool(fit.success),
        "calls": calls,
        "at_bound": np.isclose(params, lo, rtol=0.001)
        | np.isclose(params, hi, rtol=0.001),
        "rank": int(np.linalg.matrix_rank(fit.jac)),
        "residual": fit.fun * scale,
        "condition": float(np.linalg.cond(fit.jac)),
    }
