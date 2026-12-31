"""Constitutive envelopes and discrete reinforcement for the column solver."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HoekBrown:
    """Generalized Hoek-Brown. Use intact UCS and dimensionless rock mass constants."""

    ucs: float
    mb: float
    s: float
    a: float

    def __post_init__(self):
        if not (
            np.isfinite([self.ucs, self.mb, self.s, self.a]).all()
            and self.ucs > 0
            and self.mb > 0
            and 0 < self.s <= 1
            and 0 < self.a <= 1
        ):
            raise ValueError("Invalid generalized Hoek-Brown constants")

    def tangent(self, sigma, gx, gy):
        # Mohr circle tangency at normal stress sigma. Solve for
        # v=mb*sigma3/UCS+s. Upper bound corresponds to sigma3=sigma.
        u = self.s + self.mb * np.maximum(0, sigma) / self.ucs
        lo = np.zeros_like(u)
        hi = u
        for _ in range(36):
            v = 0.5 * (lo + hi)
            q = 1 + self.a * self.mb * v ** (self.a - 1)
            below = v + self.mb * v**self.a / (1 + q) < u
            lo = np.where(below, v, lo)
            hi = np.where(below, hi, v)
        v = 0.5 * (lo + hi)
        q = 1 + self.a * self.mb * v ** (self.a - 1)
        root = np.sqrt(q)
        slope = (q - 1) / (2 * root)
        c = self.ucs * (v**self.a - (q - 1) * (v - self.s) / self.mb) / (2 * root)
        return c, slope


@dataclass(frozen=True)
class PowerLaw:
    """tau = intercept + scale * (sigma'/reference)**exponent, in stress units."""

    intercept: float
    scale: float
    reference: float
    exponent: float

    def __post_init__(self):
        if not (
            0 < self.exponent <= 1
            and self.intercept >= 0
            and self.scale > 0
            and self.reference > 0
            and np.isfinite([self.intercept, self.scale, self.reference]).all()
        ):
            raise ValueError("Invalid power-law parameters")

    def tangent(self, sigma, gx, gy):
        v = np.maximum(sigma / self.reference, 1e-10)
        slope = self.exponent * self.scale * v ** (self.exponent - 1) / self.reference
        return self.intercept + (
            1 - self.exponent
        ) * self.scale * v**self.exponent, slope


@dataclass(frozen=True)
class Bedding:
    """Anisotropic layers. Dip directions are CCW from +X toward +Y.
    Each joint is (dip, direction, c, phi, full-width angle, cutoff angle).
    Interpolate shear strength by plane misalignment and use the weakest envelope.
    """

    c: float
    phi: float
    joints: tuple

    def __post_init__(self):
        if not (0 <= self.c < np.inf and 0 <= self.phi < 90 and len(self.joints) > 0):
            raise ValueError("Invalid intact strength")
        for dip, az, c, phi, a, b in self.joints:
            if not (
                0 <= dip <= 90
                and np.isfinite(az)
                and 0 <= c < np.inf
                and 0 <= phi < 90
                and 0 <= a < b <= 90
            ):
                raise ValueError("Invalid bedding orientation or angle range")

    def tangent(self, sigma, gx, gy):
        n = np.sqrt(1 + gx**2 + gy**2)
        intact = np.tan(np.deg2rad(self.phi))
        cmin, tmin = self.c, intact
        for dip, az, c, phi, a, b in self.joints:
            d, r = np.radians([dip, az])
            dot = (np.cos(d) - np.sin(d) * (gx * np.cos(r) + gy * np.sin(r))) / n
            angle = np.degrees(np.arccos(np.minimum(1, np.abs(dot))))
            w = np.clip((b - angle) / (b - a), 0, 1)
            ch = self.c + w * (c - self.c)
            th = intact + w * (np.tan(np.radians(phi)) - intact)
            weaker = ch + sigma * th < cmin + sigma * tmin
            cmin = np.where(weaker, ch, cmin)
            tmin = np.where(weaker, th, tmin)
        return cmin, tmin


@dataclass(frozen=True)
class Member:
    """One support from head to toe. Capacities are forces, bond per length.
    Stiffnesses are force/displacement. Fixity arm converts shear to bending
    moment. A positive head restraint supplies the moving-side reaction.
    """

    head: tuple
    toe: tuple
    displacement: float
    tensile: float = 0.0
    bond: float = 0.0
    axial_k: float = 0.0
    head_capacity: float = 0.0
    free_length: float = 0.0
    prestress: float = 0.0
    shear: float = 0.0
    lateral_k: float = 0.0
    bearing: float = 0.0
    moment: float = 0.0
    arm: float = 0.0

    def __post_init__(self):
        vals = [
            self.displacement,
            self.tensile,
            self.bond,
            self.axial_k,
            self.head_capacity,
            self.free_length,
            self.prestress,
            self.shear,
            self.lateral_k,
            self.bearing,
            self.moment,
            self.arm,
        ]
        if (
            np.shape([self.head, self.toe]) != (2, 3)
            or not np.isfinite([*self.head, *self.toe, *vals]).all()
            or min(vals) < 0
        ):
            raise ValueError("Invalid support data")
        if self.free_length >= np.linalg.norm(np.subtract(self.toe, self.head)):
            raise ValueError("Provide a positive embedded length")
        if self.shear and min(self.lateral_k, self.bearing, self.moment, self.arm) <= 0:
            raise ValueError(
                "Lateral resistance needs stiffness, bearing per length, moment and arm"
            )
        if self.tensile and (self.bond <= 0 or self.axial_k + self.prestress <= 0):
            raise ValueError("Tension resistance needs bond and stiffness or prestress")
        if self.shear + self.tensile <= 0:
            raise ValueError("Provide a support capacity")


class _Segments:
    def intersections(self, grid, slip, mask):
        def gap(p):
            return p[:, 2] - slip(p[:, 0], p[:, 1])[0]

        indices = np.flatnonzero((gap(self.head) > 0) & (gap(self.toe) < 0))
        if not len(indices):
            return None
        a, b = self.head[indices], self.toe[indices]
        for _ in range(30):
            mid = (a + b) * 0.5
            above = gap(mid)[:, None] > 0
            a, b = np.where(above, mid, a), np.where(above, b, mid)
        p = (a + b) * 0.5
        j = np.rint((p[:, 0] - grid.x[0, 0]) / grid.dx).astype(int)
        i = np.rint((p[:, 1] - grid.y[0, 0]) / grid.dy).astype(int)
        inside = (
            (i >= 0)
            & (i < mask.shape[0])
            & (j >= 0)
            & (j < mask.shape[1])
            & (np.abs(gap(p)) < 1e-4)
        )
        idx = np.full_like(mask, -1, dtype=int)
        idx[mask] = np.arange(mask.sum())
        k = idx[i[inside], j[inside]]
        found = k >= 0
        v = indices[inside][found]
        if not len(v):
            return None
        k = k[found]
        distance = np.linalg.norm(p[inside][found] - self.head[v], axis=1)
        return v, k, distance


class Reinforcement(_Segments):
    """Vectorized intersection and displacement-compatible axial/lateral limits."""

    def __init__(self, members):
        if not members:
            raise ValueError("Empty support array")
        for key in Member.__dataclass_fields__:
            setattr(self, key, np.asarray([getattr(m, key) for m in members], float))
        self.delta = self.toe - self.head
        self.length = np.linalg.norm(self.delta, axis=1)
        self.unit = self.delta / self.length[:, None]

    def crossings(self, grid, slip, mask, gx, gy):
        found = self.intersections(grid, slip, mask)
        if found is None:
            return None
        v, k, distance = found
        fixed = self.length[v] - np.maximum(distance, self.free_length[v])
        moving = np.maximum(0, distance - self.free_length[v])
        axial = np.minimum.reduce(
            [
                self.tensile[v],
                self.bond[v] * fixed,
                self.bond[v] * moving + self.head_capacity[v],
            ]
        )
        shear = np.minimum.reduce(
            [
                self.shear[v],
                self.bearing[v] * np.minimum(distance, self.length[v] - distance),
                self.moment[v] / np.maximum(1e-12, self.arm[v]),
            ]
        )
        return Crossings(
            k,
            v,
            self.unit[v],
            gx[k],
            gy[k],
            axial,
            shear,
            self.axial_k[v],
            self.lateral_k[v],
            self.displacement[v],
            self.prestress[v],
        )


@dataclass
class Crossings:
    index: np.ndarray
    members: np.ndarray
    unit: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    tension_limit: np.ndarray
    shear_limit: np.ndarray
    axial_k: np.ndarray
    lateral_k: np.ndarray
    movement: np.ndarray
    prestress: np.ndarray

    def forces(self, d, e):
        s = d * self.gx + e * self.gy
        u = np.column_stack((np.full_like(s, d), np.full_like(s, e), s))
        u *= (self.movement / np.sqrt(1 + s * s))[:, None]
        along = (u * self.unit).sum(axis=1)
        transverse = u - along[:, None] * self.unit
        deflection = np.linalg.norm(transverse, axis=1)
        tension = np.clip(self.prestress - self.axial_k * along, 0, self.tension_limit)
        lateral = np.minimum(self.lateral_k * deflection, self.shear_limit)
        force = (
            self.unit * tension[:, None]
            - transverse * (lateral / np.maximum(deflection, 1e-14))[:, None]
        )
        return force, tension, lateral


@dataclass(frozen=True)
class Tabulated:
    """Piecewise-linear stress envelope, extrapolating the terminal slope."""

    points: tuple

    def __post_init__(self):
        x, y = np.array(self.points, float).T
        if (
            len(x) < 2
            or x[0] != 0
            or y[0] < 0
            or np.any(np.diff(x) <= 0)
            or np.any(np.diff(y) < 0)
            or not np.isfinite(self.points).all()
        ):
            raise ValueError("Invalid shear/normal relation")

    def tangent(self, sigma, gx, gy):
        x, y = np.array(self.points, float).T
        idx = np.clip(np.searchsorted(x, sigma) - 1, 0, len(x) - 2)
        t = (np.diff(y) / np.diff(x))[idx]
        return y[idx] - x[idx] * t, t


@dataclass(frozen=True)
class BeamPile:
    """Beam with a prescribed soil movement above the slip. Use global vectors."""

    head: tuple
    toe: tuple
    transverse: tuple
    movement: tuple
    EA: float
    EI: tuple
    springs: tuple
    soil: object = None
    divisions: int = 100

    def __post_init__(self):
        for v, n in [
            (self.head, 3),
            (self.toe, 3),
            (self.transverse, 3),
            (self.movement, 3),
            (self.EI, 2),
            (self.springs, 3),
        ]:
            if np.shape(v) != (n,) or not np.isfinite(v).all():
                raise ValueError("Invalid pile vector or stiffness")
        if (
            not np.isfinite(self.EA)
            or min(self.EA, *self.EI, *self.springs) <= 0
            or self.divisions < 3
            or np.linalg.norm(
                np.cross(np.subtract(self.toe, self.head), self.transverse)
            )
            < 1.0e-10
        ):
            raise ValueError("Invalid pile axes, subdivisions or stiffness")


@dataclass
class BeamReactions:
    index: np.ndarray
    members: np.ndarray
    depth: np.ndarray
    reaction: np.ndarray
    axis: np.ndarray

    def forces(self, d, e):
        # The user-specified ground displacement already defines the direction.
        axial = (self.reaction * self.axis).sum(axis=1)
        shear = np.linalg.norm(self.reaction - axial[:, None] * self.axis, axis=1)
        return self.reaction, axial, shear


class BeamRow(_Segments):
    """Transfer independent beam-on-springs reactions at trial intersections.
    Assumes a known movement vector per pile, so solve each beam once per surface.
    """

    def __init__(self, piles):
        self.piles = tuple(piles)
        if not self.piles:
            raise ValueError("Empty beam row")
        self.head = np.array([p.head for p in self.piles], float)
        self.toe = np.array([p.toe for p in self.piles], float)
        self.length = np.linalg.norm(self.toe - self.head, axis=1)
        self.unit = (self.toe - self.head) / self.length[:, None]

    def crossings(self, grid, slip, mask, gx, gy):
        from fem3d_transfer import slip_force

        found = self.intersections(grid, slip, mask)
        if found is None:
            return None
        v, k, depth = found
        forces = []
        for i, h in zip(v, depth, strict=True):
            p = self.piles[i]
            sol = slip_force(
                self.length[i],
                h,
                self.unit[i],
                p.transverse,
                p.movement,
                p.EA,
                p.EI,
                p.springs,
                soil=p.soil,
                divisions=p.divisions,
            )
            # The reaction on the moving soil opposes its force on the shaft.
            forces.append(-sol["force"])
        return BeamReactions(k, v, depth, np.asarray(forces), self.unit[v])
