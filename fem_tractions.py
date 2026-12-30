"""Consistent exterior tractions on straight quadratic triangular section edges."""

from itertools import pairwise

import numpy as np

# Integrate a quadratic shape times linear pressure and optional radial Jacobian.
_G, _W = np.polynomial.legendre.leggauss(3)


def edge_weights(lo, hi, q0, q1, radii=None):
    """Equivalent end, end and midpoint loads per unit *whole* edge length.

    q0 and q1 are the signed intensities at the limits of the loaded interval.
    The interpolation coordinate goes from zero to one on the parent edge.
    """
    if not (0 <= lo < hi <= 1 and np.isfinite([q0, q1]).all()):
        raise ValueError("Check interval and pressure on the quadratic edge")
    t = lo + (hi - lo) * (_G + 1) / 2
    shape = np.array([(1 - t) * (1 - 2 * t), t * (2 * t - 1), 4 * t * (1 - t)])
    pressure = q0 + (q1 - q0) * (_G + 1) / 2
    if radii is not None:
        if min(radii) < 0 or not np.isfinite(radii).all():
            raise ValueError("Axisymmetric radii must be finite and nonnegative")
        pressure *= 2 * np.pi * (radii[0] * (1 - t) + radii[1] * t)
    return (shape @ (pressure * _W)) * (hi - lo) / 2


def _wet(lo, hi, p, q, radii):
    """Split at the waterline before integrating. Suction is not an external load."""
    if max(p, q) <= 0:
        return np.zeros(3)
    if p < 0 or q < 0:
        zero = lo + (hi - lo) * p / (p - q)
        if p < 0:
            lo, p = zero, 0.0
        else:
            hi, q = zero, 0.0
    if hi <= lo:
        return np.zeros(3)
    return edge_weights(lo, hi, p, q, radii)


class SectionBoundary:
    """T6 boundary in the corner-then-sorted-midpoint numbering of section()."""

    def __init__(self, vertices, triangles, axis=False):
        v, t = np.asarray(vertices, float), np.asarray(triangles, int)
        edges, first, counts = np.unique(
            np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
            axis=0,
            return_index=True,
            return_counts=True,
        )
        keep = np.flatnonzero(counts == 1)
        self.size = len(v) + len(edges)
        self.ids = np.column_stack((edges[keep], len(v) + keep))
        self.start, self.end = v[edges[keep]].transpose(1, 0, 2)
        self.delta = self.end - self.start
        self.length = np.linalg.norm(self.delta, axis=1)
        self.normal = self.delta[:, ::-1] * [1, -1]  # includes length
        inside = v[t[first[keep] // 3]].mean(1) - self.start
        dot = np.einsum("ij,ij->i", self.normal, inside)
        if (dot == 0).any() or np.any(counts > 2):
            raise ValueError("Degenerate or non-manifold section boundary")
        self.normal[dot < 0] *= -1
        # Include free vertical steps, exclude vertical side restraints and base.
        xmin, xmax = v[:, 0].min(), v[:, 0].max()
        self.top = np.flatnonzero(
            (self.normal[:, 1] < 0)
            | (
                (self.delta[:, 0] == 0)
                & (self.start[:, 0] > xmin)
                & (self.start[:, 0] < xmax)
            )
        )
        self.axis = axis

    def radii(self, j):
        return (self.start[j, 0], self.end[j, 0]) if self.axis else None

    def hydrostatic(self, water, gamma):
        """Pressure from a piecewise linear free surface, constant beyond its ends."""
        line = np.asarray(water, float)
        if (
            line.ndim != 2
            or line.shape[1] != 2
            or len(line) < 2
            or not np.isfinite(line).all()
            or not np.all(np.diff(line[:, 0]) > 0)
            or not np.isfinite(gamma)
            or gamma <= 0
        ):
            raise ValueError("Use increasing water stations and positive water weight")
        force = np.zeros((self.size, 2))
        for j in self.top:
            x, z = self.start[j]
            dx, dz = self.delta[j]
            knots = (line[:, 0] - x) / dx if dx else np.array([])
            cuts = np.r_[0.0, np.sort(knots[(knots > 0) & (knots < 1)]), 1.0]
            p = gamma * (np.interp(x + cuts * dx, *line.T) - (z + cuts * dz))
            for (lo, hi), (u, v) in zip(pairwise(cuts), pairwise(p)):
                weights = _wet(lo, hi, u, v, self.radii(j))
                force[self.ids[j]] += np.outer(weights, self.normal[j])
        return force

    def ponded(self, pressure):
        """Piecewise linear surface pressure from signed values at T6 nodes."""
        pressure = np.asarray(pressure)
        if (
            pressure.shape != (self.size,)
            or not np.isfinite(pressure[self.ids[self.top]]).all()
        ):
            raise ValueError("Incomplete surface pressure data")
        force = np.zeros((self.size, 2))
        for j in self.top:
            u, v, mid = pressure[self.ids[j]]
            weights = _wet(0, 0.5, u, mid, self.radii(j)) + _wet(
                0.5, 1, mid, v, self.radii(j)
            )
            force[self.ids[j]] += np.outer(weights, self.normal[j])
        return force

    def surcharge(self, left, right, q):
        """Downward uniform load per horizontal length, clipped to ground edges."""
        if not np.isfinite([left, right, q]).all() or not left < right:
            raise ValueError("Check surcharge extent and intensity")
        force = np.zeros((self.size, 2))
        for j in self.top:
            dx = self.delta[j, 0]
            if dx == 0:
                continue
            a, b = sorted((np.array([left, right]) - self.start[j, 0]) / dx)
            lo, hi = max(a, 0.0), min(b, 1.0)
            if hi > lo:
                force[self.ids[j], 1] -= abs(dx) * edge_weights(
                    lo, hi, q, q, self.radii(j)
                )
        return force

    def distributed(self, segments, tolerance=1e-6):
        """Apply (a,b,direction) where a,b=(x,z,q). Intensities per surface length."""
        force = np.zeros((self.size, 2))
        for a, b, direction in segments:
            a, b = np.asarray(a, float), np.asarray(b, float)
            d = b[:2] - a[:2]
            length = np.linalg.norm(d)
            if not length > 0 or direction not in ("normal", "vertical"):
                raise ValueError("Check line load length and direction")
            tangent = d / length
            perp = tangent[::-1] * [1, -1]
            dist = (self.start - a[:2]) @ perp
            end_dist = (self.end - a[:2]) @ perp
            aligned = np.maximum(abs(dist), abs(end_dist)) <= tolerance
            covered = []
            for j in np.flatnonzero(aligned):
                x = (self.start[j] - a[:2]) @ tangent
                dx = self.delta[j] @ tangent
                if abs(dx) < 1e-14:
                    continue
                l, r = sorted((-x / dx, (length - x) / dx))
                lo, hi = max(0.0, l), min(1.0, r)
                if hi <= lo:
                    continue
                bounds = x + dx * np.array([lo, hi])
                covered.append(sorted(bounds))
                u, v = a[2] + (b[2] - a[2]) * bounds / length
                weights = edge_weights(lo, hi, u, v, self.radii(j))
                vector = (
                    self.normal[j] if direction == "normal" else [0, -self.length[j]]
                )
                force[self.ids[j]] += np.outer(weights, vector)
            last = 0.0
            for begin, end in sorted(covered):
                if abs(begin - last) > tolerance:
                    raise ValueError("Gap or overlap in distributed load coverage")
                last = end
            if not covered or abs(last - length) > tolerance:
                raise ValueError("Unmatched distributed load")
        return force
