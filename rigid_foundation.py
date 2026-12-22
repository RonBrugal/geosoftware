"""Immediate settlement of a smooth, rigid footing under a centered vertical load.

The soil is a homogeneous, isotropic elastic half-space starting at the base.
For the circle use the flat-punch solution (Poulos & Davis, 1974; Settle3D
Stress Verification §14). For the rectangle solve the Boussinesq surface
integral equation for constant displacement, independently of the reference
charts in §16. This is a normal-contact model without moment or interface shear.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math


def _influence(x, y, targets):
    """Integrate 1/r over each rectangular cell, including its reflections.

    x and y are first-quadrant cell edges. Each row corresponds to one
    observation point. The area integral stays finite even in the cell
    containing that point.
    """
    import numpy as np

    u, v = targets.T
    matrix = np.zeros((len(u), (len(x) - 1) * (len(y) - 1)))
    for sign_x in (-1, 1):
        dx = x[None, :, None] - sign_x * u[:, None, None]
        for sign_y in (-1, 1):
            dy = y[None, None, :] - sign_y * v[:, None, None]
            # Mixed antiderivative. Its limit on either axis is zero.
            f = (dx * np.arcsinh(dy / np.where(dx == 0, 1, abs(dx)))
                 + dy * np.arcsinh(dx / np.where(dy == 0, 1, abs(dy))))
            cells = np.diff(np.diff(f, axis=1), axis=2)
            matrix += cells.reshape(len(u), -1)
    return matrix


@lru_cache(maxsize=32)
def _rectangle_solution(aspect, divisions=16):
    """Solve a unit-width rectangle by constant-pressure boundary elements.

    By symmetry only a quadrant is needed. Grade cells toward the perimeter
    to resolve the integrable pressure singularities at edges and corners.
    For surface displacement w = (1-nu²)/(pi E) * integral(p/r dA), solve
    integral(p/r dA) = 1 at each cell center, then normalize by total force.
    """
    import numpy as np

    ny = math.ceil(divisions * min(math.sqrt(aspect), 2.0))
    x = 0.5 * np.sin(np.linspace(0, math.pi / 2, divisions + 1))
    y = 0.5 * aspect * np.sin(np.linspace(0, math.pi / 2, ny + 1))
    centers = np.stack(np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2,
                                  indexing='ij'), axis=-1).reshape(-1, 2)
    matrix = _influence(x, y, centers)
    pressure = np.linalg.solve(matrix, np.ones(len(centers)))
    if not np.all(np.isfinite(pressure)) or np.any(pressure < 0):
        raise ValueError("Invalid compressive contact solution. Check footing dimensions.")
    total = 4 * pressure.dot(np.outer(np.diff(x), np.diff(y)).ravel())
    return 1 / (math.pi * total), x, y, pressure


@dataclass(frozen=True)
class RigidFoundationSettlement:
    """Surface footing on a single representative Young's modulus in ksf.

    Supply width_ft and length_ft for a rectangle, or radius_ft alone for
    a circle. Input pressure is the net resultant per area, not the actual
    contact pressure. The rigid plate redistributes all centered loads.
    """
    modulus_ksf: float
    poisson_ratio: float = 0.30
    width_ft: float | None = None
    length_ft: float | None = None
    radius_ft: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.modulus_ksf) or self.modulus_ksf <= 0:
            raise ValueError("Young's modulus must be positive and finite.")
        if not 0 <= self.poisson_ratio <= 0.5:
            raise ValueError("Poisson ratio must be between 0 and 0.5.")
        if self.radius_ft is None:
            dims = (self.width_ft, self.length_ft)
        elif self.width_ft is None and self.length_ft is None:
            dims = (self.radius_ft,)
        else:
            raise ValueError("Supply either a radius or both rectangular dimensions.")
        if any(d is None or not math.isfinite(d) or d <= 0 for d in dims):
            raise ValueError("Specify positive finite dimensions for the rigid footing.")

    @property
    def span_ft(self):
        """Diameter or shorter rectangular side, for the transverse section."""
        if self.radius_ft is not None:
            return 2 * self.radius_ft
        return min(self.width_ft, self.length_ft)

    def _rectangle(self):
        return _rectangle_solution(max(self.width_ft, self.length_ft) / self.span_ft)

    def calculate(self, *, net_pressure_psf=0.0, central_force_lb=0.0):
        """Return uniform settlement from the combined compressive load qA + P."""
        if not all(math.isfinite(v) and v >= 0 for v in (net_pressure_psf, central_force_lb)):
            raise ValueError("Use finite, nonnegative pressure and force for rigid contact.")
        if self.radius_ft is not None:
            area = math.pi * self.radius_ft**2
            factor = 1.0  # w = (1-nu²) P / (2 a E)
        else:
            area = self.width_ft * self.length_ft
            factor = self._rectangle()[0]
        load = net_pressure_psf * area + central_force_lb
        stiffness = self.modulus_ksf * 1000 * self.span_ft / ((1 - self.poisson_ratio**2) * factor)
        w = load / stiffness
        return dict(area_ft2=area, total_load_lb=load, mean_pressure_psf=load / area,
                    stiffness_lb_per_ft=stiffness, settlement_ft=w, settlement_in=12*w)

    def surface_ratios(self, offsets_ft):
        """Surface movement / rigid settlement along the short axis through center."""
        import numpy as np

        distance = np.abs(np.asarray(offsets_ft, dtype=float)) / self.span_ft
        ratio = np.ones_like(distance)
        outside = distance > 0.5
        if outside.any():
            u = distance[outside]
            if self.radius_ft is not None:
                ratio[outside] = 2 / math.pi * np.arcsin(0.5 / u)
            else:
                _, x, y, pressure = self._rectangle()
                targets = np.column_stack((u, np.zeros_like(u)))
                ratio[outside] = _influence(x, y, targets) @ pressure
        return ratio
