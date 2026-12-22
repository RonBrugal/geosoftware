"""Caquot–Kerisel chart for a vertical wall in granular soil.

Caltrans Trenching and Shoring Manual (July 2025), Fig. 4-20, pp. 4-28–30.
FHWA-IF-99-015, Fig. 17 uses the same chart. Angles are in degrees. Positive
beta rises away from the wall. Supply the magnitude of wall friction delta.
"""
from dataclasses import dataclass
from bisect import bisect_left
from math import cos, exp, isfinite, log, radians, sin

__all__ = ["CaquotKerisel", "caquot_kerisel"]

# Digitized on the logarithmic Kp axis at phi = 10, 12.5, ..., 45.
# Columns follow _SLOPES. Off-chart corners cannot be interpolated.
_SLOPES = (-.9, -.8, -.6, -.4, -.2, 0., .2, .4, .6, .8, 1.)
_FULL = (
    (1.16, 1.235, 1.374, 1.489, 1.586, 1.665, 1.737, 1.792, 1.851, 1.891, 1.947),
    (1.203, 1.298, 1.491, 1.655, 1.792, 1.917, 2.026, 2.113, 2.212, 2.29, 2.354),
    (1.242, 1.364, 1.62, 1.841, 2.026, 2.204, 2.358, 2.495, 2.662, 2.807, 2.888),
    (1.283, 1.438, 1.771, 2.063, 2.311, 2.562, 2.796, 3.017, 3.303, 3.555, 3.669),
    (1.323, 1.512, 1.932, 2.307, 2.644, 3.017, 3.342, 3.72, 4.134, 4.521, 4.677),
    (1.364, 1.596, 2.117, 2.597, 3.076, 3.598, 4.074, 4.622, 5.243, 5.887, 6.14),
    (1.398, 1.684, 2.311, 2.938, 3.605, 4.311, 4.945, 5.798, 6.774, 7.783, 8.224),
    (1.433, 1.778, 2.543, 3.361, 4.249, 5.194, 6.14, 7.425, 8.934, 10.45, 11.237),
    (1.47, 1.88, 2.807, 3.869, 5.024, 6.351, 7.753, 9.636, 11.947, 14.272, 15.716),
    (1.506, 1.992, 3.13, 4.48, 6.07, 7.984, 10.019, 12.897, 16.531, 20.292, 22.832),
    (1.547, 2.109, 3.514, 5.243, 7.483, 10.154, 13.348, 17.695, 23.335, 29.346, 34.731),
    (1.583, 2.232, 4.0, 6.236, 9.285, 13.146, 18.218, 24.64, 34.134, 43.785, 54.255),
    (1.625, 2.388, 4.584, 7.677, 12.038, 17.92, 26.074, 36.98, 52.681, 70.408, 93.837),
    (1.665, 2.543, 5.243, 9.358, 15.414, 24.022, 37.484, 54.981, 80.591, None, None),
    (1.704, 2.733, 6.035, 11.542, 20.036, 33.226, 53.64, 84.697, None, None, None),
)
# Inset table, reordered by increasing |delta|/phi. The curves supply R(1)=1.
_RATIOS = (0., .1, .2, .3, .4, .5, .6, .7, 1.)
_REDUCTION = (
    (.864, .881, .898, .912, .929, .946, .962, .978, 1.),
    (.775, .803, .830, .854, .881, .907, .934, .961, 1.),
    (.678, .716, .752, .787, .824, .862, .901, .939, 1.),
    (.574, .620, .666, .711, .759, .808, .860, .912, 1.),
    (.467, .520, .574, .627, .686, .746, .811, .878, 1.),
    (.362, .417, .475, .536, .603, .674, .752, .836, 1.),
    (.262, .316, .375, .439, .512, .592, .682, .783, 1.),
    (.174, .221, .276, .339, .414, .500, .600, .718, 1.),
)


def _weights(axis, x):
    """Return only the contributing indices so an adjacent missing node is harmless."""
    x = round(x, 12)
    if not axis[0] <= x <= axis[-1]:
        raise ValueError(f"Outside chart range [{axis[0]}, {axis[-1]}]")
    j = bisect_left(axis, x)
    if axis[j] == x:
        return [(j, 1.)]
    t = (x-axis[j-1])/(axis[j]-axis[j-1])
    return [(j-1, 1-t), (j, t)]


@dataclass(frozen=True)
class CaquotKerisel:
    full_kp: float
    reduction: float
    kp: float       # inclined resultant after reduction
    kph: float      # horizontal projection
    kpv: float      # upward magnitude on the wall


def caquot_kerisel(phi, delta, beta=0.):
    """Read Caltrans Fig. 4-20, interpolating log Kp and the linear R table."""
    if not all(isfinite(v) for v in (phi, delta, beta)) or not (
            10 <= phi <= 45 and 0 <= delta <= phi and -.9*phi <= beta <= phi):
        raise ValueError("Caquot–Kerisel requires 10 ≤ φ ≤ 45°, 0 ≤ δ ≤ φ and −0.9 ≤ β/φ ≤ 1")
    log_k = 0.
    for i, wi in _weights(tuple(10+2.5*j for j in range(len(_FULL))), phi):
        for j, wj in _weights(_SLOPES, beta/phi):
            node = _FULL[i][j]
            if node is None:
                raise ValueError("Caquot–Kerisel curve exceeds the digitized chart range")
            log_k += wi*wj*log(node)
    full = exp(log_k)
    reduction = sum(wi*wj*_REDUCTION[i][j]
                    for i, wi in _weights(range(10, 46, 5), phi)
                    for j, wj in _weights(_RATIOS, delta/phi))
    kp = full*reduction
    return CaquotKerisel(full, reduction, kp, kp*cos(radians(delta)),
                         kp*sin(radians(delta)))
