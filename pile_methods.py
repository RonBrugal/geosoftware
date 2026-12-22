"""Constitutive functions for straight axial piles. Stresses in psf, lengths in ft.

Chart ordinates are approximate readings of the figures identified below,
not fitted to capacity results. See PILE_CAPACITY.md for domains and sources.
"""

from bisect import bisect_right
from math import exp, isfinite, log, pi, radians, tan

KPA = 1000 * 0.3048**2 / 4.4482216152605  # psf per kPa
PCF = KPA * 0.3048  # pcf per kN/m³


def checked(value, name, minimum=0, maximum=float("inf"), *, positive=False):
    if value is None or not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    v = float(value)
    if not minimum <= v <= maximum or (positive and v <= 0):
        raise ValueError(
            f"{name} outside valid range ({'positive' if positive else minimum} to {maximum})"
        )
    return v


def interpolate(x, xs, ys):
    """Piecewise linear interpolation with constant end ordinates."""
    i = min(len(xs) - 2, max(0, bisect_right(xs, x) - 1))
    t = min(1.0, max(0.0, (x - xs[i]) / (xs[i + 1] - xs[i])))
    return ys[i] + t * (ys[i + 1] - ys[i])


def peck(n):
    """N60 to degrees, RSPile Bored Theory p. 5. Bound extrapolation separately."""
    return 27.1 + 0.3 * n - 0.00054 * n * n


def bearing_factor(phi):
    p = radians(phi)
    return tan(pi / 4 + p / 2) ** 2 * exp(pi * tan(p))


def aashto_shaft(n):
    # Bored Theory section 8, kPa to psf
    return (2.87 * n if n <= 53 else 148.7 + 2.11 * (n - 53)) * KPA


def aashto_toe(n):
    return 57.54 * min(n, 75) * KPA


def nordlund_shaft(phi, volume, family, ratio=None):
    """Driven Theory figs. 1–6, straight shafts. Volume in ft³/ft."""
    if not 25 <= phi <= 40:
        raise ValueError("Nordlund straight-shaft charts require phi from 25 to 40 degrees")
    v = volume * 0.3048**2
    angles = [25, 30, 35, 40]
    ordinates = ((0.70, 0.85, 1.15, 1.70), (0.85, 1.15, 1.75, 3.00), (1, 1.45, 2.35, 4.30))
    kd = interpolate(
        log(v),
        [log(a) for a in (0.0093, 0.093, 0.93)],
        [interpolate(phi, angles, row) for row in ordinates],
    )
    if ratio is None:
        # Fig. 5. Use shaft family, not the pile toe area after plugging.
        if family == "h":
            ratio = interpolate(
                v, [0.007, 0.016, 0.026, 0.038, 0.05], [0.72, 0.80, 0.88, 0.94, 0.99]
            )
        else:
            curve = (
                [0.46, 0.61, 0.72, 0.79, 0.85, 0.91]
                if family == "concrete"
                else [0.34, 0.48, 0.57, 0.66, 0.73, 0.79]
            )
            ratio = interpolate(v, [0.03, 0.05, 0.075, 0.10, 0.14, 0.18], curve)
    checked(ratio, "Nordlund delta/phi", 0.2, 1.4)
    cf_rows = (
        [0.74, 0.64, 0.56, 0.47, 0.34],
        [0.81, 0.73, 0.65, 0.57, 0.48],
        [0.88, 0.82, 0.76, 0.70, 0.63],
        [0.95, 0.92, 0.90, 0.87, 0.84],
        [1] * 5,
        [1.01, 1.025, 1.05, 1.075, 1.11],
        [1.04, 1.06, 1.08, 1.11, 1.15],
    )
    cf = interpolate(
        ratio,
        [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4],
        [interpolate(phi, [25, 30, 35, 40, 45], row) for row in cf_rows],
    )
    return kd, cf, ratio


def nordlund_toe(phi, slenderness):
    """Driven Theory figs. 7–9. Log ordinate for alpha_t and Nq'."""
    checked(phi, "Nordlund toe angle", 20, 45)
    xs = [20, 25, 30, 35, 40, 45]
    factors = (
        [0.37, 0.47, 0.57, 0.68, 0.75, 0.80],
        [0.25, 0.38, 0.52, 0.68, 0.75, 0.80],
        [0.18, 0.32, 0.48, 0.67, 0.75, 0.80],
    )
    at = exp(
        interpolate(
            slenderness, [20, 30, 45], [interpolate(phi, xs, list(map(log, y))) for y in factors]
        )
    )
    nq = exp(interpolate(phi, xs, list(map(log, [8, 15, 30, 61, 151, 480]))))
    # The limit chart starts at about 31 degrees. Hold the first
    # readable ordinate for looser sand, rather than extrapolating to zero.
    limit = 1000 * interpolate(
        phi,
        [31.25, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 43.8],
        [22, 32, 48, 73, 107, 149, 202, 260, 327, 405, 493, 588, 680, 750],
    )
    return at, nq, limit


def tomlinson(su, slenderness, condition="general", steel=False):
    """Adhesion (psf). General chart uses ground-to-layer-base ratio.
    Special charts use penetration into bearing clay divided by pile width.
    """
    s = su / 1000
    if condition == "general":
        # Driven Theory fig. 10, ca in ksf
        xs = [0, 0.5, 1, 1.5, 2, 2.25, 2.5, 3, 3.5]
        short, deep = (
            (
                [0, 0.44, 0.81, 1.03, 1.17, 1.15, 1.07, 0.81, 0.74],
                [0, 0.44, 0.81, 1.15, 1.48, 1.58, 1.54, 1.34, 1.23],
            )
            if steel
            else (
                [0, 0.50, 0.96, 1.26, 1.36, 1.31, 1.20, 0.94, 0.83],
                [0, 0.50, 0.96, 1.34, 1.78, 1.81, 1.77, 1.50, 1.37],
            )
        )
        return 1000 * interpolate(
            slenderness, [10, 40], [interpolate(s, xs, r) for r in (short, deep)]
        )
    # Figure 11, dimensionless alpha
    curves = {
        "sand_over_clay": (
            [10, 20, 40],
            [
                [1] * 9,
                [1, 1, 1, 1, 0.91, 0.8, 0.75, 0.75, 0.75],
                [1, 1, 0.96, 0.86, 0.73, 0.57, 0.4, 0.4, 0.4],
            ],
        ),
        "soft_over_clay": (
            [10, 20],
            [
                [0.54, 0.54, 0.43, 0.36, 0.31, 0.28, 0.25, 0.2, 0.18],
                [0.85, 0.85, 0.76, 0.71, 0.68, 0.66, 0.63, 0.57, 0.52],
            ],
        ),
        "clay": (
            [10, 40],
            [
                [1, 1, 0.92, 0.83, 0.68, 0.46, 0.29, 0.25, 0.25],
                [1, 1, 1, 1, 0.93, 0.72, 0.54, 0.32, 0.3],
            ],
        ),
    }
    if condition not in curves:
        raise ValueError("Invalid Tomlinson adhesion condition")
    ratios, rows = curves[condition]
    return su * interpolate(
        slenderness,
        ratios,
        [interpolate(s, [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5], row) for row in rows],
    )


def rock_shaft(ucs, rqd):
    """Williams & Pells via Bored Theory section 4.1, chart 4, table 4."""
    j = interpolate(rqd, [0, 50, 75, 90, 100], [0.2, 0.2, 0.5, 0.8, 1])
    beta = interpolate(
        j, [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1], [0.65, 0.71, 0.77, 0.82, 0.86, 0.93, 1]
    )
    return 0.5 * (ucs / (1000 * KPA)) ** -0.5 * beta * ucs


def rock_toe(ucs, phi):
    """Tomlinson & Woodward, closed or widely spaced joints only."""
    return 2 * tan(pi / 4 + radians(phi) / 2) ** 2 * ucs
