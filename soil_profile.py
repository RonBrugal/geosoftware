"""Vertical stresses shared by the SPT and liquefaction calculations (ft, pcf, psf)."""
from dataclasses import dataclass
from math import isfinite


def check_value(value, name, minimum=0.0, maximum=None):
    if not isfinite(value) or value < minimum or (maximum is not None and value > maximum):
        limit = f"{minimum} to {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{name} must be finite and {limit}.")
    return value


def positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and greater than zero.")
    return value


def overburden_factor(effective_psf, atmospheric_psf):
    positive(atmospheric_psf, "Atmospheric pressure")
    if effective_psf <= 0:
        return 1.7
    return min(1.7, (atmospheric_psf / effective_psf) ** 0.5)


@dataclass(frozen=True)
class SoilColumn:
    """Each (top depth, bulk weight) applies to the next top. Last layer continues."""
    gwt_depth: float
    unit_weight: float = 120.0
    layers: tuple = ()

    def __post_init__(self):
        check_value(self.gwt_depth, "Water table depth")
        positive(self.unit_weight, "Unit weight")
        layers = tuple((top, weight) for top, weight in self.layers)
        previous = -1
        for i, (top, weight) in enumerate(layers):
            check_value(top, "Layer top")
            positive(weight, "Layer weight")
            if (i == 0 and top != 0) or top <= previous:
                raise ValueError("Layer tops must start at 0 ft and increase strictly.")
            previous = top
        object.__setattr__(self, 'layers', layers)

    def stresses(self, depth):
        check_value(depth, "Depth")
        total = 0.0
        top, weight = 0.0, self.unit_weight
        for boundary, next_weight in self.layers:
            if boundary >= depth:
                break
            total += (boundary - top) * weight
            top, weight = boundary, next_weight
        total += (depth - top) * weight
        effective = total - 62.4 * max(0.0, depth - self.gwt_depth)
        if depth > 0 and effective <= 0:
            raise ValueError(f"Nonpositive effective stress at {depth:g} ft. Check bulk weights and water level.")
        return total, effective
