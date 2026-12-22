"""Read peak cyclic shear and initial vertical effective stress from a site analysis."""
import csv
from dataclasses import dataclass
from math import isclose
from pathlib import Path

from soil_profile import check_value, positive

PSF_TO_KPA = 0.04788025898033584
US_HEADERS = ("depth_ft", "tau_max_psf", "sigma_v_eff_psf")
SI_HEADERS = ("depth_m", "tau_max_kpa", "sigma_v_eff_kpa")


@dataclass(frozen=True)
class StressProfile:
    """Ordered (depth_ft, peak absolute shear_psf, initial effective_psf) points."""
    source: str
    points: tuple

    def __post_init__(self):
        points = tuple((z, tau, eff) for z, tau, eff in self.points)
        if not self.source.strip() or not points:
            raise ValueError("Specify a stress profile source and at least one point.")
        previous = -1
        for depth, tau, effective in points:
            check_value(depth, "Stress profile depth")
            check_value(tau, "Peak absolute shear stress")
            positive(effective, "Initial effective vertical stress")
            if depth <= previous:
                raise ValueError("Stress profile depths must increase strictly.")
            previous = depth
        object.__setattr__(self, "points", points)

    @classmethod
    def from_csv(cls, path):
        """Require explicit, consistent units in the three column names."""
        path = Path(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = tuple(cell.strip().lower() for cell in next(reader, []))
            if header not in (US_HEADERS, SI_HEADERS):
                raise ValueError("Expected CSV header " + ",".join(US_HEADERS)
                                 + " or " + ",".join(SI_HEADERS))
            points = []
            for row in reader:
                if not row:
                    continue
                try:
                    depth, tau, effective = map(float, row)
                except ValueError as exc:
                    raise ValueError(f"CSV line {reader.line_num} needs three numbers.") from exc
                if header == SI_HEADERS:
                    depth, tau, effective = depth / 0.3048, tau / PSF_TO_KPA, effective / PSF_TO_KPA
                points.append((depth, tau, effective))
        return cls(path.name, tuple(points))

    def at(self, depth_ft):
        """Interpolate each stress separately. Never extrapolate or substitute PGA."""
        check_value(depth_ft, "Depth")
        previous = None
        for z, tau, eff in self.points:
            if isclose(z, depth_ft, abs_tol=1e-8):
                return tau, eff
            if z > depth_ft:
                if previous is None:
                    break
                top, shear, stress = previous
                fraction = (depth_ft - top) / (z - top)
                return (shear + fraction * (tau - shear),
                        stress + fraction * (eff - stress))
            previous = z, tau, eff
        raise ValueError(f"{self.source} does not cover {depth_ft:g} ft. "
                         "Provide a wider stress profile or clear the import.")
