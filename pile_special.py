"""Helical resistance and axial load transfer in consistent ft and lb units."""

import itertools
import math
from math import atan, ceil, exp, pi, radians, sin, tan

from pile_methods import bearing_factor, checked, interpolate


def _plate(pile, z, d, uplift):
    """Helical Verification Manual equations 5–8, side selected by direction."""
    layer = pile._layer_at(z, "above" if uplift else "below")
    sv = pile._effective_stress_at(z)
    if layer["kind"] == "clay":
        return 9 * layer["c"] + (sv if uplift else 0.0)
    phi = radians(layer["phi"])
    nq = bearing_factor(layer["phi"])
    ng = (nq - 1) * tan(1.4 * phi)
    k = z / d if z <= d else atan(z / d)
    dq = 1 + 2 * k * tan(phi) * (1 - sin(phi)) ** 2
    saturated = pile.gwt_depth is not None and (
        z > pile.gwt_depth or (z == pile.gwt_depth and not uplift)
    )
    gamma = layer["gamma_sat"] - pile.GAMMA_W if saturated else layer["gamma"]
    return sv * (nq * (1 + tan(phi)) * dq - (0 if uplift else 1)) + 0.5 * gamma * d * ng * 0.6


def _intervals(pile, start, end):
    z = {start, end}
    z.update(l["bot"] for l in pile.layers if start < l["bot"] < end)
    if pile.gwt_depth is not None and start < pile.gwt_depth < end:
        z.add(pile.gwt_depth)
    z = sorted(z)
    for a, b in itertools.pairwise(z):
        yield a, b, pile._layer_at((a + b) / 2)


def _cylinder(pile, top, bottom):
    """Exact integration of linear diameter times piecewise linear stress."""
    z1, d1 = top
    z2, d2 = bottom
    total = 0.0

    def shear(z, layer):
        d = d1 + (d2 - d1) * (z - z1) / (z2 - z1)
        if layer["kind"] == "clay":
            f = layer["c"]
        else:
            f = (
                0.09
                * exp(0.08 * layer["phi"])
                * pile._effective_stress_at(z)
                * tan(radians(layer["phi"]))
            )
        return pi * d * f

    for a, b, layer in _intervals(pile, z1, z2):
        mid = (a + b) / 2
        total += (b - a) * (shear(a, layer) + 4 * shear(mid, layer) + shear(b, layer)) / 6
    return total


def helical_capacity(pile):
    """Use shaft above first helix and min(plate, adjacent cylinder) per interval."""
    plates = []
    for z, d in pile.helices:
        z = checked(z, "plate depth", 0, pile.L, positive=True)
        d = checked(d, "plate diameter", positive=True)
        if d <= pile.D or (plates and plates[-1][0] >= z):
            raise ValueError("Helices must exceed shaft width and increase in depth")
        plates.append((z, d))
    first, D = plates[0]
    effective = D * pile.height_factor
    shallow = first < effective
    rows = []

    def shaft(stop, record=False):
        q = 0.0
        for a, b, l in _intervals(pile, 0, stop):
            sv = pile._effective_stress_at((a + b) / 2)
            f = 0.0
            if pile.helical_adhesion:
                f = min(pile._shaft(l, sv, a, b)[0], pile.shaft_limit)
            area = (b - a) * pile.perimeter
            q += f * area
            if record:
                rows.append(
                    dict(
                        top=a,
                        bot=b,
                        thickness=b - a,
                        sigma_v=sv,
                        f_s=f,
                        area=area,
                        Q=f * area,
                        method="shaft",
                    )
                )
        return q

    qs = shaft(first, True)
    qu = (
        _cylinder(pile, (0, D), plates[0])
        if shallow
        else shaft(first - effective) * pile.uplift_ratio
    )
    cylinders = [_cylinder(pile, a, b) for a, b in itertools.pairwise(plates)]
    qp = 0.0
    detail = []
    for i, (z, d) in enumerate(plates):
        area = pi * d * d / 4
        qc = min(pile.toe_limit, _plate(pile, z, d, False))
        qt = min(pile.toe_limit, _plate(pile, z, d, True))
        comp = min(qc * area, cylinders[i]) if i < len(cylinders) else qc * area
        uplift = min(qt * area, cylinders[i - 1]) if i else (0.0 if shallow else qt * area)
        qp += comp
        qu += uplift
        detail.append(
            dict(
                depth=z, diameter=d, q_compression=qc, q_uplift=qt, compression=comp, uplift=uplift
            )
        )
    skin = dict(Q_s=qs, positive=qs, drag=0.0, layers=rows)
    toe = dict(
        Q_p=qp,
        q_p=qc,
        tip_area=area,
        Nq_star=None,
        sigma_v_tip=pile._effective_stress_at(z),
        mode="helices and soil cylinders",
    )
    pile._warn("Helical totals use gross plate areas. Weight covers the shaft only.")
    return skin, toe, dict(plates=detail, cylinders=cylinders, shallow=shallow, gross_uplift=qu)


def _curve(points, label):
    """Normalized force mobilization versus nonnegative displacement in ft."""
    if len(points) < 2:
        raise ValueError(f"{label} requires two or more points")
    x, y = zip(*points)
    for u, v in points:
        checked(u, "displacement")
        checked(v, "mobilization", 0, 1)
    if (
        x[0] != 0
        or y[0] != 0
        or y[-1] != 1
        or any(b <= a for a, b in itertools.pairwise(x))
        or any(b < a for a, b in itertools.pairwise(y))
    ):
        raise ValueError(f"{label} must increase from (0,0) to full resistance")
    return x, y


def load_transfer(pile, *, modulus, tz, qz, head_load=0.0, settlement=(), segments=120):
    """Solve axial equilibrium via toe displacement shooting.

    Downward displacements and applied compressive forces are positive.
    Settlement intervals are (top ft, bottom ft, downward displacement ft).
    Curves are (ft, fraction of local ultimate resistance) with a plateau.
    Forces are incremental, excluding pile weight. No tensile toe resistance.
    """
    if pile.helices or pile.drag or pile.stage != "ultimate":
        raise ValueError(
            "Use an ultimate straight pile and impose soil motion instead of prescribed drag"
        )
    ea = pile.material_area * checked(modulus, "elastic modulus", positive=True)
    head_load = checked(head_load, "head load", -math.inf)
    if not isinstance(segments, int) or not 1 <= segments <= 5000:
        raise ValueError("Use 1 to 5000 segments")
    tx, ty = _curve(tz, "t-z")
    qx, qy = _curve(qz, "Q-z")
    shifts, depth = [], pile.head
    for a, b, s in settlement:
        a = checked(a, "settlement top", depth, pile.L)
        b = checked(b, "settlement base", a, pile.L)
        if a == b:
            raise ValueError("Settlement interval must have thickness")
        shifts.append((a, b, checked(s, "soil displacement", -math.inf)))
        depth = b
    cells = []
    for row in pile.skin_friction_capacity()["layers"]:
        a, b = row["top"], row["bot"]
        cuts = [a] + sorted({x for u, v, _ in shifts for x in (u, v) if a < x < b}) + [b]
        for left, right in itertools.pairwise(cuts):
            count = max(1, ceil((right - left) * segments / (pile.L - pile.head) - 1e-9))
            h = (right - left) / count
            for i in range(count):
                z = left + i * h
                m = z + h / 2
                shift = next((s for u, v, s in shifts if u <= m < v), 0.0)
                sv = pile._effective_stress_at(m)
                f = (
                    0.0
                    if row["method"] == "excluded"
                    else min(pile.shaft_limit, pile._shaft(pile._layer_at(m), sv, z, z + h)[0])
                )
                cells.append((z, h, shift, f * h * row["area"] / row["thickness"]))
    toe = pile.end_bearing_capacity()["Q_p"]
    capacity = sum(c[-1] for c in cells)
    if not -capacity * pile.uplift_ratio < head_load < capacity + toe:
        raise ValueError("Head load reaches or exceeds available axial resistance")

    def march(w, record=False):
        n = toe * interpolate(max(0.0, w), qx, qy)
        nodes = [(pile.L, w, n)]
        for z, h, soil, limit in reversed(cells):
            # w_mid = w_bottom + h*(N_bottom/2 + shaft_force/8)/EA.
            # Invert the piecewise linear local compatibility relation.
            trial = w + n * h / (2 * ea) - soil
            if trial < 0:
                limit *= -pile.uplift_ratio
            scale = abs(limit) * h / (8 * ea)
            coords = [x - scale * y for x, y in zip(tx, ty)]
            if any(b <= a for a, b in itertools.pairwise(coords)):
                raise ValueError("Refine axial discretization")
            shear = limit * interpolate(abs(trial), coords, ty)
            w += (n + 0.5 * shear) * h / ea
            n += shear
            if record:
                nodes.append((z, w, n))
        return n, nodes[::-1]

    span = max(tx[-1], qx[-1]) + max([abs(s) for _, _, s in shifts] or [0.0])
    low, high = -span, span
    tol = max(1.0e-6, 1.0e-10 * (toe + capacity))
    for _ in range(100):
        mid = (low + high) / 2
        force, _ = march(mid)
        if abs(force - head_load) <= tol:
            break
        if force > head_load:
            high = mid
        else:
            low = mid
    else:
        raise ValueError("Axial equilibrium failed to converge")
    force, nodes = march(mid, True)
    z, u, n = zip(*nodes)
    return dict(
        depth=z,
        displacement=u,
        force=n,
        head_displacement=u[0],
        toe_reaction=n[-1],
        peak_force=max(n),
        residual=force - head_load,
    )
