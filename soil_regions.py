"""Simple polygon checks and vertical sections shared by the site and slice solvers."""

import itertools
import math


def edges(points):
    return itertools.pairwise([*points, points[0]])


def validate_polygon(points):
    if not isinstance(points, list) or not 3 <= len(points) <= 256:
        raise ValueError("Use 3 to 256 vertices for a soil region.")
    for p in points:
        if (
            not isinstance(p, (list, tuple))
            or len(p) != 2
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in p)
        ):
            raise ValueError("Invalid polygon vertex.")

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def touches(a, b, c, d):
        for i in (0, 1):
            if max(min(a[i], b[i]), min(c[i], d[i])) > min(
                max(a[i], b[i]), max(c[i], d[i])
            ):
                return False
        return (
            cross(a, b, c) * cross(a, b, d) <= 0
            and cross(c, d, a) * cross(c, d, b) <= 0
        )

    sides = list(edges(points))
    for i, (a, b) in enumerate(sides):
        c = points[i - 1]
        if math.dist(a, b) < 1e-6 or (
            abs(cross(a, b, c)) < 1e-10
            and sum((b[j] - a[j]) * (c[j] - a[j]) for j in (0, 1)) > 0
        ):
            raise ValueError("Remove duplicate vertices or folded edges.")
        for j in range(i + 2, len(points)):
            if (i or j != len(points) - 1) and touches(a, b, *sides[j]):
                raise ValueError("Polygon edges may not cross or touch.")
    if abs(sum(cross(points[0], a, b) for a, b in sides)) < 1e-6:
        raise ValueError("A region must enclose a positive area.")


def intervals(points, x):
    """Half-open edge rule, using the right-hand column at a vertical contact."""
    cuts = sorted(
        y + (x - a) * (z - y) / (b - a)
        for (a, y), (b, z) in edges(points)
        if (a <= x < b or b <= x < a)
    )
    return zip(cuts[::2], cuts[1::2])


def material_index(regions, x, y):
    for r in reversed(regions):
        if any(lo < y <= hi for lo, hi in intervals(r["points"], x)):
            return r["material"]
    return None
