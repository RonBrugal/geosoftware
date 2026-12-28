"""Isolated material checks for entries with missing geometry. No slope FS inferred."""

import csv
import sys

import numpy as np

from fem3d import Mesh, Solid

# (c, friction, weight) for one listed zone per case, in the manual's own units.
CASES = {
    "E39": (20, 25, 18),
    "E44": (7, 13, 20),
    "E45": (0, 31, 21.2),
    "E46": (0, 35, 20.5),
    "3D2": (0, 20, 110),
    "3D3": (100, 35, 20),
    "3D4": (100, 35, 20),
    "3D5": (209, 38, 115),
    "3D7": (1000, 15, 120),
    "3D9": (30, 30, 21.7),
    "3D10": (24, 23.7, 16.1),
    "3D12": (200, 45, 20),
    "3D14": (1000, 40, 24),
    "3D15": (1000, 40, 24),
    "3D16": (1000, 40, 24),
    "3D17": (1000, 40, 24),
    "3D18": (50, 25, 19),
    "3D19": (2, 15, 15),
    "3D20": (2, 12, 15),
    "3D21": (10.5, 35, 18),
    "3D22": (90, 50, 30),
    "3D23": (36, 22, 17.658),
    "3D24": (36, 22, 17.658),
    "3D25": (45, 26, 19.8162),
    "3D26": (100, 19, 18),
    "3D27": (10, 38, 20),
    "3D28": (38, 10, 20),
    "3D29": (1, 35, 20),
}
ROCK = {
    "3D30": (50000, 1.67677, 0.0038659, 0.505938, 20),
    "3D31": (70000, 0.8832, 0.00073, 0.51595, 24),
}


def sample(key):
    # Rotate principal directions. Start inside the yield surface and overdrive in compression.
    m = Mesh.box([0, 1], [0, 1], [0, 1], 1)
    if key in ROCK:
        ucs, mb, s, a, g = ROCK[key]
        spec = {"model": "hb_mass", "ucs": ucs, "mb": mb, "s": s, "a": a}

        def strength(p):
            return ucs * (s + mb * p / ucs) ** a
    else:
        c, phi, g = CASES[key]
        spec = {"model": "mc", "c": c, "phi": phi}
        angle = np.deg2rad(phi)

        def strength(p):
            return 2 * (c * np.cos(angle) + p * np.sin(angle)) / (1 - np.sin(angle))

    solid = Solid(m, 1e7, 0.25, strength=spec)
    p = g * 10
    a1 = np.array([2, 3, 4]) / np.sqrt(29)
    strain = -1.5 * strength(p) * (1.25 * np.outer(a1, a1) - 0.25 * np.eye(3)) / 1e7
    u = m.xyz @ strain
    r = solid.solve(
        0 * u, np.ones_like(u, bool), initial=[-p] * 3 + [0] * 3, prescribed=u
    )
    low, _, high = np.sort(r.principal[0])
    q = high - low
    return (
        key,
        "psf" if key in ["3D2", "3D5", "3D7"] else "kPa",
        -high,
        q,
        strength(-high),
        q / strength(-high) - 1,
    )


def wedge():
    # Extruded 38. Figure 38 defines a tetrahedron sliding on a triangular weak plane.
    vertices = np.array(
        [[0.0, 0.0, 4.0], [4.0, 2.0, 4.0], [4.0, 0.0, 0.0], [4.0, 0.0, 4.0]]
    )
    m = Mesh(vertices, [[0, 1, 2, 3]], 1)
    f = Solid(m, 1, 0.2, gamma=20).gravity().sum(0)
    a, b, c = vertices[:3]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    normal = abs(f @ n)
    return normal * np.tan(np.radians(32)) / np.linalg.norm(f - (f @ n) * n)


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        ["case", "unit", "confinement", "q_return", "q_envelope", "relative_error"]
    )
    for key in [*CASES, *ROCK]:
        w.writerow(sample(key))
