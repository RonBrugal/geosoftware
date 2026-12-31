"""Additional reconstructed terrain and reinforcement inputs. SI unless noted."""

import numpy as np

from lem3d import Soil
from lem3d_geometry import corner, swept_section
from lem3d_materials import Bedding, HoekBrown, Member, Reinforcement, Tabulated


def zones(i):
    if i == 20:
        law = Bedding(
            120, 30, ((81, 90 - 132, 2, 12, 5, 10), (74, 90 - 49, 2, 12, 5, 10))
        )
        return [0.3, 0.4, 0.46], [
            (120, 30, 24),
            (35, 30, 15),
            (2, 12, 15),
            Soil(120, 30, 20, law=law),
        ]
    if i == 22:
        a = Bedding(50, 36, ((27, 0, 30, 32, 5, 10),))
        b = Bedding(20, 32, ((27, 0, 15, 22, 5, 10),))
        return [0.18, 0.5, 0.76], [
            (10000, 65, 20),
            (90, 50, 30),
            Soil(50, 36, 25, law=a),
            Soil(20, 32, 20, law=b),
        ]
    if i == 30:
        return [0.55], [
            Soil(0, 0, 20, law=HoekBrown(50000, 1.67677, 0.0038659, 0.505938)),
            (300, 25, 20),
        ]
    if i == 31:
        return [0.55, 0.62], [
            Soil(0, 0, 24, law=HoekBrown(88000, 2.01213, 0.003866, 0.505734)),
            Soil(0, 0, 14, law=HoekBrown(5000, 1.40783, 0.001273, 0.511368)),
            Soil(0, 0, 24, law=HoekBrown(70000, 0.8832, 0.00073, 0.51595)),
        ]
    if i == 46:
        rock = Tabulated(
            (
                (0, 0),
                (3.4, 5.4),
                (24.1, 30.3),
                (41.4, 49.1),
                (82.7, 91.4),
                (275.8, 269.3),
                (482.6, 445),
                (689.5, 612.8),
                (1103, 933.8),
                (4826, 3494.9),
                (6894.8, 4802.8),
            )
        )
        return [0.07, 0.1, 0.4, 0.8], [
            Soil(0, 0, 25, law=rock),
            (0, 33, 21),
            (0, 28, 20),
            (0, 30, 18),
            (0, 35, 20.5),
        ]
    raise ValueError("Unknown rock example")


def nail_array(i):
    # Arc length stations on the face of the circular or filleted excavation.
    r, side = (5.0, 10.0) if i == 23 else (25.0, 0.0)
    run = r * np.pi / 2
    members = []
    pitch = np.radians(5)
    for s in np.arange(0.5, 2 * side + run, 1.5):
        t = np.clip((s - side) / r, 0, np.pi / 2)
        nx, ny = np.cos(t), np.sin(t)
        x = min(side, max(0, 2 * side + run - s)) + r * nx
        y = min(s, side) + r * ny
        for h in np.arange(11, 20, 2):
            toe = (
                x - 10 * nx * np.cos(pitch),
                y - 10 * ny * np.cos(pitch),
                h - 10 * np.sin(pitch),
            )
            members.append(
                Member(
                    (x, y, h),
                    toe,
                    0.025,
                    tensile=200,
                    bond=35,
                    axial_k=16000,
                    head_capacity=100,
                )
            )
    return Reinforcement(members)


def swept(i, kw, shape):
    """Normal distance fields for the plan drawings. Extend cut ends to cell bounds."""
    params = {"free_y": True, "rotate": True}
    note = "plan sweep with extended section edges"
    if i in (2, 3, 6, 8, 13, 16, 19, 21):
        bounds, f = {
            2: ((5, 100, 0, 95), lambda x, y: np.maximum(x, 5 + y)),
            3: ((5, 100, 0, 95), lambda x, y: 5 + np.hypot(x - 5, y)),
            6: ((5, 129, 0, 124), lambda x, y: np.minimum(x, 129 - y)),
            8: ((0, 60, 0, 60), lambda x, y: np.minimum(x, 60 - y)),
            13: ((-195, 100, 0, 295), lambda x, y: np.maximum(x, y - 195)),
            16: ((0, 40, 0, 40), lambda x, y: np.minimum(x, 40 - y)),
            19: ((0, 18, 0, 18), lambda x, y: np.maximum(18 - x, y)),
            21: ((-5, 10, 0, 15), lambda x, y: np.maximum(x + 5, y)),
        }[i]
        if i == 21:
            kw.update(kh=0.1, ky=0.1, kv=0.1)
    elif i in (22, 23, 24, 25):
        l = 25 if i < 24 else 40
        bounds = (0, l, 0, l)

        def f(x, y):
            return 15 + corner(x - 15, y - 15, 5) if i < 24 else np.hypot(x, y)

        if i in (23, 25):
            params["supports"] = nail_array(i)
            note += ", published layout, assumed nail stiffness, capacity and slip"
    elif i in (11, 14):
        l = 55 if i == 11 else 55.95
        bounds = (0, l, 0, l)

        def f(x, y):
            return l - np.hypot(x, y) if i == 11 else np.hypot(x, y) - 25.95

        if i == 14:
            params["family"] = "sphere"
            members = []
            for a in np.arange(1.6 / 41.45, np.pi / 2, 3.2 / 41.45):
                u, v = 41.45 * np.cos(a), 41.45 * np.sin(a)
                members.append(
                    Member(
                        (u, v, 15.5),
                        (u, v, 0.0),
                        0.025,
                        shear=1.0e10,
                        lateral_k=12000,
                        bearing=110,
                        moment=600,
                        arm=2,
                    )
                )
            params["supports"] = Reinforcement(members)
            note += ", pile spacing and shear cap per manual, assumed lateral stiffness, bearing and moment"
    elif i == 26:
        bounds = (0, 46, 0, 26)

        def f(x, y):
            return np.hypot(x, y)

        note = "radial sweep over rectangular footprint, approximate foundation"
    else:
        # Bisector coordinates, two section planes at +/-22.5 degrees.
        w = 95 if i in (4, 5) else 20 if i == 20 else 40
        x0, x1 = kw["surface"][0][0], kw["surface"][-1][0]
        pivot = {4: 43, 5: 67, 9: 40, 17: 20, 20: 8}[i]
        direction = 1 if i in (4, 20) else -1
        bounds = (x0, x1, -w * 0.5, w * 0.5)
        a = np.radians(22.5)

        def f(x, y):
            return pivot + (x - pivot) * np.cos(a) + direction * abs(y) * np.sin(a)

        note = "45 degree miter, approximate extents"
    return swept_section(bounds, shape, f, **kw), params, note


def pile_fan():
    members = []
    for az in np.radians(np.arange(9, 90, 9)):
        nx, ny = np.cos(az), np.sin(az)
        for r in [15, 20, 25, 30, 35]:
            z = 10 + (r - 15) / 2
            members.append(
                Member(
                    (r * nx, r * ny, z),
                    ((r + 5) * nx, (r + 5) * ny, z - 5 * np.sqrt(3)),
                    0.025,
                    tensile=1200,
                    bond=120,
                    axial_k=2.2e7 * 0.5 / 10,
                    shear=600,
                    bearing=150,
                    lateral_k=3 * 2.2e7 * (0.5 / 12) / 5**3,
                    moment=900,
                    arm=2,
                )
            )
    return Reinforcement(members)
