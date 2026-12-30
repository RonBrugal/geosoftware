"""Independent collapse estimates. Section reductions are not 3D slope certification."""

import csv
import sys

from fem3d_limit import footing, section_ssr


def profiles():
    # prefix, indices, reference values, qualification, section inputs
    def add(group, ids, ref, note, surface, materials, **kw):
        return group, ids, ref, note, dict(surface=surface, materials=materials, **kw)

    E = "2D-Extruded"
    S = "2D-Swept"
    rock = (1000, 40, 19)
    surface = [(20, 25), (30, 25), (50, 35), (70, 35)]
    yield add(E, [1, 2], [1.06] * 2, "ACADS", surface, [(3, 19.6, 20)], base=20)
    for j in [3, 5]:
        yield add(
            E,
            [j, j + 1],
            [1.44, 1.35] if j == 3 else [1.01] * 2,
            "ACADS layers",
            surface,
            [(0, 38, 19.5), (5.3, 23, 19.5), (7.2, 20, 19.5)],
            base=20,
            layers=[
                [(30, 25), (40, 27), (50, 29), (54, 31), (70, 31)],
                [(30, 25), (40, 27), (52, 24), (70, 24)],
            ],
            kh=-0.15 if j == 5 else 0,
        )
    yield add(
        E,
        [7],
        [1.4],
        "base at seam",
        [(20, 27.75), (43, 27.75), (67.5, 40), (84, 40)],
        [(28.5, 20, 18.84), (0, 10, 18.84)],
        base=26.5,
        layers=[[(20, 27), (84, 27)]],
    )
    yield add(
        E,
        [8, 9],
        [1.53] * 2,
        "Arai",
        [(0, 15), (18, 15), (40, 35), (66, 35)],
        [(41.65, 15, 18.82)],
    )
    yield add(
        E,
        [10, 11],
        [0.44] * 2,
        "Arai layered",
        [(0, 15), (18, 15), (24, 19), (48, 35), (96, 35)],
        [(29.4, 12, 18.82), (9.8, 5, 18.82), (1000, 40, 18.82)],
        base=3,
        layers=[[(0, 15), (18, 15), (24, 19), (72, 35), (96, 35)], [(0, 3), (96, 35)]],
    )
    for j in [12, 13]:
        yield add(
            E,
            [j],
            [2.71 if j == 12 else 1.96],
            "reservoir",
            [
                (0, 7.3),
                (33.5, 7.3),
                (87.2, 24.4),
                (100.4, 28.6),
                (107.7, 28.6),
                (157.9, 7.3),
                (191.4, 7.3),
            ],
            [(13.8, 37, 18.2)],
            water=None
            if j == 12
            else [(0, 24.4), (87.2, 24.4), (157.9, 7.3), (191.4, 7.3)],
        )
    for j in [14, 15, 16]:
        yield add(
            E,
            [j],
            [[2.39, 1.33, 1.27][j - 14]],
            "weak seam variants",
            [(0, 18.3), (18.3, 18.3), (42.7, 6.1), (50, 6.1)],
            [(29, 20, 18.8)] + ([(10, 0, 18.8)] if j > 14 else []),
            base=4.5 if j > 14 else 0,
            layers=[[(0, 5), (50, 5)]] if j > 14 else [],
            water=[(0, 12.2), (42.7, 6.1), (50, 6.1)] if j == 16 else None,
        )
    yield add(
        E,
        [17],
        [1.04],
        "two layers",
        [(0, 15), (20, 15), (60, 50), (90, 50)],
        [(20, 30, 18), (15, 25, 17)],
        layers=[[(0, 10), (20, 10), (90, 40)]],
    )
    yield add(
        E, [18], [1.4], "toe at base", [(0, 0), (10, 10), (20, 10)], [(10, 25, 18)]
    )
    yield add(
        E,
        [19],
        [2.03],
        "homogeneous",
        [(0, 20), (40, 20), (60, 30), (80, 30)],
        [(15, 20, 17)],
    )
    yield add(
        E,
        [20],
        [1.2],
        "seam and approximate piezometric line",
        [
            (0, 72.01),
            (40, 60),
            (80, 60),
            (88.1, 55.55),
            (125, 35),
            (135, 35),
            (180, 10),
            (200, 10),
        ],
        [(9.8, 30, 22), (58.8, 25, 24), (49.8, 30, 26), (9.8, 20, 20), (10000, 65, 27)],
        layers=[
            [(0, 55.55), (88.1, 55.55), (125, 35), (135, 35), (180, 10), (200, 10)],
            [(0, 48.66), (82.19, 42.72), (125, 35), (135, 35), (180, 10), (200, 10)],
            [(0, 26.1), (200, 4.09)],
            [(0, 24.17), (200, 2.16)],
        ],
        water=[(0, 52.27), (82.19, 42.72), (180, 10)],
    )
    yield add(
        E,
        [21],
        [1.68],
        "strip surcharge",
        [(0, 10), (10, 10), (40, 25), (42, 25), (50, 25), (60, 25)],
        [(14, 25, 18.5)],
        load=(42, 50, 40),
    )
    yield add(
        E,
        [22],
        [1.25],
        "unreinforced baseline only",
        [(0, 45), (25, 45), (40, 30), (50, 30)],
        [(3.4, 33, 18)],
    )
    for j, ref in enumerate([1.261, 1.242, 1.196, 1.131]):
        yield add(
            E,
            [23 + j],
            [ref],
            "Slide3 Spencer only, 0.15 m seam approximation, no imposed slip path",
            [(0, 6), (9, 6), (15, 12), (32, 12), (35, 12)],
            [(20, 15, 20), (10, 10, 20), (20, 15, 20)],
            layers=[[(9, 6), (32, 12)], [(9, 5.85), (32, 11.85)]],
            water=[(0, 6 + j * 1.2), (35, 6 + j * 1.2)],
        )
    yield add(
        E,
        [27, 28],
        [1.43] * 2,
        "submerged",
        [(0, 15), (30, 15), (105, 45), (140, 45)],
        [(100, 20, 128)],
        water=[(0, 75), (140, 75)],
        gw=62.4,
    )
    yield add(
        E,
        [29],
        [1.37],
        "sand over clay",
        [(0, 50), (100, 50), (300, 150), (400, 150), (600, 50), (700, 50)],
        [(0, 40, 140), (2500, 0, 140)],
        layers=[[(0, 50), (700, 50)]],
    )
    yield add(
        E,
        [30, 31],
        [1.08] * 2,
        "ponded",
        [(0, 0), (100, 40), (120, 48), (135, 48), (255, 0)],
        [(100, 30, 100)],
        water=[
            (0, 40),
            (100, 40),
            (102.21, 38.927),
            (120.69, 35.616),
            (135, 33.1),
            (177.48, 24.809),
            (205.21, 18.519),
            (213.56, 16.356),
            (255, 0),
        ],
        gw=62.4,
    )
    yield add(
        E,
        [32, 33],
        [1.49] * 2,
        "core and shell",
        [(0, 127), (580.25, 338), (660.25, 338), (1234.9, 127)],
        [(0, 38, 140), (0, 20, 120)],
        base=127,
        layers=[[(293.75, 127), (595.25, 328), (645.25, 328), (946.75, 127)]],
        water=[
            (0, 315),
            (517, 315),
            (571.94, 312.46),
            (583.84, 303.96),
            (833.82, 184.81),
            (884.57, 162.86),
            (897.25, 160),
            (1153.3, 151.36),
            (1179.5, 149.17),
            (1240.5, 127),
        ],
        gw=62.4,
    )
    for i, h, ref in [(34, 30, 1.18), (36, 46.5, 1.16)]:
        yield add(
            E,
            [i, i + 1],
            [ref] * 2,
            "unconstrained failure surface",
            [(0, h), (90, h), (130, h + 50), (240, h + 50)],
            [(1000, 0, 100)],
        )
    for j in [1, 12]:
        dry = j == 1
        yield add(
            S,
            list(range(1, 7)) if dry else [12, 13],
            [2.17, 1.48, 1.47, 1.38, 1.27, 1.3] if dry else [1.4] * 2,
            "weak seam, straight section only",
            [(5, 28), (43, 28), (67, 40), (100, 40)],
            [(28.5 if dry else 48, 20, 19), (0, 10 if dry else 20, 18.5), rock],
            layers=[[(5, 18), (100, 36)], [(5, 16), (100, 34)]],
            water=None
            if dry
            else [(5, 28), (43, 28), (66, 36), (74, 38), (80, 38.5), (100, 38.5)],
        )
    yield add(
        S,
        [7, 8, 9],
        [2.81, 2.91, 2.87],
        "straight section only",
        [(0, 10), (20, 10), (40, 20), (60, 20)],
        [(40, 20, 20)],
    )
    yield add(
        S,
        [10],
        [1.95],
        "axisymmetric cone, fixed stadium",
        [(0, 6), (7.5, 6), (19.5, 0)],
        [(9.81, 20, 16.68)],
        axis=True,
    )
    for j in [11, 14]:
        yield add(
            S,
            [j],
            [1.41 if j == 11 else 1.49],
            "straight section without reinforcement",
            [(0, 10), (10, 10), (20, 20), (30, 20)],
            [(15, 24, 18)],
            water=None
            if j == 11
            else [(0, 9), (10, 9), (14.6, 11.4), (19.8, 13.5), (24.1, 14.9), (30, 16)],
        )
    yield add(
        S,
        [15, 16, 17],
        [0.74, 0.64, 0.56],
        "straight section only",
        [(0, 10), (20, 10), (20, 20), (40, 20)],
        [(40, 20, 20)],
    )
    yield add(
        S,
        [18, 19, 20],
        [1.71, 1.55, 1.86],
        "straight section only",
        [(0, 5), (8, 5), (8, 10), (18, 10)],
        [(24.5, 20, 17.64)],
    )
    yield add(
        S,
        [21],
        [1.11],
        "in-plane seismic component only",
        [(0, 15), (10, 15), (10, 7), (15, 7)],
        [(24.5, 20, 17.6)],
        kh=0.1,
        kv=0.1,
    )
    yield add(
        S,
        [22, 23],
        [0.24, 0.96],
        "straight section only",
        [(0, 20), (15, 20), (15, 10), (25, 10)],
        [(10, 18, 15)],
    )
    yield add(
        S,
        [24, 25],
        [0.31, 0.93],
        "straight section without nails",
        [(0, 20), (25, 20), (25, 10), (40, 10)],
        [(10, 18, 15)],
    )
    yield add(
        S,
        [26],
        [0.78],
        "straight profile only",
        [(0, 23), (12, 23), (26, 16), (36, 11), (46, 11)],
        [(29.3, 20, 19.2), (17.5, 10, 18), (0, 10, 19.2)],
        base=10,
        layers=[[(0, 16), (26, 16), (36, 11), (46, 11)], [(0, 10.5), (46, 10.5)]],
        water=[(0, 20), (36, 11), (46, 11)],
    )
    yield add(
        "3D",
        [8],
        [1.16],
        "XZ slice only",
        [(0, 5), (4, 5), (20, 10), (30, 15), (60, 20)],
        [(15, 20, 19)],
    )
    yield add(
        "3D",
        [11],
        [0.47],
        "end cut only",
        [(0, 5), (5, 5), (5, 15), (20, 15)],
        [(10, 18, 15)],
    )

    yield add(
        "3D",
        [6],
        [0.51],
        "approximate first profile only",
        [(-25, 104), (0, 104), (0, 109), (25, 109), (100, 180), (155, 197), (230, 200)],
        [(2, 25, 19), (6000, 40, 21)],
        base=90,
        layers=[[(-25, 90), (0, 105), (25, 105), (100, 141), (155, 181), (230, 194)]],
    )


def slopes():
    for index, (group, ids, refs, note, kw) in enumerate(profiles()):
        if len(sys.argv) == 3 and index % int(sys.argv[2]) != int(sys.argv[1]):
            continue
        try:
            for level, (r, _, t, norm) in enumerate(
                section_ssr(**kw, retry_scaling=True)
            ):
                for i, ref in zip(ids, refs, strict=True):
                    yield [
                        f"RS3 {group} {i}",
                        note,
                        level,
                        len(t),
                        r["lower"],
                        r["upper"],
                        ref,
                        r["unstable"]["residual"],
                        norm.max(),
                    ]
        except (ArithmeticError, ValueError) as e:
            print(group, ids, e, file=sys.stderr)


def paths():
    for name, args, ref in [
        ("RS3 Stress 4", (3, 15, 30, 100, 0, 0, False), 514),
        ("RS3 Stress 5", (3, 15, 30, 100, 20), 2010),
        ("PLAXIS Circular", (1, 5, 4, 1.6, 30, 16), 232.74),
    ]:
        for n in (4, 8, 14, 20, 26):
            s = footing(*args, divisions=n)
            yield [name, n, s["multiplier"], ref, s["residual"]]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if "footings" in sys.argv:
        writer.writerow(["case", "divisions", "kPa", "reference", "residual"])
        rows = paths()
    else:
        writer.writerow(
            [
                "case",
                "scope",
                "level",
                "elements",
                "lower",
                "upper",
                "reference",
                "residual",
                "max_strain_rate",
            ]
        )
        rows = slopes()
    for row in rows:
        writer.writerow(row)
        sys.stdout.flush()
