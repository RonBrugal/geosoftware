"""XSLOPE dedicated plane-strain verification set. Inputs are the published workbooks."""

import csv
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from fem3d_limit import section_ssr


def cases(folder):
    files = folder / "docs/fem/files"
    groups = [
        ("griffiths1", 1.372),
        ("griffiths2", 1.347),
        *[
            ("griffiths3_r" + suffix, ref)
            for suffix, ref in zip(
                ["1", "0p8", "0p6", "0p5", "0p4", "0p2", "0p2_thin"],
                [1.4531, 1.44, 1.38, 1.19, 0.96, 0.50, 0.56],
            )
        ],
        ("griffiths4_r1", 1.453),
        ("griffiths4_r2", 2.058),
        *[
            ("griffiths5_" + suffix, ref)
            for suffix, ref in zip(
                ["m0p2", "0", "0p4", "0p7", "1"], [1.89, 1.853, 1.41, 1.291, 1.368]
            )
        ],
        ("griffiths6_dry", 2.422),
        ("griffiths6_full", 1.867),
        ("torggler_3a_nopile", 1.129),
        ("torggler_3a_plate", 1.195),
        ("torggler_3b_nopile", 1.064),
        ("torggler_3b_plate", 1.743),
    ]
    for name, ref in groups:
        w = load_workbook(files / ("xslope_" + name + ".xlsx"), data_only=True)

        def line(sheet, col=0, w=w):
            return [
                (r[col], r[col + 1])
                for r in w[sheet].values
                if isinstance(r[col], (int, float))
                and isinstance(r[col + 1], (int, float))
            ]

        mats = [(r[5], r[6], r[2]) for r in list(w["mat"].values)[10:12]]
        kw = {
            "surface": line("profile"),
            "base": w["profile"]["B2"].value,
            "materials": mats[:1],
            "water": line("piezo") or None,
            "gw": 62.4 if mats[0][2] == 125 else 9.81,
        }
        if name.startswith(("griffiths3", "griffiths4")):
            kw.update(surface=[(0, 100), (100, 100), (200, 50), (300, 50)], base=0)
            if name.startswith("griffiths3"):
                kw["inclusion"] = (line("polygon", 3), mats[1])
            else:
                kw.update(layers=[[(0, 50), (300, 50)]], materials=mats)
        if "3b_" in name:
            kw.update(
                surface=[(0, 20), (20, 20), (37.32, 30), (65, 30)],
                base=0,
                inclusion=(line("polygon", 6), mats[1]),
            )
        if name.endswith("plate"):
            kw.update(plate=(28.66, 15 if "3b" in name else 7.5))
        yield name, ref, kw
    gsi = 5
    yield (
        "hammah_hb1",
        1.166,
        {
            "surface": [(0, 5), (20, 5), (30, 15), (50, 15)],
            "materials": [(0, 0, 25)],
            "rock": (
                30000,
                2 * np.exp((gsi - 100) / 28),
                np.exp((gsi - 100) / 9),
                0.5 + (np.exp(-gsi / 15) - np.exp(-20 / 3)) / 6,
            ),
        },
    )


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "level",
            "elements",
            "lower",
            "upper",
            "geo",
            "xslope",
            "difference_pct",
        ]
    )
    for j, (name, ref, kw) in enumerate(cases(Path(sys.argv[1]))):
        if "--wet" in sys.argv:
            if kw.get("water") is None:
                continue
        elif len(sys.argv) > 2 and j % 3 != int(sys.argv[2]):
            continue
        for offset, density in ((0, 13), (2, 28)):
            try:
                for level, (r, _, t, _) in enumerate(
                    section_ssr(**kw, density=density)
                ):
                    fs = (r["lower"] + r["upper"]) / 2
                    writer.writerow(
                        [
                            name,
                            level + offset,
                            len(t),
                            r["lower"],
                            r["upper"],
                            fs,
                            ref,
                            100 * (fs / ref - 1),
                        ]
                    )
                    sys.stdout.flush()
            except (ArithmeticError, ValueError) as e:
                print(name, e, file=sys.stderr)
