"""Compare plane-strain associated limit and zero-dilation displacement solutions."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from examples.verify_fem3d_xslope import coarsen, workbook_loads
from fem_reduction import triangular_search


def model(file, density, *, local=False):
    with ZipFile(file) as z:

        def raw(suffix):
            return z.read(next(k for k in z.namelist() if k.endswith(suffix)))

        m = json.loads(raw("_mesh.json"))
        w = load_workbook(io.BytesIO(raw(".xlsx")), read_only=True, data_only=True)
    v, t, tags = coarsen(m, density)
    if local:
        from fem_mesh import refine_window

        v, t, parent = refine_window(v, t, (3.5, 4.0, 9.0, 7.0), 0.4)
        tags = tags[parent]
    rows = {
        r[0]: r for r in w["mat"].iter_rows(min_row=11, max_row=50, values_only=True)
    }
    if any(rows[j][4] != "mc" or rows[j][14] != "none" for j in tags):
        raise ValueError("Require dry Mohr-Coulomb")
    fields = {
        "gamma": 2,
        "c": 5,
        "phi": 6,
        "dilation": 10,
        "tension": 11,
        "E": 12,
        "nu": 13,
    }
    mat = {k: np.array([rows[j][col] or 0 for j in tags]) for k, col in fields.items()}
    return v, t, dict(mat, loads=workbook_loads(w))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--local", action="store_true", help="Problem 62 with a local 0.4 m edge target"
    )
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "case",
            "density",
            "elements",
            "iterations",
            "lower",
            "upper",
            "geo",
            "xslope",
            "plaxis",
            "rs2",
            "elastic_residual",
            "n_uncertain",
            "status",
        ]
    )
    for key, plaxis, rs2 in [
        ("rs2_62c", 0.82, 0.81),
        ("rs2_62b", 0.85, 0.89),
        ("rs2_62a", 0.86, 0.88),
        ("rs2_29clay", None, None),
    ]:
        if args.local and plaxis is None:
            continue
        file = args.folder / (key + ".xslz")
        with ZipFile(file) as z:
            reference = json.loads(
                z.read(next(k for k in z.namelist() if k.endswith("_fem_meta.json")))
            )["FS"]
        for density in (12,) if args.local else (12, 24):
            v, t, kw = model(file, density, local=args.local)
            limit = 2000
            try:
                r = triangular_search(v, t, **kw, iterations=limit)
                result = [
                    r["lower"],
                    r["upper"],
                    r["factor"],
                    reference,
                    plaxis,
                    rs2,
                    r["elastic_residual"],
                    sum(a["status"] == "uncertain" for a in r["trials"]),
                    "resolved" if r["factor"] is not None else "unresolved",
                ]
            except (ValueError, ArithmeticError) as exc:
                result = [
                    None,
                    None,
                    None,
                    reference,
                    plaxis,
                    rs2,
                    None,
                    None,
                    str(exc),
                ]
            out.writerow(
                [key, "12+local" if args.local else density, len(t), limit, *result]
            )
            sys.stdout.flush()
