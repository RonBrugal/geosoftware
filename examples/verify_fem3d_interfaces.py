"""Check archived XSLOPE joint limits at supplied normal tractions, without inferring global FS."""

import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from fem3d_interaction import interface_limit


def check(file, z, member):
    data = json.loads(z.read(member.replace("_joints.csv", "_meta.json")))
    w = load_workbook(
        io.BytesIO(z.read(next(k for k in z.namelist() if k.endswith(".xlsx")))),
        data_only=True,
        read_only=True,
    )
    f = data["final_interval"][0]
    props = {}
    for sheet, indices in (("joints", (6, 7, 14)), ("reinforce", (12, 13, 23))):
        for r in w[sheet].values:
            if not isinstance(r[0], int) or r[2] is None:
                continue
            c, phi, red = [r[k] for k in indices]
            props[sheet, r[0]] = (
                c or 0,
                np.tan(np.radians(phi or 0)),
                1 if str(red).lower() == "no" else f,
            )
    raw = [
        s for s in z.read(member).decode().splitlines() if s and not s.startswith("#")
    ]
    errors = []
    count = sum(k[0] == "reinforce" for k in props)
    for row in csv.DictReader(raw):
        key = (
            "joints" if row["side"] == "2" else "reinforce",
            int(row["line_id"]) - (count if row["side"] == "2" else 0),
        )
        if key not in props:
            raise ValueError("Unmapped interface")
        limit = interface_limit(-float(row["tn"]), *props[key])
        errors.append((abs(limit - float(row["tlim"])), abs(float(row["tlim"]))))
    e, target = np.array(errors).T
    return [
        file.name,
        data["benchmark"],
        f,
        len(e),
        e.max(),
        100 * e.sum() / target.sum(),
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "archive",
            "case",
            "applied_reduction",
            "points",
            "max_abs_error",
            "sum_abs_error_pct",
        ]
    )
    for file in sorted(Path(sys.argv[1]).glob("*.xslz")):
        with ZipFile(file) as z:
            member = next(
                (n for n in z.namelist() if n.endswith("_fem_joints.csv")), None
            )
            if member:
                w.writerow(check(file, z, member))
