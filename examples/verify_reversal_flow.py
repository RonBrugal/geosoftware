"""Displacement checks on the original dry, piezometric and ru meshes.

Use the strength and flow parameters in the workbooks. Do not initialize
from the saved FS, displacements, or stresses.
"""

import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from examples.verify_fem3d_xslope import (
    lower_edges,
    read_zones,
    water_at,
    workbook_controls,
    workbook_loads,
)
from examples.verify_section_partitions import OPTIONS, ROCK
from fem_mesh import split
from fem_reduction import triangular_search

CASES = ("xslope_acads_simple", "vp018", "vp020", "vp044c", "vp044a")


def section(file, *, nail_slip=None):
    with ZipFile(file) as archive:

        def raw(suffix):
            return archive.read(
                next(k for k in archive.namelist() if k.endswith(suffix))
            )

        m = json.loads(raw("_mesh.json"))
        w = load_workbook(io.BytesIO(raw(".xlsx")), read_only=True, data_only=True)
        seep = (
            raw("_seep.csv")
            if any(z.endswith("_seep.csv") for z in archive.namelist())
            else None
        )
        name = json.loads(raw("_fem_meta.json"))["benchmark"]
    kv, side, mode = workbook_controls(w)
    if (
        read_zones(w)
        or (m.get("elements_1d") and nail_slip is None)
        or m.get("elements_joint")
        or set(m["element_types"]) - {3, 6}
        or mode != "auto"
    ):
        raise ValueError("Require unjointed soil triangles with automatic ponding")
    ids, t = np.unique(np.asarray(m["elements"])[:, :3], return_inverse=True)
    t = t.reshape(-1, 3)
    v = np.asarray(m["nodes"])[ids]
    xy = split(v, t)[0]
    fixed = np.zeros_like(xy, dtype=bool)
    fixed[lower_edges(v, t)] = True
    x, z = xy.T
    fixed[
        np.isclose(x, x.min()) | np.isclose(x, x.max()), : 2 if side == "fixed" else 1
    ] = True
    rows = {
        r[0]: r for r in w["mat"].iter_rows(min_row=11, max_row=50, values_only=True)
    }
    mats = [rows[j] for j in m["element_materials"]]
    fields = {
        "gamma": 2,
        "c": 5,
        "phi": 6,
        "dilation": 10,
        "tension": 11,
        "E": 12,
        "nu": 13,
    }
    kw = {k: np.array([r[i] or 0 for r in mats], float) for k, i in fields.items()}
    if any(r[3] and r[3] != r[2] for r in mats):
        raise ValueError("Different wet and dry weights")
    split_rock = OPTIONS.get(file.stem) == ROCK
    elastic_names = set(ROCK) if split_rock else set()
    if not elastic_names.issubset({r[1] for r in mats}):
        raise ValueError("Missing prescribed elastic rock partition")
    kw["elastic"] = np.array([r[4] == "elastic" or r[1] in elastic_names for r in mats])
    models = {r[4] for r in mats} - {"elastic"}
    if models == {"pow"}:
        (params,) = {tuple(r[18:22]) for r in mats if r[4] == "pow"}
        if any(params[2:]):
            raise ValueError("Require unshifted power law")
        kw["power"] = params[:2]
    elif models == {"hb"}:
        ((ucs, gsi, mi, d),) = {tuple(r[22:26]) for r in mats}
        kw["rock"] = (ucs, mi, gsi, d)
    elif models != {"mc"}:
        raise ValueError("Unsupported strength")
    (method,) = {r[14] for r in mats}
    if method == "ru":
        (gradient,) = {r[15] * r[2] for r in mats}
        top = lower_edges(v * [1, -1], t)
        order = top[np.argsort(x[top])]
        kw["nodal_pressure"] = gradient * np.maximum(
            0, np.interp(x, x[order], z[order]) - z
        )
    elif method == "piezo":
        w["piezo"].reset_dimensions()
        kw["water"] = [
            r[:2]
            for r in w["piezo"].iter_rows(min_row=4, values_only=True)
            if all(isinstance(a, (int, float)) for a in r[:2])
        ]
        kw["water_weight"] = w["main"]["D10"].value
        if file.stem == "rs2_65":
            # The piezometric line doubles back at x = 80.77. Preserve its
            # order and the upper-intersection convention of the section run.
            head = water_at(np.asarray(kw.pop("water")), x)
            top = lower_edges(v * [1, -1], t)
            if np.max((head - z)[top]) > 1e-8:
                raise ValueError("Nodal field requires a separate ponding load")
            kw["nodal_pressure"] = kw["water_weight"] * (head - z)
    elif method == "seep" and file.stem in {"rs2_28a", "rs2_28b", "rs2_28c"}:
        # These cuts have prescribed side heads and no external reservoir.
        from scipy.spatial import cKDTree

        nodes = np.asarray(m["nodes"])
        data = np.genfromtxt(
            io.BytesIO(seep),
            delimiter=",",
            skip_header=1
            + next(
                i
                for i, line in enumerate(seep.splitlines())
                if line.startswith(b"node_id,")
            ),
            usecols=(0, 2),
        )
        dist, perm = cKDTree(nodes).query(xy)
        if (
            max(dist) > 1e-7
            or len(np.unique(perm)) != len(nodes)
            or len(perm) != len(nodes)
            or not np.array_equal(np.sort(data[:, 0]), np.arange(1, len(nodes) + 1))
        ):
            raise ValueError("Incomplete or ambiguous signed pressure field")
        kw["nodal_pressure"] = data[np.argsort(data[:, 0]), 1][perm]
        kw["phi_b"] = np.asarray([r[16] or 0 for r in mats])
        caps = {r[17] for r in mats if r[16]}
        (kw["suction_cap"],) = caps
    elif method != "none":
        raise ValueError("Unsupported water")
    kw.update(
        fixed=fixed,
        kv=kv,
        kh=w["main"]["D13"].value or 0,
        loads=workbook_loads(w),
        reduce_tension=split_rock or file.stem == "rs2_65",
    )
    if nail_slip is not None:
        if file.stem != "vp060" or not nail_slip > 0:
            raise ValueError("Expected VP60 and positive mobilization slip")
        bars = []
        for r in w["reinforce"].iter_rows(min_row=3, values_only=True):
            if not isinstance(r[0], int) or r[2] is None:
                continue
            if tuple(r[6:9]) != ("Nail", "Axial", "Passive") or r[10] or not r[11]:
                raise ValueError("Unexpected nail properties")
            # Use the actual stations of the conforming axial elements.
            segments = np.asarray(m["elements_1d"])[
                np.asarray(m["element_materials_1d"]) == r[0]
            ]
            points = np.asarray(m["nodes"])[np.unique(segments[:, :3]), :2]
            axis = np.subtract(r[4:6], r[2:4])
            points = points[np.argsort(points @ axis)]
            if not np.allclose(points[[0, -1]], [r[2:4], r[4:6]]):
                raise ValueError("Incomplete nail endpoints")
            spacing = r[16] or 1.0
            strength = r[9] / spacing
            bond = strength / r[11]
            bars.append(
                {
                    "name": r[1],
                    "points": points.tolist(),
                    "EA": r[18] * r[19] / spacing,
                    "capacity": strength,
                    "prestress": 0.0,
                    "bond_strength": bond,
                    "free_development_start": True,
                    "bond_stiffness": bond / nail_slip,
                }
            )
        if len(bars) != 5:
            raise ValueError("Expected five nails")
        kw.update(reinforcement=bars, reduce_tension=True)
    return name, v, t, kw


def solve(path, iterations=3000):
    case, v, t, kw = section(path)
    cut = path.stem.startswith(("rs2_28", "rs2_64l_", "rs2_65"))
    result = triangular_search(
        v,
        t,
        **kw,
        iterations=iterations,
        tolerance=0.025 if cut else 0.008,
        near_unity=not cut,
    )
    return {
        "case": case,
        "archive": path.name,
        "elements": len(t),
        "lower": result["lower"],
        "upper": result["upper"],
        "geo": result["factor"],
        "residual": result["elastic_residual"],
        "iterations": iterations,
        "trials": json.dumps(result["trials"]),
    }


if __name__ == "__main__":
    writer = None
    for key in sys.argv[2:] or CASES:
        row = solve(Path(sys.argv[1]) / (key + ".xslz"))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
