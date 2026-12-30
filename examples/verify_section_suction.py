"""RS2 Part I 28a-c with the saved XSLOPE T6 pressure fields.

Use the original topology and the tensile limit held fixed during strength
reduction. Prescribed heads are on the model sides. The cut has no reservoir.
"""

import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from fem3d_limit import reduction, section, solve_cones
from fem_reduction import unsaturated_strength


def cut(file):
    with ZipFile(file) as z:

        def data(suffix):
            return z.read(next(k for k in z.namelist() if k.endswith(suffix)))

        mesh = json.loads(data("_mesh.json"))
        meta = json.loads(data("_fem_meta.json"))
        seep = data("_seep.csv")
        workbook = load_workbook(
            io.BytesIO(data(".xlsx")), read_only=True, data_only=True
        )
    nodes = np.asarray(mesh["nodes"])
    cells = np.asarray(mesh["elements"])[:, :6]
    if set(mesh["element_types"]) != {6}:
        raise ValueError("A T6 seepage mesh is required")
    _, _, B, H, w = section(nodes, cells[:, :3], connectivity=cells)
    mat = {
        r[0]: r
        for r in workbook["mat"].iter_rows(min_row=11, max_row=12, values_only=True)
    }
    tags = np.asarray(mesh["element_materials"])
    if mat[1][4] != "mc" or mat[2][4] != "elastic" or set(tags) != {1, 2}:
        raise ValueError("Require MC corridor with elastic outer zone")
    gamma, c, phi, cap, phi_b, maximum = [mat[1][i] for i in [2, 5, 6, 11, 16, 17]]
    raw = np.genfromtxt(
        io.BytesIO(seep),
        delimiter=",",
        skip_header=next(
            i + 1
            for i, line in enumerate(seep.splitlines())
            if line.startswith(b"node_id,")
        ),
        usecols=(0, 2),
    )
    if not np.array_equal(np.sort(raw[:, 0]), np.arange(1, len(nodes) + 1)):
        raise ValueError("Seepage field must cover each original node exactly once")
    p = raw[np.argsort(raw[:, 0]), 1]
    # In associated limit analysis a connected non-yielding block attached
    # to the base has no admissible velocity. Eliminate its reactions exactly.
    x, z = nodes.T
    outer = cells[tags == 2]
    fixed = np.isclose(z, z.min()) | np.isclose(x, x.min())
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = outer[:, [0, 1, 2, 0]].reshape(-1, 4)
    graph = coo_matrix(
        (np.ones(len(outer) * 3), (edges[:, :3].ravel(), edges[:, 1:].ravel())),
        shape=(len(nodes),) * 2,
    )
    _, label = connected_components(graph, directed=False)
    for group in np.unique(label[outer[:, 0]]):
        anchors = nodes[fixed & (label == group)]
        if len(np.unique(anchors, axis=0)) < 2:
            raise ValueError("Unrestrained non-yielding block")
    fixed[outer] = True
    free = np.c_[~(fixed | np.isclose(x, x.max())), ~fixed].ravel()
    keep = np.repeat(tags == 1, 3)
    G = B[np.repeat(keep, 3)][:, free]
    H = H[keep]
    w = w[keep]
    pressure = H @ p
    effective, positive = unsaturated_strength(c, pressure, phi_b, maximum)
    gravity = H.T @ (w * gamma)
    force = np.c_[np.zeros_like(gravity), -gravity].ravel()[free]
    L = np.ptp(x)
    scale = gamma * np.ptp(z)

    def solve(F):
        r = solve_cones(
            G,
            w / L,
            effective / (F * scale),
            np.degrees(np.arctan(np.tan(np.radians(phi)) / F)),
            force * 0,
            force / (L * scale),
            pressure=positive / scale,
            tension=cap / scale,
            reserve=True,
            retry_scaling=True,
        )
        return dict(r, reserve=r["multiplier"])

    bracket = reduction(solve, tol=0.006, expand=True)
    lo, hi = bracket["lower"], bracket["upper"]
    return (
        meta["benchmark"],
        len(cells),
        len(w) // 3,
        lo,
        hi,
        (lo + hi) / 2,
        meta["FS"],
        effective.max() - c,
        bracket["stable"]["residual"],
    )


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "elements",
            "yielding_elements",
            "lower",
            "upper",
            "geo",
            "xslope",
            "max_suction_cohesion_kpa",
            "residual",
            "rs2",
            "slide2",
            "head_m",
        ]
    )
    for suffix, r, s, h in zip(
        "abc", [1.64, 1.55, 1.41], [1.616, 1.535, 1.399], [61, 62, 63]
    ):
        values = cut(Path(sys.argv[1]) / f"rs2_28{suffix}.xslz")
        writer.writerow([*values, r, s, h])
        sys.stdout.flush()
