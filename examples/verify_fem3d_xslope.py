"""Plane-strain checks from unmodified XSLOPE XSLZ benchmark archives.
Run with the download directory as argument. Reference FS is read only for reporting.
"""

import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import triangle
from openpyxl import load_workbook
from scipy.sparse import csr_matrix

from fem3d import Mesh, Solid
from fem3d_limit import reduction, section, solve_cones

CASES = [
    "xslope_acads_simple",
    "vp003",
    "vp004",
    "vp005",
    "xslope_arai_tagyo",
    "vp015",
    "vp017",
    "vp019",
    "vp021a",
    "vp022a",
    "vp024",
    "rs2_56a",
    "rs2_56b",
    "rs2_57a",
    "rs2_57b",
    "rs2_58a",
    "rs2_58b",
    "rs2_58c5",
    "rs2_59",
    "rs2_61a",
    "rs2_63",
]


def coarsen(m, density):
    # Keep interfaces and outside edges. Collapse collinear degree-two stations.
    pts = np.array(m["nodes"])
    t = np.asarray(m["elements"])[:, :3]
    tags = np.array(m["element_materials"])
    edges = {}
    for i, tri in enumerate(t):
        for a, b in zip(tri, np.roll(tri, 1)):
            edges.setdefault(tuple(sorted((a, b))), []).append(i)
    graph = {}
    for (a, b), cells in edges.items():
        if len(cells) == 1 or len(set(tags[cells])) > 1:
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)
    for j in list(graph):
        if len(graph[j]) != 2:
            continue
        a, b = graph[j]
        u, v = pts[[a, b]] - pts[j]
        if u @ v >= 0 or abs(u[0] * v[1] - u[1] * v[0]) > 1e-8 * abs(u @ v):
            continue
        for k, l in [(a, b), (b, a)]:
            graph[k].remove(j)
            graph[k].add(l)
        del graph[j]
    ids, seg = np.unique(
        [(a, b) for a, row in graph.items() for b in row if a < b], return_inverse=True
    )
    area = (np.ptp(pts[:, 0]) / density) ** 2 / 2
    geo = triangle.triangulate(
        {"vertices": pts[ids], "segments": seg.reshape(-1, 2)}, f"pq24a{area:.10f}Q"
    )
    v, f = geo["vertices"], geo["triangles"]
    a, b, c = pts[t].transpose(1, 0, 2)
    inv = np.linalg.inv(np.stack([b - a, c - a], axis=2))

    def locate(q):
        r = np.einsum("ijk,ik->ij", inv, q - a)
        match = np.flatnonzero((r.min(1) >= -1e-8) & (r.sum(1) <= 1 + 1e-8))
        if not len(match):
            raise ValueError("Point outside source domain")
        return tags[match[0]]

    return v, f, np.array([locate(q) for q in v[f].mean(1)])


def run(file, density):
    with ZipFile(file) as z:

        def data(end):
            return z.read(next(k for k in z.namelist() if k.endswith(end)))

        meta = json.loads(data("_fem_meta.json"))
        m = json.loads(data("_mesh.json"))
        w = load_workbook(io.BytesIO(data(".xlsx")), read_only=True, data_only=True)
    if set(m["element_types"]) != {6}:
        raise ValueError("Require quadratic triangles")
    v, t, tags = coarsen(m, density)
    mat = {
        row[0]: row
        for row in w["mat"].iter_rows(min_row=11, max_row=50, values_only=True)
    }
    if any(mat[j][4] != "mc" or mat[j][14] != "none" for j in tags):
        raise ValueError("Scope is dry Mohr-Coulomb")
    gamma, c, phi, cut, E, nu = np.array(
        [[mat[j][k] or 0 for k in (2, 5, 6, 11, 12, 13)] for j in tags], float
    ).T
    kh, kv = w["main"]["D13"].value or 0, w["main"]["D14"].value or 0
    nodes, _pts, B, _, weights = section(v, t)
    mesh = Mesh.sweep(v, t, [0, 1], 2)
    s = Solid(mesh, E[mesh.parent], nu[mesh.parent], gamma=gamma[mesh.parent])
    load = s.gravity()
    load[:, 0] = -kh * load[:, 2]
    load[:, 2] *= 1 + kv
    # T10 traces of a common quadratic section on the two ends and diagonal edges.
    from scipy.spatial import cKDTree

    dist, index = cKDTree(nodes).query(mesh.xyz[:, [0, 2]])
    if max(dist) > 1e-7:
        raise ArithmeticError("Projection mismatch")
    x, z = nodes.T
    bot = np.isclose(z, z.min())
    free = np.c_[~(bot | np.isclose(x, x.min()) | np.isclose(x, x.max())), ~bot].ravel()
    rows = np.arange(mesh.ndof).reshape(-1, 3)[:, [0, 2]].ravel()
    P = csr_matrix(
        (np.ones(len(rows)), (rows, (2 * index[:, None] + [0, 1]).ravel())),
        shape=(mesh.ndof, len(free)),
    )[:, free]
    fixed = (np.diff(P.indptr) == 0).reshape(-1, 3)
    r = s.solve(load, fixed, projection=P)
    # Exact elimination of out-of-plane normal stress for associated plane-strain yield.
    # During collapse integration, three triangle points replace twelve tetrahedral points.
    L = np.ptp(x)
    scale = max(gamma) * np.ptp(z)
    force = P.T @ load.ravel() / (L * scale)

    def check(F):
        sol = solve_cones(
            B[:, free],
            weights / L,
            np.repeat(c, 3) / (F * scale),
            np.repeat(np.degrees(np.arctan(np.tan(np.radians(phi)) / F)), 3),
            force * 0,
            force,
            reserve=True,
            tension=np.repeat(cut, 3) / (F * scale),
        )
        sol["multiplier"] = 1 + sol["multiplier"]
        return sol

    res = reduction(check, tol=0.0008 if density >= 42 else 0.01)
    fs = (res["lower"] + res["upper"]) / 2
    ref = meta["FS"]
    return [
        meta["benchmark"],
        file.name,
        density,
        len(mesh.cells),
        r.residual,
        res["lower"],
        res["upper"],
        fs,
        ref,
        100 * (fs / ref - 1),
    ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "archive",
            "density",
            "tets",
            "elastic_residual",
            "lower",
            "upper",
            "geo",
            "xslope",
            "difference_pct",
        ]
    )
    for case in CASES:
        densities = [10, 16, 28]
        if case in CASES[:4]:
            densities.append(42)
        if case == CASES[0]:
            densities.append(54)
        for d in densities:
            try:
                writer.writerow(run(Path(sys.argv[1]) / (case + ".xslz"), d))
            except (ValueError, ArithmeticError, KeyError) as e:
                print(case, d, e, file=sys.stderr)
            sys.stdout.flush()
