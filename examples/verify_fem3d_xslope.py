"""Plane-strain checks from unmodified XSLOPE XSLZ benchmark archives.
Run with the download directory as argument. Reference FS is read only for reporting.
"""

import csv
import io
import itertools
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
    if len(np.unique(pts[ids], axis=0)) != len(ids):
        raise ValueError("Split interface nodes require explicit joint connectivity")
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


def hydrostatic_edges(v, t, lines, gw):
    """Integrate exterior water pressure over exposed quadratic edges.
    Edge ordering is shared with section(). The opposite vertex determines the inward normal.
    """
    edges, first, count = np.unique(
        np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
        axis=0,
        return_index=True,
        return_counts=True,
    )
    forces = np.zeros((len(v) + len(edges), 2))
    for j in np.flatnonzero(count == 1):
        a, b = edges[j]
        dx, dz = v[b] - v[a]
        mid = (v[b] + v[a]) * 0.5
        normal = np.array([dz, -dx])
        if normal @ (v[t[first[j] // 3]].mean(0) - mid) < 0:
            normal = -normal
        if normal[1] >= 0:
            continue
        x, z = np.array([v[a], v[b], mid]).T
        u = gw * np.maximum(0, np.interp(x, *lines.T) - z)
        forces[[a, b, len(v) + j]] += np.outer(u * [1, 1, 4], normal) / 6
    return forces


def surface_loads(v, t, segments):
    """Vertical intensity per horizontal length. Integrate partial edges exactly for linear segments."""
    edges, count = np.unique(
        np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
    )
    forces = np.zeros((len(v) + len(edges), 2))
    for a, b in segments:
        if a[0] > b[0]:
            a, b = b, a
        if a[0] == b[0]:
            raise ValueError("Vertical line load segment")
        found = 0.0
        for j in np.flatnonzero(count == 1):
            l, r = edges[j]
            x0, z0 = v[l]
            dx, dz = v[r] - v[l]
            lo, hi = max(a[0], min(x0, x0 + dx)), min(b[0], max(x0, x0 + dx))
            if hi <= lo:
                continue
            x = (lo + hi) / 2 + np.array([-1, 1]) * (hi - lo) / (2 * np.sqrt(3))
            q = (x - x0) / dx
            frac = (x - a[0]) / (b[0] - a[0])
            if not np.allclose(z0 + q * dz, a[1] + frac * (b[1] - a[1]), atol=0.01):
                continue
            N = np.array([(1 - q) * (1 - 2 * q), q * (2 * q - 1), 4 * q * (1 - q)])
            forces[[l, r, len(v) + j], 1] -= (
                (N @ (a[2] + frac * (b[2] - a[2]))) * (hi - lo) / 2
            )
            found += hi - lo
        if not np.isclose(found, b[0] - a[0]):
            raise ValueError("Unmatched distributed load")
    return forces


def run(file, density, *, ponding=False):
    with ZipFile(file) as z:

        def data(end):
            return z.read(next(k for k in z.namelist() if k.endswith(end)))

        if not any(n.endswith("_fem_meta.json") for n in z.namelist()):
            raise ValueError("No saved XSLOPE FEM reference")
        if any(n.endswith("_fem_joints.csv") for n in z.namelist()):
            raise ValueError("Split joint model requires explicit interface conditions")
        meta = json.loads(data("_fem_meta.json"))
        m = json.loads(data("_mesh.json"))
        w = load_workbook(io.BytesIO(data(".xlsx")), read_only=True, data_only=True)
        seep = (
            data("_seep.csv")
            if any(k.endswith("_seep.csv") for k in z.namelist())
            else None
        )
    if not set(m["element_types"]) <= {6, 3}:
        raise ValueError("Require triangular mesh")
    v, t, tags = coarsen(m, density)
    mat = {
        row[0]: row
        for row in w["mat"].iter_rows(min_row=11, max_row=50, values_only=True)
    }
    models = {mat[j][4] for j in tags}
    if not (
        models <= {"mc", "cp", "elastic"}
        or models - {"elastic"} == {"pow"}
        or models == {"hb"}
    ):
        raise ValueError("Unsupported strength combination " + str(sorted(models)))
    gamma, c, phi, cut, E, nu = np.array(
        [[mat[j][k] or 0 for k in (2, 5, 6, 11, 12, 13)] for j in tags], float
    ).T
    elastic = np.repeat([mat[j][4] == "elastic" for j in tags], 3)
    for idx, j in enumerate(tags):
        if mat[j][4] == "cp":
            c[idx] += mat[j][7] * max(0, mat[j][8] - v[t[idx], 1].mean())
            phi[idx] = 0
    kh, kv = w["main"]["D13"].value or 0, w["main"]["D14"].value or 0
    nodes, _pts, B, _, weights = section(v, t)
    pore = np.zeros(len(weights))
    methods = np.repeat([mat[j][14] for j in tags], 3)
    if set(methods) - {"none", "piezo", "ru", "seep"}:
        raise ValueError("Unsupported groundwater assignment")
    if "piezo" in methods:
        w["piezo"].reset_dimensions()
        lines = np.asarray(
            [
                (r[0], r[1])
                for r in w["piezo"].iter_rows(min_row=4, values_only=True)
                if isinstance(r[0], (float, int)) and isinstance(r[1], (float, int))
            ]
        )
        if len(lines) < 2 or np.any(np.diff(lines[:, 0]) < 0):
            raise ValueError("Require a monotone piezometric surface")
        mask = methods == "piezo"
        xx, zz = _pts[mask].T
        pore[mask] = float(w["main"]["D10"].value) * np.maximum(
            0, np.interp(xx, *lines.T) - zz
        )
    if "ru" in methods:
        # Vertical cover from the upper mesh envelope.
        x, z = v.T
        xgrid, order = np.unique(x, return_inverse=True)
        zgrid = np.full(len(xgrid), -np.inf)
        np.maximum.at(zgrid, order, z)
        # Use only exposed top edges to avoid internal stations below grade.
        edges, count = np.unique(
            np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
            axis=0,
            return_counts=True,
        )
        ends = np.unique(edges[count == 1])
        top = np.unique(order[ends][z[ends] == zgrid[order[ends]]])
        top = top[zgrid[top] > z.min()]
        if len(top) < 2:
            raise ValueError("No upper envelope")
        depth = np.maximum(
            0, np.interp(_pts[:, 0], xgrid[top], zgrid[top]) - _pts[:, 1]
        )
        mask = methods == "ru"
        pore[mask] = (
            np.repeat([mat[j][15] or 0 for j in tags], 3) * np.repeat(gamma, 3) * depth
        )[mask]
    if "seep" in methods:
        from scipy.interpolate import LinearNDInterpolator

        if seep is None:
            raise ValueError("Missing seepage field")
        header = next(
            i
            for i, line in enumerate(seep.splitlines())
            if line.strip().startswith(b"node_id,")
        )
        raw = np.genfromtxt(
            io.BytesIO(seep),
            delimiter=",",
            skip_header=header + 1,
            usecols=(0, 2),
            ndmin=2,
        )
        if not len(raw) or not np.isfinite(raw).all() or (raw[:, 0] % 1).any():
            raise ValueError("Invalid seepage node data")
        ids = raw[:, 0].astype(int) - 1
        if min(ids) < 0 or max(ids) >= len(m["nodes"]):
            raise ValueError("Incompatible pressure node numbering")
        mask = methods == "seep"
        pore[mask] = LinearNDInterpolator(np.asarray(m["nodes"])[ids], raw[:, 1])(
            _pts[mask]
        )
    if not np.isfinite(pore).all():
        raise ValueError("Incomplete pressure coverage")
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
    segments = []
    if file.stem in {"vp025", "vp026", "vp027_fem"}:
        sheet = w["dloads"]
        sheet.reset_dimensions()
        lines_load = list(sheet.iter_rows(values_only=True))
        for col in range(1, max(map(len, lines_load)), 4):
            line = [
                row[col : col + 3]
                for row in lines_load
                if len(row) >= col + 3
                and all(isinstance(value, (float, int)) for value in row[col : col + 3])
            ]
            segments.extend(itertools.pairwise(line))
        if not segments:
            raise ValueError("No distributed loads")
    scale = max(
        [max(gamma) * np.ptp(z)]
        + [abs(point[2]) for segment in segments for point in segment]
    )
    force = P.T @ load.ravel() / (L * scale)

    if segments:
        force += surface_loads(v, t, segments).ravel()[free] / (L * scale)
    curves = []
    rock = None
    if "pow" in models:
        params = {tuple(mat[j][18:22]) for j in tags if mat[j][4] == "pow"}
        if len(params) != 1:
            raise ValueError("Multiple power envelopes")
        a, b, offset, shift = params.pop()
        if not (0 < b <= 1 and a > 0 and shift >= 0):
            raise ValueError("Check concave envelope")
        for stress in np.geomspace(1e-6 * scale, 20 * scale, 32):
            slope = a * b * (stress + shift) ** (b - 1)
            curves.append(
                ((a * (stress + shift) ** b + offset - slope * stress) / scale, slope)
            )
        c[:] = scale * curves[0][0]
        phi[:] = np.degrees(np.arctan(curves[0][1]))
    if "hb" in models:
        if len(set(tags)) != 1:
            raise ValueError("Multiple HB materials")
        ucs, gsi, mi, disturbance = mat[tags[0]][22:26]
        rock = (
            ucs / scale,
            mi * np.exp((gsi - 100) / (28 - 14 * disturbance)),
            np.exp((gsi - 100) / (9 - 3 * disturbance)),
            0.5 + (np.exp(-gsi / 15) - np.exp(-20 / 3)) / 6,
        )

    if ponding:
        if "piezo" not in methods:
            raise ValueError("External water needs a piezometric line")
        force += hydrostatic_edges(v, t, lines, float(w["main"]["D10"].value)).ravel()[
            free
        ] / (L * scale)

    def check(F):
        sol = solve_cones(
            B[:, free],
            weights / L,
            np.repeat(c, 3) / (F * scale),
            np.repeat(np.degrees(np.arctan(np.tan(np.radians(phi)) / F)), 3),
            force * 0,
            force,
            pressure=pore / scale,
            reserve=rock is None,
            rock=None if rock is None else (*rock, F),
            elastic=elastic if elastic.any() else None,
            tangents=[(intercept / F, slope / F) for intercept, slope in curves[1:]],
            tension=np.repeat(cut, 3) / (F * scale),
        )
        if rock is None:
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
