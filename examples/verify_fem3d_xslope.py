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


def coarsen(m, density, *, guides=None):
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
    vertex = pts[ids]
    if guides is not None and len(guides):
        # Retain some original stations inside a narrow reduction corridor.
        # Avoid placing near-duplicates beside the existing constrained banks.
        from scipy.spatial import cKDTree

        spacing = np.sqrt(2 * area) / 5
        _, pick = np.unique(
            np.round((guides - pts.min(0)) / spacing), axis=0, return_index=True
        )
        extra = guides[pick]
        extra = extra[cKDTree(vertex).query(extra)[0] > spacing * 0.25]
        # Source edge coordinates can miss a collapsed collinear segment by
        # roundoff. A near-coincident guide creates arbitrarily thin triangles.
        for a, b in vertex[seg.reshape(-1, 2)]:
            d = b - a
            q = np.clip((extra - a) @ d / (d @ d), 0, 1)
            extra = extra[
                np.linalg.norm(extra - a - q[:, None] * d, axis=1) > spacing * 0.05
            ]
        vertex = np.vstack((vertex, extra))
    geo = triangle.triangulate(
        {"vertices": vertex, "segments": seg.reshape(-1, 2)}, f"pq24a{area:.10f}Q"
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
        u = gw * np.maximum(0, water_at(lines, x) - z)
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


def lower_edges(v, t):
    """Lower boundary of an x-monotone section, including T6 edge midpoints."""
    edges, first, n = np.unique(
        np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
        axis=0,
        return_index=True,
        return_counts=True,
    )
    a, b = v[edges].transpose(1, 0, 2)
    dx, dy = (b - a).T
    inward = v[t[first // 3]].mean(axis=1) - a
    lower = np.flatnonzero(
        (n == 1) & (dx * (dx * inward[:, 1] - dy * inward[:, 0]) > 0)
    )
    if not np.isclose(abs(dx[lower]).sum(), np.ptp(v[:, 0])):
        raise ValueError("Lower boundary is not a single-valued graph")
    return np.unique(np.r_[edges[lower].ravel(), len(v) + lower])


def water_at(lines, x):
    """At an overhang take the uppermost vertical intersection for a sensitivity check."""
    if np.all(np.diff(lines[:, 0]) >= 0):
        return np.interp(x, *lines.T)
    head = np.full_like(x, -np.inf, dtype=float)
    for a, b in itertools.pairwise(lines):
        if b[0] < a[0]:
            a, b = b, a
        if b[0] == a[0]:
            continue
        inside = (x >= a[0]) & (x <= b[0])
        head[inside] = np.maximum(
            head[inside], np.interp(x[inside], [a[0], b[0]], [a[1], b[1]])
        )
    head[x < lines[:, 0].min()] = lines[lines[:, 0].argmin(), 1]
    head[x > lines[:, 0].max()] = lines[lines[:, 0].argmax(), 1]
    return head


def read_zones(w):
    if "polygon" not in w:
        return []
    sheet = w["polygon"]
    sheet.reset_dimensions()
    grid = list(sheet.iter_rows(values_only=True))
    zones = []
    for col in range(0, len(grid[4]) - 1, 3):
        kind = str(grid[4][col + 1]).lower().strip()
        if kind not in ("ssr reduce", "ssr elastic", "ssr hold"):
            continue
        pts = [
            r[col : col + 2]
            for r in grid[9:]
            if len(r) > col + 1
            and all(isinstance(q, (int, float)) for q in r[col : col + 2])
        ]
        zones.append((kind, pts))
    return zones


def zone_masks(zones, points):
    """Separate strength held fixed from unlimited elastic strength."""
    from matplotlib.path import Path as Polygon

    active = np.zeros(len(points), bool)
    hold = active.copy()
    elastic = active.copy()
    restricted = False
    for kind, pts in zones:
        if (
            len(pts) < 3
            or not np.isfinite(pts).all()
            or np.linalg.matrix_rank(np.asarray(pts) - pts[0]) < 2
        ):
            raise ValueError("Invalid SSR polygon")
        mask = Polygon(pts).contains_points(points)
        if kind == "ssr reduce":
            active |= mask
            restricted = True
        elif kind == "ssr elastic":
            elastic |= mask
        elif kind == "ssr hold":
            hold |= mask
        else:
            raise ValueError("Unknown strength reduction zone")
    if restricted:
        hold |= ~active
    return hold | elastic, elastic


def workbook_controls(w):
    """Decode the XSLOPE main sheet. v28 inserted vertical seismic load at D14."""
    main = w["main"]
    version = int(main["D5"].value or 0)
    if version < 22:
        raise ValueError("Require XSLOPE template v22 or newer")
    offset = int(version >= 25) + int(version >= 28)
    mode = str(main[f"D{23 + offset}"].value or "manual").strip().lower()
    side = str(main[f"D{22 + offset}"].value or "roller").strip().lower()
    if mode not in ("auto", "manual") or side not in ("fixed", "roller"):
        raise ValueError("Unsupported side restraint or water mode")
    kv = (main["D14"].value or 0) if version >= 28 else 0
    return float(kv), side, mode


def workbook_loads(w):
    """Read stage-one blocks, with independent force directions per block."""
    if "dloads" not in w:
        return []
    sheet = w["dloads"]
    sheet.reset_dimensions()
    rows = list(sheet.iter_rows(values_only=True))
    blocks = []
    for col in range(1, max(map(len, rows), default=0), 4):
        line = []
        for row in rows[6:]:
            values = row[col : col + 3]
            if not any(v is not None for v in values):
                continue
            if len(values) != 3 or not all(isinstance(v, (int, float)) for v in values):
                raise ValueError("Incomplete distributed load point")
            line.append(values)
        if line:
            if len(line) < 2:
                raise ValueError("Incomplete distributed load block")
            word = rows[4][col + 2] if len(rows[4]) > col + 2 else None
            direction = str(word or "normal").strip().lower()
            blocks.extend((a, b, direction) for a, b in itertools.pairwise(line))
    return blocks


def bonded_nails(m, w, nodes, *, transfer=False):
    """Build two axial segments on each original quadratic nail element."""
    from scipy import sparse as sp
    from scipy.spatial import cKDTree

    from fem3d_capacity import bonded_cable_map, cables_map, developed_cables

    rows = {
        r[0]: r
        for r in w["reinforce"].iter_rows(min_row=3, values_only=True)
        if isinstance(r[0], int) and r[2] is not None
    }
    bars = np.array(m["elements_1d"])[:, :3]
    tag = np.array(m["element_materials_1d"])
    dist, idx = cKDTree(nodes).query(np.array(m["nodes"])[bars])
    if dist.max() > 1e-6 or set(rows) != set(tag):
        raise ValueError("Reinforcement does not conform to the section")
    cables = []
    maps = []
    for key, row in rows.items():
        if (
            row[6] != "Nail"
            or row[7] != "Axial"
            or row[8] != "Passive"
            or any(row[12:14])
        ):
            raise ValueError(
                "Require passive bonded axial nails with development lengths"
            )
        spans = idx[tag == key][:, [0, 2, 2, 1]].reshape(-1, 2)
        args = nodes, spans, row[2:4], row[4:6], row[9]
        kw = {
            "spacing": row[16] or 1.0,
            "development": row[10:12],
            "anchor": row[14:16],
        }
        if transfer:
            maps.append(bonded_cable_map(*args, **kw))
        else:
            cables.extend(developed_cables(*args, **kw))
    if transfer:
        G, C, b = zip(*maps)
        return sp.hstack(G, format="csr"), sp.block_diag(C), np.concatenate(b)
    return cables_map(nodes, cables)


def elastic_partition(rows, names=()):
    """Apply exact, case-specific material assignments, including elastic skins."""
    names = set(names)
    missing = names - {row[1] for row in rows}
    if missing:
        raise ValueError(f"Unknown elastic materials {sorted(missing)}")
    mask = np.array([row[4] == "elastic" or row[1] in names for row in rows])
    if mask.all():
        raise ValueError("No yielding materials remain")
    return np.repeat(mask, 3)


def run(
    file,
    density,
    *,
    ponding=False,
    extended=False,
    external=None,
    source=False,
    audit=None,
    elastic_names=(),
    reduce_tension=True,
    refinement=None,
    transfer=False,
    crest_depth=None,
    tolerance=None,
):
    """source=True uses declared loading, water, zoning and restraint options.
    The legacy path remains available for paired comparisons with earlier screens.
    """
    if source:
        from fem_tractions import SectionBoundary

        extended = True
        if ponding:
            raise ValueError("Automatic and explicit ponding cannot be combined")
    with ZipFile(file) as z:

        def data(end):
            return z.read(next(k for k in z.namelist() if k.endswith(end)))

        if external is None and not any(
            n.endswith("_fem_meta.json") for n in z.namelist()
        ):
            raise ValueError("No saved XSLOPE FEM reference")
        if any(n.endswith("_fem_joints.csv") for n in z.namelist()):
            raise ValueError("Split joint model requires explicit interface conditions")
        meta = (
            json.loads(data("_fem_meta.json"))
            if external is None
            else {"FS": external, "benchmark": file.stem}
        )
        m = json.loads(data("_mesh.json"))
        w = load_workbook(io.BytesIO(data(".xlsx")), read_only=True, data_only=True)
        seep = (
            data("_seep.csv")
            if any(k.endswith("_seep.csv") for k in z.namelist())
            else None
        )
    if extended and 4 in m["element_types"] and set(m["element_types"]) <= {3, 4}:
        elements = []
        tags = []
        xy = np.asarray(m["nodes"])
        for e, k, j in zip(m["elements"], m["element_types"], m["element_materials"]):
            if k == 3:
                elements.append(e[:3])
                tags.append(j)
                continue
            # Pick an interior diagonal even for a concave four-node cell.
            for offset in (0, 1):
                a, b, c, d = np.roll(e[:4], offset)
                if (
                    np.prod(
                        [np.linalg.det(xy[[q, r]] - xy[a]) for q, r in [(b, c), (c, d)]]
                    )
                    > 0
                ):
                    elements.extend([[a, b, c], [a, c, d]])
                    tags.extend([j, j])
                    break
            else:
                raise ValueError("Folded quadrilateral")
        m.update(
            elements=elements, element_materials=tags, element_types=[3] * len(tags)
        )
    if not set(m["element_types"]) <= {6, 3}:
        raise ValueError("Require triangular mesh")
    if extended and file.stem == "vp072a_zone" and seep is None:
        # Same dam, unconstrained seepage field. Retain that field's own numbering.
        with ZipFile(file.with_name("vp072a.xslz")) as base:
            seep = base.read("vp072a_seep.csv")
            seep_nodes = json.loads(base.read("vp072a_mesh.json"))["nodes"]
    else:
        seep_nodes = m["nodes"]
    nails = source and bool(m.get("elements_1d"))
    if transfer and not nails:
        raise ValueError("Require original bonded reinforcement")
    if nails:
        density = None
        if audit is not None:
            audit["density"] = "original"
    zones = read_zones(w) if extended else []
    guides = None
    if source and any(k == "ssr reduce" for k, _ in zones) and density is not None:
        original = np.asarray(m["nodes"])
        held, _ = zone_masks(zones, original)
        guides = original[~held]
    if density is None:
        ids, triangles = np.unique(np.array(m["elements"])[:, :3], return_inverse=True)
        v, t, tags = (
            np.array(m["nodes"])[ids],
            triangles.reshape(-1, 3),
            np.array(m["element_materials"]),
        )
    else:
        v, t, tags = coarsen(m, density, guides=guides)
    if refinement is not None:
        from fem_mesh import refine_window

        if nails:
            raise ValueError("Refinement requires remapping line elements")
        v, t, source_ids = refine_window(v, t, **refinement)
        tags = tags[source_ids]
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
    elastic = elastic_partition([mat[j] for j in tags], elastic_names)
    for idx, j in enumerate(tags):
        if mat[j][4] == "cp":
            c[idx] += mat[j][7] * max(0, mat[j][8] - v[t[idx], 1].mean())
            phi[idx] = 0
    kh, kv = w["main"]["D13"].value or 0, w["main"]["D14"].value or 0
    nodes, _pts, B, shape, weights = section(v, t)
    if source:
        kv, side, mode = workbook_controls(w)
        boundary = SectionBoundary(v, t)
        blocks = workbook_loads(w)
        if audit is not None:
            audit.update(mode=mode, side=side, segments=len(blocks), triangles=len(t))
    hold = np.zeros(len(weights), bool)
    if zones:
        if source:
            excluded, rigid = zone_masks(zones, v[t].mean(1))
            hold = np.repeat(excluded, 3)
            elastic |= np.repeat(rigid, 3)
            if hold.all():
                raise ValueError("No reduced elements in search area")
            if ("pow" in models or "hb" in models) and (hold & ~elastic).any():
                raise ValueError("Held nonlinear strength needs separate envelopes")
        else:
            elastic |= zone_masks(zones, _pts)[0]
    if source and audit is not None:
        audit.update(
            elastic_points=int(elastic.sum()), held_points=int((hold & ~elastic).sum())
        )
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
        if len(lines) < 2 or (not extended and np.any(np.diff(lines[:, 0]) < 0)):
            raise ValueError("Require a monotone piezometric surface")
        mask = methods == "piezo"
        xx, zz = _pts[mask].T
        pore[mask] = float(w["main"]["D10"].value) * np.maximum(
            0, water_at(lines, xx) - zz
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
        if min(ids) < 0 or max(ids) >= len(seep_nodes):
            raise ValueError("Incompatible pressure node numbering")
        mask = methods == "seep"
        pore[mask] = LinearNDInterpolator(np.asarray(seep_nodes)[ids], raw[:, 1])(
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
    if extended:
        bot[lower_edges(v, t)] = True
    free = np.c_[~(bot | np.isclose(x, x.min()) | np.isclose(x, x.max())), ~bot].ravel()
    if source and side == "fixed":
        free[1::2] &= ~(np.isclose(x, x.min()) | np.isclose(x, x.max()))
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
    if source:
        segments = [(a, b) for a, b, _ in blocks]
    elif file.stem in {"vp025", "vp026", "vp027_fem"}:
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

    if source:
        # Use the section quadrature for both the dry and the wet body weights.
        # A missing saturated weight means no density jump at the water table.
        wet_gamma = np.repeat([mat[j][3] or mat[j][2] for j in tags], 3)
        unit_weight = np.where(
            (pore > 0) & np.isin(methods, ["piezo", "seep"]),
            wet_gamma,
            np.repeat(gamma, 3),
        )
        gravity = shape.T @ (weights * unit_weight)
        load2 = np.c_[kh * gravity, -(1 + kv) * gravity]
        surcharge = boundary.distributed(blocks, tolerance=0.001)
        wet = np.zeros_like(load2)
        if "seep" in methods:
            if "piezo" in methods and mode == "auto":
                raise ValueError("Mixed water fields need explicit exterior regions")
            if mode == "auto":
                q = LinearNDInterpolator(np.asarray(seep_nodes)[ids], raw[:, 1])(nodes)
                wet = boundary.ponded(q)
            pore = np.maximum(0, pore)
        if mode == "auto" and "piezo" in methods:
            gw = float(w["main"]["D10"].value)
            if np.all(np.diff(lines[:, 0]) > 0):
                wet = boundary.hydrostatic(lines, gw)
            else:
                wet = boundary.ponded(gw * (water_at(lines, x) - z))
        if audit is not None:
            audit.update(
                qx=surcharge[:, 0].sum(),
                qz=surcharge[:, 1].sum(),
                wx=wet[:, 0].sum(),
                wz=wet[:, 1].sum(),
            )
        force = (load2 + surcharge + wet).ravel()[free] / (L * scale)
    elif segments:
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

    if extended and not source and "seep" in methods:
        # Integrate archived compression on upward-facing boundary facets.
        # Ignore suction rather than applying tensile free-water loads.
        pore = np.maximum(0, pore)
        edges, first, n = np.unique(
            np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
            axis=0,
            return_index=True,
            return_counts=True,
        )
        q = LinearNDInterpolator(np.asarray(seep_nodes)[ids], raw[:, 1])(nodes)
        wet = np.zeros_like(nodes)
        for j in np.flatnonzero(n == 1):
            a, b = edges[j]
            dx, dz = v[b] - v[a]
            normal = np.array([dz, -dx])
            if normal @ (v[t[first[j] // 3]].mean(0) - v[a]) < 0:
                normal = -normal
            if normal[1] >= 0:
                continue
            ix = [a, b, len(v) + j]
            wet[ix] += np.outer(np.maximum(q[ix], 0) * [1, 1, 4], normal) / 6
        force += wet.ravel()[free] / (L * scale)
    if ponding:
        if "piezo" not in methods:
            raise ValueError("External water needs a piezometric line")
        force += hydrostatic_edges(v, t, lines, float(w["main"]["D10"].value)).ravel()[
            free
        ] / (L * scale)

    interaction = None
    if nails:
        G, C, cap = bonded_nails(m, w, nodes, transfer=transfer)
        interaction = (G[free], C, cap / (scale * L))

    tensile_limit = np.repeat(cut, 3)
    if crest_depth is not None:
        if not 0 < crest_depth < np.ptp(z):
            raise ValueError("Check crest tension-free zone depth")
        tensile_limit[_pts[:, 1] >= z.max() - crest_depth] = 0.0

    def check(F):
        factor = np.where(hold, 1.0, F)
        sol = solve_cones(
            B[:, free],
            weights / L,
            np.repeat(c, 3) / (factor * scale),
            np.degrees(np.arctan(np.repeat(np.tan(np.radians(phi)), 3) / factor)),
            force * 0,
            force,
            pressure=pore / scale,
            reserve=rock is None,
            retry_scaling=source,
            interaction=interaction,
            rock=None if rock is None else (*rock, F),
            elastic=elastic if elastic.any() else None,
            tangents=[(intercept / F, slope / F) for intercept, slope in curves[1:]],
            tension=tensile_limit / ((factor if reduce_tension else 1.0) * scale),
        )
        if rock is None:
            sol["multiplier"] = 1 + sol["multiplier"]
        return sol

    res = reduction(
        check,
        tol=tolerance
        if tolerance is not None
        else (0.0008 if density is not None and density >= 42 else 0.01),
        expand=extended,
    )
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
