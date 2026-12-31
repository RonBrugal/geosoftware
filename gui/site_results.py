"""Session results in original site coordinates. No drawing coordinates in solvers."""

import math
from itertools import pairwise

import numpy as np

from gui import cad
from gui.site_model import ANALYSIS_OBJECT, Column, at, slope_datum


def slope_overlay(s, critical):
    if not critical:
        return None
    x0, z0, sign, _, _ = slope_datum(s)
    xs = np.linspace(critical["x_entry"], critical["x_exit"], 201)
    if "path" in critical:
        xs = np.unique(
            np.r_[xs, [x for x, _ in critical["path"] if xs[0] < x < xs[-1]]]
        )
        ys = np.interp(xs, *zip(*critical["path"]))
    else:
        ys = critical["yc"] - np.sqrt(
            np.maximum(0, critical["R"] ** 2 - (xs - critical["xc"]) ** 2)
        )
    path = list(zip(x0 + xs * sign, z0 + ys))
    slices = [(x0 + sl["x_mid"] * sign, z0 + sl["base_y"]) for sl in critical["slices"]]
    return {
        "label": f"Critical slip   ·   FS {critical['FS']:.3f}",
        "slip": path,
        "slices": slices,
    }


def overlay(s, key, ctx):
    if key == "LEM3DPanel":
        return ctx["overlay"]
    if key == "SolidPanel":
        x,y,z = ctx["mesh"].xyz[ctx["peak"]]
        return {
            "label": f"3D surface movement {ctx['settlement']:.4f} in down at Y {y:g} ft",
            "at": (float(x),float(z)),
        }
    if key == "SlopePanel":
        return slope_overlay(s, ctx[1]["critical"])
    obj = ANALYSIS_OBJECT.get(key)
    data = {}
    if key == "BearingPanel":
        label = f"Ultimate bearing   {ctx[1]['qu']:,.0f} psf"
    elif key == "SettlementPanel":
        val = ctx[1]["settlement_in"] if isinstance(ctx[1], dict) else ctx[1] * 12
        label = f"Mat settlement   {val:.3f} in"
    elif key == "FootingSettlementPanel":
        for method, record in zip(("Schmertmann", "Burland–Burbidge"), ctx):
            if "settlement_by_time_in" in record:
                values = record["settlement_by_time_in"]
                t = max(values)
                label = f"{method}   {values[t]:.3f} in at {t:g} yr"
                break
        else:
            return None
    elif key == "ConsolidationPanel":
        label = f"Ultimate primary   {ctx['S_primary_in']:.3f} in"
    elif key == "PileCapacityPanel":
        label = f"Allowable compression   {ctx['Q_allow_comp'] / 1000:.2f} kip"
    elif key == "LateralPilePanel":
        label = f"Head movement   {ctx['y_head_in']:.3f} in"
        data["profile"] = list(zip(ctx["z"], ctx["y_in"]))
    elif key == "LiquefactionPanel":
        if ctx["minimum_fs"] is None:
            return None
        obj = ctx["boring_id"]
        label = f"{obj}   ·   Minimum FS {ctx['minimum_fs']:.3f}"
        data["samples"] = [
            (r["depth_ft"], r["FS"]) for r in ctx["rows"] if r["FS"] is not None
        ]
    else:
        obj = "wall"  # Tieback forces are shown at their host wall.
        if key == "LateralPanel":
            label = f"Thrust   {ctx[3][0]:,.0f} lb/ft"
            data["profile"] = list(zip(ctx[0], ctx[1]))
        elif key == "LogSpiralPanel":
            label = f"Horizontal passive   {ctx[1]['Pp_h_effective']:,.0f} lb/ft"
        elif key == "TiebackPanel":
            label = f"Anchor capacity   {ctx['governing_capacity']:.2f} kip"
        elif key == "WallPanel" and ctx[1]["fs_sliding"] is not None:
            label = f"Sliding FS {ctx[1]['fs_sliding']:.2f}   ·   OT FS {ctx[1]['fs_overturning']:.2f}"
        else:
            return None
    k = cad.target(s, obj)
    x = s["borings"][k] if k in s["borings"] else s[k]["x"]
    return dict(label=label, at=(x, at(s, s["ground"], x)), **data)


def head_contours(mesh, h):
    """Intersect P1 element edges at five equally spaced interior heads."""
    if np.ptp(h) < 1e-7:
        return []
    heights = h[mesh.cells]
    zmin, zmax = heights.min(axis=1), heights.max(axis=1)
    out = []
    for level in np.linspace(h.min(), h.max(), 7)[1:-1]:
        for tri in mesh.cells[(zmin <= level) & (level < zmax)]:
            points = []
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                if (h[a] <= level) != (h[b] <= level):
                    f = (level - h[a]) / (h[b] - h[a])
                    points.append(mesh.xy[a] + f * (mesh.xy[b] - mesh.xy[a]))
            out.append(points)
    return out


def section_mesh(
    s, resolution, richards=False, stations=(), graded=False, refinements=(), order=1
):
    """Conforming ground/base, centroid-assigned horizontal and vertical k, top boundary spans."""
    from slope_water import DarcyMesh

    bc = [b for b in s["conditions"] if b["kind"] in ("head", "flux")]

    breaks = sorted(
        {
            *s["x"],
            *(d[0] for d in s["analysis"]["drains"]),
            *(x for x in stations if s["x"][0] < x < s["x"][-1]),
            *(v for b in bc for v in (b["left"], b["right"])),
        }
    )
    dx = (breaks[-1] - breaks[0]) / resolution
    xs = [breaks[0]]
    for a, b in pairwise(breaks):
        if b - a < 1e-6:
            raise ValueError(
                "Align nearly coincident boundary stations before meshing."
            )
        xs.extend(np.linspace(a, b, max(2, math.ceil((b - a) / dx)) + 1)[1:])
    ny = resolution // 2
    if len(xs) * (ny + 1) > 35000:
        raise ValueError(
            "Too many nodes. Reduce mesh density or the number of stations."
        )
    nodes = []
    triangles = []
    for i, x in enumerate(xs):
        start = len(nodes)
        base = at(s, s["layers"][-1]["bottom"], x)
        top = at(s, s["ground"], x)
        # Resolve the early consolidation boundary layer at the drained top.
        levels = (
            top - (top - base) * np.linspace(1, 0, ny + 1) ** 2
            if graded
            else np.linspace(base, top, ny + 1)
        )
        levels[0] = base
        nodes.extend((x, z) for z in levels)
        if i:
            for j in range(start, start + ny):
                l = j - ny - 1
                triangles.extend([(l, j, j + 1), (l, j + 1, l + 1)])
    from fem_mesh import high_order, split

    nodes, triangles = np.asarray(nodes), np.asarray(triangles)
    for marks in refinements:
        nodes, triangles, _ = split(nodes, triangles, marks)
    if order in (2, 4):
        nodes, triangles, parent = split(nodes, triangles)
        if order == 4:
            nodes, triangles, _ = split(nodes, triangles)
    xy = nodes
    centroids = xy[triangles].mean(axis=1)
    cols = {}
    materials = cad.palette(s)
    indices = {id(m): i for i, m in enumerate(materials)}
    tags = []
    conductivities = []
    for x, z in centroids:
        if x not in cols:
            cols[x] = Column(s, x)
        col = cols[x]
        m = col.material(col.ground - z)
        tags.append(indices[id(m)])
        conductivities.append(m["k"])
    tags = np.array(tags)
    radial = s["analysis"]["radial"]
    ky = np.asarray(conductivities) * np.array([m["ky_ratio"] for m in materials])[tags]
    if richards:
        from slope_seepage import RichardsMesh, VanGenuchten

        laws = [
            VanGenuchten(m["alpha"], m["vg_n"], m["theta_r"], m["theta_s"])
            for m in materials
        ]
        mesh = RichardsMesh(
            nodes,
            triangles,
            conductivities,
            laws,
            material=tags,
            ky=ky,
            radial=radial,
            storage=np.array([m["ss"] for m in materials])[tags],
            saturated_storage_only=True,
        )
    else:
        mesh = DarcyMesh(nodes, triangles, conductivities, ky=ky, radial=radial)
    mesh.orient(np.array([m["k_angle"] for m in materials])[tags])
    mesh.biot = np.array([m["biot"] for m in materials])[tags]
    mesh.tags = tags
    mesh.order = order
    if order > 1:
        high_order(mesh, parent, order)

    def boundary(line):
        ids = np.flatnonzero(
            np.isclose(xy[:, 1], np.interp(xy[:, 0], s["x"], line), rtol=0, atol=1e-8)
        )
        return ids[np.argsort(xy[ids, 0])]

    mesh.top = boundary(s["ground"])
    mesh.base = boundary(s["layers"][-1]["bottom"])
    xs = xy[mesh.top, 0]
    heads = {}
    source = np.zeros(len(nodes))
    for b in bc:
        for j, x in enumerate(xs):
            top = mesh.top[j]
            if b["kind"] == "head" and b["left"] <= x <= b["right"]:
                heads[top] = b["value"]
            if b["kind"] == "flux" and j and b["left"] <= xs[j - 1] and x <= b["right"]:
                q = b["value"] * (x - xs[j - 1]) / 2
                source[top] += q * ((2 * x + xs[j - 1]) / 3 if radial else 1)
                source[mesh.top[j - 1]] += q * (
                    (x + 2 * xs[j - 1]) / 3 if radial else 1
                )
    mesh.drain_nodes = []
    for x, low, high, head in s["analysis"]["drains"]:
        ids = np.flatnonzero(
            (np.abs(xy[:, 0] - x) < 1e-8)
            & (xy[:, 1] >= low - 1e-8)
            & (xy[:, 1] <= high + 1e-8)
        )
        if not len(ids):
            raise ValueError(
                "No mesh node in the specified internal drain. Refine or extend the interval."
            )
        for i in ids:
            if i in heads and abs(heads[i] - head) > 1e-8:
                raise ValueError("Conflicting total heads at a drain.")
            heads[i] = head
        mesh.drain_nodes.extend(ids)
    return mesh, heads, source


def darcy(s, resolution=60):
    mesh, heads, source = section_mesh(s, resolution)
    if not heads:
        raise ValueError(
            "Draw at least one fixed head span on grade before solving flow."
        )
    result = mesh.solve(heads, source=source)
    xy = mesh.xy
    h = result["head"]
    lo, hi = h.min(), h.max()
    warning = " · negative pressure" if np.min(h - xy[:, 1]) < -1e-6 else ""
    from matplotlib.tri import LinearTriInterpolator

    return {
        "label": f"Total head   {lo:.2f} – {hi:.2f} ft{warning}",
        "flow": (mesh, h),
        "probe": LinearTriInterpolator(mesh.mesh, h),
        "contours": head_contours(mesh, h),
        "imbalance": float(result["reactions"].sum() + source.sum()),
    }
