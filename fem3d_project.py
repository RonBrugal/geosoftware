"""Independent block models. Coordinates in feet, forces in pounds."""

import itertools

import numpy as np

from fem3d import Mesh, Solid

BLOCKS = [
    "Name",
    "X min",
    "X max",
    "Y min",
    "Y max",
    "Z min",
    "Z max",
    "E (ksf)",
    "ν",
    "γ (pcf)",
    "c (psf)",
    "φ (°)",
]
STAGES = ["Stage", "Active blocks", "Weight factor", "Water Z (ft)", "Steps"]
LOADS = ["Stage", "X min", "X max", "Y min", "Y max", "Z", "q (psf)"]


OPTIONS = {
    "bars": ["Stage", "X1", "Y1", "Z1", "X2", "Y2", "Z2", "EA (kip)"],
    "restraints": ["Stage", "Axis", "Coordinate", "Fix XYZ"],
    "flow": [
        "Stage",
        "Left head",
        "Right head",
        "k (ft/day)",
        "Storage (1/ft)",
        "Days",
    ],
    "terrain": ["X", "Y", "Top Z"],
}


def example():
    return {
        "blocks": [
            ["Base", 0, 30, 0, 24, -16, -4, 500, 0.28, 120, 300, 32],
            ["Cap", 0, 30, 0, 24, -4, 0, 300, 0.3, 115, 200, 30],
        ],
        "stages": [
            ["Gravity", "Base, Cap", 1, -10, 2],
            ["Excavate", "Base", 1, -10, 2],
            ["Footing", "Base", 1, -10, 3],
        ],
        "loads": [["Footing", 10, 20, 8, 16, -4, 500]],
        "size": 8.0,
        "refine": True,
        "order": 1,
        "plastic": False,
    }


def prepare(data):
    groups = {}
    for key, fields in zip(("blocks", "stages", "loads"), (BLOCKS, STAGES, LOADS)):
        rows = data[key]
        if not isinstance(rows, list) or any(
            not isinstance(r, list) or len(r) != len(fields) for r in rows
        ):
            raise ValueError("Invalid " + key + " table.")
        names = [str(r[0]).strip() for r in rows]
        if key != "loads" and (
            not names
            or len(set(names)) != len(names)
            or any(not a or "," in a for a in names)
        ):
            raise ValueError("Provide unique block and stage names without commas.")
        groups[key] = names
    for key, fields in OPTIONS.items():
        for row in data.get(key, []):
            if len(row) != len(fields) or (
                key != "terrain" and row[0] not in groups["stages"]
            ):
                raise ValueError(f"Invalid row or unknown stage in {key}.")
    names = groups["blocks"]
    b = np.asarray([r[1:] for r in data["blocks"]], float)
    l = np.asarray([r[1:] for r in data["loads"]], float).reshape(-1, 6)
    if (
        not np.isfinite(b).all()
        or not np.isfinite(l).all()
        or np.any(b[:, :6:2] >= b[:, 1:6:2])
        or np.any(l[:, :4:2] >= l[:, 1:4:2])
        or set(groups["loads"]) - set(groups["stages"])
    ):
        raise ValueError("Check block dimensions, load extents and stage names.")
    size = float(data["size"])
    if not 0 < size < np.inf or data["order"] not in (1, 2):
        raise ValueError("Invalid target size or order.")
    axes = []
    for j in range(3):
        vals = b[:, 2 * j : 2 * j + 2].ravel()
        cuts = l[:, 2 * j : min(2 * j + 2, 5)].ravel()
        if j == 2 and data.get("terrain"):
            # Check actual surface heights after mapping the reference grid.
            cuts = np.array([])
        if np.any((cuts < vals.min()) | (cuts > vals.max())):
            raise ValueError("Load outside model.")
        extra = [float(r[k + j]) for r in data.get("bars", []) for k in (1, 4)]
        extra += [
            float(r[2])
            for r in data.get("restraints", [])
            if str(r[1]).lower() == "xyz"[j]
        ]
        if j == 2 and data.get("terrain"):
            extra = []
        if any(not vals.min() <= v <= vals.max() for v in extra):
            raise ValueError("Support outside domain.")
        edges = np.unique(np.r_[vals, cuts, extra])
        if np.ptp(edges) / size > 250:
            raise ValueError("Increase target size.")
        fine = []
        for a, c in itertools.pairwise(edges):
            if c - a < 1e-7:
                raise ValueError("Nearly coincident boundaries.")
            count = int(np.ceil((c - a) / size))
            if data["refine"] and np.any((cuts == a) | (cuts == c)):
                count *= 2
            fine.extend(np.linspace(a, c, count, endpoint=False))
        axes.append(np.r_[fine, edges[-1]])
    if 6 * np.prod([len(x) - 1 for x in axes]) > (
        2900 if data["order"] == 2 else 18000
    ):
        raise ValueError("Coarsen the block mesh or turn off local refinement.")
    m = Mesh.box(*axes, order=data["order"])
    centers = m.vertices[m.corners].mean(1)
    tags = np.full(len(centers), -1)
    for i, r in enumerate(b):
        inside = ((centers > r[:6:2]) & (centers < r[1:6:2])).all(1)
        if (tags[inside] >= 0).any():
            raise ValueError("Overlapping blocks. Split them into adjoining volumes.")
        tags[inside] = i
    # Empty space is inactive. Its elastic properties never enter equilibrium.
    if data.get("terrain"):
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import QhullError

        topo = np.asarray(data["terrain"], float)
        if len(topo) < 3 or len(np.unique(topo[:, :2], axis=0)) != len(topo):
            raise ValueError("Provide unique terrain XY coordinates.")
        try:
            top = LinearNDInterpolator(topo[:, :2], topo[:, 2])(m.vertices[:, :2])
        except QhullError as exc:
            raise ValueError("Terrain requires non-collinear points.") from exc
        z0, z1 = axes[2][[0, -1]]
        if not np.isfinite(top).all() or min(top) <= z0:
            raise ValueError("Terrain must cover the model above its base.")
        xyz = m.vertices.copy()
        xyz[:, 2] = z0 + (xyz[:, 2] - z0) * (top - z0) / (z1 - z0)
        m = Mesh(xyz, m.corners, m.order)
        centers = m.vertices[m.corners].mean(1)
    E, nu, gamma, c, phi = b[tags, 6:].T
    solid = Solid(
        m,
        E * 1000,
        nu,
        gamma=gamma,
        strength={"c": c, "phi": phi} if data["plastic"] else None,
    )
    fixed = np.zeros_like(m.xyz, bool)
    fixed[m.xyz[:, 2] == axes[2][0]] = True
    for j in [0, 1]:
        fixed[np.isin(m.xyz[:, j], axes[j][[0, -1]]), j] = True
    phases = []
    last_head = None
    for name, row in zip(groups["stages"], data["stages"]):
        labels = [s.strip() for s in str(row[1]).split(",")]
        on = np.isin(tags, [names.index(s) for s in labels])
        weight, water, steps = map(float, row[2:])
        if (
            not np.isfinite([weight, water, steps]).all()
            or weight < 0
            or not 1 <= steps <= 200
            or not steps.is_integer()
        ):
            raise ValueError("Invalid phase parameters.")
        faces, owners = m.skin(on)
        x, y, _z = m.vertices[faces].mean(1).T
        force = weight * solid.gravity(on)
        for a, d, e, h, level, q in l[np.array(groups["loads"], dtype=str) == name]:
            mask = (
                np.isclose(m.vertices[faces, 2], level, rtol=0, atol=1e-9).all(1)
                & (centers[owners, 2] < level)
                & (x > a)
                & (x < d)
                & (y > e)
                & (y < h)
            )
            patch = m.traction(mask, [0, 0, -q], faces=faces)
            if not np.isclose(-patch[:, 2].sum(), (d - a) * (h - e) * q):
                raise ValueError("Load must fit an exposed horizontal surface.")
            force += patch
        phase_fixed = fixed.copy()
        for stage, axis, level, dofs in data.get("restraints", []):
            if stage != name:
                continue
            axis = str(axis).lower()
            if axis not in ("x", "y", "z") or not dofs:
                raise ValueError("Specify support plane and restrained directions.")
            nodes = m.plane("xyz".index(axis), float(level))
            if not len(nodes):
                raise ValueError("No nodes on support plane.")
            for ch in str(dofs).lower():
                phase_fixed[nodes, "xyz".index(ch)] = True
        bars = []
        for row_bar in data.get("bars", []):
            if row_bar[0] != name:
                continue
            ij = []
            for start in [1, 4]:
                node = np.flatnonzero(
                    np.isclose(
                        m.xyz,
                        np.array(row_bar[start : start + 3], float),
                        rtol=0,
                        atol=1e-8,
                    ).all(1)
                )
                if not len(node):
                    raise ValueError(
                        "Bar endpoint does not match a physical mesh node."
                    )
                ij.append(int(node[0]))
            bars.append((*ij, 1000 * float(row_bar[7])))
        z = m.vertices[:, 2]
        pressure = 62.4 * np.maximum(water - z, 0)
        flows = [r for r in data.get("flow", []) if r[0] == name]
        if flows:
            if len(flows) != 1 or not on.all():
                raise ValueError(
                    "Use one hydraulic schedule per phase with the entire volume active."
                )
            from fem3d_extensions import diffusion

            left, right, k, storage, days = map(float, flows[0][1:])
            if days < 0:
                raise ValueError("Specify nonnegative duration.")
            bc = {
                i: level
                for level, coord in zip([left, right], axes[0][[0, -1]])
                for i in np.flatnonzero(m.vertices[:, 0] == coord)
            }
            if days == 0:
                head = solid.flow(k, bc)[0]
            else:
                initial = water if last_head is None else last_head
                for _, head, _ in diffusion(
                    solid,
                    k,
                    storage,
                    initial,
                    bc,
                    np.linspace(0, days, int(steps) + 1)[1:],
                ):
                    pass
            pressure = 62.4 * (head - z)
            if pressure.min() < -1e-6:
                raise ValueError(
                    "Saturated schedule produces suction. Check the specified heads."
                )
            last_head = head
        else:
            last_head = pressure / 62.4 + z
        phases.append(
            {
                "name": name,
                "active": on,
                "steps": int(steps),
                "pressure": pressure,
                "bars": bars,
                "fixed": phase_fixed,
                "load": force,
            }
        )
    return solid, fixed, tags, phases


def run(prepared):
    solid, _fixed, _tags, phases = prepared
    last = None
    for phase in phases:
        options = phase.copy()
        label = options.pop("name")
        try:
            from copy import copy

            body = copy(solid)
            bars = options.pop("bars")
            if bars:
                support = Solid(solid.mesh, solid.E, solid.nu, bars=bars)
                body.bars = bars
                body.barK = support.barK
            last = body.solve(previous=last, **options)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{label} — {exc}") from exc
        yield last
