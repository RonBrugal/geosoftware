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
        if np.any((cuts < vals.min()) | (cuts > vals.max())):
            raise ValueError("Load outside model.")
        edges = np.unique(np.r_[vals, cuts])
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
                (m.vertices[faces, 2] == level).all(1)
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
        phases.append(
            {
                "name": name,
                "active": on,
                "steps": int(steps),
                "pressure": 62.4 * np.maximum(water - m.vertices[:, 2], 0),
                "load": force,
            }
        )
    return solid, fixed, tags, phases


def run(prepared):
    solid, fixed, _tags, phases = prepared
    last = None
    for phase in phases:
        options = phase.copy()
        label = options.pop("name")
        try:
            last = solid.solve(fixed=fixed, previous=last, **options)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{label} — {exc}") from exc
        yield last
