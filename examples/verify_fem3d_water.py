"""Read published RS3 groundwater model archives locally. Select first input variant.
Reconstruct boundary conditions explicitly. No vendor result fields used.
"""

import csv
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import erfc

from fem3d import Mesh, Solid
from fem3d_extensions import RetentionField, diffusion
from fem3d_water import Tabulated, seepage
from slope_seepage import VanGenuchten


def deck(folder, i):
    with ZipFile(folder / f"groundwater-{i:03d}.zip") as z:
        name = next(k for k in z.namelist() if k.endswith(".rs3v3"))
        db = sqlite3.connect(":memory:")
        try:
            db.deserialize(z.read(name))
            db.execute("pragma trusted_schema=OFF")
            db.execute("pragma query_only=ON")
            xml = db.execute(
                "select __big_blob__ from __files__ where value='project'"
            ).fetchone()[0]
            blobs = {
                k.split("/")[-1]: v
                for k, v in db.execute(
                    "select key,value from [__key_value_storage(mesh_data)__] where key like '%/nodes' or key like '%/elements'"
                )
            }
        finally:
            db.close()
    x = np.frombuffer(blobs["nodes"], "<f8", offset=4).reshape(-1, 3)
    raw = np.frombuffer(blobs["elements"], "<i4", offset=4)
    e = raw.reshape(-1, 1 + raw[0] // 4)
    if not np.all(e[:, 0] == raw[0]) or raw[0] not in (16, 40):
        raise ValueError("Unsupported topology")
    ids, idx = np.unique(e[:, 1:5], return_inverse=True)
    materials = [
        r.find(".//WCSat/..")
        for r in ET.fromstring(xml).findall(".//PropertyData")
        if r.findtext("Name") != "Derive" and r.find(".//WCSat") is not None
    ]
    return x[ids], idx.reshape(-1, 4), materials


def curve(f):
    a = f.find("Models")[int(f.findtext("ModelType"))]

    def points(key):
        return [
            (float(n[0].text) / 9.81, max(float(n[1].text), 1e-20))
            for n in a.findall(key + "Points/one_node")
        ]

    k = points("Permeability")
    w = points("WaterContent")
    if k:
        return Tabulated(k, w if len(w) > 1 else [(0, 0.4), (100, 0.1)])
    if a.find("GardnerA") is not None:
        x = np.r_[0, np.geomspace(1e-4, 100, 180)]
        return Tabulated(
            np.c_[
                x,
                float(f.findtext("Permeability"))
                / (
                    1
                    + float(a.findtext("GardnerA")) * x ** float(a.findtext("GardnerN"))
                ),
            ],
            [(0, 0.4), (100, 0.1)],
        )
    law = VanGenuchten(
        float(a.findtext("VanGnuAlpha", "1")), float(a.findtext("VanGnuN", "2")), 0, 0.4
    )
    return law


def solve(i, folder, *, fields=False):
    """fields=True enables the diagnostic reconstructions and returns full head fields.

    Default mode deliberately preserves earlier runs for paired regression.
    """
    p, t, materials = deck(folder, i)
    if i == 13:
        # Uniform transverse geometry. Remesh the half section instead of factoring 80k heads.
        from scipy.spatial import Delaunay

        a = np.array([(x, z) for x in range(61) for z in range(51) if z <= 40 + x])
        tri = Delaunay(a).simplices
        tri = tri[np.linalg.norm(np.ptp(a[tri], axis=1), axis=1) < 2]
        m = Mesh.sweep(a, tri, [0, 1], 1)
    elif i == 19:
        a = np.arange(53)
        b = np.linspace(0, 1, 13)
        profile = np.array(
            [
                (x, z * np.interp(x, [0, 24, 28, 52], [0, 12, 12, 0]))
                for x in a
                for z in b
            ]
        )
        from scipy.spatial import Delaunay

        profile = np.unique(profile, axis=0)
        m = Mesh.sweep(profile, Delaunay(profile).simplices, [0, 5], 1)
    else:
        m = Mesh(p, t, 1)
    s = Solid(m, 1, 0.2)
    x, _, z = m.vertices.T

    def close(v, y):
        return np.isclose(v, y, atol=1e-5)

    def heads(mask, value):
        if not mask.any():
            raise ValueError("Empty hydraulic boundary")
        return dict.fromkeys(np.flatnonzero(mask), value)

    def props(x, z):
        if i == 5:
            if fields:
                return ((z >= 4) & (z <= 6)).astype(int)
            return (x > 30).astype(int)
        if i in [7, 22]:
            if fields:
                return ((z >= 0.6) & (z <= 0.7)).astype(int)
            return (z > 0.5).astype(int)
        if i == 8:
            return (z > 0.1).astype(int)
        if i == 21:
            return ((z >= 9) & (x <= 2)).astype(int)
        return np.zeros(len(x), int)

    tags = props(x, z)
    curves = [curve(f) for f in materials[: 1 + max(tags)]]
    if fields and i == 6:
        # Fig 6-2, isotropic dam, Function A (kPa converted to m).
        curves = [
            Tabulated(
                [
                    (0, 1e-7),
                    (10 / 9.81, 1e-7),
                    (100 / 9.81, 1e-10),
                    (150 / 9.81, 1e-11),
                ],
                [(0, 0.4), (100, 0.1)],
            )
        ]
    law = RetentionField(tags, curves)
    ks = np.array(
        [
            getattr(c, "ks", float(f.findtext("Permeability")))
            for c, f in zip(curves, materials)
        ]
    )
    k = ks[props(*m.points[:, [0, 2]].T)]
    face = np.zeros(len(x), bool)
    source = np.zeros(len(x))
    times = [1.0]
    steady = True
    start = None
    if i in [4, 6, 9, 11, 19, 20]:
        h, ratio, drain = {
            4: (4, 2, 21.89),
            6: (10, 2, 40),
            9: (18.5, 2.5, 99.9),
            11: (40, 1.98, 182.9),
            19: (10, 2, 40),
            20: (10, 2, 40),
        }[i]
        up = close(x, ratio * z) & (z <= h + 1e-4)
        bc = heads(up, h) | heads((x >= drain) & close(z, 0), 0)
        if i in (19, 20):
            steady = False
            times = [
                3600 * v
                for v in (
                    [1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383]
                    if i == 19
                    else [0.6, 2, 6, 20, 60, 200, 600, 2000, 6000, 19656]
                )
            ]
            start = np.interp(x, [0, 8, 40], [4, 4, 0])
    if i in [5, 10]:
        h = 10
        bc = heads(close(x, 0), 10) | heads(
            close(x, x.max()) & (z <= (4 if i == 5 else 2) + 1e-6), 4 if i == 5 else 2
        )
        if i == 10:
            face = close(x, 10) & (z > 2)
    if i in [7, 8, 22]:
        h = 0 if i == 8 else 0.3
        bc = heads(close(x, 0) & (z <= h + 1e-6), h)
        face = close(x, 0) if i == 8 else close(z, x / 2 + 0.2)
        f = m.faces[close(z[m.faces], z.max()).all(1)]
        a, b, c = m.vertices[f].transpose(1, 0, 2)
        rate = 4.4444e-5 if i == 8 else 2.1e-4
        np.add.at(
            source,
            f,
            (rate * np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6)[:, None],
        )
        if i == 22:
            steady = False
            times = [1, 2, 4.6, 10, 20, 50, 100, 208]
            start = h
    if i in [12, 13]:
        h = 50
        upper = (
            np.interp(x, [10, 25, 35, 70], [40, 40, 50, 50])
            if i == 12
            else np.minimum(40 + x, 50)
        )
        bc = heads(close(z, upper) & (x <= (35 if i == 12 else 10)), 50)
        face = close(z, 0)
    if i == 21:
        h = 11
        start = 5
        steady = False
        times = np.array([1, 10, 60, 300, 900, 2700, 5400, 11340]) * 60
        bc = heads(close(z, 10) & (x <= 2), 11) | heads(close(x, 19) & (z <= 5), 5)
    if i in (12, 13):
        start = z.copy()
    if fields:
        if i == 4:
            face = close(x, 21.9 + 1.05592543 * z)
        if i == 5:
            bc = heads(close(x, 0), 10) | heads(
                (close(x, 30) & (z <= 4.0001))
                | ((x >= 30) & close(z, 2))
                | close(x, 40),
                4,
            )
            # Only the external part of the vertical step is submerged.
            bc = {
                j: v for j, v in bc.items() if not (close(x[j], 30) and z[j] < 1.9999)
            }
        if i in (9, 11, 20):
            down = {9: 2.0, 11: 76.9 / 45, 20: 2.0}[i]
            face = close(x, x.max() - down * z)
            bc = heads(up, h) | heads(close(x, x.max()) & close(z, 0), 0)
        if i in (7, 22):
            bc = heads((close(x, 0) | face) & (z <= h + 1.0e-5), h)
        if i in (19, 20):
            # Start at steady reservoir level before the sudden rise.
            dry = heads(close(x, 2 * z) & (z <= 4.0001), 4) | heads(
                (x >= (40 if i == 19 else 51.9999)) & close(z, 0), 0
            )
            start = next(
                seepage(
                    s,
                    k,
                    law,
                    start,
                    dry,
                    [1.0],
                    face,
                    steady=True,
                    max_iter=700,
                    relaxation=0.55,
                    tol=min(ks) * 1.0e-6,
                )
            )["head"]
    if fields and i == 21:
        times = sorted(set(times) | {73 * 60, 416 * 60, 792 * 60})
    if fields and i == 22:
        times = sorted(times + [31])
    if start is None:
        start = np.interp(x, [x.min(), x.max()], [h, min(bc.values())])
    tol = max(1e-18, min(ks) * 1e-6)
    for r in seepage(
        s,
        k,
        law,
        start,
        bc,
        times,
        face,
        source=source,
        steady=steady,
        storage=9.81 * float(materials[0].findtext("MV")),
        conductivity_tangent=i in [12, 13],
        relaxation=1.0 if i in [12, 13] else 0.55,
        max_iter=700,
        tol=tol,
    ):
        if fields:
            yield m, r
            continue
        q = r["reaction"]
        active = np.flatnonzero(r["draining"])
        yield [
            i,
            len(x),
            r["time"],
            r["head"].min(),
            r["head"].max(),
            sum(q[j] for j in bc if bc[j] == h),
            z[active].max() if len(active) else 0.0,
            x[active].max() - x.min() if len(active) else 0.0,
            r["switches"],
        ]


def aquifer():
    m = Mesh.box(np.linspace(0, 100, 201), [0, 1], [0, 5], 1)
    s = Solid(m, 1, 0.2)
    x = m.vertices[:, 0]
    k, storage = 4.0, 62.4 * 0.09
    for base in [0, 5]:
        bc = dict.fromkeys(np.flatnonzero(x == 0), base + 5)
        for t, h, _ in diffusion(s, k, storage, base, bc, np.arange(1, 6001) / 10):
            if t in [1, 12, 24, 48, 72, 120, 240, 600]:
                for a in [5, 10, 20]:
                    yield [
                        base,
                        t,
                        a,
                        h[x == a].mean(),
                        base + 5 * erfc(a / np.sqrt(4 * t * k / storage)),
                    ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if sys.argv[1] == "aquifer":
        writer.writerow(["initial_ft", "hours", "x_ft", "head_ft", "Ferris_ft"])
        writer.writerows(aquifer())
    else:
        writer.writerow(
            [
                "RS3_water",
                "nodes",
                "seconds_or_static_step",
                "min_head",
                "max_head",
                "upstream_supply",
                "exit_z",
                "draining_width",
                "switches",
            ]
        )
        for i in map(int, sys.argv[2:]):
            try:
                for row in solve(i, Path(sys.argv[1])):
                    writer.writerow(row)
                    sys.stdout.flush()
            except (ValueError, ArithmeticError) as e:
                print(i, e, file=sys.stderr, flush=True)
