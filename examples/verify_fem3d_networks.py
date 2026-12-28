"""Elastic joint mobilization on RS3 model meshes. Does not predict global SRF."""

import csv
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fem3d import Mesh, Solid
from fem3d_paths import joint_stiffness, split_network


def read(folder, i):
    with ZipFile(folder / f"RS3-Joint-Verification-{i:02}.zip") as z:
        db = sqlite3.connect(":memory:")
        try:
            db.deserialize(
                z.read(next(x for x in z.namelist() if x.endswith(".rs3v3")))
            )
            db.execute("pragma trusted_schema=OFF")
            db.execute("pragma query_only=ON")
            props = ET.fromstring(
                db.execute(
                    "select __big_blob__ from __files__ where value='project'"
                ).fetchone()[0]
            ).findall(".//PropertyData")
            b = {
                k.split("/")[-1]: v
                for k, v in db.execute(
                    "select key,value from [__key_value_storage(mesh_data)__]"
                )
            }
        finally:
            db.close()
    x = np.frombuffer(b["nodes"], "<f8", offset=4).reshape(-1, 3)
    e = np.frombuffer(b["elements"], "<i4", offset=4).reshape(-1, 11)[:, 1:5]
    v = b["face_id_2_face_node_ids"]
    off = 4
    fs = []
    for _ in range(int.from_bytes(v[:4], "little")):
        size = int.from_bytes(v[off + 44 : off + 48], "little")
        off += 48
        fs.append(
            np.frombuffer(v, "<i4", count=size // 4, offset=off).reshape(-1, 7)[:, 1:4]
        )
        off += size
    faces = np.unique(np.sort(np.vstack(fs), axis=1), axis=0)
    ids, index = np.unique(e, return_inverse=True)
    mesh = Mesh(x[ids], index.reshape(-1, 4), 1)
    boundary = set(map(tuple, np.sort(mesh.faces, axis=1)))
    f = np.searchsorted(ids, faces)
    if not np.array_equal(ids[f], faces):
        raise ValueError("Noncorner joint node")
    interior = np.array([row for row in f if tuple(row) not in boundary])
    mat = next(
        p
        for p in props
        if p.get("ValueType") == "Material Property" and p.findtext("Name") != "Derive"
    )
    joint = next(p for p in props if p.get("ValueType") == "Interface Property")
    param = [
        float(p.findtext(".//" + key))
        for p, keys in [
            (mat, ["YoungsModulus", "PoissonsRatio"]),
            (
                joint,
                [
                    "NormalStiffness",
                    "ShearStiffness",
                    "PeakCohesion",
                    "PeakFrictionAngle",
                ],
            ),
        ]
        for key in keys
    ]
    return mesh, interior, param


def run(folder, i):
    mesh, faces, params = read(folder, i)
    m, a, b = split_network(mesh, faces)
    E, nu, kn, kt, c, phi = params
    gamma = {7: 25, 13: 25.506, 14: 19.62, 15: 19.62, 16: 27}.get(i, 26.1)
    s = Solid(m, E, nu, gamma=gamma / 1000)
    s.barK, traction = joint_stiffness(m, a, b, kn, kt)
    x, y, z = m.xyz.T
    fixed = np.zeros_like(m.xyz, bool)
    fixed[np.isclose(z, z.min(), atol=1e-6)] = True
    for j, u in enumerate([x, y]):
        fixed[:, j] |= np.isclose(u, u.min(), atol=1e-6) | np.isclose(
            u, u.max(), atol=1e-6
        )
    r = s.solve(s.gravity(), fixed)
    normal, shear = traction(r.displacement)
    exceeds = shear > c + np.maximum(0, -normal) * np.tan(np.radians(phi))
    return [
        i,
        len(m.xyz),
        len(a),
        *params,
        np.linalg.norm(r.displacement, axis=1).max(),
        shear.max(),
        exceeds.mean(),
        r.residual,
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "nodes",
            "interfaces",
            "E_MPa",
            "nu",
            "kn",
            "kt",
            "c_MPa",
            "phi",
            "max_u_m",
            "max_shear_MPa",
            "fraction_above_peak",
            "residual",
        ]
    )
    for j in range(7, 17):
        try:
            w.writerow(run(Path(sys.argv[1]), j))
        except (ArithmeticError, ValueError) as e:
            print(j, e, file=sys.stderr)
        sys.stdout.flush()
