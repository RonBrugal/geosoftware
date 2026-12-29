"""XSLOPE RS2-68. Full-strength horizontal capacity on the archived triangle topology."""

import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fem3d_limit import section, solve_cones


def critical(folder, letter):
    with ZipFile(folder / f"rs2_68{letter}.xslz") as f:
        data = json.loads(f.read(f"rs2_68{letter}_mesh.json"))
    ids, tri = np.unique(np.asarray(data["elements"])[:, :3], return_inverse=True)
    tri = tri.reshape(-1, 3)
    v = np.asarray(data["nodes"])[ids]
    nodes, pts, B, H, w = section(v, tri)
    x, z = nodes.T
    fixed = np.isclose(x, x.min()) | np.isclose(x, x.max()) | np.isclose(z, z.min())
    free = np.repeat(~fixed, 2)
    props = np.array(
        [(4, 30, 17), (25, 15, 19), (15, 45, 19)] if letter == "c" else [(25, 30, 20)]
    )
    c, phi, g = props[np.repeat(data["element_materials"], 3) - 1].T
    pressure = np.zeros_like(w)
    if letter == "a":
        edges, count = np.unique(
            np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
            axis=0,
            return_counts=True,
        )
        edge = v[edges[count == 1]]
        edge = edge[
            (edge[:, :, 1].max(1) > z.min() + 1e-6)
            & (np.ptp(edge[:, :, 0], axis=1) > 1e-6)
        ].reshape(-1, 2)
        top = edge[edge[:, 0].argsort()]
        pressure = 0.5 * g * np.maximum(0, np.interp(pts[:, 0], *top.T) - pts[:, 1])
    force = H.T @ (w * g)
    vertical = np.c_[0 * force, -force].ravel()[free]
    horiz = np.c_[-force, 0 * force].ravel()[free]
    scale = max(g) * np.ptp(z)
    length = np.ptp(x)
    result = solve_cones(
        B[:, free],
        w / length,
        c / scale,
        phi,
        vertical / (length * scale),
        horiz / (length * scale),
        pressure / scale,
        tension=c / scale,
    )
    return len(tri), result["multiplier"], result["residual"]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["case", "elements", "kc", "xslope", "rs2", "difference_pct", "residual"]
    )
    for k, ref, vendor in zip("abc", [0.123, 0.403, 0.152], [0.125, 0.413, 0.161]):
        try:
            n, kc, res = critical(Path(sys.argv[1]), k)
        except ArithmeticError as error:
            print(k, error, file=sys.stderr)
            continue
        writer.writerow(["RS2-68" + k, n, kc, ref, vendor, 100 * (kc / ref - 1), res])
        sys.stdout.flush()
