"""Associated T6 global strength reduction on XSLOPE split-node archives."""

import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from examples.verify_fem3d_xslope import elastic_partition
from fem3d_capacity import section_links
from fem3d_limit import reduction, section, solve_cones


def rows(w, k):
    return {r[0]: r for r in w[k].values if isinstance(r[0], int) and r[2] is not None}


def solve(
    file,
    *,
    elastic_names=(),
    reduce_tension=True,
    sheet_strength=None,
    davis=False,
    tolerance=0.01,
):
    """Optional sheet limit in force per sheet, prior to spacing adjustment.

    Preserve independent end tie capacities, with tension also limited by the
    sheet itself. The joint strengths and facing construction remain unchanged.
    """
    if sheet_strength is not None and (
        not np.isfinite(sheet_strength) or sheet_strength <= 0
    ):
        raise ValueError("Positive sheet strength required")
    with ZipFile(file) as z:
        m = json.loads(z.read(file.stem + "_mesh.json"))
        meta = json.loads(z.read(file.stem + "_fem_meta.json"))
        w = load_workbook(
            io.BytesIO(z.read(next(k for k in z.namelist() if k.endswith(".xlsx")))),
            read_only=True,
            data_only=True,
        )
    nodes = np.array(m["nodes"])[:, :2]
    cells = np.array(m["elements"])[:, :6]
    if set(m["element_types"]) != {6}:
        raise ValueError("Need T6 triangles")
    _, pts, B, H, wt = section(nodes, cells[:, :3], connectivity=cells)
    materials = {
        r[0]: r for r in w["mat"].iter_rows(min_row=11, max_row=50, values_only=True)
    }
    mat = [materials[i] for i in m["element_materials"]]
    if any(
        r[4] not in ("elastic", "mc") or r[14] not in ("none", "piezo") for r in mat
    ):
        raise ValueError("Requires dry MC or elastic")
    gamma, c, phi, cut = np.repeat(
        np.array([[r[j] or 0 for j in (2, 5, 6, 11)] for r in mat], float).T, 3, axis=1
    )
    elastic = elastic_partition(mat, elastic_names)
    pore = np.zeros(len(wt))
    if any(r[14] == "piezo" for r in mat):
        w["piezo"].reset_dimensions()
        line = np.array(
            [
                r[:2]
                for r in w["piezo"].iter_rows(min_row=4, values_only=True)
                if isinstance(r[0], (float, int)) and isinstance(r[1], (float, int))
            ]
        )
        if np.any(np.diff(line[:, 0]) < 0):
            raise ValueError("Nonmonotone piezometric surface")
        pore = (
            np.repeat([r[14] == "piezo" for r in mat], 3)
            * float(w["main"]["D10"].value)
            * np.maximum(0, np.interp(pts[:, 0], *line.T) - pts[:, 1])
        )
        # Uniform water level inside and outside RS2-53. The boundary pressure
        # cancels the pore term on all submerged faces, including split faces.
        # Integrating the pressure gradient gives submerged body weight.
        if not np.allclose(line[:, 1], line[0, 1]) or any(
            r[14] != "piezo" for r in mat
        ):
            raise ValueError("Require a common horizontal water level")
        gamma = gamma - (pore > 0) * float(w["main"]["D10"].value)
        pore[:] = 0
    bars = rows(w, "reinforce")
    planes = rows(w, "joints")
    cables = []
    axes = {}
    for (a, b, k), i in zip(m["elements_1d"], m["element_materials_1d"]):
        if i > len(bars):
            continue
        r = bars[i]
        strength = r[9] if sheet_strength is None else sheet_strength
        cap = strength / (r[16] or 1.0)
        if r[6] != "Geosynthetic":
            raise ValueError("Check reinforcement type")
        cables.extend([(a, k, cap), (k, b, cap)])
        axes[i] = (nodes[b] - nodes[a]) / np.linalg.norm(nodes[b] - nodes[a])
    ties = []
    for r in m["ties"]:
        line = r["line"]
        capacity = r["capacity"]
        if sheet_strength is not None:
            capacity = min(capacity, sheet_strength / (bars[line][16] or 1.0))
        ties.append((r["bar_node"], r["soil_node"], axes[line], capacity))
    joints = []
    for conn, i, side in zip(
        m["elements_joint"], m["element_materials_joint"], m["element_side_joint"]
    ):
        a, b, k, *_ = conn
        d = nodes[b] - nodes[a]
        L = np.linalg.norm(d)
        if side == 2:
            r = planes[i - len(bars)]
            co, ang, red = r[6], r[7], r[14]
        else:
            r = bars[i]
            co, ang, red = r[12], r[13], r[23]
        for u, v, weight in zip(conn[:3], conn[3:], (1, 1, 4)):
            if u != v:
                joints.append(
                    (
                        u,
                        v,
                        d / L,
                        L * weight / 6,
                        co or 0,
                        np.tan(np.radians(ang or 0)),
                        str(red).lower() != "no",
                    )
                )
    x, y = nodes.T
    bot = np.isclose(y, y.min())
    free = np.c_[~(bot | np.isclose(x, x.min()) | np.isclose(x, x.max())), ~bot].ravel()
    g = H.T @ (wt * gamma)
    kh, kv = [w["main"][key].value or 0 for key in ("D13", "D14")]
    load = np.c_[kh * g, -(1 + kv) * g]
    surface = [
        r[1:4]
        for r in w["dloads"].iter_rows(min_row=7, values_only=True)
        if isinstance(r[1], (float, int))
    ]
    if surface:
        (x1, y1, q1), (x2, y2, q2) = surface
        if y1 != y2 or q1 != q2 or x1 >= x2:
            raise ValueError("Expected horizontal uniform surcharge")
        width = 0.0
        for a, b, k in (
            [i, j, l]
            for row in cells
            for i, j, l in (row[[0, 1, 3]], row[[1, 2, 4]], row[[2, 0, 5]])
        ):
            if not (np.isclose(y[a], y1) and np.isclose(y[b], y1)):
                continue
            lo = max(min(x[a], x[b]), x1)
            hi = min(max(x[a], x[b]), x2)
            if hi <= lo:
                continue
            width += hi - lo
            for z in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
                t = ((lo + hi + z * (hi - lo)) / 2 - x[a]) / (x[b] - x[a])
                load[[a, b, k], 1] -= (
                    q1
                    * (hi - lo)
                    / 2
                    * np.array(
                        [(1 - t) * (1 - 2 * t), t * (2 * t - 1), 4 * t * (1 - t)]
                    )
                )
        if not np.isclose(width, x2 - x1):
            raise ValueError("Surcharge coverage mismatch")
    load = load.ravel()[free]
    shear = np.tan(np.radians(phi))

    dilation = np.repeat([r[10] or 0.0 for r in mat], 3)

    def check(F):
        if davis:
            from fem3d_limit import equivalent_associated

            intercept, angle = equivalent_associated(c, phi, dilation, F)
        else:
            intercept, angle = c / F, np.degrees(np.arctan(shear / F))
        G, C, b = section_links(nodes, cables, joints, ties, F)
        r = solve_cones(
            B[:, free],
            wt,
            intercept / 100,
            angle,
            0 * load,
            load / 100,
            pressure=pore / 100,
            tension=cut / (100 * (F if reduce_tension else 1.0)),
            elastic=elastic if elastic.any() else None,
            reserve=True,
            interaction=(G[free], C, b / 100),
        )
        return dict(r, reserve=r["multiplier"])

    out = reduction(check, tol=tolerance, expand=True)
    fs = (out["lower"] + out["upper"]) / 2
    ref = meta["FS"]
    return [
        meta["benchmark"],
        len(cells),
        len(cables),
        len(joints),
        len(ties),
        out["lower"],
        out["upper"],
        fs,
        ref,
        100 * (fs / ref - 1),
        out["stable"]["residual"],
        "",
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "archive",
            "case",
            "triangles",
            "segments",
            "pairs",
            "ties",
            "lower",
            "upper",
            "geo",
            "saved",
            "difference_pct",
            "residual",
            "error",
        ]
    )
    for r in csv.DictReader(
        (Path(__file__).parent / "fem3d_check/interfaces.csv").open()
    ):
        name = r["archive"]
        try:
            w.writerow([name, *solve(Path(sys.argv[1]) / name)])
        except (ArithmeticError, ValueError, KeyError) as exc:
            w.writerow([name, r["case"], *[""] * 10, str(exc)])
        sys.stdout.flush()
