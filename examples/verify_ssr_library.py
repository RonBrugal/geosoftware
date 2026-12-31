"""Repeat the Geo Freeware 2D verification inventory without consuming saved Geo predictions.

From the repository root run python -m examples.verify_ssr_library --help.
Use a clean results directory. The matched suite requires the XSLOPE Python
package on PYTHONPATH and uses only its workbook reader and mesh generator.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

from examples.audit_reversals import FLOW_JOBS
from examples.verify_reversal_projects import calculate, schedule
from fem_mesh import split
from fem_reduction import triangular_search

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "ssr_review" / "matched_reference.csv"
SUITES = (
    "matched",
    "xslope",
    "refined",
    "native",
    "projects",
    "walls",
    "sections",
    "material",
    "published",
    "confirm",
)


def matched(row, root, method="matched", **options):
    from xslope.fem import build_fem_data
    from xslope.fileio import load_slope_data
    from xslope.mesh import build_mesh_from_polygons, get_material_polygons

    src = root / "docs/verification/files/rocscience" / row["model"]
    data = load_slope_data(str(src))
    mesh = build_mesh_from_polygons(
        get_material_polygons(data), target_size=float(row["size"]), element_type="tri6"
    )
    model = build_fem_data(data, mesh)
    (mat,) = data["materials"]
    ids, cells = np.unique(model["elements"][:, :3], return_inverse=True)
    v = model["nodes"][ids, :2]
    t = cells.reshape(-1, 3)
    xy = split(v, t)[0]
    distances, perm = cKDTree(model["nodes"]).query(xy)
    x, z = xy.T
    bc = np.where(
        np.isclose(z, z.min()),
        1,
        np.where(np.isclose(x, x.min()) | np.isclose(x, x.max()), 2, 0),
    )
    params = {k: mat[k] for k in ("E", "nu", "gamma", "phi", "c")}
    if (
        mat["u"] != "none"
        or mat["psi"] != 0
        or mat["t_cut"] != mat["c"]
        or any(params[k] != float(row[k]) for k in params)
        or not np.all(model["element_types"] == 6)
        or len(t) != int(row["elements"])
        or len(xy) != len(model["nodes"])
        or len(xy) != int(row["nodes"])
        or max(distances) >= 1e-8
        or len(np.unique(perm)) != len(xy)
        or not np.array_equal(bc, model["bc_type"][perm])
        or np.any(model["bc_values"])
    ):
        raise ValueError("Changed XSLOPE inputs or mesh. Rebaseline the paired models.")
    if method == "xslope":
        from xslope.fem import solve_ssrm

        model["k0"] = None
        answer = solve_ssrm(
            model,
            F_min=0.25,
            F_max=2.5,
            tolerance=0.02,
            max_iterations=3000,
            max_iterations_ceiling=6000,
            tension_srf=False,
            capture_failure_state=False,
            fem_solver="auto",
            failure_criterion="hybrid",
        )
        if answer.get("fs_is_lower_bound") or answer.get("FS") is None:
            raise ValueError("XSLOPE returned no point estimate")
        lo, hi = answer["final_interval"]
        return {
            "factor": answer["FS"],
            "lower": lo,
            "upper": hi,
            "trials": [
                {
                    k: str(t.get(k))
                    for k in ("F", "iterations", "verdict", "exit_reason")
                }
                for t in answer["trials"]
            ],
        }
    options.setdefault("tolerance", 0.01)
    options.setdefault("iterations", 2000)
    params.update(tension=mat["t_cut"], reduce_tension=False)
    if method == "mesh":
        from fem_reduction import adaptive_search

        return adaptive_search(v, t, **params, **options)
    return triangular_search(v, t, **params, **options)


def jobs(suites):
    if "projects" in suites:
        for job in schedule():
            yield "projects", job
    with REFERENCE.open() as stream:
        for row in csv.DictReader(stream):
            for method in ("matched", "refined", "xslope"):
                if method in suites:
                    yield method, row
    if "native" in suites:
        for keys in FLOW_JOBS.values():
            for stem in keys:
                yield "native", stem
    if "confirm" in suites:
        for f in (0.96875, 0.9765625):
            yield "confirm", ("vp044c", f, 16000)
        for f in (0.96875, 0.984375, 0.9921875):
            yield "confirm", ("vp020", f, 16000)
        yield "confirm", ("xslope_acads_simple", 1.0, 6000)
    if "walls" in suites:
        for key in ("vp032a", "vp032c", *(f"vp{i:03}" for i in range(87, 95))):
            for capacity in [10.0, 11.6] if key == "vp093" else [None]:
                yield "walls", (key, capacity)
    if "sections" in suites:
        for label, mod in [
            ("nails", "reversal_nails"),
            ("bond_extended", "ssr_nails"),
            ("local", "section_flow"),
            ("band", "section_band"),
            ("seismic", "fem3d_seismic"),
            ("suction", "section_suction"),
        ]:
            yield "sections", (label, "verify_" + mod)
    if "published" in suites:
        yield "published", ("cut", "verify_reversal_cut")
        yield "published", ("ssrm", "verify_fem3d_ssrm")
        yield "published", ("seams", "verify_fem3d_localization")
    if "material" in suites:
        for label, mod in [
            ("engine", "verify_engine"),
            ("hardening", "verify_hardening"),
            ("drained", "verify_oedometer"),
            ("consolidated", "verify_oedometer"),
            ("strip", "verify_fem"),
        ]:
            yield "material", (label, mod)


def manifest(folder, output):
    records = []
    for file in sorted(folder.glob("*.xslz")):
        with ZipFile(file) as z:
            entry = next(
                (k for k in z.namelist() if k.endswith("_fem_meta.json")), None
            )
            meta = json.loads(z.read(entry)) if entry else {}
        records.append(
            (
                file.name,
                hashlib.sha256(file.read_bytes()).hexdigest(),
                meta.get("benchmark"),
                meta.get("FS"),
            )
        )
    with (output / "inputs.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(("archive", "sha256", "case", "saved_fs"))
        w.writerows(records)
    if len(records) != 132:
        raise ValueError(
            "Expected 132 benchmark files. See examples/fem3d_diagnostics/archive_links.txt"
        )


def run_one(args):
    a, job = args
    method, params = job
    raw, new = a.out / "raw", a.out / "new"
    if method in {"material", "published", "sections"}:
        label, mod = params
        cmd = [sys.executable, "-m", "examples." + mod]
        if method != "material":
            cmd.append(str(a.archives if method == "sections" else a.workbooks))
        cmd.extend(
            {
                "local": ["--local"],
                "strip": ["--problem", "strip", "--mesh", "30"],
                "seams": ["--seams-only"],
                "consolidated": ["--consolidate"],
            }.get(label, ())
        )
        ext = "jsonl" if label == "bond_extended" else "csv"
        with (raw / f"{label}.{ext}").open("w") as stream:
            subprocess.run(cmd, stdout=stream, check=True)
        return label
    if method == "projects":
        name, density, dedicated = params
        obj = calculate(a.archives / name, density, dedicated)
        if not obj.get("geo"):
            raise ValueError(f"{name} did not resolve: {obj.get('status')}")
        dst = raw / (name + ".json")
    elif method == "walls":
        from examples.verify_fem3d_split import solve
        from examples.verify_section_partitions import FACE

        stem, cap = params
        path = a.archives / (stem + "_fem.xslz")
        case, n, _, _, _, lo, hi, f, _, _, res, _ = solve(
            path,
            elastic_names=FACE if stem.startswith("vp032") else (),
            sheet_strength=cap,
            reduce_tension=False,
            tolerance=0.002,
        )
        obj = {
            "case": case,
            "archive": path.name,
            "geo": f,
            "sheet": cap,
            "lower": lo,
            "upper": hi,
            "elements": n,
            "residual": res,
        }
        dst = raw / f"wall-{case}{cap}.json"
    elif method == "confirm":
        from examples.verify_reversal_flow import section

        stem, f, limit = params
        _, v, t, kw = section(a.archives / f"{stem}.xslz")
        obj = triangular_search(
            v, t, **kw, iterations=limit, confirm_flow=True, trial_factors=[f]
        )["trials"][0]
        dst = new / (
            f"confirm-{f}.json" if stem == "vp044c" else f"high-{stem}-{f}.json"
        )
    else:
        key = case = params if method == "native" else params["case"]
        if method in {"matched", "xslope"}:
            result = matched(params, a.matched, method)
        elif method == "native":
            from examples.verify_reversal_flow import section

            case, v, t, kw = section(a.archives / (key + ".xslz"))
            result = triangular_search(
                v,
                t,
                **kw,
                iterations=6000 if key == "vp020" else 1500,
                tolerance=0.025,
                near_unity=True,
            )
        else:
            from examples.verify_fem import slope
            from gui import stages

            problem, variant = map(int, key.split("-"))
            site = slope(problem, variant, 30, True)
            site["analysis"].update(order=2, iterations=2000)
            result = stages.run(site, safety=True)[0]["ssr"]
        obj = {k: result[k] for k in ("factor", "lower", "upper", "trials")}
        obj.update(case=case, key=key)
        dst = new / f"{method}-{key}.json"
    dst.write_text(json.dumps(obj, default=float, allow_nan=False))
    return dst.name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, help="Directory of XSLOPE xslz files")
    p.add_argument("--workbooks", type=Path, help="XSLOPE source tree at ebe9870")
    p.add_argument("--matched", type=Path, help="XSLOPE source tree at d07394b")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--suite", nargs="+", choices=SUITES, default=SUITES)
    a = p.parse_args()
    for key, required in (
        ("archives", {"projects", "native", "walls", "sections", "confirm"}),
        ("workbooks", {"published"}),
        ("matched", {"matched", "xslope"}),
    ):
        if required.intersection(a.suite) and not getattr(a, key):
            p.error("--" + key + " required by selected suite")
    a.out.mkdir(parents=True, exist_ok=False)
    for sub in ("new", "raw"):
        (a.out / sub).mkdir()
    if a.archives:
        manifest(a.archives, a.out)
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        QT_QPA_PLATFORM="offscreen",
    )
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name in pool.map(run_one, ((a, j) for j in jobs(a.suite))):
            print(name, flush=True)


if __name__ == "__main__":
    main()
