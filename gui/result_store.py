"""Versioned, display-only stage records. Recompute from the model for each solve."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation

from gui import stages
from gui.report_schema import TASKS, validate_capture
from gui.site_results import head_contours

FIELDS = {
    "mechanism": ("Shear strain range", ""),
    "movement": ("Trial movement", "in"),
    "settlement": ("Settlement", "in"),
    "step": ("Stage settlement", "in"),
    "lateral": ("Lateral displacement", "in"),
    "vertical": ("Vertical effective stress", "psf"),
    "horizontal": ("Horizontal effective stress", "psf"),
    "shear": ("Shear stress", "psf"),
    "plastic": ("Accumulated plastic multiplier", ""),
    "excess": ("Excess pressure", "psf"),
    "pore": ("Combined pore pressure", "psf"),
    "head": ("Hydraulic head", "ft"),
    "psi": ("Pressure head", "ft"),
}
BASIC = set(FIELDS) - {"mechanism", "movement"}
FIELDS.update(
    {
        "volume_ratio": ("Volume ratio J", ""),
        "relative_k": ("Conductivity / reference", ""),
        "saturation": ("Degree of saturation", ""),
        "hoop": ("Hoop effective stress", "psf"),
        "effective_pressure": ("Bishop weighted pore pressure", "psf"),
        "temperature": ("Temperature", "°C"),
        "vapor": ("Water vapour density", "g/m³"),
        "ice_fraction": ("Frozen fraction of water", ""),
        "pc": ("Preconsolidation pressure", "psf"),
        "crack_strain": ("Concrete plastic tension", "%"),
        "crush_strain": ("Concrete plastic compression", "%"),
        "concrete_age": ("Concrete age", "days"),
        "hardening": ("Plastic shear history", "%"),
        "compaction": ("Plastic volume compression", "%"),
        "reversals": ("Strain or stress reversals", ""),
        "void": ("Void ratio", ""),
        "creep_vertical": ("Delayed vertical strain", "%"),
        "pga": ("Peak absolute acceleration", "g"),
        "pga_secondary": ("Peak acceleration · other axis", "g"),
        "velocity": ("Velocity", "ft/s"),
    }
)
ELEMENT = {
    "mechanism",
    "crack_strain",
    "crush_strain",
    "concrete_age",
    "vertical",
    "horizontal",
    "shear",
    "plastic",
    "hoop",
    "pc",
    "void",
    "creep_vertical",
    "hardening",
    "compaction",
    "reversals",
    "relative_k",
    "volume_ratio",
}


def signatures(d):
    s = d["site"]
    # Include the complete upstream construction path and shared mesh inputs.
    token = "stage-v1"
    stations = stages.common_stations(s)
    for part in stages.sections(s):
        payload = [
            token,
            part,
            d["samples"],
            d["corrections"],
            stations,
        ]
        token = hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        yield token


def synchronize(d, archive):
    return [
        (
            archive[i]
            if i < len(archive) and archive[i].get("basis") == token
            else {"basis": token, "panels": {}}
        )
        for i, token in enumerate(signatures(d))
    ]


def array(value, shape):
    v = np.asarray(value)
    if v.shape != shape or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Invalid stored result values.")
    return v


def _validate_reduction(info):
    if not 1 <= len(info["trials"]) <= 50:
        raise ValueError("Invalid trial count.")
    for trial in info["trials"]:
        if trial["status"] not in ("flow", "equilibrium", "uncertain"):
            raise ValueError("Invalid SSR status.")
        array(
            [
                trial[k]
                for k in (
                    "factor",
                    "residual",
                    "iterations",
                    "movement",
                    "rate_ratio",
                )
            ],
            (5,),
        )
    for k in ("factor", "lower", "upper"):
        if info[k] is not None:
            array([info[k]], (1,))
    if info["factor"] is not None and not (
        info["lower"]
        and info["upper"]
        and 0 < info["lower"] < info["factor"] < info["upper"]
    ):
        raise ValueError("Invalid SSR limits.")


def _validate_actions(action):
    count = len(action["forces"])
    array(action["ends"], (2, 2))
    array(action["forces"], (count, 2))
    if "tension" in action:
        array(action["tension"], (count - 1,))
    if "toe_lb" in action:
        array([action["toe_lb"]], (1,))
    if "moments" in action:
        array(action["moments"], (count - 2,))
    if "contact" in action:
        contact = action["contact"]
        array(contact["slip_in"], (count,))
        array(contact["gap_in"], (count,))
        array(contact["tractions_psf"], (count, 2))
    if "pullout_in" in action:
        array([action["pullout_in"]], (1,))
    if not count:
        raise ValueError("Missing member actions.")


def validate_record(r):
    if type(r.get("radial", False)) is not bool:
        raise ValueError("Invalid stored geometry formulation.")
    n, m = len(r["nodes"]), len(r["cells"])
    if not 3 <= n <= 35000 or not 1 <= m <= 70000:
        raise ValueError("Invalid stored mesh size.")
    xy = array(r["nodes"], (n, 2))
    cells = array(r["cells"], (m, 3))
    if cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= n:
        raise ValueError("Invalid stored triangle.")
    tri = Triangulation(*xy.T, triangles=cells)
    tri.get_trifinder()
    fields = r["fields"]
    extra = {"mechanism", "movement"}
    if "ssr" in r:
        if set(fields) != extra | {"head", "psi"}:
            raise ValueError("Missing SSR mechanism.")
        _validate_reduction(r["ssr"])
    elif (
        set(fields) != {"head", "psi"}
        and not BASIC <= set(fields) <= set(FIELDS) - extra
    ):
        raise ValueError("Incomplete field set.")
    if "motion" in r:
        motion = r["motion"]
        if (
            type(motion["probe"]) is not int
            or not 0 <= motion["probe"] < n
            or motion["axis"] not in ("x", "y")
            or not {"pga", "velocity"} <= set(fields)
        ):
            raise ValueError("Invalid dynamic probe.")
        array(motion["trace"], (len(r["history"]) + 1, 4))
    elif "pga" in fields or "velocity" in fields:
        raise ValueError("Missing dynamic history.")
    for k, v in fields.items():
        array(v, (m if k in ELEMENT else n,))
    if not r["history"] or not all(isinstance(w, str) for w in r["warnings"]):
        raise ValueError("Invalid stage history.")
    array(r["history"], (len(r["history"]), 5))
    array([r["residual"], r["balance"]], (2,))
    for action in r["actions"].values():
        _validate_actions(action)


def _validate_panel(key, panel):
    if "review" in panel:
        validate_capture(panel["review"])
    data = panel["overlay"]
    if (
        not key.endswith("Panel")
        or not all(
            isinstance(t, str) for t in (panel["title"], panel["text"], data["label"])
        )
        or not set(data) <= {"label", "slip", "slices", "at", "profile", "samples"}
    ):
        raise ValueError("Invalid stored overlay.")
    if "at" in data:
        array(data["at"], (2,))
    for k in ("slip", "slices", "profile", "samples"):
        if k in data:
            if not data[k]:
                raise ValueError("Empty stored overlay.")
            array(data[k], (len(data[k]), 2))
    if ("slip" in data) != ("slices" in data):
        raise ValueError("Incomplete slip overlay.")


def validate_archive(d):
    records = d["results"]
    if not isinstance(records, list) or len(records) != len(d["site"]["stages"]):
        raise ValueError("Results must match construction stages.")
    for entry in records:
        if not set(entry) <= {"panels", "basis", *TASKS}:
            raise ValueError("Unknown result set.")
        for key in TASKS:
            if key in entry:
                if ("ssr" in entry[key]) != (key == "safety"):
                    raise ValueError("Misplaced SSR results.")
                validate_record(entry[key])
        for key, panel in entry["panels"].items():
            _validate_panel(key, panel)
    d["results"] = synchronize(d, records)


def flow_record(data):
    mesh, h = data["flow"]
    return {
        "nodes": mesh.xy.tolist(),
        "cells": mesh.cells.tolist(),
        "fields": {"head": h.tolist(), "psi": (h - mesh.xy[:, 1]).tolist()},
        "history": [[0, float(h.min()), float(h.max()), 0, 0]],
        "actions": {},
        "balance": data["imbalance"],
        "radial": getattr(mesh, "radial", False),
        "residual": 0,
        "warnings": (
            ["Negative pressure head in saturated flow."]
            if min(h - mesh.xy[:, 1]) < -1e-6
            else []
        ),
    }


def display(r, key):
    """Build plotting objects only for the selected map."""
    xy = np.asarray(r["nodes"])
    cells = np.asarray(r["cells"])
    tri = Triangulation(*xy.T, triangles=cells)
    values = np.asarray(r["fields"][key])
    title, unit = FIELDS[key]
    if key in ("mechanism", "movement"):
        fs = r["ssr"]["factor"]
        title = "SSR " + title + (f" · FS {fs:.3f}" if fs else " · unresolved")
    mesh = SimpleNamespace(xy=xy, cells=cells)
    if key in ELEMENT:
        find = tri.get_trifinder()

        def probe(x, y):
            idx = int(find(x, y))
            return np.ma.masked if idx < 0 else np.ma.array(values[idx])

        contours = []
    else:
        probe = LinearTriInterpolator(tri, values)
        contours = head_contours(mesh, values)
    return {
        "label": f"{title}   {values.min():.4g} to {values.max():.4g} {unit}",
        "flow": (mesh, values),
        "cellwise": key in ELEMENT,
        "probe": probe,
        "contours": contours,
        "field": key,
        "unit": unit,
        "warnings": r["warnings"],
    }


def report(entry):
    parts = []
    if "safety" in entry:
        rec = entry["safety"]
        info = rec["ssr"]

        def fmt(k):
            return "—" if info[k] is None else f"{info[k]:.4f}"

        parts.append(
            f"Mohr–Coulomb FEM · FS {fmt('factor')}   Equilibrium {fmt('lower')}   Flow {fmt('upper')}"
        )
        parts.extend(rec["warnings"])
        for level in info.get("mesh_history", []):
            fs = level["factor"]
            value = "unresolved" if fs is None else f"{fs:.4f}"
            parts.append(f"Mesh · {level['elements']} elements · FS {value}")
        parts.append(
            "Factor   State        Iter.   Residual   Peak u/H   Late rate ratio"
        )
        for t in info["trials"]:
            parts.append(
                f"{t['factor']:6.4f}   {t['status']:11}  {t['iterations']:4d}   {t['residual']:.3g}   {t['movement']:.3g}   {t['rate_ratio']:.3g}"
            )
            if "reason" in t:
                parts.append(
                    f"  {t['reason']} · yield error {t['yield_error']:.2g} · plastic participation {t['plastic_area']:.2%} · {t['extensions']} extensions"
                )
                if "acceleration" in t:
                    parts.append(
                        f"  Change in normalized movement rate {t['acceleration']:.3g} per iteration · active participation {t['active_area']:.2%} · accepted Newton steps {t['newton_steps']}"
                    )
            for name, bar in t.get("reinforcement", {}).items():
                slip = max(map(abs, bar.get("slip", [0])))
                parts.append(
                    f"  {name} · peak tension {max(bar['tension']):.4g} · peak slip {slip:.4g} ft"
                )
    for key, label in (
        ("analysis", "Coupled stage fields"),
        ("hydraulic", "Flow sequence"),
        ("quick", "Quick Darcy solve"),
    ):
        if key not in entry:
            continue
        d = entry[key]
        parts.append(f"{label}   ·   {len(d['cells'])} triangles")
        parts.extend(d["warnings"])
        unit = "ft³/day/rad" if d.get("radial") else "ft²/day"
        parts.append(
            f"Max equilibrium residual {d['residual']:.3g}   ·   Flow imbalance {d['balance']:.3g} {unit}"
        )
        parts.append(
            "Day       Head range (ft)       Max settlement (in)      Max excess (psf)"
        )
        for t, lo, hi, z, p in d["history"]:
            parts.append(
                f"{t:8g}   {lo:8.3f} – {hi:8.3f}      {z:10.5f}             {p:10.3f}"
            )
        if "motion" in d:
            motion = d["motion"]
            parts.append(
                f"Peak absolute acceleration along {motion['axis']} = {max(d['fields']['pga']):.5g} g"
            )
            headings = (
                "Incident g     Absolute g     Absolute in"
                if motion.get("incident")
                else "Base g     Absolute g     Relative in"
            )
            parts.append(f"Top node {motion['probe']}    Seconds      {headings}")
            for t, base, acc, move in motion["trace"]:
                parts.append(f"{t:12.6g} {base:12.6g} {acc:12.6g} {move:12.6g}")
        if d["actions"]:
            parts.append("Peak magnitude of member nodal force per section width")
            for name, a in d["actions"].items():
                parts.append(
                    f"{name}   {np.linalg.norm(a['forces'], axis=1).max():.3f} lb/ft"
                )
                if "tension" in a:
                    parts.append(f"  Peak tensile force {max(a['tension']):.5g} lb/ft")
                if "toe_lb" in a:
                    parts.append(f"  Toe compression {a['toe_lb']:.5g} lb per pile")
                if "moments" in a:
                    parts.append(
                        f"  Peak bending moment {max(map(abs, a['moments'])):.5g} lb ft per ft"
                    )
                if "contact" in a:
                    c = a["contact"]
                    parts.append(
                        f"  Max opening {max(c['gap_in']):.5g} in  |  Max slip {max(map(abs, c['slip_in'])):.5g} in"
                    )
                if "pullout_in" in a:
                    parts.append(f"  Pullout {a['pullout_in']:.5g} in")
    for p in entry["panels"].values():
        parts.extend(["", p["title"], p["overlay"]["label"], p["text"]])
    return "\n".join(parts) or "No stored results for this stage."
