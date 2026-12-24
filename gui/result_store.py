"""Versioned, display-only stage records. Recompute from the model for each solve."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation

from gui import stages
from gui.site_results import head_contours

FIELDS = {
    "settlement": ("Settlement", "in"),
    "step": ("Stage settlement", "in"),
    "lateral": ("Lateral displacement", "in"),
    "vertical": ("Vertical effective stress", "psf"),
    "horizontal": ("Horizontal effective stress", "psf"),
    "shear": ("Shear stress", "psf"),
    "plastic": ("Accumulated plastic multiplier", ""),
    "excess": ("Excess pressure", "psf"),
    "pore": ("Combined pore pressure", "psf"),
    "head": ("Background head", "ft"),
    "psi": ("Pressure head", "ft"),
}
ELEMENT = {"vertical", "horizontal", "shear", "plastic"}


def signatures(d):
    s = d["site"]
    # Include the complete upstream construction path and shared mesh inputs.
    token = "stage-v1"
    for part in stages.sections(s):
        payload = [
            token,
            part,
            d["samples"],
            d["corrections"],
            stages.common_stations(s),
        ]
        token = hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        yield token


def synchronize(d, archive):
    return [
        archive[i]
        if i < len(archive) and archive[i].get("basis") == token
        else {"basis": token, "panels": {}}
        for i, token in enumerate(signatures(d))
    ]


def array(value, shape):
    v = np.asarray(value)
    if v.shape != shape or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Invalid stored result values.")
    return v


def validate_record(r):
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
    if set(fields) not in (set(FIELDS), {"head", "psi"}):
        raise ValueError("Incomplete field set.")
    for k, v in fields.items():
        array(v, (m if k in ELEMENT else n,))
    if not r["history"] or not all(isinstance(w, str) for w in r["warnings"]):
        raise ValueError("Invalid stage history.")
    array(r["history"], (len(r["history"]), 5))
    array([r["residual"], r["balance"]], (2,))
    for a in r["actions"].values():
        array(a["ends"], (2, 2))
        array(a["forces"], (len(a["forces"]), 2))
        if not a["forces"]:
            raise ValueError("Missing member actions.")


def validate_archive(d):
    records = d["results"]
    if not isinstance(records, list) or len(records) != len(d["site"]["stages"]):
        raise ValueError("Results must match construction stages.")
    for entry in records:
        if not set(entry) <= {"panels", "basis", "analysis", "hydraulic", "quick"}:
            raise ValueError("Unknown result set.")
        for key in ("analysis", "hydraulic", "quick"):
            if key in entry:
                validate_record(entry[key])
        for key, panel in entry["panels"].items():
            data = panel["overlay"]
            if (
                not key.endswith("Panel")
                or not all(
                    isinstance(t, str)
                    for t in (panel["title"], panel["text"], data["label"])
                )
                or not set(data)
                <= {"label", "slip", "slices", "at", "profile", "samples"}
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
        "residual": 0,
        "warnings": ["Negative pressure head in saturated flow."]
        if min(h - mesh.xy[:, 1]) < -1e-6
        else [],
    }


def display(r, key):
    """Build plotting objects only for the selected map."""
    xy = np.asarray(r["nodes"])
    cells = np.asarray(r["cells"])
    tri = Triangulation(*xy.T, triangles=cells)
    values = np.asarray(r["fields"][key])
    title, unit = FIELDS[key]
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
        parts.append(
            f"Max equilibrium residual {d['residual']:.3g}   ·   Flow imbalance {d['balance']:.3g} ft²/day"
        )
        parts.append(
            "Day       Head range (ft)       Max settlement (in)      Max excess (psf)"
        )
        for t, lo, hi, z, p in d["history"]:
            parts.append(
                f"{t:8g}   {lo:8.3f} – {hi:8.3f}      {z:10.5f}             {p:10.3f}"
            )
        if d["actions"]:
            parts.append("Peak magnitude of member nodal force per section width")
            for name, a in d["actions"].items():
                parts.append(
                    f"{name}   {np.linalg.norm(a['forces'], axis=1).max():.3f} lb/ft"
                )
    for p in entry["panels"].values():
        parts.extend(["", p["title"], p["overlay"]["label"], p["text"]])
    return "\n".join(parts) or "No stored results for this stage."
