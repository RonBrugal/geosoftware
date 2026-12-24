"""Construction sequence driver. All coordinates refer to the undeformed site."""

import math
from itertools import pairwise

import numpy as np
from matplotlib.tri import LinearTriInterpolator
from scipy.sparse import csr_matrix, eye, kron

from gui import cad
from gui.site_model import at, validate
from gui.site_results import section_mesh
from section_fem import Body, SoilLaw, frame, interpolation


def sections(s):
    return [
        t["state"]
        if t["state"] is not None
        else {k: v for k, v in s.items() if k not in ("name", "stages")}
        for t in s["stages"]
    ]


def transfer(old, mesh, water):
    """Nodal projection by shape functions, element state by containing triangle."""
    n = len(mesh.xy)
    state = {
        "u": np.zeros((n, 2)),
        "excess": np.zeros(n),
        "head": water.copy(),
        "stress": np.zeros((len(mesh.cells), 4)),
        "plastic": np.zeros(len(mesh.cells)),
        "members": {},
    }
    if old is None:
        return state
    prev = old["mesh"]
    for key in ("head", "excess", "u"):
        if np.array_equal(mesh.xy, prev.xy) and np.array_equal(mesh.cells, prev.cells):
            state[key] = old[key].copy()
        else:
            for a, b in zip(
                old[key].reshape(len(prev.xy), -1).T, state[key].reshape(n, -1).T
            ):
                interp = LinearTriInterpolator(prev.mesh, a)
                out = interp(*mesh.xy.T)
                b[:] = out.filled(b)
    centroids = mesh.xy[mesh.cells].mean(axis=1)
    indices = prev.mesh.get_trifinder()(*centroids.T)
    for key in ("stress", "plastic"):
        inside = indices >= 0
        state[key][inside] = old[key][indices[inside]]
    state["members"] = old["members"]
    return state


def surface_load(s, mesh):
    """Integrate vertical pressures per horizontal area and normal pond pressure."""
    loads = np.zeros_like(mesh.xy)
    conditions = list(s["conditions"])
    for key, on in s["enabled"].items():
        if on and cad.kind(key) == "strip":
            d = s[key]
            conditions.append(
                {
                    "kind": "load",
                    "left": d["x"] - d["width"] / 2,
                    "right": d["x"] + d["width"] / 2,
                    "value": d["q"],
                    "end": d["q"],
                }
            )
    for i, j in pairwise(mesh.top):
        (a, y), (b, z) = mesh.xy[[i, j]]
        slope = (z - y) / (b - a)
        for bc in conditions:
            k = bc["kind"]
            l, r = bc["left"], bc["right"]
            lo, hi = max(l, a), min(r, b)
            if lo >= hi or k not in ("load", "pond"):
                continue
            v = bc["value"]
            if k == "pond" and slope:
                edge = a + (v - y) / slope
                if slope > 0:
                    hi = min(hi, edge)
                else:
                    lo = max(lo, edge)
                if lo >= hi:
                    continue
            for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
                x = (lo + hi + (hi - lo) * xi) / 2
                if k == "pond":
                    q = 62.4 * max(0, v - y - slope * (x - a))
                    vec = np.array([slope * q, -q])
                else:
                    q = v + (bc["end"] - v) * (x - l) / (r - l)
                    vec = np.array([0, -q])
                loads[[i, j]] += (
                    np.outer([(b - x) / (b - a), (x - a) / (b - a)], vec)
                    * (hi - lo)
                    / 2
                )
    return loads.ravel()


def install(s, mesh, previous):
    """Sample soil movement along embedded members, preserving forces after activation."""
    opts = s["analysis"]
    loads = surface_load(s, mesh)
    members = {}
    for key, on in s["enabled"].items():
        k = cad.kind(key)
        if not on or k == "strip":
            continue
        obj = s[key]
        host = s[key.replace("anchor", "wall")]
        x = host["x"]
        y = at(s, s["ground"], x)
        spacing = obj.get("spacing", 1.0)
        if k == "anchor":
            angle = math.radians(obj["angle"])
            head = [x, y - 0.32 * host["height"]]
            tail = [
                x + obj["length"] * math.cos(angle),
                head[1] - obj["length"] * math.sin(angle),
            ]
        elif k == "footing":
            head = [x - obj["width"] / 2, y - obj["depth"]]
            tail = [x + obj["width"] / 2, y - obj["depth"]]
        else:
            head = [x, y]
            tail = [x, y - obj["length" if k == "pile" else "height"]]
        if not opts["interaction"] and k in ("anchor", "wall"):
            continue
        count = (
            1
            if k == "anchor"
            else max(
                4,
                min(
                    60,
                    math.ceil(
                        math.dist(head, tail) / (np.ptp(mesh.xy[:, 0]) / opts["mesh"])
                    ),
                ),
            )
        )
        if k == "wall":
            count = 25  # 0.32 L is the tieback joint.
        points = np.linspace(head, tail, count + 1)
        try:
            P = kron(interpolation(mesh, points), eye(2), format="csr")
        except ValueError as exc:
            raise ValueError(f"{cad.title(key)}. {exc}") from exc
        forces = np.zeros_like(points)
        if k == "pile":
            forces[0, 0] = obj["shear"] / spacing
        elif k == "footing":
            forces[:, 1] = -obj["q"] * obj["width"] / count
            forces[[0, -1], 1] *= 0.5
        loads += P.T @ forces.ravel()
        if not opts["interaction"]:
            continue
        e = obj["ea"] * 1000 / spacing
        i = obj.get("ei", 0) * 1000 / spacing
        K = csr_matrix(frame(points, e, i))
        start = np.zeros(2 * len(points))
        old = previous.get(key)
        if (
            old
            and np.allclose(old["ends"], [head, tail], rtol=0, atol=1e-7)
            and old["stiffness"] == (e, i)
        ):
            # Same member, possibly with a new analysis discretization.
            for j in (0, 1):
                v = old["local"][j::2]
                start[j::2] = np.interp(
                    np.linspace(0, 1, len(points)), np.linspace(0, 1, len(v)), v
                )
        members[key] = {
            "ends": [head, tail],
            "local": start,
            "P": P,
            "K": K,
            "stiffness": (e, i),
        }
    return members, loads


def hydraulics(mesh, a, heads, source, head):
    if a["flow"] == "line":
        return head, 0.0
    if not heads:
        raise ValueError("Add a fixed head under Draw or select the drawn water line.")
    kwargs = {}
    if a["flow"] == "transient":
        kwargs.update(previous=head, dt=a["days"] / a["steps"])
    r = mesh.solve(heads, source=source, **kwargs)
    return r["head"], abs(float(r.get("balance", source.sum() + r["reactions"].sum())))


def common_stations(s):
    parts = sections(s)
    return sorted(
        {x for d in parts for x in d["x"]}
        | {
            b[k]
            for d in parts
            for b in d["conditions"]
            if b["kind"] in ("head", "flux")
            for k in ("left", "right")
        }
    )


def solve_stage(s, old=None, only_flow=False, stations=(), check=None):
    a = s["analysis"]
    rich = a["flow"] in ("steady", "transient")
    mesh, heads, source = section_mesh(s, a["mesh"], rich, stations, graded=True)
    xy = mesh.xy
    water = np.interp(xy[:, 0], s["x"], s["water"])
    state = transfer(old, mesh, water)
    state["mesh"] = mesh
    if a["flow"] == "line":
        state["head"] = water
    materials = cad.palette(s)

    def prop(k):
        return np.array([m[k] for m in materials])[mesh.tags]

    fixed = np.zeros_like(xy, dtype=bool)
    fixed[mesh.base] = True
    fixed[:, 0] |= (xy[:, 0] == s["x"][0]) | (xy[:, 0] == s["x"][-1])
    law = SoilLaw(prop("E") * 1000, prop("nu"), prop("phi"), prop("c"), a["plastic"])
    residual = balance = 0.0
    initial = state["u"].copy()
    members = {}
    if not only_flow:
        members, loads = install(s, mesh, state["members"])

    def pressure():
        return np.maximum(0.0, 62.4 * (state["head"] - xy[:, 1]))

    def gravity():
        density = np.where(
            (state["head"] - xy[:, 1])[mesh.cells].mean(axis=1) > 0,
            prop("sat"),
            prop("gamma"),
        )
        g = np.zeros_like(xy)
        np.add.at(g[:, 1], mesh.cells.ravel(), np.repeat(-density * mesh.area / 3, 3))
        return g.ravel()

    def setup(p):
        drains = p <= 0
        drains[mesh.top] = True
        wet = p[mesh.cells].max(axis=1) > 0
        return Body(mesh, law, fixed, drains, prop("ss"), wet)

    if not only_flow:
        # Establish drained in-situ stresses before installing the first structures.
        p = pressure()
        body = setup(p)
        if old is None:
            _, state["stress"], _, mult, _, residual = body.increment(
                state["stress"], gravity() + body.Q @ p, state["excess"], None
            )
            state["plastic"] += mult
        base = body.internal(state["stress"]) - body.Q @ (p + state["excess"])
        for m in members.values():
            base += m["P"].T @ (m["K"] @ m["local"])
        start_load = base - gravity()
    trace = []
    for j in range(1, a["steps"] + 1):
        if check:
            check()
        if j == 1 or a["flow"] == "transient":
            state["head"], err = hydraulics(mesh, a, heads, source, state["head"])
            balance = max(balance, err)
        p = pressure()
        if not only_flow:
            body = setup(p)
            f = j / a["steps"]
            force = gravity() + start_load * (1 - f) + loads * f + body.Q @ p
            for m in members.values():
                P, K = m["P"], m["K"]
                body.members += P.T @ K @ P
                force -= P.T @ (K @ m["local"])
            dt = a["days"] / a["steps"] if a["coupled"] else None
            du, stress, dp, mult, _, err = body.increment(
                state["stress"], force, state["excess"], dt
            )
            residual = max(residual, err)
            state["stress"] = stress
            state["excess"] = dp
            state["plastic"] += mult
            state["u"] += du.reshape(-1, 2)
            for m in members.values():
                m["local"] += m["P"] @ du
        trace.append(
            [
                j * a["days"] / a["steps"],
                float(state["head"].min()),
                float(state["head"].max()),
                float(-12 * state["u"][:, 1].min()),
                float(state["excess"].max()),
            ]
        )
    state["members"] = members
    fields = {"head": state["head"], "psi": state["head"] - xy[:, 1]}
    warnings = []
    if a["flow"] == "darcy" and fields["psi"].min() < -1e-6:
        warnings.append(
            "Negative pressure head in saturated flow. Check Richards flow."
        )
    if a["flow"] == "line" and any(
        b["kind"] in ("head", "flux") for b in s["conditions"]
    ):
        warnings.append("Drawn water line selected. Flow boundaries ignored.")
    if old and not np.array_equal(old["mesh"].xy, xy):
        warnings.append(
            "Mesh changed. History was interpolated. Check transfer sensitivity."
        )
    if not only_flow:
        if any(
            on and cad.kind(key) == "wall" and s[key]["q"]
            for key, on in s["enabled"].items()
        ):
            warnings.append(
                "Wall calculator surcharge is excluded. Use an explicit surface load for FEM."
            )
        if not a["interaction"] and any(s["enabled"].values()):
            warnings.append(
                "Member stiffness off. Pile shear and footing pressure still apply."
            )
        fields.update(
            settlement=-12 * state["u"][:, 1],
            step=-12 * (state["u"] - initial)[:, 1],
            lateral=12 * state["u"][:, 0],
            excess=state["excess"],
            pore=p + state["excess"],
            vertical=-state["stress"][:, 1],
            horizontal=-state["stress"][:, 0],
            shear=state["stress"][:, 3],
            plastic=state["plastic"],
        )
        if fields["pore"].min() < -0.01:
            warnings.append(
                "Negative combined pressure. Check saturation and pressure oscillations."
            )
        if np.max(abs(state["u"])) > 0.02 * np.ptp(xy[:, 1]):
            warnings.append("Large displacement. Check small-strain validity.")
    actions = {
        key: {
            "ends": m["ends"],
            "forces": (m["K"] @ m["local"]).reshape(-1, 2).tolist(),
        }
        for key, m in members.items()
    }
    record = {
        "nodes": xy.tolist(),
        "cells": mesh.cells.tolist(),
        "fields": {k: v.tolist() for k, v in fields.items()},
        "history": trace,
        "actions": actions,
        "balance": balance,
        "residual": float(residual),
        "warnings": warnings,
    }
    return state, record


def run(s, only_flow=False, progress=None):
    """Recompute the entire prefix. Never seed a solve with a stored display field."""
    validate(s)
    state = None
    results = []
    stations = common_stations(s)
    for i, d in enumerate(sections(s)[: cad.stage_index(s) + 1]):
        if progress:
            progress(i)
        try:
            state, record = solve_stage(
                d,
                state,
                only_flow,
                stations,
                (lambda i=i: progress(i)) if progress else None,
            )
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            raise ValueError(f"Stage {i + 1} · {exc}") from exc
        results.append(record)
    return results
