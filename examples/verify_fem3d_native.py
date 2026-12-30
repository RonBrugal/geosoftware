"""RS3 strip load paths. Native mesh vertices and corner connectivity, regenerated midsides."""

import csv
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fem3d import Mesh, Solid


def read(folder, series, label):
    with ZipFile(
        Path(folder)
        / (series + "-Verification" + ("-10" if series == "Stress" else "") + ".zip")
    ) as z:
        (name,) = [n for n in z.namelist() if label in n and n.endswith(".rs3v3")]
        con = sqlite3.connect(":memory:")
        try:
            con.deserialize(z.read(name))
            con.execute("pragma trusted_schema=off")
            con.execute("pragma query_only=on")
            doc = ET.fromstring(
                con.execute(
                    "select __big_blob__ from __files__ where value='project'"
                ).fetchone()[0]
            )
            d = {
                k.split("/")[-1]: v
                for k, v in con.execute(
                    'select key,value from "__key_value_storage(mesh_data)__"'
                )
            }
        finally:
            con.close()
    v = np.frombuffer(d["nodes"], dtype="<f8", offset=4).reshape(-1, 3)
    e = np.frombuffer(d["elements"], dtype="<i4", offset=4)
    if e[0] not in (16, 40):
        raise ValueError("Unsupported mesh")
    cells = e.reshape(-1, e[0] // 4 + 1)
    if np.any(cells[:, 0] != e[0]):
        raise ValueError("Mixed connectivity")
    ids, t = np.unique(cells[:, 1:5], return_inverse=True)
    return Mesh(v[ids], t.reshape(-1, 4), 1 if e[0] == 16 else 2), doc


def sand(
    folder,
    steps,
    *,
    integration=None,
    midpoint=False,
    increments=None,
    corrections=1,
    state_exponent=0.0,
    full_path=False,
    control=None,
):
    m, _doc = read(folder, "Stress", "steps=" + str(steps) + ".")
    x, y, z = m.xyz.T
    fixed = np.c_[
        np.isclose(x, 0) | np.isclose(x, 1.77),
        np.isclose(y, 0) | np.isclose(y, 0.1),
        np.isclose(z, 0),
    ]
    foot = (m.points[:, 2] > 1.67) & (m.points[:, 0] < 0.1)
    top = np.isclose(z, 1.72) & (x <= 0.100001)
    area = top[m.faces].all(1)
    unit = m.traction(area, [0, 0, -144])
    if not np.isclose(unit[:, 2].sum(), -1.44):
        raise ValueError("Check loaded area")
    spec = {
        "model": "duncan",
        "K": 300,
        "Kur": 3000,
        "state_exponent": state_exponent,
        "full_path": full_path,
        "nu": 0.35,
        "n": 0.55,
        "c": 0,
        "rf": 0.83,
        "p_ref": 2115.694448,
        "phi": 35.5,
        "plastic": False,
        "elastic_E": np.where(foot, 1.0e10, 0.0),
    }
    s = Solid(m, 20000, 0.35, gamma=np.where(foot, 171.8788, 91.0), strength=spec)
    f = s.gravity()
    init = (
        91
        * (m.points[:, 2, None] - np.where(m.points[:, 0, None] < 0.1, 1.72, 3.33))
        * np.array([1, 1, 1, 0, 0, 0])
    )
    state = s.solve(f, fixed, initial=init, tol=1.0e-6)
    base = state.displacement[top, 2].mean()
    # Marker centres, RS3 Stress Verification Fig 10.2 (inches).
    refs = {
        1: [
            0.0077,
            0.0185,
            0.0305,
            0.046,
            0.0677,
            0.098,
            0.1384,
            0.1878,
            0.2452,
            0.308,
            0.38,
            0.46,
        ],
        10: [
            0.009,
            0.0193,
            0.0305,
            0.046,
            0.0677,
            0.0976,
            0.1367,
            0.1851,
            0.2425,
            0.3077,
            0.3802,
            0.4595,
        ],
    }
    if integration is not None:
        from fem3d_paths import adaptive_path

        def monitor(r):
            return 12 * (base - r.displacement[top, 2].mean())

        for i, r in enumerate(
            adaptive_path(
                s,
                fixed,
                2.5 * np.arange(1, 16),
                lambda q: {"load": f + q * unit},
                initial=state,
                monitor=monitor,
                tol=1.0e-6,
                **integration,
            )
        ):
            state = r.pop("state")
            r.update(
                graph=refs[steps][i] if i < 12 else None,
                settlement=monitor(state),
                residual=state.residual,
            )
            yield r
        return
    for i in range(15):
        q = 2.5 * (i + 1)
        if control is not None:
            from fem3d_paths import duncan_controlled

            state, n = duncan_controlled(
                s,
                state,
                fixed,
                f + (q - 2.5) * unit,
                f + q * unit,
                rtol=control,
                tol=1e-6,
                corrections=corrections,
                relaxation=0.6,
            )
            yield (
                q,
                12 * (base - state.displacement[top, 2].mean()),
                refs[steps][i] if i < 12 else None,
                state.residual,
                n,
            )
            continue
        if midpoint:
            from fem3d_paths import duncan_step

            for pressure in np.linspace(q - 2.5, q, (increments or steps) + 1)[1:]:
                state = duncan_step(
                    s,
                    state,
                    fixed,
                    f + pressure * unit,
                    tol=1.0e-6,
                    corrections=corrections,
                    relaxation=0.6,
                )
        else:
            state = s.solve(
                f + q * unit, fixed, previous=state, steps=steps, tol=1.0e-6
            )
        yield (
            q,
            12 * (base - state.displacement[top, 2].mean()),
            refs[steps][i] if i < 12 else None,
            state.residual,
        )


def ramp(
    folder,
    native=True,
    *,
    direct=False,
    diagnostics=False,
    graded=False,
    mean_dilatation=False,
    tresca=False,
    isochoric=False,
    crossed=0,
    return_steps=1,
    reflected=False,
    alternating=False,
    cubic=False,
    half_steps=False,
):
    m, doc = read(
        folder,
        "Consolidation",
        "005 (undrained conditions)" if direct else "005 (load rate)",
    )
    if not native:
        m = Mesh.box(
            np.r_[np.linspace(0, 1, 5), np.geomspace(1, 16, 8)[1:]],
            [0, 1],
            -np.r_[0, np.geomspace(0.1, 8, 11)][::-1],
            2,
        )
    if crossed and (not graded or crossed not in (1, 2)):
        raise ValueError("Use a graded strip at crossed resolution 1 or 2")
    if graded:
        if native:
            raise ValueError("Select a structured grid for graded refinement")
        xgrid = np.r_[np.linspace(0, 1, 8), 1 + np.geomspace(0.08, 15, 11)]
        zgrid = -np.r_[0, np.geomspace(0.06, 8, 15)][::-1]
        if crossed:
            # Refine both sides of the pressure discontinuity. No change
            # to the edge gauge, external drainage or pressure history.
            n = 4 + 2 * crossed
            h = 0.4 / n
            xgrid = np.r_[
                1 - np.geomspace(h, 1, n)[::-1], 1, 1 + np.geomspace(h, 15, n + 4)
            ]
            zgrid = -np.r_[0, np.geomspace(h, 8, n + 5)][::-1]
            m = Mesh.crossed(xgrid, [0, 1], zgrid, 2)
        else:
            m = Mesh.box(xgrid, [0, 1], zgrid, 2, alternating=alternating)
    if reflected:
        if not graded or crossed:
            raise ValueError("Reflection requires the graded box")
        m = Mesh.box(-xgrid[::-1], [0, 1], zgrid, 2)
        m = Mesh(m.vertices * [-1, 1, 1], m.corners, 2)
    if cubic:
        m = Mesh(m.vertices, m.corners, 2, cubic_rule=True)
    times = np.array([float(a.text) for a in doc.findall(".//Stages/Stage/Time")])
    press = np.r_[
        0, [float(a.text) for a in doc.findall(".//LoadStageFactor/MagnitudeFactor")]
    ]
    if times.shape != press.shape or not np.isclose(press[-1], 4.83):
        raise ValueError("Stage history mismatch")
    x, y, z = m.xyz.T
    fixed = np.c_[
        np.isclose(x, 0) | np.isclose(x, 16),
        np.isclose(y, 0) | np.isclose(y, 1),
        np.isclose(z, -8),
    ]
    load = m.traction((np.isclose(z, 0) & (x <= 1.00001))[m.faces].all(1), [0, 0, -1])
    if not np.isclose(load.sum(), -1):
        raise ValueError("Incorrect ramp area")
    if tresca and not direct:
        raise ValueError(
            "The zero effective mean stress reference requires sealed loading"
        )
    # Ideal incompressible plane strain, zero initial stress and zero
    # dilation imply principal effective stresses (+q,0,-q) before
    # localization. The MC shear intercept is then c' cos(phi').
    c, phi = (np.cos(np.radians(20)), 0.0) if tresca else (1.0, 20.0)
    s = Solid(
        m,
        200,
        0.3,
        mean_dilatation=mean_dilatation,
        strength={"c": c, "phi": phi, "dilation": 0.0, "tension": 1.0e6},
    )
    # Fig 5-3 filled squares, 100 settlement/B plotted across 401.08 PDF points.
    refs = dict(
        zip(
            [*np.arange(2, 29, 2), 29, 30, 31, 32, 33],
            (
                np.array(
                    [
                        125.5,
                        131.9,
                        138.3,
                        144.7,
                        151.1,
                        157.5,
                        163.9,
                        170.3,
                        176.7,
                        185.1,
                        198.3,
                        217.5,
                        245.7,
                        286.5,
                        312.9,
                        345.5,
                        387.3,
                        442.3,
                        456.5,
                    ]
                )
                + 3.4
                - 122.66
            )
            * 0.16
            / 401.08,
        )
    )
    if direct:
        # Open squares in the same figure. Direct undrained project, all stages.
        centers = np.array(
            [
                125.5,
                131.9,
                138.3,
                144.7,
                150.9,
                157.3,
                163.7,
                170.1,
                176.5,
                185.1,
                198.5,
                218.1,
                246.7,
                287.9,
                315.1,
                347.9,
                391.1,
                450.9,
                463.3,
            ]
        )
        refs = dict(zip(refs, (centers + 3.4 - 122.66) * 0.16 / 401.08))
    edge = np.isclose(x, 1) & np.isclose(z, 0)
    extra = {}
    peak = cuts = 0
    if graded:
        fixed[:, 1] = True
        # Apply the same transverse restriction to both trial spaces,
        # otherwise an antisymmetric pressure mode can have zero work.
        groups = {}
        for j, (X, Z) in enumerate(zip(x, z)):
            for k in (0, 2):
                if not fixed[j, k]:
                    groups.setdefault((round(X, 10), round(Z, 10), k), []).append(
                        3 * j + k
                    )
        pressure = {}
        for j, (X, _, Z) in enumerate(m.vertices):
            if direct or not np.isclose(Z, 0):
                pressure.setdefault((X, Z), []).append(j)
        extra = {
            "plastic_limit": 0.05,
            "ties": [v for v in groups.values() if len(v) > 1],
            "pressure_ties": list(pressure.values()),
        }

    def loading(t):
        return load * np.interp(t, times, press)

    if isochoric:
        if not direct:
            raise ValueError("Use isochoric response only with closed boundaries")
        results = s.incompressible(fixed, times[1:], loading, max_cuts=7, **extra)
    else:
        results = s.consolidate(
            fixed,
            np.zeros(len(m.vertices), bool)
            if direct
            else np.isclose(m.vertices[:, 2], 0),
            None if direct else 0.01,
            9.81,
            np.sort(np.r_[times[1:], (times[:-1] + times[1:]) / 2])
            if half_steps
            else times[1:],
            loading,
            storage=0 if direct else 1e-7,
            max_cuts=10 if half_steps else 7 if graded else 3,
            reuse_lu=native,
            return_steps=return_steps,
            **extra,
        )
    for r in results:
        peak = max(peak, r["peak_plastic_increment"])
        cuts = max(cuts, r["cut_depth"])
        i = np.argmin(abs(times - r["time"]))
        if np.isclose(times[i], r["time"]):
            if diagnostics:
                yield {
                    "pressure": press[i],
                    "settlement": -r["displacement"][edge, 2].mean(),
                    "graph": refs.get(i),
                    "peak_pressure": max(r["pressure"]),
                    "fluid": r["fluid_residual"],
                    "force": r["mechanical_residual"],
                    "outflow": r["drained_volume"],
                    **(
                        {
                            "mean": np.sum(load * r["displacement"]),
                            "center": -r["displacement"][(x == 0) & (z == 0), 2].mean(),
                            "peak_increment": peak,
                            "cut_depth": cuts,
                            "participation": r["plastic_volume_fraction"],
                            "max_plastic": max(r["plastic"]),
                        }
                        if graded
                        else {}
                    ),
                }
                peak = cuts = 0
                continue
            yield (
                press[i],
                -r["displacement"][edge, 2].mean(),
                refs.get(i),
                r.get("residual", ""),
            )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        ["model", "pressure", "settlement", "graph", "difference_pct", "residual"]
    )
    for mode in sys.argv[2:]:
        runs = (
            ramp(sys.argv[1], mode == "native")
            if mode in ("native", "box")
            else sand(sys.argv[1], int(mode))
        )
        for q, d, ref, res in runs:
            w.writerow([mode, q, d, ref, 100 * (d / ref - 1) if ref else "", res])
            sys.stdout.flush()
