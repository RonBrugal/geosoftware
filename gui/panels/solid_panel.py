"""Sweep the selected site stage into a finite-width solid."""

import numpy as np

from fem3d import Solid
from fem3d_mesh import Mesh
from gui import cad
from gui.panels.base_panel import BasePanel
from gui.site_model import initial_site
from gui.site_results import section_mesh
from gui.widgets import Field


def inputs(site):
    key = cad.target(site, "footing")
    if not site["enabled"][key]:
        key = next(
            (k for k, on in site["enabled"].items() if on and cad.kind(k) == "strip"),
            None,
        )
    span = site["x"][-1] - site["x"][0]
    patch = (
        site[key] if key else {"x": site["x"][0] + span / 2, "width": span / 5, "q": 0}
    )
    length = patch.get("length", patch["width"])
    return (
        {
            "cx": patch["x"],
            "cy": 0.0,
            "width3": patch["width"],
            "length3": length,
            "q3": patch["q"],
            "extent": max(span / 2, 4 * length),
        },
        (cad.title(key) if key else "Unloaded patch")
        + " at grade. Section swept along Y. Check length and boundaries. Other structures and stage history excluded.",
    )


def volume_mesh(site, v):
    x, w, y, l, span = [v[k] for k in ("cx", "width3", "cy", "length3", "extent")]
    left, right = x - w / 2, x + w / 2
    front, back = y - l / 2, y + l / 2
    if not (
        site["x"][0] <= left < right <= site["x"][-1]
        and -span / 2 <= front < back <= span / 2
    ):
        raise ValueError("Keep the pressure patch inside the section and model width.")
    sec, _, _ = section_mesh(site, v["density3"], stations=[left, x, right])
    ys = np.unique(
        np.r_[np.linspace(-span / 2, span / 2, v["rows3"] + 1), front, y, back]
    )
    if np.min(np.diff(ys)) < 1e-6:
        raise ValueError("Align nearly coincident transverse mesh stations.")
    if len(sec.cells) * 3 * (len(ys) - 1) > (2900 if v["order3"] == 2 else 18000):
        raise ValueError(
            "Reduce section or transverse divisions for the desktop solver."
        )
    mesh = Mesh.sweep(sec.xy, sec.cells, ys, v["order3"])
    return mesh, sec, ys, (left, right, front, back)


def run_volume(site, v):
    mesh, sec, ys, (left, right, front, back) = volume_mesh(site, v)
    w, l = v["width3"], v["length3"]
    if v["mode3"] == "elastic" and v.get("component3") == "p":
        raise ValueError("Select gravity or consolidation for pore pressure.")
    if v["mode3"] == "biot" and v["order3"] != 2:
        raise ValueError("Select 10-node elements for coupled consolidation.")
    if v["mode3"] != "gravity" and v["q3"] == 0:
        raise ValueError("Specify a nonzero pressure or choose self-weight.")
    mats = cad.palette(site)

    def prop(name):
        return np.array([d[name] for d in mats])[sec.tags[mesh.parent]]

    X, Y, Z = mesh.xyz.T
    tx = site["x"]
    ground = np.interp(X, tx, site["ground"])
    base = np.interp(X, tx, site["layers"][-1]["bottom"])
    close = lambda a, b: np.isclose(a, b, rtol=0, atol=1e-7)
    top = close(Z, ground)
    fixed = np.zeros_like(mesh.xyz, bool)
    fixed[close(Z, base)] = True
    fixed[close(X, tx[0]) | close(X, tx[-1]), 0] = True
    fixed[close(Y, ys[0]) | close(Y, ys[-1]), 1] = True
    centers = mesh.vertices[mesh.corners].mean(1)
    a, _b, h = centers.T
    depth = np.interp(a, tx, site["ground"]) - h
    wet = h < np.interp(a, tx, site["water"])
    law = None
    if v["mode3"] == "mc":
        law = {
            "phi": prop("phi"),
            "c": prop("c") + depth * prop("c_grad"),
            "dilation": prop("dilation"),
            "tension": prop("tension"),
        }
    solid = Solid(
        mesh,
        1000 * (prop("E") + depth * prop("E_grad")),
        prop("nu"),
        gamma=np.where(wet, prop("sat"), prop("gamma")),
        biot=prop("biot"),
        strength=law,
    )
    u, t, _ = mesh.vertices[mesh.faces].mean(1).T
    mask = top[mesh.faces].all(1) & (u > left) & (u < right) & (t > front) & (t < back)
    load = mesh.traction(mask, [0, 0, -v["q3"]], projected=True)
    if not np.isclose(-load[:, 2].sum(), w * l * v["q3"]):
        raise ArithmeticError("Surface load integration mismatch.")
    ids = np.unique(mesh.face_nodes(mesh.faces[mask]))
    ties = []
    if v["platen"]:
        if v["mode3"] == "biot" or np.ptp(Z[ids]) > 1e-6:
            raise ValueError("A rigid platen requires level grade and static analysis.")
        ties = [3 * ids + 2]
    pressure = None
    notes = []
    if v["mode3"] == "biot":
        if np.any(prop("k_angle") != 0):
            raise ValueError("Use axis-aligned permeability in the 3D panel.")
        k = prop("k")
        steps = v["increments"]
        for state in solid.consolidate(
            fixed,
            top[: len(mesh.vertices)],
            np.column_stack((k, k, k * prop("ky_ratio"))),
            62.4,
            np.linspace(v["days"] / steps, v["days"], steps),
            load,
            storage=prop("ss") / 62.4,
        ):
            pass
        disp = state["displacement"]
        reaction = state["reaction"]
        stress = np.einsum("qij,qj->qi", solid.D, solid.strain(disp))
        pressure = state["pressure"]
        notes.append(
            f"Saturated throughout • top drained • {v['days']:g} days • peak excess pressure {pressure.max():,.2f} psf"
        )
        if pressure.min() < -1e-6:
            notes.append(
                "Negative excess pressure. Check drainage, time step and mesh."
            )
    else:
        if v["mode3"] in ("gravity", "mc"):
            weight = solid.gravity()
            pressure = (
                62.4
                * np.maximum(0, np.interp(X, tx, site["water"]) - Z)[
                    : len(mesh.vertices)
                ]
            )
            if v["mode3"] == "mc":
                state = solid.solve(
                    weight, fixed, pressure=pressure, steps=v["increments"]
                )
                origin = state.displacement
                state = solid.solve(
                    weight + load,
                    fixed,
                    previous=state,
                    ties=ties,
                    steps=v["increments"],
                )
                load = weight + load
                notes.append(
                    f"MC loading after gravity • {np.count_nonzero(state.plastic)} yielded integration points"
                )
            else:
                load = weight + load
                state = solid.solve(load, fixed, pressure=pressure, ties=ties)
                origin = 0
                notes.append(
                    "Total elastic movement from stress-free state including weight and hydrostatic pressure."
                )
        else:
            state = solid.solve(load, fixed, ties=ties)
            origin = 0
            notes.append(
                "Drained elastic load increment only. No gravity or initial pore pressure."
            )
        disp = state.displacement - origin
        reaction = state.reaction
        stress = state.effective
        notes.append(f"Relative force residual {state.residual:.2e}")
    peak = np.argmin(np.where(top, disp[:, 2], np.inf))
    settlement = -disp[peak, 2] * 12
    if ties:
        notes.append(
            f"Rigid platen movement {-12 * disp[ids, 2].mean():.5f} in • no rotation or separation"
        )
    lines = [
        f"Peak downward surface movement   {settlement:.5f} in    at X {X[peak]:.2f}, Y {Y[peak]:.2f} ft",
        f"Vertical load {-load[:, 2].sum() / 1000:,.3f} kip   •   support reaction {reaction[:, 2].sum() / 1000:,.3f} kip",
        f"{len(mesh.cells):,} tetrahedra   •   {len(mesh.xyz):,} nodes   •   {mesh.ndof:,} displacement DOFs",
        *notes,
        "One surface patch. Check mesh density and model extent. No embedded structures or historical stages.",
    ]
    return {
        "mesh": mesh,
        "disp": disp,
        "pressure": pressure,
        "stress": stress.reshape(solid.n, solid.q, 6).mean(1),
        "peak": peak,
        "settlement": settlement,
    }, lines


class SolidPanel(BasePanel):
    title = "3D FEM · Solid deformation"
    site = None

    def preview(self, canvas):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        from gui.site_model import COLORS

        mesh, sec, _, bounds = volume_mesh(self.site, self.form.values())
        fig = canvas.figure
        fig.clear()
        ax = fig.add_subplot(111, projection="3d")
        xyz = mesh.vertices[mesh.faces]
        palette = cad.palette(self.site)
        colors = np.array([COLORS[p["color"]] for p in palette])[
            sec.tags[mesh.parent[mesh.owner]]
        ]
        left, right, front, back = bounds
        x, y, _ = xyz.mean(axis=1).T
        top = np.isclose(
            mesh.vertices[:, 2],
            np.interp(mesh.vertices[:, 0], self.site["x"], self.site["ground"]),
        )
        patch = (
            top[mesh.faces].all(1) & (x > left) & (x < right) & (y > front) & (y < back)
        )
        colors[patch] = "#dd6439"
        ax.add_collection3d(
            Poly3DCollection(
                xyz, facecolors=colors, edgecolors="#263e5270", linewidths=0.4
            )
        )
        ax.auto_scale_xyz(*mesh.vertices.T)
        ax.set_box_aspect(np.ptp(mesh.vertices, axis=0))
        ax.set(xlabel="Station (ft)", ylabel="Y (ft)", zlabel="Elevation (ft)")
        ax.view_init(24, -62)
        canvas.refresh()
        return len(mesh.cells)

    def fields(self):
        return [
            Field(
                "mode3",
                "Calculation",
                kind="choice",
                choices=[
                    ("Elastic load increment", "elastic"),
                    ("Gravity + patch", "gravity"),
                    ("Mohr–Coulomb after gravity", "mc"),
                    ("Saturated consolidation", "biot"),
                ],
            ),
            Field(
                "platen",
                "Load transfer",
                kind="choice",
                choices=[("Flexible pressure", False), ("Rigid • no rotation", True)],
            ),
            Field("extent", "Model width Y", 60, "ft", minimum=0.01),
            Field("cx", "Load center X", 72, "ft", minimum=-1e5),
            Field("cy", "Load center Y", 0, "ft", minimum=-1e5),
            Field("width3", "Loaded width X", 10, "ft", minimum=0.01),
            Field("length3", "Loaded length Y", 10, "ft", minimum=0.01),
            Field("q3", "Downward pressure", 350, "psf"),
            Field(
                "order3",
                "Tetrahedron",
                kind="choice",
                choices=[("10 nodes · quadratic", 2), ("4 nodes · linear", 1)],
            ),
            Field(
                "density3", "Section divisions", 8, kind="int", minimum=4, maximum=40
            ),
            Field(
                "rows3", "Transverse divisions", 4, kind="int", minimum=2, maximum=24
            ),
            Field(
                "increments",
                "Load or time steps",
                10,
                kind="int",
                minimum=1,
                maximum=200,
            ),
            Field("days", "Consolidation time", 30, "days", minimum=0.001),
            Field(
                "component3",
                "Contours",
                kind="choice",
                choices=[
                    ("Vertical movement", "z"),
                    ("Total movement magnitude", "m"),
                    ("Vertical effective stress", "s"),
                    ("Pore pressure", "p"),
                ],
            ),
            Field(
                "cut3",
                "Display",
                kind="choice",
                choices=[("Exterior", False), ("Section at patch center", True)],
            ),
            Field("scale3", "Deformation scale", 1, "×", maximum=10000),
        ]

    def compute(self, v):
        return run_volume(self.site or initial_site(), v)

    def draw(self, ax, v, ctx):
        from matplotlib import colormaps, colors
        from matplotlib.cm import ScalarMappable
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        m = ctx["mesh"]
        fig = ax.figure
        ax.remove()
        ax = fig.add_subplot(111, projection="3d")
        faces, owners = m.faces, m.owner
        if v["cut3"]:
            faces, owners = m.skin(m.vertices[m.corners, 1].mean(1) > v["cy"])
        ids = m.face_nodes(faces)
        if m.order == 2:
            ids = ids[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2], [3, 5, 4]]].reshape(-1, 3)
            owners = np.repeat(owners, 4)
        disp = ctx["disp"]
        key = v["component3"]
        if key == "s":
            values = -ctx["stress"][owners, 2]
            label = "Vertical effective compression (psf)"
        elif key == "p":
            if ctx["pressure"] is None:
                raise ValueError("Select gravity or consolidation for pore pressure.")
            values = ctx["pressure"][m.corners[owners]].mean(1)
            label = (
                "Excess" if v["mode3"] == "biot" else "Hydrostatic"
            ) + " pressure (psf)"
        else:
            field = -disp[:, 2] if key == "z" else np.linalg.norm(disp, axis=1)
            values = 12 * field[ids].mean(1)
            label = "Downward movement (in)" if key == "z" else "Movement (in)"
        norm = colors.Normalize(values.min(), values.max())
        cmap = colormaps["viridis"]
        xyz = m.xyz + disp * v["scale3"]
        ax.add_collection3d(
            Poly3DCollection(
                xyz[ids],
                facecolors=cmap(norm(values)),
                linewidths=0.2,
                edgecolors="#14294155",
            )
        )
        ax.auto_scale_xyz(*xyz.T)
        ax.set_box_aspect(np.ptp(xyz, axis=0))
        ax.set(xlabel="X (ft)", ylabel="Y (ft)", zlabel="Elevation (ft)")
        ax.view_init(26, -62)
        ax.set_title(f"3D FEM   •   {v['scale3']:g}× deformation")
        fig.colorbar(
            ScalarMappable(norm, cmap), ax=ax, shrink=0.66, pad=0.18, label=label
        )
