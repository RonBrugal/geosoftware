"""Finite-width slope search on the current shared construction stage."""

import numpy as np

from gui import cad
from gui.panels.base_panel import BasePanel
from gui.site_model import Column, initial_site
from gui.widgets import Field
from lem3d import Grid, Soil, search
from lem3d_materials import Bedding, HoekBrown, Member, Reinforcement
from lem3d_reliability import Variable, reliability
from lem3d_stages import bbar_drawdown, pool, richards_stages, search_drawdown


def inputs(site):
    span = site["x"][-1] - site["x"][0]
    return (
        {"span3": span / 2},
        "Sweep of the current stage. Includes soil regions, water, ponds, strips, footing pressures and surface loads. Member resistance is optional. Review the assumed support and water inputs.",
    )


def model(site, v):
    width = v["span3"]
    n = v["nx3"]
    m = v["ny3"]

    radius = v.get("radius3", 0)
    if radius and (
        abs(radius) <= (site["x"][-1] - site["x"][0]) / 2
        or site["regions"]
        or v.get("members3")
    ):
        raise ValueError(
            "For a circular sweep use a radius larger than half the section span and straight bands without polygon regions or supports."
        )

    def station(x, y):
        if not radius:
            return x
        mid = (site["x"][0] + site["x"][-1]) / 2
        return mid + np.sign(radius) * np.hypot(radius + x - mid, y) - radius

    def profile(z):
        return lambda x, y: np.interp(station(x, y), site["x"], z)

    ground = profile(site["ground"])
    water = profile(site["water"])

    def head(x, y):
        a = water(x, y)
        x = station(x, y)
        for bc in site["conditions"]:
            if bc["kind"] == "pond":
                mask = (x >= bc["left"]) & (x <= bc["right"])
                a[mask] = np.maximum(a[mask], bc["value"])
        return a

    def loads(x, y):
        x = station(x, y)
        a = np.zeros_like(x)
        for key, on in site["enabled"].items():
            if not on or cad.kind(key) not in ("strip", "footing"):
                continue
            p = site[key]
            mask = np.abs(x - p["x"]) <= p["width"] / 2
            if cad.kind(key) == "footing":
                mask &= np.abs(y) <= p["length"] / 2
            a[mask] += p["q"]
        for bc in site["conditions"]:
            if bc["kind"] == "load":
                a += np.interp(
                    x,
                    [bc["left"], bc["right"]],
                    [bc["value"], bc["end"]],
                    left=0,
                    right=0,
                )
        return a

    layer = v.get("layer3", 1) - 1
    law = v.get("law3", "mc")
    if (law != "mc" or v.get("study3") in ("dww", "prob") or v.get("seam3")) and (
        site["regions"] or layer >= len(site["layers"])
    ):
        raise ValueError(
            "Select a valid top-down layer and remove polygon overrides for layer-specific options."
        )

    def material(d):
        envelope = None
        if law != "mc" and d is site["layers"][layer]:
            if law == "hb":
                envelope = HoekBrown(v["ucs3"], v["mb3"], v["s3"], v["a3"])
            else:
                envelope = Bedding(
                    d["c"],
                    d["phi"],
                    ((v["dip3"], v["az3"], v["jc3"], v["jp3"], 5, 10),),
                )
        return Soil(d["c"], d["phi"], d["gamma"], d["sat"], envelope)

    bands = site["layers"]
    g = Grid.build(
        (site["x"][0], site["x"][-1], -width / 2, width / 2),
        (n, m),
        ground,
        [material(b) for b in bands],
        [profile(b["bottom"]) for b in bands[:-1]],
        profile(bands[-1]["bottom"]),
        head,
        loads,
        62.4,
        (v["kx3"], v["ky3"], v["kv3"]),
    )
    if site["regions"]:
        # Resolve polygon intersections exactly in elevation at every sampled x.
        strata = {}
        for i, x in enumerate(g.x[0]):
            col = Column(site, x)
            for j, d in enumerate(col.layers):
                key = (j, material(d))
                if key not in strata:
                    strata[key] = (g.bottom[0].copy(), g.bottom[0].copy())
                upper, lower = strata[key]
                upper[i] = col.ground - col.depths[j]
                lower[i] = col.ground - col.depths[j + 1]
        g.layers = [
            (d, np.broadcast_to(h, g.x.shape), np.broadcast_to(l, g.x.shape))
            for (_, d), (h, l) in strata.items()
        ]
    g.tension = v.get("contact3", "total")
    return g


def supports(site, v):
    members = []
    for key, on in site["enabled"].items():
        k = cad.kind(key)
        if not on or k not in ("pile", "anchor"):
            continue
        obj = site[key]
        host = site[key.replace("anchor", "wall")]
        x = host["x"]
        z = np.interp(x, site["x"], site["ground"])
        spacing = obj["spacing"]
        count = max(1, int(v["span3"] / spacing))
        if count > 500:
            raise ValueError("Reduce member count or width.")
        for y in (np.arange(count) - (count - 1) / 2) * spacing:
            if k == "anchor":
                h = z - 0.32 * host["height"]
                a = np.radians(obj["angle"])
                end = (x + obj["length"] * np.cos(a), y, h - obj["length"] * np.sin(a))
                members.append(
                    Member(
                        (x, y, h),
                        end,
                        v["move3"] / 12,
                        tensile=min(v["yield3"], obj.get("pullout") or v["yield3"]),
                        bond=v["bond3"],
                        head_capacity=v["yield3"],
                        axial_k=obj["ea"] * 1000 / obj["length"],
                    )
                )
            else:
                arm = v["arm3"]
                members.append(
                    Member(
                        (x, y, z),
                        (x, y, z - obj["length"]),
                        v["move3"] / 12,
                        shear=v["shear3"],
                        bearing=v["bear3"],
                        moment=min(v["bend3"], obj.get("moment_limit") or v["bend3"]),
                        arm=arm,
                        lateral_k=3 * obj["ei"] * 1000 / arm**3,
                    )
                )
    if not members:
        raise ValueError("Enable a pile or a wall with an anchor on this stage.")
    return Reinforcement(members)


class LEM3DPanel(BasePanel):
    title = "3D LEM · Slope stability"
    site = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for k in ("study3", "law3", "members3", "family3", "seam3"):
            self.form.on_choice_changed(k, self.sync_rows)
        self.sync_rows()

    def sync_rows(self):
        v = self.form.values()
        study = v["study3"]

        def show(keys, visible):
            for key in keys.split():
                self.form.set_row_visible(key, visible)

        show("layer3", study in ("dww", "prob") or v["law3"] != "mc" or v["seam3"])
        show("ucs3 mb3 s3 a3", v["law3"] == "hb")
        show("dip3 az3 jc3 jp3", v["law3"] == "joint")
        show("move3 yield3 bond3 shear3 bear3 bend3 arm3", v["members3"])
        show("drop3", study in ("dww", "instant", "flow"))
        show("bbar3", study == "instant")
        show("rc3 rp3", study == "dww")
        show("days3 perm3 suction3", study == "flow")
        show("cov3 draws3", study == "prob")

    def fields(self):
        return [
            Field(
                "method3",
                "Equilibrium",
                kind="choice",
                choices=[
                    ("Spencer", "Spencer"),
                    ("GLE · half-sine", "GLE"),
                    ("Bishop simplified", "Bishop"),
                    ("Janbu simplified", "Janbu"),
                ],
            ),
            Field(
                "family3",
                "Slip surface",
                kind="choice",
                choices=[
                    ("Ellipsoid", "ellipsoid"),
                    ("Altered ellipsoid", "altered"),
                    ("Noncircular refinement", "free"),
                    ("Sphere", "sphere"),
                    ("Cylinder · full width", "cylinder"),
                ],
            ),
            Field(
                "study3",
                "Analysis",
                kind="choice",
                choices=[
                    ("Static", "static"),
                    ("Rapid drawdown · B-bar", "instant"),
                    ("Drawdown · DWW", "dww"),
                    ("Transient · Richards", "flow"),
                    ("Reliability · LHS", "prob"),
                ],
            ),
            Field(
                "contact3",
                "Tension treatment",
                kind="choice",
                choices=[
                    ("Limit total tension", "total"),
                    ("Limit effective tension", "limited"),
                    ("Retain cohesion", "retain"),
                    ("Reject tensile bases", "reject"),
                ],
            ),
            Field(
                "seam3",
                "Weak horizon",
                kind="choice",
                choices=[("Off", False), ("Track selected layer", True)],
            ),
            Field(
                "law3",
                "Strength",
                kind="choice",
                choices=[
                    ("Site Mohr–Coulomb", "mc"),
                    ("Hoek–Brown", "hb"),
                    ("Bedding plane", "joint"),
                ],
            ),
            Field("layer3", "Layer from top", 1, kind="int", minimum=1, maximum=100),
            Field("ucs3", "Intact UCS", 500000, "psf", minimum=0.01),
            Field("mb3", "Hoek–Brown mb", 1.5, minimum=0.001),
            Field("s3", "Hoek–Brown s", 0.003, minimum=0.000001, maximum=1, decimals=6),
            Field("a3", "Hoek–Brown a", 0.51, minimum=0.01, maximum=1),
            Field("dip3", "Joint dip", 20, "°", maximum=90),
            Field("az3", "Dip direction", 180, "°", maximum=360),
            Field("jc3", "Joint cohesion", 0, "psf"),
            Field("jp3", "Joint friction", 15, "°", maximum=89),
            Field("drop3", "Water level fall", 5, "ft", minimum=0.01),
            Field("bbar3", "B-bar", 1.0, maximum=1, step=0.1),
            Field("rc3", "R cohesion", 100, "psf"),
            Field("rp3", "R friction", 10, "°", maximum=89),
            Field("days3", "Elapsed time", 10, "day", minimum=0.01),
            Field("perm3", "Saturated K", 0.3, "ft/day", minimum=0.000001, decimals=6),
            Field(
                "suction3", "Gardner alpha", 0.04, "1/ft", minimum=0.0001, decimals=4
            ),
            Field("cov3", "Friction COV", 10, "%", minimum=0.1, maximum=30),
            Field("draws3", "LHS samples", 16, kind="int", minimum=5, maximum=100),
            Field(
                "members3",
                "Member resistance",
                kind="choice",
                choices=[("Off", False), ("Piles + anchors", True)],
            ),
            Field("move3", "Mobilized slip", 1, "in", minimum=0.001),
            Field("yield3", "Anchor capacity", 25000, "lb", minimum=1),
            Field("bond3", "Bond per length", 1000, "lb/ft", minimum=1),
            Field("shear3", "Pile shear limit", 30000, "lb", minimum=1),
            Field("bear3", "Lateral bearing", 3000, "lb/ft", minimum=1),
            Field("bend3", "Moment limit", 120000, "lb ft", minimum=1),
            Field("arm3", "Fixity arm", 8, "ft", minimum=0.1),
            Field("radius3", "Sweep radius", 0, "ft", minimum=-1e6),
            Field("span3", "Model width Y", 60, "ft", minimum=0.1),
            Field("nx3", "Columns along X", 80, kind="int", minimum=30, maximum=200),
            Field("ny3", "Rows along Y", 48, kind="int", minimum=16, maximum=160),
            Field(
                "samples3", "Search samples", 256, kind="int", minimum=32, maximum=4096
            ),
            Field("minspan3", "Minimum X span", 12, "%", minimum=2, maximum=85),
            Field("crack3", "Dry crest crack", 0, "ft"),
            Field("kx3", "Seismic X", 0, "g", minimum=-1, maximum=1, step=0.01),
            Field("ky3", "Seismic Y", 0, "g", minimum=-1, maximum=1, step=0.01),
            Field("kv3", "Seismic down", 0, "g", minimum=-0.95, maximum=1, step=0.01),
        ]

    def compute(self, v):
        site = self.site or initial_site()
        g = model(site, v)
        method = v["method3"]
        layer = v["layer3"] - 1
        study = v["study3"]
        family = v["family3"]
        if v["seam3"] and family not in ("free", "altered"):
            raise ValueError(
                "Select noncircular or altered search for horizon tracking."
            )
        args = {
            "family": "ellipsoid" if family in ("free", "altered") else family,
            "alter": family in ("free", "altered"),
            "freeform": 3 if family == "free" else 0,
            "samples": v["samples3"],
            "min_span": v["minspan3"] / 100,
            "crack": v["crack3"],
            "free_y": family != "cylinder",
            "rotate": family == "free",
            "seams": (layer,) if v["seam3"] else (),
            "supports": supports(site, v) if v["members3"] else (),
        }
        info = [f"Study   {study}   ·   Strength   {v['law3']}"]
        if study in ("instant", "dww", "flow"):
            if not g.pond[0].any():
                raise ValueError(
                    "Add ponded water on the site before simulating a water level fall."
                )
            level = g.head - v["drop3"]
            if study == "instant":
                g = bbar_drawdown(g, level, v["bbar3"])
            if study == "dww":
                if v["law3"] != "mc":
                    raise ValueError("Choose linear drained strengths for DWW.")
                before = g
                g = pool(g, level, internal=level)
            if study == "flow":
                from scipy.interpolate import RegularGridInterpolator

                from slope_seepage import Gardner

                field = RegularGridInterpolator(
                    (g.y[:, 0], g.x[0]), level, bounds_error=False, fill_value=None
                )
                levels = lambda t, x, y: field((y, x))
                for stage, state in richards_stages(
                    g,
                    levels,
                    np.linspace(0, v["days3"], 5)[1:],
                    v["perm3"],
                    Gardner(v["suction3"], 0.06, 0.36),
                    storage=0.00003,
                    conductivity_tangent=True,
                    tol=1.0e-7,
                ):
                    g = stage
                info.append(
                    f"Flow time   {state['time']:g} days   ·   Gardner θr/θs 0.06/0.36, storage 0.00003 /ft"
                )
        if study == "dww":
            result = search_drawdown(
                before, g, {layer: (v["rc3"], v["rp3"])}, method, **args
            )[method]
            info.append("Stage 3   ·   Lower drained or undrained strength")
        else:
            result = search(g, method, **args)[method]
        if study == "prob":
            phi = g.layers[layer][0].phi
            sd = phi * v["cov3"] / 100
            if not 0 < phi < 89 or v["law3"] != "mc":
                raise ValueError(
                    "Sample a Mohr–Coulomb layer with positive friction below 89°."
                )
            var = Variable(
                layer,
                "phi",
                "normal",
                phi,
                sd,
                max(0, phi - 3 * sd),
                min(89, phi + 3 * sd),
            )
            screen = dict(args, samples=min(64, args["samples"]), keep=3, refine=15)
            stats = reliability(g, [var], method, v["draws3"], **screen)["direct"]
            info.append(
                f"LHS   {stats['solved']}/{stats['samples']} solved, mean FS {stats['mean']:.3f}, failure fraction {stats['pf_lower']:.1%}–{stats['pf_upper']:.1%}. Reduced search, nominal plot."
            )
        shape = getattr(result.slip, "shell", result.slip)
        if result.support_forces:
            ids, _, axial, lateral = result.support_forces
            info.append(
                f"{len(ids)} members engaged   ·   {sum(axial):,.0f} lb tension, {sum(lateral):,.0f} lb lateral"
            )
        else:
            info.append("No members engaged on this surface.")
        z, _, _ = result.slip(g.x, g.y)
        mask = z < g.top - 1.0e-9
        row = int(np.argmax(np.where(mask, g.top - z, 0).sum(axis=1)))
        path = list(zip(g.x[row, mask[row]].tolist(), z[row, mask[row]].tolist()))
        y = g.y[row, 0]
        ctx = {
            "grid": g,
            "z": z,
            "mask": mask,
            "overlay": {
                "label": f"3D {method}   ·   FS {result.fs:.3f} at Y {y:.1f} ft",
                "slip": path,
                "slices": path[::3],
            },
        }
        return ctx, [
            f"{method}   ·   FS {result.fs:.4f}",
            f"Sliding azimuth   {result.azimuth % 360:.1f}° from +X",
            f"{result.columns:,} active columns   ·   {result.trials:,} trials",
            f"Volume   {result.volume:,.0f} ft³",
            f"Soil weight   {result.weight / 1000:,.1f} kip",
            f"Max normalized residual   {result.error:.2e}",
            f"Tensile bases   {result.tensile_fraction:.1%}   ·   Shear capped   {result.contact_limited:.1%}",
            *info,
            f"Section overlay   Y = {y:.2f} ft",
            "",
            f"Grid   {v['nx3']} × {v['ny3']}   ·   {v['span3']:g} ft wide",
            "Center X, Y, Z (ft)   "
            + ", ".join(f"{a:.2f}" for a in result.slip.center),
            "Seed radii X, Y, Z (ft)   " + ", ".join(f"{a:.2f}" for a in shape.radii),
            f"Transverse exponent   {shape.power:.2f}",
            f"Seismic X, Y, down   {v['kx3']:g}, {v['ky3']:g}, {v['kv3']:g} g",
            "",
            "Exploratory result. Refine the grid and repeat the search. Check the critical surface.",
            "Footings act at grade. Verify all inputs and member limits. Wall resistance and prior stress history excluded.",
        ]

    def draw(self, ax, v, ctx):
        from matplotlib import colormaps, colors
        from matplotlib.cm import ScalarMappable

        fig = ax.figure
        ax.remove()
        ax = fig.add_subplot(111, projection="3d")
        g, z, m = ctx["grid"], ctx["z"], ctx["mask"]
        depth = np.where(m, g.top - z, 0)
        norm = colors.Normalize(0, depth.max())
        cmap = colormaps["YlOrRd"]
        terrain = np.where(m, np.nan, g.top)
        ax.plot_surface(
            g.x,
            g.y,
            terrain,
            color="#83b9ae",
            edgecolor="#33666654",
            linewidth=0.35,
            rstride=1,
            cstride=1,
        )
        ax.plot_surface(
            g.x,
            g.y,
            np.where(m, z, np.nan),
            facecolors=cmap(norm(depth)),
            shade=False,
            rstride=1,
            cstride=1,
        )
        ax.plot_wireframe(
            g.x,
            g.y,
            np.where(m, g.top, np.nan),
            color="#304e6250",
            linewidth=0.5,
            rcount=12,
            ccount=18,
        )
        ax.set_box_aspect(
            (
                np.ptp(g.x),
                np.ptp(g.y),
                max(np.ptp(g.x) * 0.22, g.top.max() - z[m].min()),
            )
        )
        ax.set(xlabel="Station (ft)", ylabel="Y (ft)", zlabel="Elevation (ft)")
        ax.view_init(31, -63)
        fig.colorbar(
            ScalarMappable(norm, cmap),
            ax=ax,
            shrink=0.56,
            pad=0.1,
            label="Depth to slip surface (ft)",
        )
