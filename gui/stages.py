"""Construction sequence driver. All coordinates refer to the undeformed site."""

import math

import numpy as np
from matplotlib.tri import LinearTriInterpolator
from scipy.sparse import csr_matrix, eye, kron

import fem_hardening as hard
from fem_dynamics import G, Newmark
from fem_flow import RichardsBalance, retention
from fem_materials import CamClay, Composite, DelayedElastic, JointedRock
from fem_mesh import mark
from fem_thermal import temperature, thermal_load
from gui import cad
from gui.site_model import Column, at, validate
from gui.site_results import section_mesh
from mohr_coulomb import HoekBrown, MohrCoulomb
from section_fem import Body, SoilLaw, frame, interpolation


def sections(s):
    return [
        (
            t["state"]
            if t["state"] is not None
            else {k: v for k, v in s.items() if k not in ("name", "stages")}
        )
        for t in s["stages"]
    ]


def transfer(old, mesh, water, temp=10.0):
    """Nodal projection by shape functions, element state by containing triangle."""
    n = len(mesh.xy)
    state = {
        "u": np.zeros((n, 2)),
        "velocity": np.zeros((n, 2)),
        "acceleration": np.zeros((n, 2)),
        "temperature": np.full(n, temp, float),
        "volumetric": np.zeros(len(mesh.cells)),
        "pc": np.zeros(len(mesh.cells)),
        "void": np.zeros(len(mesh.cells)),
        "advanced": np.zeros((len(mesh.cells), hard.SIZE)),
        "delayed": np.zeros((len(mesh.cells), 4)),
        "excess": np.zeros(n),
        "head": water.copy(),
        "stress": np.zeros((len(mesh.cells), 4)),
        "plastic": np.zeros(len(mesh.cells)),
        "members": {},
    }
    if old is None:
        return state
    prev = old["mesh"]
    for key in ("head", "excess", "u", "temperature", "velocity", "acceleration"):
        if key not in old or key == "temperature" and not old.get("heated"):
            continue
        if np.array_equal(mesh.xy, prev.xy) and np.array_equal(mesh.cells, prev.cells):
            state[key] = old[key].copy()
        elif key == "u" and hasattr(prev, "parent"):
            inside = prev.mesh.get_trifinder()(*mesh.xy.T) >= 0
            if inside.any():
                state[key][inside] = interpolation(prev, mesh.xy[inside]) @ old[key]
        else:
            for a, b in zip(
                old[key].reshape(len(prev.xy), -1).T, state[key].reshape(n, -1).T
            ):
                interp = LinearTriInterpolator(prev.mesh, a)
                out = interp(*mesh.xy.T)
                b[:] = out.filled(b)
    centroids = getattr(mesh, "qpoints", mesh.xy[mesh.cells].mean(axis=1))
    indices = prev.mesh.get_trifinder()(*centroids.T)
    if np.array_equal(mesh.xy, prev.xy) and np.array_equal(mesh.cells, prev.cells):
        indices = np.arange(len(mesh.cells))
    for key in ("stress", "plastic", "volumetric", "pc", "void", "delayed", "advanced"):
        if key not in old:
            continue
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
    from fem_mesh import line_shape

    stride = mesh.order
    points, weights = np.polynomial.legendre.leggauss(stride + 1)
    for start in range(0, len(mesh.top) - 1, stride):
        ids = mesh.top[start : start + stride + 1]
        i, j = ids[0], ids[-1]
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
            for xi, w in zip(points, weights):
                x = (lo + hi + (hi - lo) * xi) / 2
                if k == "pond":
                    q = 62.4 * max(0, v - y - slope * (x - a))
                    vec = np.array([slope * q, -q])
                else:
                    q = v + (bc["end"] - v) * (x - l) / (r - l)
                    vec = np.array([0, -q])
                t = (x - a) / (b - a)
                N = line_shape(t, stride)
                loads[ids] += (
                    np.outer(N, vec) * (hi - lo) * w * (x if mesh.radial else 1) / 2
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
        from fem_members import member_mass

        mass = member_mass(points, obj.get("line_weight", 0.0) / spacing)
        if k == "pile":
            forces[0, 1] = -obj["axial"] / spacing
            if opts["interaction"] != "contact" and (
                obj["toe_limit"] or obj["skin_top"] or obj["skin_base"]
            ):
                raise ValueError(
                    "Select Contact to apply the pile shaft or foot limits."
                )
            forces[0, 0] = obj["shear"] / spacing
        elif k == "footing":
            forces[:, 1] = -obj["q"] * obj["width"] / count
            forces[[0, -1], 1] *= 0.5
        if obj.get("moment_limit") and opts["interaction"] != "contact":
            raise ValueError("Select Contact to apply a plastic moment limit.")
        if opts["weight"] and opts["interaction"]:
            forces += (mass @ np.tile([0.0, -G], len(points))).reshape(-1, 2)
        if opts["interaction"] != "contact":
            loads += P.T @ forces.ravel()
        if not opts["interaction"]:
            continue
        e = obj["ea"] * 1000 / spacing
        i = obj.get("ei", 0) * 1000 / spacing
        K = csr_matrix(frame(points, e, i))
        start = np.zeros(2 * len(points))
        old = previous.get(key)
        carry = (
            old
            and ("relative" in old) == (opts["interaction"] == "contact")
            and np.allclose(old["ends"], [head, tail], rtol=0, atol=1e-7)
            and old["stiffness"] == (e, i)
        )
        if carry:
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
            "mass": mass,
        }
        if opts["interaction"] == "contact":

            def history(name, default, carry=carry, old=old, count=count):
                if not carry or old.get(name) is None:
                    return default
                prev = old[name]
                if np.ndim(prev) == 0:
                    return prev

                def project(values):
                    return np.interp(
                        np.linspace(0, 1, count + 1),
                        np.linspace(0, 1, len(values)),
                        values,
                    )

                return (
                    project(prev)
                    if prev.ndim == 1
                    else np.column_stack([project(v) for v in prev.T])
                )

            previous_load = np.zeros_like(forces)
            if carry:
                previous = old["load"].reshape(-1, 2).sum(axis=0)
                if old["load"].shape == forces.ravel().shape:
                    previous_load[:] = old["load"].reshape(-1, 2)
                elif k == "footing":
                    previous_load[:] = previous / count
                    previous_load[[0, -1]] *= 0.5
                elif k == "pile":
                    previous_load[0] = previous
            members[key].update(
                object=obj,
                load=forces.ravel(),
                previous_load=previous_load.ravel(),
                relative=history("relative", np.zeros_like(points)),
                slip=history("slip", np.zeros(len(points))),
                clamp=history("clamp", None),
                draw=history("draw", 0.0),
                toe_set=history("toe_set", 0.0),
                rotation=(
                    old["rotation"].copy()
                    if carry
                    and len(old["rotation"]) == count - 1
                    and obj.get("moment_limit")
                    else np.zeros(count - 1)
                ),
                velocity=(
                    history("velocity", np.zeros_like(points))
                    if opts["dynamic"]
                    else np.zeros_like(points)
                ),
                acceleration=(
                    history("acceleration", np.zeros_like(points))
                    if opts["dynamic"]
                    else np.zeros_like(points)
                ),
                elong=history("elong", 0.0),
            )
    return members, loads


def hydraulics(mesh, a, heads, source, head):
    if a["flow"] == "line":
        return head, 0.0
    if not heads and a["flow"] != "richards_biot":
        raise ValueError("Add a fixed head under Draw or select the drawn water line.")
    kwargs = {}
    if a["flow"] in ("transient", "richards_biot"):
        kwargs.update(
            previous=head,
            dt=a["days"] / a["steps"],
            sealed=a["flow"] == "richards_biot",
        )
    r = mesh.solve(heads, source=source, **kwargs)
    return r["head"], abs(float(r.get("balance", source.sum() + r["reactions"].sum())))


def common_stations(s):
    parts = sections(s)
    return sorted(
        {x for d in parts for x in d["x"]}
        | {v[0] for d in parts for v in d.get("analysis", {}).get("drains", [])}
        | {
            b[k]
            for d in parts
            for b in d["conditions"]
            if b["kind"] in ("head", "flux")
            for k in ("left", "right")
        }
    )


def restraints(mesh, a):
    x, y = mesh.xy.T
    fixed = np.zeros_like(mesh.xy, dtype=bool)
    boundaries = {
        "left": x == x.min(),
        "right": x == x.max(),
        "top": mesh.top,
        "base": mesh.base,
    }
    for edge, ids in boundaries.items():
        for k, axis in enumerate("xy"):
            if axis in a[edge]:
                fixed[ids, k] = True
    if a["top_shift"]:
        fixed[mesh.top, 1] = True
    if mesh.radial:
        fixed[x == 0, 0] = True
    if a["dynamic"] and a["viscous"] in ("base", "both") and not fixed.all():
        # The effective mass matrix restrains translations during time stepping.
        return fixed
    if mesh.radial:
        if not fixed[:, 1].any() or fixed.all():
            raise ValueError(
                "Restrain vertical translation and leave free degrees of freedom."
            )
        return fixed
    # Remove both translations and the in-plane rigid rotation.
    modes = np.zeros((len(x), 2, 3))
    modes[:, 0, 0] = modes[:, 1, 1] = 1
    modes[:, 0, 2] = -y
    modes[:, 1, 2] = x
    if fixed.all() or not fixed.any() or np.linalg.matrix_rank(modes[fixed]) < 3:
        raise ValueError(
            "Check edge restraints. Remove all three rigid body modes and leave free degrees of freedom."
        )
    return fixed


def solve_stage(s, old=None, only_flow=False, stations=(), check=None, *, safety=False):
    refinements = []
    for step in range(s["analysis"]["adapt"]):
        # Elastic predictor avoids carrying plastic history from trial meshes.
        pilot = dict(s, analysis=dict(s["analysis"], plastic=False))
        state, _ = _solve(pilot, old, only_flow, stations, check, refinements, False)
        mesh = state["mesh"]
        if only_flow:
            values = np.einsum("eij,ej->ei", mesh.B, state["head"][mesh.cells]).T
        else:
            values = state["stress"].T
        marked = mark(mesh, values)
        if not len(marked):
            break
        refinements.append(marked)
    a = s["analysis"]
    attempts = (
        1
        if a["dynamic"] or only_flow or safety or a["motion"] or a["motion_secondary"]
        else 1 + a["retries"]
    )
    for cut in range(attempts):
        steps = a["steps"] * 2**cut
        trial = s if not cut else dict(s, analysis=dict(a, steps=steps))
        try:
            state, record = _solve(
                trial, old, only_flow, stations, check, refinements, safety
            )
        except ArithmeticError:
            if cut + 1 == attempts or steps * 2 > 20000:
                raise
            continue
        if cut:
            record["warnings"].append(
                f"Restarted the stage with {steps} increments after nonconvergence."
            )
        return state, record


def _solve(s, old, only_flow, stations, check, refinements, safety):
    a = s["analysis"]
    if a["dynamic"] and not only_flow:
        if safety or a["top_shift"]:
            raise ValueError(
                "Dynamic stages require no imposed top movement and no simultaneous strength reduction."
            )
        if a["radial"] and (a["axis"] == "x" or a["motion_secondary"]):
            raise ValueError("Axisymmetric input motion must be vertical.")
        if a["viscous"] in ("sides", "both", "free_field") and (
            a["left"] != "free" or a["right"] != "free"
        ):
            raise ValueError("Release both sides for viscous side boundaries.")
        if a["viscous"] == "free_field" and (a["radial"] or a["base"] != "xy"):
            raise ValueError(
                "Free-field columns require plane strain and a fixed base."
            )
        if a["viscous"] in ("base", "both") and a["base"] != "free":
            raise ValueError("Release the base to apply viscous base damping.")
        a = dict(a, days=a["seconds"] / 86400)
    if old and a["radial"] != old["mesh"].radial:
        raise ValueError("Keep the same geometry formulation throughout construction.")
    if (
        a["radial"]
        and not only_flow
        and any(on and cad.kind(k) != "strip" for k, on in s["enabled"].items())
    ):
        raise ValueError(
            "Axisymmetry requires radial pressure spans. Disable planar members."
        )
    joint = a["flow"] == "richards_biot" and not only_flow
    if joint:
        if safety or not a["coupled"]:
            raise ValueError(
                "Richards–Biot requires coupling on and a deformation run."
            )
        a = dict(a, suction=True)
    rich = a["flow"] in ("steady", "transient", "richards_biot")
    mesh, heads, source = section_mesh(
        s,
        a["mesh"],
        rich,
        stations,
        graded=not a["dynamic"] and (a["coupled"] or a["order"] == 1),
        refinements=refinements,
        order=a["order"],
    )
    xy = mesh.xy
    water = np.interp(xy[:, 0], s["x"], s["water"])
    state = transfer(old, mesh, water, a["temp"])
    state["heated"] = a["thermal"] != "off" or bool(old and old.get("heated"))
    if not a["dynamic"]:
        state["velocity"].fill(0)
        state["acceleration"].fill(0)
    state["mesh"] = mesh
    state["finite"] = a["finite"] and not only_flow
    if old and state["finite"] != old.get("finite", False):
        raise ValueError("Keep the same finite-strain formulation across stages.")
    if state["finite"]:
        if (
            safety
            or a["dynamic"]
            or a["thermal"] != "off"
            or a["initial"] != "zero"
            or a["plastic"] == "mixed"
            and any(m["law"] in ("joint", "adp", "so", "sov") for m in cad.palette(s))
            or a["plastic"] in ("joint", "adp", "so", "sov")
            or a["flow"] != "line"
            or a["suction"]
            or a["coupled"]
            or (water > xy[:, 1] + 1e-9).any()
            or a["adapt"]
            or any(on and cad.kind(k) != "strip" for k, on in s["enabled"].items())
            or any(b["kind"] == "pond" for b in s["conditions"])
        ):
            raise ValueError(
                "Finite elasticity and plasticity need a dry drawn water line, zero initialization, no coupling, heat, dynamics, SSR, refinement, ponds, fixed material axes or planar members."
            )
        if old and (
            not np.array_equal(mesh.xy, old["mesh"].xy)
            or not np.array_equal(mesh.cells, old["mesh"].cells)
        ):
            raise ValueError(
                "Finite elasticity requires the same reference mesh throughout."
            )

    if a["flow"] == "line":
        state["head"] = water
    materials = cad.palette(s)

    def prop(k):
        return np.array([m[k] for m in materials])[mesh.tags]

    fixed = restraints(mesh, a) if not only_flow else None
    warnings = []
    if a["dynamic"] and a["viscous"] == "free_field":
        warnings.append(
            "Free-field boundaries use elastic side columns initialized at rest. Check edge stratigraphy and wave resolution."
        )
    locations = getattr(mesh, "qpoints", xy[mesh.cells].mean(axis=1))
    depth = np.interp(locations[:, 0], s["x"], s["ground"]) - locations[:, 1]
    args = (
        (prop("E") + depth * prop("E_grad")) * 1000,
        prop("nu"),
        prop("phi"),
        prop("c") + depth * prop("c_grad"),
    )

    def assign(confinement):
        groups = []
        for tag in np.unique(mesh.tags):
            ids = np.flatnonzero(mesh.tags == tag)
            model = materials[tag]["law"] if a["plastic"] == "mixed" else a["plastic"]

            def value(k, ids=ids):
                return prop(k)[ids]

            E, nu, phi, c = [x[ids] for x in args]
            if model == "mc":
                material = MohrCoulomb(
                    E, nu, phi, c, value("dilation"), value("tension")
                )
            elif model == "su":
                material = MohrCoulomb(E, nu, 0.0, value("su"), 0.0, value("tension"))
            elif model == "hb":
                material = HoekBrown(
                    E,
                    nu,
                    value("ucs"),
                    value("mi"),
                    value("gsi"),
                    value("disturbance"),
                    value("dilation"),
                    value("tension"),
                )
            elif model == "joint":
                material = JointedRock(
                    E,
                    nu,
                    value("normal_E") * 1000,
                    value("joint_G") * 1000,
                    value("dip"),
                    [(value("dip"), phi, c, value("dilation"), value("tension"))],
                )
            elif model == "concrete" and not confinement:
                from fem_concrete import Concrete

                length = 2 * np.sqrt(mesh.area[ids] / np.sqrt(3.0))
                material = Concrete(
                    state["stress"][ids],
                    materials[tag],
                    length,
                    state["advanced"][ids],
                    a["days"] / a["steps"],
                )
                warnings.append(
                    "Concrete uses E at 28 days, fracture-energy softening and a held-stress creep approximation. Verify member age and mesh sensitivity."
                )
            elif model == "creep":
                material = DelayedElastic(
                    E, nu, value("creep"), value("retardation"), state["delayed"][ids]
                )
                material.dt = 0.0 if confinement else a["days"] / a["steps"]
            elif (
                model in ("hs", "hss", "soft", "ssc", "adp", "cyclic", "so", "sov")
                and not confinement
            ):
                group = (state["stress"][ids], materials[tag], state["advanced"][ids])
                if model in ("hs", "hss"):
                    material = hard.HardeningSoil(
                        *group, small=model == "hss", cohesion=c
                    )
                elif model in ("soft", "ssc"):
                    material = hard.SoftSoil(
                        *group,
                        creep=model == "ssc",
                        dt=a["days"] / a["steps"],
                        cohesion=c,
                    )
                elif model in ("so", "sov"):
                    material = hard.SekiguchiOhta(
                        *group, viscous=model == "sov", dt=a["days"] / a["steps"]
                    )
                elif model == "adp":
                    if mesh.radial:
                        raise ValueError("The ADP shear ellipse requires plane strain.")
                    material = hard.AnisotropicClay(*group, depth=depth[ids])
                else:
                    material = hard.CyclicSand(*group, cohesion=c)
                    if not a["coupled"]:
                        warnings.append(
                            "Cyclic sand without fluid coupling cannot generate excess water pressure."
                        )
                warnings.append(
                    f"{materials[tag]['name']} uses an experimental history-dependent law. Verify calibration, initial stress and step size."
                )
            elif model == "mcc" and not confinement:
                previous = (state["pc"][ids] > 0) & (
                    state["advanced"][ids, hard.FAMILY] == 0
                )
                pc = np.where(previous, state["pc"][ids], value("pc"))
                void = np.where(previous, state["void"][ids], value("e0"))
                material = CamClay(
                    state["stress"][ids],
                    nu,
                    value("Cc") / np.log(10),
                    value("kappa"),
                    value("critical"),
                    void,
                    pc,
                )
                if not any(w.startswith("Cam-Clay") for w in warnings):
                    warnings.append(
                        "Cam-Clay uses Cc / ln(10) for λ and elastic initialization. Check initial confinement, cap and step sensitivity."
                    )
            else:
                material = SoilLaw(E, nu, phi, c, model is True)
            groups.append((ids, material))
        return Composite(groups, len(mesh.cells))

    if safety:
        if a["interaction"] == "contact" and any(
            on and cad.kind(k) != "strip" for k, on in s["enabled"].items()
        ):
            raise ValueError("Strength reduction requires bonded or disabled members.")
        if a["plastic"] == "hb":
            reduction_law = HoekBrown(
                args[0],
                args[1],
                prop("ucs"),
                prop("mi"),
                prop("gsi"),
                prop("disturbance"),
                prop("dilation"),
                prop("tension"),
            )
            warnings.append(
                "Rock SSR divides the Hoek–Brown differential strength at fixed confinement by the trial factor."
            )
        elif a["plastic"] == "su":
            reduction_law = MohrCoulomb(
                args[0], args[1], 0.0, prop("su"), 0.0, prop("tension")
            )
        else:
            reduction_law = MohrCoulomb(*args, prop("dilation"), prop("tension"))
            if a["plastic"] != "mc":
                warnings.append(
                    "This strength reduction uses the specified Mohr–Coulomb envelope for all layers. Check the effective strength inputs."
                )
        law = SoilLaw(*args, False)
        warnings.append(
            "SSR uses a linear elastic predictor for the selected stage and freezes final pore pressures. Trial movements are numerical indicators."
        )
    elif only_flow or type(a["plastic"]) is bool:
        law = SoilLaw(*args, a["plastic"] is True)
    elif a["plastic"] == "mc":
        law = MohrCoulomb(*args, prop("dilation"), prop("tension"))
    else:
        law = assign(True)
    if refinements:
        warnings.append(
            f"Adaptive refinement · {len(refinements)} pass(es), {len(xy)} nodes."
        )
    residual = balance = 0.0
    initial = state["u"].copy()
    members = {}
    if not only_flow:
        members, loads = install(s, mesh, state["members"])

    def pressure():
        psi = state["head"] - xy[:, 1]
        if not a["suction"]:
            return np.maximum(0.0, 62.4 * psi)
        if rich:
            return 62.4 * psi * retention(mesh, state["head"])[0]
        # Bishop chi = van Genuchten effective saturation, lumped to nodes.
        n = prop("vg_n")[:, None]
        se = (1 + (prop("alpha")[:, None] * np.maximum(-psi[mesh.cells], 0)) ** n) ** (
            1 / n - 1
        )
        chi = np.bincount(mesh.cells.ravel(), (mesh.lump * se).ravel()) / np.bincount(
            mesh.cells.ravel(), mesh.lump.ravel()
        )
        return 62.4 * psi * chi

    def weight():
        return np.where(
            (state["head"] - xy[:, 1])[mesh.cells].mean(axis=1) > 0,
            prop("sat"),
            prop("gamma"),
        )

    def gravity():
        if not a["weight"]:
            return np.zeros(2 * len(xy))
        density = weight()
        g = np.zeros_like(xy)
        if hasattr(mesh, "shape"):
            np.add.at(
                g[:, 1],
                mesh.mechanical.ravel(),
                (-density[:, None] * body.weights[:, None] * mesh.shape).ravel(),
            )
        else:
            np.add.at(
                g[:, 1], mesh.cells.ravel(), (-density[:, None] * mesh.lump).ravel()
            )
        return g.ravel()

    def setup(p):
        drains = state["head"] < xy[:, 1] - 1e-9
        if a["drain"] in ("top", "both", "all"):
            drains[mesh.top] = True
        if a["drain"] in ("base", "both", "all"):
            drains[mesh.base] = True
        if a["drain"] in ("sides", "all"):
            drains[(xy[:, 0] == xy[:, 0].min()) | (xy[:, 0] == xy[:, 0].max())] = True
        drains[mesh.drain_nodes] = True
        wet = p[mesh.cells].max(axis=1) > 0
        # Exclude pressure DOFs without any saturated incident element, even
        # at the water line. Zero storage otherwise leaves an empty row.
        drains |= np.bincount(mesh.cells[wet].ravel(), minlength=len(xy)) == 0
        return Body(mesh, law, fixed, drains, prop("ss"), wet)

    contact = None
    released = ties = None
    if not only_flow:
        if a["dynamic"] and a["viscous"] != "none":
            static = dict(a, dynamic=False)
            if a["viscous"] in ("base", "both"):
                static["base"] = "xy"
                warnings.append(
                    "Compliant base uses upward incident motion. Displacement and velocity use absolute coordinates."
                )
            if a["viscous"] in ("sides", "both", "free_field"):
                static.update(left="x", right="x")
            static_fixed = restraints(mesh, static)
            released = (static_fixed & ~fixed).ravel()
            dynamic_fixed = fixed
            fixed = static_fixed
        # Establish drained in-situ stresses before installing the first structures.
        p = pressure()
        body = setup(p)
        if old is None and a["initial"] != "zero":
            if a["initial"] == "k0":
                if not a["weight"]:
                    raise ValueError("K₀ requires self-weight.")
                locations = getattr(mesh, "qpoints", xy[mesh.cells].mean(axis=1))
                for idx, (x, z) in enumerate(locations):
                    col = Column(s, x)
                    sv = col.column.stresses(col.ground - z)[1]
                    state["stress"][idx, :3] = [-a["k0"] * sv, -sv, -a["k0"] * sv]
            du0, state["stress"], _, mult, _, residual = body.increment(
                state["stress"], gravity() + body.Q @ p, state["excess"], None
            )
            peak = np.linalg.norm(du0.reshape(-1, 2), axis=1).max()
            if peak > 0.02 * np.ptp(xy[:, 1]):
                warnings.append(
                    f"Initial equilibrium movement {peak:.4g} ft before zeroing. Check small-strain validity and stability."
                )
            state["plastic"] += mult
        if isinstance(law, Composite):
            law = assign(False)
        finite = None
        if state["finite"]:
            from fem_finite import FiniteElastic

            if a["plastic"] is False:
                finite = FiniteElastic(body)
            else:
                from fem_finite import FiniteIncremental

                body = setup(p)
                finite = FiniteIncremental(body, state["stress"], state["u"].ravel())
                warnings.append(
                    "Finite plasticity uses incremental corotated logarithmic strain with reference loads. Check convergence with smaller steps."
                )
            base = (
                finite.evaluate(state["u"].ravel())[0]
                if a["plastic"] is False
                else finite.carried_force()
            )
        else:
            base = body.internal(state["stress"]) - body.Q @ (p + state["excess"])
        if a["interaction"] == "contact" and members:
            from fem_contact import Interfaces

            contact = Interfaces(mesh, members, state["stress"])
            base += contact.start()
        else:
            for m in members.values():
                base += m["P"].T @ (m["K"] @ m["local"])
        if a["reinforcement"]:
            if safety or mesh.radial or finite:
                raise ValueError(
                    "Axial reinforcement requires a small-strain plane-strain deformation run."
                )
            from fem_reinforcement import Reinforcement

            ties = Reinforcement(
                mesh, a["reinforcement"], old.get("ties", {}) if old else {}
            )
            base += ties.evaluate(np.zeros(2 * len(xy)))[0]
        start_load = base - gravity()
        if released is not None:
            fixed = dynamic_fixed
            # Retain pre-existing static reactions on edges that switch to dashpots.
            loads[released] += start_load[released]
        if a["coupled"] and a["order"] > 1 and not a["dynamic"] and not joint:
            # Vermeer–Verruijt screen for saturated 1D consolidation, per parent.
            wet = p[mesh.cells].max(axis=1) > 0
            h = np.repeat(np.ptp(xy[mesh.parent[:, :3], 1], axis=1), mesh.order**2)
            divisor = 40 if mesh.order == 2 else 80
            critical = (
                h**2
                * (62.4 / (law.K + 4 * law.G / 3) + prop("ss"))
                / (divisor * mesh.k[:, 1])
            )
            limit = np.max(critical[wet], initial=0.0)
            if a["days"] / a["steps"] < limit:
                warnings.append(
                    f"Step below the 1D consolidation screening time ({limit:.3g} days). Check for pressure oscillations and refine the mesh."
                )
    trace = []
    dynamics = None
    duration = a["days"] / a["steps"]
    previous_fraction = 0.0
    if not only_flow and a["thermal"] == "advection" and a["flow"] == "line":
        raise ValueError("Select a flow solution to compute heat advection.")
    for j in range(1, a["steps"] + 1):
        if check:
            check()
        if not joint and (j == 1 or a["flow"] in ("transient", "richards_biot")):
            state["head"], err = hydraulics(mesh, a, heads, source, state["head"])
            balance = max(balance, err)
        p = pressure()
        if not only_flow:
            body = setup(p)
            f = min(1.0, j / (a["steps"] * a["ramp"])) if a["ramp"] else 1.0
            force = gravity() + start_load * (1 - f) + loads * f + body.Q @ p
            if ties:
                body.ties = ties
                ties.fraction = f
            if contact:
                body.contact = contact
                contact.fraction = f
            for m in ([] if contact else members.values()):
                P, K = m["P"], m["K"]
                body.members += P.T @ K @ P
                force -= P.T @ (K @ m["local"])
            dt = duration if a["coupled"] else None
            strain = fluid = 0.0
            iterate_heat = joint and a["thermal"] in ("advection", "freezing")
            if a["thermal"] != "off" and not iterate_heat:
                before = state["temperature"]
                flux = None
                if a["thermal"] == "advection":
                    flux = mesh.darcy_flux(state["head"])
                    if rich:
                        psi = (state["head"] - xy[:, 1])[mesh.cells].mean(1)
                        for selection, curve in mesh.groups:
                            flux[selection] *= curve(psi[selection])[0][:, None]
                wet = p[mesh.cells].max(axis=1) > 0
                porosity = prop("theta_s")
                latent = 8990.0 * porosity * wet if a["thermal"] == "freezing" else None
                state["temperature"] = temperature(
                    mesh,
                    before,
                    prop("heat_k"),
                    prop("heat_c"),
                    a["temp_top"],
                    a["temp_base"],
                    None if a["thermal"] == "steady" else duration,
                    flux,
                    latent=latent,
                )
                strain, fluid = thermal_load(
                    mesh,
                    state["temperature"] - before,
                    prop("expansion") * 1e-6,
                    porosity,
                    a["water_expansion"] * 1e-6,
                    wet,
                )
            imposed = None
            if a["top_shift"]:
                imposed = np.zeros(2 * len(xy))
                imposed[2 * mesh.top + 1] = (
                    -a["top_shift"] * (f - previous_fraction) / 12
                )
                previous_fraction = f
            if a["dynamic"]:
                if dynamics is None:
                    added = csr_matrix(body.members.shape)
                    if not contact:
                        for m in members.values():
                            added += m["P"].T @ m["mass"] @ m["P"]
                    dynamics = Newmark(body, weight(), a, added_mass=added)
                    state["velocity"][fixed] = 0.0
                    init_force = force.copy()
                    if a["ramp"]:
                        init_force -= f * (loads - start_load)
                    if dt is not None:
                        init_force += body.Q @ state["excess"]
                    if ties:
                        ties.fraction = 0.0 if a["ramp"] else f
                        init_force -= ties.evaluate(np.zeros(2 * len(xy)))[0]
                        ties.fraction = f
                    if contact:
                        contact.fraction = 0.0 if a["ramp"] else f
                        init_force -= contact.initialize_dynamics(dynamics)
                        contact.fraction = f
                    dynamics.start(state, body, init_force)
                    h = (
                        2
                        * mesh.area
                        / np.linalg.norm(
                            np.diff(xy[mesh.cells[:, [0, 1, 2, 0]]], axis=1), axis=2
                        ).max(1)
                    )
                    cp = np.sqrt((law.K + 4 * law.G / 3) * G / weight())
                    limit = np.min(h / cp)
                    if dynamics.dt > limit:
                        warnings.append(
                            f"Dynamic step exceeds the minimum element P-wave transit time ({limit:.3g} s). Refine time sampling."
                        )
                    if (
                        not a["motion"]
                        and a["frequency"] * dynamics.dt >= 0.5
                        and a["accel"]
                    ):
                        raise ValueError(
                            "Harmonic input at or above Nyquist. Increase steps."
                        )
                force = dynamics.prepare(state, body, force, j)
                if contact:
                    contact.prepare(dynamics, j)
            flow = None
            if joint:
                flow = RichardsBalance(
                    body,
                    state["head"] + state["excess"] / 62.4,
                    heads,
                    source,
                    duration,
                    p,
                    prop("theta_s"),
                    (
                        state["temperature"]
                        if a["thermal"] != "off" and not iterate_heat
                        else None
                    ),
                    a["change_k"],
                    state["volumetric"],
                )
            if iterate_heat:
                from fem_thermal import coupled_step

                du, stress, dp, mult, _, err = coupled_step(
                    body, state, flow, force, dt, imposed, a, prop
                )
            elif finite:
                du, stress, volume_ratio, err = finite.solve(
                    state["u"].ravel(), force, imposed
                )
                mult = getattr(finite, "mult", np.zeros(len(mesh.cells)))
                dp = np.zeros(len(xy))
            else:
                du, stress, dp, mult, _, err = body.increment(
                    state["stress"],
                    force,
                    state["excess"],
                    dt,
                    strain=strain,
                    fluid=fluid,
                    imposed=imposed,
                    richards=flow,
                )
            state["volumetric"] += np.einsum(
                "ei,ei->e", body.B[:, :3].sum(axis=1), du[body.dofs]
            )
            if joint:
                state["head"] = dp
                balance = max(balance, flow.balance)
                p = flow.pressure
                dp = np.zeros_like(p)
            residual = max(residual, err)
            state["stress"] = stress
            state["excess"] = dp
            state["plastic"] += mult
            state["u"] += du.reshape(-1, 2)
            if dynamics:
                dynamics.accept(state, du, j)
            for m in ([] if contact else members.values()):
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
    if a["flow"] == "darcy" and fields["psi"].min() < -1e-6:
        warnings.append(
            "Negative pressure head in saturated flow. Check Richards flow."
        )
    if a["flow"] == "line" and a["drains"]:
        warnings.append(
            "With drawn water, internal drains fix excess pressure at zero. A flow solution is required to apply their prescribed total head."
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
        if joint:
            fields["relative_k"] = flow.factor
            fields["saturation"] = retention(mesh, state["head"])[2]
            warnings.append(
                "Richards–Biot solves total head directly. Excess is zero by convention. Head, internal drain and flux boundaries control drainage."
            )
        if mesh.radial:
            fields["hoop"] = -state["stress"][:, 2]
        if a["suction"]:
            fields["effective_pressure"] = fields["pore"]
            fields["pore"] = 62.4 * fields["psi"] + state["excess"]
        if state["heated"]:
            fields["temperature"] = state["temperature"]
            if a["thermal"] == "freezing":
                fields["ice_fraction"] = np.clip(-state["temperature"], 0.0, 1.0)
            if joint and iterate_heat:
                from fem_thermal import vapor_density

                fields["vapor"] = 1000 * vapor_density(
                    state["temperature"], fields["psi"]
                )
        state["pc"].fill(0)
        state["void"].fill(0)
        state["advanced"].fill(0)
        state["delayed"].fill(0)
        for ids, material in getattr(law, "groups", []):
            if isinstance(material, hard.HistoryLaw):
                h = material.history
                state["advanced"][ids] = h
                if isinstance(material, (hard.CapLaw, hard.SekiguchiOhta)):
                    state["pc"][ids] = h[:, hard.PC]
                    fields["pc"] = state["pc"]
                if h[0, hard.FAMILY] == 6:
                    from fem_concrete import AGE, CRACK, CRUSH

                    for name, col, scale in [
                        ("concrete_age", AGE, 1.0),
                        ("crack_strain", CRACK, 100.0),
                        ("crush_strain", CRUSH, 100.0),
                    ]:
                        fields.setdefault(name, np.zeros(len(mesh.cells)))[ids] = (
                            scale * h[:, col]
                        )
                    continue
                for name, col, scale in [
                    ("hardening", hard.SHEAR, 100.0),
                    ("compaction", hard.BULK, 100.0),
                    ("reversals", hard.REVERSALS, 1.0),
                ]:
                    fields.setdefault(name, np.zeros(len(mesh.cells)))[ids] = (
                        scale * h[:, col]
                    )
            if isinstance(material, CamClay):
                state["pc"][ids] = material.pc
                state["void"][ids] = material.void
                fields["pc"] = state["pc"]
                fields["void"] = np.where(state["void"] > 0, state["void"], prop("e0"))
            if isinstance(material, DelayedElastic):
                state["delayed"][ids] = material.history
                fields["creep_vertical"] = -100 * state["delayed"][:, 1]
        if dynamics:
            fields["pga"] = dynamics.peak
            if a["motion_secondary"]:
                fields["pga_secondary"] = dynamics.peak_other
            fields["velocity"] = state["velocity"][:, dynamics.axis]
        if not a["suction"] and fields["pore"].min() < -0.01:
            warnings.append(
                "Negative combined pressure. Check saturation and pressure oscillations."
            )
        if finite:
            fields["volume_ratio"] = volume_ratio
        elif np.max(abs(state["u"])) > 0.02 * np.ptp(xy[:, 1]):
            warnings.append("Large displacement. Check small-strain validity.")
    if safety:
        # The elastic predictor balances current loads, member forces and
        # fixed pressures. Only incremental member stiffness enters the trials.
        from fem_reduction import search

        ssr, mechanism, movement = search(
            body,
            state["stress"],
            body.internal(state["stress"]),
            reduction_law,
            a,
            check,
        )
        fields = {
            "head": fields["head"],
            "psi": fields["psi"],
            "mechanism": mechanism,
            "movement": movement,
        }
        if ssr["upper"] is not None and ssr["upper"] <= 1:
            warnings.insert(
                0,
                "Sustained movement at or below original strength. Review slope stability.",
            )
        elif (
            ssr["lower"] is not None
            and ssr["upper"] is not None
            and ssr["lower"] <= 1 <= ssr["upper"]
        ):
            warnings.insert(
                0, "The strength bracket includes unity. Refine the analysis."
            )
        if ssr["factor"] is None:
            warnings.append(
                "Strength reduction unresolved. Inspect trial evidence and refine mesh or increase iterations."
            )
        if ssr["upper"] is None:
            warnings.append(
                "No sustained flow observed. Map shows the last trial only."
            )
    actions = {
        key: {
            "ends": m["ends"],
            "forces": (m["K"] @ m["local"]).reshape(-1, 2).tolist(),
        }
        for key, m in members.items()
    }
    if contact:
        for key, m in members.items():
            if "beam" in m:
                actions[key]["forces"] = m["action"].reshape(-1, 2).tolist()
                actions[key]["moments"] = m["beam"].moment.tolist()
            if key.startswith("pile") and "toe" in m:
                actions[key]["toe_lb"] = float(m["toe"] * m["object"]["spacing"])
            if "gap" in m:
                actions[key]["contact"] = {
                    "gap_in": (12 * m["gap"]).tolist(),
                    "slip_in": (12 * m["slip"]).tolist(),
                    "tractions_psf": m["traction"].tolist(),
                }
            else:
                actions[key]["pullout_in"] = 12 * float(m["draw"])
                if m["draw"] > 0:
                    warnings.append(f"{cad.title(key)} reached its pullout limit.")
    if ties:
        actions.update(ties.actions())
        state["ties"] = ties.history()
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
    record["radial"] = mesh.radial
    if dynamics:
        record["motion"] = {
            "incident": dynamics.incident,
            "probe": dynamics.probe,
            "axis": a["axis"],
            "trace": dynamics.trace,
        }
    if safety:
        record["ssr"] = ssr
    return state, record


def run(s, only_flow=False, progress=None, *, safety=False):
    """Recompute the entire prefix. Never seed a solve with a stored display field."""
    validate(s)
    if safety and only_flow:
        raise ValueError("Strength reduction requires mechanics.")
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
                safety=safety and i == cad.stage_index(s),
            )
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            raise ValueError(f"Stage {i + 1} · {exc}") from exc
        results.append(record)
    return results
