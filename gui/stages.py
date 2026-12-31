"""Construction sequence driver. All coordinates refer to the undeformed site."""

import math

import numpy as np
from matplotlib.tri import LinearTriInterpolator
from scipy.sparse import csr_matrix, eye, kron

import fem_hardening as hard
from fem_dynamics import G, Newmark
from fem_flow import RichardsBalance, retention
from fem_materials import Composite
from fem_mesh import mark
from fem_thermal import temperature, thermal_load
from gui import cad, stage_results
from gui.site_model import Column, at, validate
from gui.site_results import section_mesh
from gui.stage_materials import StageMaterials
from section_fem import Body, frame, interpolation

_RICHARDS = ("steady", "transient", "richards_biot")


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
    if safety and s["analysis"]["adapt"]:
        from fem_reduction import mechanism_marks, mesh_record

        history = []
        for level in range(s["analysis"]["adapt"] + 1):
            # Rebuild every trial from the preceding construction stage.
            state, record = _solve(
                s, old, only_flow, stations, check, refinements, True
            )
            mesh = state["mesh"]
            cells = getattr(mesh, "parent", mesh.cells)
            info = record["ssr"]
            row = mesh_record(info, len(cells), history[-1] if history else None)
            history.append(row)
            if row["stable"] or level == s["analysis"]["adapt"]:
                break
            marked = mechanism_marks(cells, record["fields"]["mechanism"])
            if not len(marked):
                break
            refinements.append(marked)
        info["mesh_history"] = history
        info["mesh_converged"] = history[-1]["stable"]
        if not info["mesh_converged"]:
            record["warnings"].append(
                "Mesh convergence not established. Check the failure surface and refine further."
            )
        return state, record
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


def _stage_options(s, old, only_flow, safety):
    """Validate combinations and normalize dynamic time without changing the project."""
    options = s["analysis"]
    if options["dynamic"] and not only_flow:
        if safety or options["top_shift"]:
            raise ValueError(
                "Dynamic stages require no imposed top movement and no simultaneous strength reduction."
            )
        if options["radial"] and (
            options["axis"] == "x" or options["motion_secondary"]
        ):
            raise ValueError("Axisymmetric input motion must be vertical.")
        if options["viscous"] in ("sides", "both", "free_field") and (
            options["left"] != "free" or options["right"] != "free"
        ):
            raise ValueError("Release both sides for viscous side boundaries.")
        if options["viscous"] == "free_field" and (
            options["radial"] or options["base"] != "xy"
        ):
            raise ValueError(
                "Free-field columns require plane strain and a fixed base."
            )
        if options["viscous"] in ("base", "both") and options["base"] != "free":
            raise ValueError("Release the base to apply viscous base damping.")
        options = dict(options, days=options["seconds"] / 86400)
    if old and options["radial"] != old["mesh"].radial:
        raise ValueError("Keep the same geometry formulation throughout construction.")
    if (
        options["radial"]
        and not only_flow
        and any(on and cad.kind(k) != "strip" for k, on in s["enabled"].items())
    ):
        raise ValueError(
            "Axisymmetry requires radial pressure spans. Disable planar members."
        )
    joint = options["flow"] == "richards_biot" and not only_flow
    if joint:
        if safety or not options["coupled"]:
            raise ValueError(
                "Richards–Biot requires coupling on and a deformation run."
            )
        options = dict(options, suction=True)
    return options


def _initial_state(s, options, old, mesh, only_flow, safety):
    xy = mesh.xy
    water = np.interp(xy[:, 0], s["x"], s["water"])
    state = transfer(old, mesh, water, options["temp"])
    state["heated"] = options["thermal"] != "off" or bool(old and old.get("heated"))
    if not options["dynamic"]:
        state["velocity"].fill(0)
        state["acceleration"].fill(0)
    state["mesh"] = mesh
    state["finite"] = options["finite"] and not only_flow
    if old and state["finite"] != old.get("finite", False):
        raise ValueError("Keep the same finite-strain formulation across stages.")
    if state["finite"]:
        if (
            safety
            or options["dynamic"]
            or options["thermal"] != "off"
            or options["initial"] != "zero"
            or options["plastic"] == "mixed"
            and any(m["law"] in ("joint", "adp", "so", "sov") for m in cad.palette(s))
            or options["plastic"] in ("joint", "adp", "so", "sov")
            or options["flow"] != "line"
            or options["suction"]
            or options["coupled"]
            or (water > xy[:, 1] + 1e-9).any()
            or options["adapt"]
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

    if options["flow"] == "line":
        state["head"] = water
    return state


class _Mechanics:
    """A single trial mesh and load path. Retries always get a fresh instance."""

    def __init__(self, site, options, state, warnings, safety):
        self.options = options
        self.state = state
        self.mesh = mesh = state["mesh"]
        self.warnings = warnings
        self.initial = state["u"].copy()
        self.duration = options["days"] / options["steps"]
        self.joint = options["flow"] == "richards_biot"
        self.iterate_heat = self.joint and options["thermal"] in (
            "advection",
            "freezing",
        )
        self.fixed = restraints(mesh, options)
        self.materials = StageMaterials(site, mesh, options, warnings)
        if (
            safety
            and options["interaction"] == "contact"
            and any(on and cad.kind(k) != "strip" for k, on in site["enabled"].items())
        ):
            raise ValueError("Strength reduction requires bonded or disabled members.")
        self.reduction_law = self.materials.reduction_law() if safety else None
        self.law = self.materials.predictor(state, safety)
        self.members, self.loads = install(site, mesh, state["members"])
        self.contact = self.ties = self.finite = self.dynamics = self.flow = None
        self.volume_ratio = None
        self.previous_fraction = 0.0
        self.residual = 0.0
        self.balance = 0.0

    def _pressure(self):
        mesh, state = self.mesh, self.state
        prop = self.materials.values
        psi = state["head"] - mesh.xy[:, 1]
        if not self.options["suction"]:
            return np.maximum(0.0, 62.4 * psi)
        if self.options["flow"] in _RICHARDS:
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

    def _unit_weight(self):
        mesh, prop = self.mesh, self.materials.values
        return np.where(
            (self.state["head"] - mesh.xy[:, 1])[mesh.cells].mean(axis=1) > 0,
            prop("sat"),
            prop("gamma"),
        )

    def _gravity(self, body):
        mesh, xy = self.mesh, self.mesh.xy
        if not self.options["weight"]:
            return np.zeros(2 * len(xy))
        density = self._unit_weight()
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

    def _body(self, p, fixed):
        mesh, xy, options = self.mesh, self.mesh.xy, self.options
        drains = self.state["head"] < xy[:, 1] - 1e-9
        if options["drain"] in ("top", "both", "all"):
            drains[mesh.top] = True
        if options["drain"] in ("base", "both", "all"):
            drains[mesh.base] = True
        if options["drain"] in ("sides", "all"):
            drains[(xy[:, 0] == xy[:, 0].min()) | (xy[:, 0] == xy[:, 0].max())] = True
        drains[mesh.drain_nodes] = True
        wet = p[mesh.cells].max(axis=1) > 0
        # Exclude pressure DOFs without any saturated incident element, even
        # at the water line. Zero storage otherwise leaves an empty row.
        drains |= np.bincount(mesh.cells[wet].ravel(), minlength=len(xy)) == 0
        return Body(mesh, self.law, fixed, drains, self.materials.values("ss"), wet)

    def _static_restraints(self):
        """Hold compliant boundaries fixed during static initialization."""
        options = self.options
        if options["dynamic"] and options["viscous"] != "none":
            static = dict(options, dynamic=False)
            if options["viscous"] in ("base", "both"):
                static["base"] = "xy"
                self.warnings.append(
                    "Compliant base uses upward incident motion. Displacement and velocity use absolute coordinates."
                )
            if options["viscous"] in ("sides", "both", "free_field"):
                static.update(left="x", right="x")
            return restraints(self.mesh, static)
        return self.fixed

    def initialize(self, site, old, safety):
        options, state = self.options, self.state
        static = self._static_restraints()
        self.pressure = self._pressure()
        body = self._body(self.pressure, static)
        # Establish drained in-situ stresses before applying structural forces.
        if old is None and options["initial"] != "zero":
            self._equilibrate(site, body)
        if isinstance(self.law, Composite):
            self.law = self.materials.composite(state)
        if state["finite"]:
            base = self._finite_force(body)
        else:
            base = body.internal(state["stress"]) - body.Q @ (
                self.pressure + state["excess"]
            )
        self._add_structures(base, old, safety)
        self.start_load = base - self._gravity(body)
        # Keep the static reactions on edges that switch to dashpots.
        released = (static & ~self.fixed).ravel()
        self.loads[released] += self.start_load[released]
        if (
            options["coupled"]
            and options["order"] > 1
            and not options["dynamic"]
            and not self.joint
        ):
            self._check_consolidation_step()

    def _equilibrate(self, site, body):
        options, state = self.options, self.state
        if options["initial"] == "k0":
            if not options["weight"]:
                raise ValueError("K₀ requires self-weight.")
            for idx, (x, z) in enumerate(self.materials.locations):
                col = Column(site, x)
                sv = col.column.stresses(col.ground - z)[1]
                state["stress"][idx, :3] = [
                    -options["k0"] * sv,
                    -sv,
                    -options["k0"] * sv,
                ]
        du0, state["stress"], _, mult, _, self.residual = body.increment(
            state["stress"],
            self._gravity(body) + body.Q @ self.pressure,
            state["excess"],
            None,
        )
        peak = np.linalg.norm(du0.reshape(-1, 2), axis=1).max()
        if peak > 0.02 * np.ptp(self.mesh.xy[:, 1]):
            self.warnings.append(
                f"Initial equilibrium movement {peak:.4g} ft before zeroing. Check small-strain validity and stability."
            )
        state["plastic"] += mult

    def _finite_force(self, body):
        from fem_finite import FiniteElastic

        state = self.state
        if self.options["plastic"] is False:
            self.finite = FiniteElastic(body)
            return self.finite.evaluate(state["u"].ravel())[0]

        from fem_finite import FiniteIncremental

        body = self._body(self.pressure, self.fixed)
        self.finite = FiniteIncremental(body, state["stress"], state["u"].ravel())
        self.warnings.append(
            "Finite plasticity uses incremental corotated logarithmic strain with reference loads. Check convergence with smaller steps."
        )
        return self.finite.carried_force()

    def _add_structures(self, base, old, safety):
        mesh, options, members = self.mesh, self.options, self.members
        if options["interaction"] == "contact" and members:
            from fem_contact import Interfaces

            self.contact = Interfaces(mesh, members, self.state["stress"])
            base += self.contact.start()
        else:
            for m in members.values():
                base += m["P"].T @ (m["K"] @ m["local"])
        if options["reinforcement"]:
            if mesh.radial or self.finite:
                raise ValueError(
                    "Axial reinforcement requires a small-strain plane-strain run."
                )
            from fem_reinforcement import Reinforcement

            self.ties = Reinforcement(
                mesh, options["reinforcement"], old.get("ties", {}) if old else {}
            )
            base += self.ties.evaluate(np.zeros(2 * len(mesh.xy)))[0]

    def _check_consolidation_step(self):
        mesh, xy, law = self.mesh, self.mesh.xy, self.law
        # Vermeer–Verruijt screen for saturated 1D consolidation, per parent.
        wet = self.pressure[mesh.cells].max(axis=1) > 0
        h = np.repeat(np.ptp(xy[mesh.parent[:, :3], 1], axis=1), mesh.order**2)
        divisor = 40 if mesh.order == 2 else 80
        critical = (
            h**2
            * (62.4 / (law.K + 4 * law.G / 3) + self.materials.values("ss"))
            / (divisor * mesh.k[:, 1])
        )
        limit = np.max(critical[wet], initial=0.0)
        if self.duration < limit:
            self.warnings.append(
                f"Step below the 1D consolidation screening time ({limit:.3g} days). Check for pressure oscillations and refine the mesh."
            )

    def _force(self, body, fraction):
        """Interpolate external loads and assemble member reactions for this step."""
        force = (
            self._gravity(body)
            + self.start_load * (1 - fraction)
            + self.loads * fraction
            + body.Q @ self.pressure
        )
        if self.ties:
            body.ties = self.ties
            self.ties.fraction = fraction
        if self.contact:
            body.contact = self.contact
            self.contact.fraction = fraction
        else:
            for m in self.members.values():
                P, K = m["P"], m["K"]
                body.members += P.T @ K @ P
                force -= P.T @ (K @ m["local"])
        return force

    def _thermal_load(self):
        options, state, mesh = self.options, self.state, self.mesh
        prop = self.materials.values
        before = state["temperature"]
        flux = None
        if options["thermal"] == "advection":
            flux = mesh.darcy_flux(state["head"])
            if options["flow"] in _RICHARDS:
                psi = (state["head"] - mesh.xy[:, 1])[mesh.cells].mean(1)
                for selection, curve in mesh.groups:
                    flux[selection] *= curve(psi[selection])[0][:, None]
        wet = self.pressure[mesh.cells].max(axis=1) > 0
        porosity = prop("theta_s")
        latent = 8990.0 * porosity * wet if options["thermal"] == "freezing" else None
        state["temperature"] = temperature(
            mesh,
            before,
            prop("heat_k"),
            prop("heat_c"),
            options["temp_top"],
            options["temp_base"],
            None if options["thermal"] == "steady" else self.duration,
            flux,
            latent=latent,
        )
        return thermal_load(
            mesh,
            state["temperature"] - before,
            prop("expansion") * 1e-6,
            porosity,
            options["water_expansion"] * 1e-6,
            wet,
        )

    def _start_dynamics(self, body, force, fraction):
        options, state, xy = self.options, self.state, self.mesh.xy
        ties, contact = self.ties, self.contact
        added = csr_matrix(body.members.shape)
        if not contact:
            for m in self.members.values():
                added += m["P"].T @ m["mass"] @ m["P"]
        dynamics = Newmark(body, self._unit_weight(), options, added_mass=added)
        state["velocity"][self.fixed] = 0.0
        init_force = force.copy()
        if options["ramp"]:
            init_force -= fraction * (self.loads - self.start_load)
        if options["coupled"]:
            init_force += body.Q @ state["excess"]
        if ties:
            ties.fraction = 0.0 if options["ramp"] else fraction
            init_force -= ties.evaluate(np.zeros(2 * len(xy)))[0]
            ties.fraction = fraction
        if contact:
            contact.fraction = 0.0 if options["ramp"] else fraction
            init_force -= contact.initialize_dynamics(dynamics)
            contact.fraction = fraction
        dynamics.start(state, body, init_force)
        self.dynamics = dynamics
        self._check_wave_resolution(dynamics.dt)

    def _check_wave_resolution(self, dt):
        mesh, xy, law, options = self.mesh, self.mesh.xy, self.law, self.options
        h = (
            2
            * mesh.area
            / np.linalg.norm(
                np.diff(xy[mesh.cells[:, [0, 1, 2, 0]]], axis=1), axis=2
            ).max(1)
        )
        cp = np.sqrt((law.K + 4 * law.G / 3) * G / self._unit_weight())
        limit = np.min(h / cp)
        if dt > limit:
            self.warnings.append(
                f"Dynamic step exceeds the minimum element P-wave transit time ({limit:.3g} s). Refine time sampling."
            )
        if (
            not options["motion"]
            and options["frequency"] * dt >= 0.5
            and options["accel"]
        ):
            raise ValueError("Harmonic input at or above Nyquist. Increase steps.")

    def _flow_balance(self, body, heads, source):
        state, options = self.state, self.options
        return RichardsBalance(
            body,
            state["head"] + state["excess"] / 62.4,
            heads,
            source,
            self.duration,
            self.pressure,
            self.materials.values("theta_s"),
            (
                state["temperature"]
                if options["thermal"] != "off" and not self.iterate_heat
                else None
            ),
            options["change_k"],
            state["volumetric"],
        )

    def _increment(self, body, force, imposed, strain, fluid):
        options, state = self.options, self.state
        dt = self.duration if options["coupled"] else None
        if self.iterate_heat:
            from fem_thermal import coupled_step

            return coupled_step(
                body,
                state,
                self.flow,
                force,
                dt,
                imposed,
                options,
                self.materials.values,
            )
        if self.finite:
            du, stress, self.volume_ratio, err = self.finite.solve(
                state["u"].ravel(), force, imposed
            )
            mult = getattr(self.finite, "mult", np.zeros(len(self.mesh.cells)))
            return du, stress, np.zeros(len(self.mesh.xy)), mult, None, err
        return body.increment(
            state["stress"],
            force,
            state["excess"],
            dt,
            strain=strain,
            fluid=fluid,
            imposed=imposed,
            richards=self.flow,
        )

    def advance(self, step, heads, source):
        options, state = self.options, self.state
        self.pressure = self._pressure()
        self.body = body = self._body(self.pressure, self.fixed)
        fraction = (
            min(1.0, step / (options["steps"] * options["ramp"]))
            if options["ramp"]
            else 1.0
        )
        force = self._force(body, fraction)
        strain = fluid = 0.0
        if options["thermal"] != "off" and not self.iterate_heat:
            strain, fluid = self._thermal_load()
        imposed = None
        if options["top_shift"]:
            imposed = np.zeros(2 * len(self.mesh.xy))
            imposed[2 * self.mesh.top + 1] = (
                -options["top_shift"] * (fraction - self.previous_fraction) / 12
            )
            self.previous_fraction = fraction
        if options["dynamic"]:
            if self.dynamics is None:
                self._start_dynamics(body, force, fraction)
            force = self.dynamics.prepare(state, body, force, step)
            if self.contact:
                self.contact.prepare(self.dynamics, step)
        if self.joint:
            self.flow = self._flow_balance(body, heads, source)
        du, stress, dp, mult, _, err = self._increment(
            body, force, imposed, strain, fluid
        )
        state["volumetric"] += np.einsum(
            "ei,ei->e", body.B[:, :3].sum(axis=1), du[body.dofs]
        )
        if self.joint:
            state["head"] = dp
            self.balance = max(self.balance, self.flow.balance)
            self.pressure = self.flow.pressure
            dp = np.zeros_like(self.pressure)
        self.residual = max(self.residual, err)
        state["stress"] = stress
        state["excess"] = dp
        state["plastic"] += mult
        state["u"] += du.reshape(-1, 2)
        if self.dynamics:
            self.dynamics.accept(state, du, step)
        if not self.contact:
            for member in self.members.values():
                member["local"] += member["P"] @ du


def _solve(s, old, only_flow, stations, check, refinements, safety):
    """Solve one stage on one mesh, without retry or adaptive refinement."""
    options = _stage_options(s, old, only_flow, safety)
    mesh, heads, source = section_mesh(
        s,
        options["mesh"],
        options["flow"] in _RICHARDS,
        stations,
        graded=not options["dynamic"] and (options["coupled"] or options["order"] == 1),
        refinements=refinements,
        order=options["order"],
    )
    state = _initial_state(s, options, old, mesh, only_flow, safety)
    warnings = []
    if options["dynamic"] and options["viscous"] == "free_field":
        warnings.append(
            "Free-field boundaries use elastic side columns initialized at rest. Check edge stratigraphy and wave resolution."
        )
    mechanics = None if only_flow else _Mechanics(s, options, state, warnings, safety)
    if refinements:
        warnings.append(
            f"Adaptive refinement · {len(refinements)} pass(es), {len(mesh.xy)} nodes."
        )
    if mechanics:
        mechanics.initialize(s, old, safety)
    trace = []
    balance = 0.0
    joint = mechanics is not None and mechanics.joint
    if (
        not only_flow
        and options["thermal"] == "advection"
        and options["flow"] == "line"
    ):
        raise ValueError("Select a flow solution to compute heat advection.")
    for j in range(1, options["steps"] + 1):
        if check:
            check()
        if not joint and (j == 1 or options["flow"] in ("transient", "richards_biot")):
            state["head"], err = hydraulics(mesh, options, heads, source, state["head"])
            balance = max(balance, err)
        if mechanics:
            mechanics.advance(j, heads, source)
        trace.append(
            [
                j * options["days"] / options["steps"],
                float(state["head"].min()),
                float(state["head"].max()),
                float(-12 * state["u"][:, 1].min()),
                float(state["excess"].max()),
            ]
        )

    state["members"] = mechanics.members if mechanics else {}
    fields = stage_results.flow_fields(s, state, old, warnings)
    actions = {}
    if mechanics:
        stage_results.mechanical_fields(s, state, fields, mechanics, warnings)
        if safety:
            fields, ssr = stage_results.strength_reduction(
                mechanics.body,
                state,
                fields,
                mechanics.reduction_law,
                options,
                check,
                warnings,
            )
        actions = stage_results.member_actions(
            state, mechanics.contact, mechanics.ties, warnings
        )
        balance = max(balance, mechanics.balance)
    record = {
        "nodes": mesh.xy.tolist(),
        "cells": mesh.cells.tolist(),
        "fields": {k: v.tolist() for k, v in fields.items()},
        "history": trace,
        "actions": actions,
        "balance": balance,
        "residual": float(mechanics.residual) if mechanics else 0.0,
        "warnings": warnings,
    }
    dynamics = mechanics.dynamics if mechanics else None
    record["radial"] = mesh.radial
    if dynamics:
        record["motion"] = {
            "incident": dynamics.incident,
            "probe": dynamics.probe,
            "axis": options["axis"],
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
