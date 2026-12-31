"""Map material regions onto the mechanical integration points of one stage."""

import numpy as np

import fem_hardening as hard
from fem_materials import CamClay, Composite, DelayedElastic, JointedRock
from gui import cad
from mohr_coulomb import HoekBrown, MohrCoulomb
from section_fem import SoilLaw

_HISTORY_MODELS = ("hs", "hss", "soft", "ssc", "adp", "cyclic", "so", "sov")


class StageMaterials:
    """Build the predictor and working laws from the same depth-adjusted properties."""

    def __init__(self, site, mesh, options, warnings):
        self.mesh = mesh
        self.options = options
        self.warnings = warnings
        self.palette = cad.palette(site)
        self.locations = getattr(mesh, "qpoints", mesh.xy[mesh.cells].mean(axis=1))
        x, z = self.locations.T
        self.depth = np.interp(x, site["x"], site["ground"]) - z
        prop = self.values
        self.parameters = (
            (prop("E") + self.depth * prop("E_grad")) * 1000,
            prop("nu"),
            prop("phi"),
            prop("c") + self.depth * prop("c_grad"),
        )

    def values(self, key):
        return np.array([material[key] for material in self.palette])[self.mesh.tags]

    def predictor(self, state, safety):
        """Use elastic confinement for laws requiring a starting stress history."""
        model = self.options["plastic"]
        if safety or type(model) is bool:
            return SoilLaw(*self.parameters, model is True and not safety)
        if model == "mc":
            return MohrCoulomb(
                *self.parameters, self.values("dilation"), self.values("tension")
            )
        return self.composite(state, confinement=True)

    def reduction_law(self):
        args, prop = self.parameters, self.values
        options, warnings = self.options, self.warnings
        if options["plastic"] == "hb":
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
        elif options["plastic"] == "su":
            reduction_law = MohrCoulomb(
                args[0], args[1], 0.0, prop("su"), 0.0, prop("tension")
            )
        else:
            reduction_law = MohrCoulomb(*args, prop("dilation"), prop("tension"))
            if options["plastic"] != "mc":
                warnings.append(
                    "This strength reduction uses the specified Mohr–Coulomb envelope for all layers. Check the effective strength inputs."
                )
        warnings.append(
            "SSR uses a linear elastic predictor for the selected stage and freezes final pore pressures. Trial movements are numerical indicators."
        )
        return reduction_law

    def composite(self, state, *, confinement=False):
        groups = []
        for tag in np.unique(self.mesh.tags):
            ids = np.flatnonzero(self.mesh.tags == tag)
            material = self._material(self.palette[tag], ids, state, confinement)
            groups.append((ids, material))
        return Composite(groups, len(self.mesh.cells))

    def _material(self, region, ids, state, confinement):
        mesh, options = self.mesh, self.options
        model = region["law"] if options["plastic"] == "mixed" else options["plastic"]

        def value(key):
            return self.values(key)[ids]

        E, nu, phi, c = (x[ids] for x in self.parameters)
        if model == "mc":
            material = MohrCoulomb(E, nu, phi, c, value("dilation"), value("tension"))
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
                region,
                length,
                state["advanced"][ids],
                options["days"] / options["steps"],
            )
            self.warnings.append(
                "Concrete uses E at 28 days, fracture-energy softening and a held-stress creep approximation. Verify member age and mesh sensitivity."
            )
        elif model == "creep":
            material = DelayedElastic(
                E, nu, value("creep"), value("retardation"), state["delayed"][ids]
            )
            material.dt = 0.0 if confinement else options["days"] / options["steps"]
        elif model in _HISTORY_MODELS and not confinement:
            return self._history_law(model, region, ids, state, c)
        elif model == "mcc" and not confinement:
            return self._cam_clay(state, ids, nu, value)
        else:
            material = SoilLaw(E, nu, phi, c, model is True)
        return material

    def _history_law(self, model, region, ids, state, c):
        mesh, options, warnings = self.mesh, self.options, self.warnings
        group = (state["stress"][ids], region, state["advanced"][ids])
        if model in ("hs", "hss"):
            material = hard.HardeningSoil(*group, small=model == "hss", cohesion=c)
        elif model in ("soft", "ssc"):
            material = hard.SoftSoil(
                *group,
                creep=model == "ssc",
                dt=options["days"] / options["steps"],
                cohesion=c,
            )
        elif model in ("so", "sov"):
            material = hard.SekiguchiOhta(
                *group, viscous=model == "sov", dt=options["days"] / options["steps"]
            )
        elif model == "adp":
            if mesh.radial:
                raise ValueError("The ADP shear ellipse requires plane strain.")
            material = hard.AnisotropicClay(*group, depth=self.depth[ids])
        else:
            material = hard.CyclicSand(*group, cohesion=c)
            if not options["coupled"]:
                warnings.append(
                    "Cyclic sand without fluid coupling cannot generate excess water pressure."
                )
        warnings.append(
            f"{region['name']} uses an experimental history-dependent law. Verify calibration, initial stress and step size."
        )
        return material

    def _cam_clay(self, state, ids, nu, value):
        warnings = self.warnings
        previous = (state["pc"][ids] > 0) & (state["advanced"][ids, hard.FAMILY] == 0)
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
        return material

    def save_history(self, law, state, fields):
        """Carry only histories produced by the current material in each region."""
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
                self._history_fields(fields, ids, h)
            if isinstance(material, CamClay):
                state["pc"][ids] = material.pc
                state["void"][ids] = material.void
                fields["pc"] = state["pc"]
                fields["void"] = np.where(
                    state["void"] > 0, state["void"], self.values("e0")
                )
            if isinstance(material, DelayedElastic):
                state["delayed"][ids] = material.history
                fields["creep_vertical"] = -100 * state["delayed"][:, 1]

    def _history_fields(self, fields, ids, history):
        if history[0, hard.FAMILY] == 6:
            from fem_concrete import AGE, CRACK, CRUSH

            columns = (
                ("concrete_age", AGE, 1.0),
                ("crack_strain", CRACK, 100.0),
                ("crush_strain", CRUSH, 100.0),
            )
        else:
            columns = (
                ("hardening", hard.SHEAR, 100.0),
                ("compaction", hard.BULK, 100.0),
                ("reversals", hard.REVERSALS, 1.0),
            )
        for name, col, scale in columns:
            if name not in fields:
                fields[name] = np.zeros(len(self.mesh.cells))
            fields[name][ids] = scale * history[:, col]
