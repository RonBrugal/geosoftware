"""Single axial pile capacity. Inputs in ft, pcf, degrees and psf. Forces in lb.

See PILE_CAPACITY.md for soil definitions, stage conventions, input examples,
method domains and source manuals. This module does not check structural strength.
"""

import itertools
import math
from bisect import bisect_right
from math import pi, radians, sin, tan

from cli import print_header, prompt_float
from pile_methods import (
    aashto_shaft,
    aashto_toe,
    bearing_factor,
    checked,
    interpolate,
    nordlund_shaft,
    nordlund_toe,
    peck,
    rock_shaft,
    rock_toe,
    tomlinson,
)

__all__ = ["PileGeotechnicalCapacity"]


class PileGeotechnicalCapacity:
    """Layer depths measured down from grade. L is toe depth below grade."""

    GAMMA_W = 62.4
    PA = 2116.0
    NC_STAR = 9.0
    GAMMA_CONCRETE = 150.0
    K_DRIVEN = 1.0
    COHESIVE_PHI = 1.0

    def __init__(
        self,
        pile_diameter,
        embedded_length,
        layers=None,
        pile_type="driven",
        shape="circular",
        gamma=120.0,
        phi=30.0,
        cohesion=0.0,
        gamma_sat=None,
        gwt_depth=None,
        K=None,
        delta_ratio=None,
        alpha=None,
        Nq_star=None,
        fs=3.0,
        *,
        method="classic",
        stage="ultimate",
        head_depth=0.0,
        long_scour=0.0,
        local_scour=0.0,
        soft_depth=0.0,
        drag_depth=0.0,
        tip_side="below",
        wall_thickness=None,
        steel_area=None,
        flange_width=None,
        pile_gamma=None,
        plug="auto",
        uplift_ratio=1.0,
        ks_ratio=1.0,
        adhesion="general",
        spt=None,
        concrete_fc=None,
        shaft_limit=None,
        toe_limit=None,
        helices=None,
        helical_adhesion=True,
        height_factor=2.0,
        extend=True,
    ):
        self.warnings = []
        self.D = checked(pile_diameter, "diameter", positive=True)
        self.L = checked(embedded_length, "toe depth", positive=True)
        self.head = checked(head_depth, "head depth")
        if self.head >= self.L:
            raise ValueError("Pile head must be above the toe")
        self.shape, self.pile_type = shape.lower(), pile_type.lower()
        self.method, self.stage = method, stage
        if self.pile_type not in ("driven", "drilled", "bored"):
            raise ValueError("Invalid installation type")
        if method not in ("classic", "nordlund", "ks_delta", "aashto"):
            raise ValueError("Unknown capacity method")
        if stage not in ("ultimate", "restrike", "driving"):
            raise ValueError("Unknown stage")
        if self.pile_type != "driven" and (method == "nordlund" or stage != "ultimate"):
            raise ValueError("Nordlund and driving stages require driven installation")
        if self.pile_type == "driven" and method in ("ks_delta", "aashto"):
            raise ValueError("Select drilled/bored installation for this method")
        if tip_side not in ("above", "below"):
            raise ValueError("Choose above or below for the toe at an interface")
        self.tip_side = tip_side
        self.fs = checked(fs, "safety factor", positive=True)
        self.gwt_depth = None if gwt_depth is None else checked(gwt_depth, "water depth")
        self.K = None if K is None else checked(K, "K", positive=True)
        self.ratio = None if delta_ratio is None else checked(delta_ratio, "delta/phi", 0, 1.4)
        self.delta_ratio = 0.8 if self.ratio is None else self.ratio
        self.alpha = None if alpha is None else checked(alpha, "alpha", 0, 1)
        self.Nq_star = None if Nq_star is None else checked(Nq_star, "Nq", positive=True)
        self.ks_ratio = checked(ks_ratio, "Ks/K0", positive=True)
        self.uplift_ratio = checked(uplift_ratio, "uplift shaft ratio", 0, 1)
        self.adhesion = adhesion
        self.shaft_limit = math.inf if shaft_limit is None else checked(shaft_limit, "shaft limit")
        if concrete_fc is not None:
            self.shaft_limit = min(
                self.shaft_limit, 0.05 * checked(concrete_fc, "concrete strength", positive=True)
            )
        self.toe_limit = math.inf if toe_limit is None else checked(toe_limit, "toe limit")
        long_scour = checked(long_scour, "long-term scour")
        local_scour = checked(local_scour, "local scour")
        soft_depth = checked(soft_depth, "soft depth")
        drag_depth = checked(drag_depth, "drag depth")
        if (long_scour or local_scour) and (soft_depth or drag_depth):
            raise ValueError("Select either scour or soft soil / negative friction for a stage")
        self.grade = long_scour if stage == "ultimate" else 0.0
        self.scour = self.grade + (local_scour if stage == "ultimate" else 0.0)
        self.soft = soft_depth if stage == "ultimate" else 0.0
        self.drag = drag_depth if stage == "ultimate" else 0.0
        if self.scour >= self.L or max(self.soft, self.drag) >= self.L:
            raise ValueError("Toe must penetrate below the excluded or downdrag zone")
        self._geometry(wall_thickness, steel_area, flange_width, pile_gamma, plug)
        self.layers = self._normalize_layers(layers, gamma, phi, cohesion, gamma_sat, extend)
        self.spt = []
        for z, n in spt or []:
            z, n = checked(z, "SPT depth"), checked(n, "SPT N60")
            if self.spt and z <= self.spt[-1][0]:
                raise ValueError("SPT depths must strictly increase")
            self.spt.append((z, n))
        if (
            method == "aashto"
            and not self.spt
            and any(l["kind"] == "sand" and "n60" not in l for l in self.layers)
        ):
            raise ValueError("Provide SPT N60 samples or a layer N60 for AASHTO")
        if method == "aashto" and (
            any(n > 75 for _, n in self.spt) or any(l.get("n60", 0) > 75 for l in self.layers)
        ):
            self._warn(
                "N60 above 75. Toe count limited to 75. Specify a project shaft limit for high counts."
            )
        if self.shape == "open_pipe":
            self._warn(
                "Preliminary open pipe estimate. Check plugging and internal shear independently before use."
            )
        if self.shape == "closed_pipe":
            self._warn(
                "Closed pipe weight assumes a sealed, unfilled pipe. Check flooding or infill."
            )
        self.helices = helices
        self.helical_adhesion = helical_adhesion
        self.height_factor = checked(height_factor, "height reduction", positive=True)
        if helices is not None:
            if (
                not helices
                or any([self.scour, self.drag, self.soft, self.head])
                or stage != "ultimate"
            ):
                raise ValueError(
                    "Helical analysis requires plates, grade-level head and no stage adjustments"
                )
            if method != "classic" or self.shape not in (
                "circular",
                "square",
                "open_pipe",
                "closed_pipe",
            ):
                raise ValueError(
                    "Use the classic shaft option and a circular or square shaft for helices"
                )
            if any(l["kind"] not in ("sand", "clay") for l in self.layers):
                raise ValueError("Helical analysis supports sand and undrained clay only")

    def _warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def _geometry(self, t, steel_area, flange, density, plug):
        d, shape = self.D, self.shape
        self.pipe = shape in ("open_pipe", "closed_pipe")
        self.steel = self.pipe or shape == "h"
        if plug not in ("auto", "plugged", "unplugged"):
            raise ValueError("Unknown plug option")
        if shape != "open_pipe" and plug != "auto":
            raise ValueError("Plug option applies only to an open pipe")
        self.plug = plug
        self.pile_gamma = checked(
            (490 if self.steel else self.GAMMA_CONCRETE) if density is None else density,
            "material weight",
            positive=True,
        )
        self.inner = 0.0
        if shape == "h":
            width = checked(flange, "flange width", positive=True)
            self.perimeter = 2 * (d + width)
            self.tip_area = d * width
            self.material_area = checked(steel_area, "steel area", 0, self.tip_area, positive=True)
            self._warn(
                "H-section uses box perimeter and box toe. Verify effective areas for site conditions."
            )
        elif shape == "square":
            self.perimeter, self.tip_area = 4 * d, d * d
            self.material_area = self.tip_area
        elif shape == "circular" or self.pipe:
            self.perimeter, self.tip_area = pi * d, pi * d * d / 4
            self.material_area = self.tip_area
            if self.pipe:
                t = checked(t, "pipe thickness", positive=True)
                if 2 * t >= d:
                    raise ValueError("Wall thickness must be less than radius")
                self.inner = d - 2 * t
                self.material_area -= pi * self.inner**2 / 4
        else:
            raise ValueError("Unknown pile cross section")
        if not self.pipe and t is not None:
            raise ValueError("Wall thickness applies only to pipe sections")
        self.displaced_area = self.tip_area if shape == "closed_pipe" else self.material_area

    def _normalize_layers(self, layers, gamma, phi, cohesion, gamma_sat, extend):
        if layers is None:
            layers = [dict(thickness=self.L, gamma=gamma, phi=phi, c=cohesion)]
        if not layers:
            raise ValueError("Supply at least one soil layer")
        out, top = [], 0.0
        for item in layers:
            l = dict(item)
            allowed = {
                "thickness",
                "kind",
                "gamma",
                "gamma_sat",
                "phi",
                "c",
                "su",
                "phi_tip",
                "loss",
                "K",
                "alpha",
                "Nq",
                "Nc",
                "beta",
                "ks_ratio",
                "delta_ratio",
                "ocr",
                "n60",
                "unit_shaft",
                "unit_toe",
                "ucs",
                "rqd",
                "rock_factor",
                "closed_joints",
                "adhesion",
            }
            if set(l) - allowed:
                raise ValueError(f"Unknown layer inputs: {sorted(set(l) - allowed)}")
            h = checked(l["thickness"], "layer thickness", positive=True)
            g = checked(l.get("gamma", gamma), "unit weight", positive=True)
            gs = l.get("gamma_sat", gamma_sat)
            gs = g if gs is None else checked(gs, "saturated weight", positive=True)
            if (
                self.gwt_depth is not None
                and min(top + h, self.L) > max(self.gwt_depth, top)
                and gs <= self.GAMMA_W
            ):
                raise ValueError("Saturated unit weight must exceed water weight")
            kind = l.get("kind", "clay" if "su" in l else None)
            a = checked(l.get("phi", 0 if kind in ("clay", "effective") else phi), "phi", 0, 55)
            c = checked(l.get("su", l.get("c", cohesion)), "strength")
            if kind is None:
                kind = "clay" if a < self.COHESIVE_PHI else ("mixed" if c else "sand")
            if "su" in l and ("c" in l or kind != "clay"):
                raise ValueError("Su is only for undrained clay. Do not specify both Su and c.")
            if kind not in ("clay", "sand", "effective", "mixed", "rock"):
                raise ValueError("Unknown soil kind")
            if kind == "clay" and (a >= 1 or c <= 0):
                raise ValueError("Undrained clay requires positive Su and phi below one degree")
            if kind == "sand" and (a < 1 or c):
                raise ValueError("Use mixed or effective for soils with both friction and cohesion")
            if kind == "mixed" and (a < 1 or not c):
                raise ValueError("Mixed soil requires friction and adhesion input")
            if kind == "rock":
                if "phi" not in l and "rock_factor" not in l and "unit_toe" not in l:
                    raise ValueError(
                        "Specify the rock friction angle or an explicit rock toe model"
                    )
                l["ucs"] = checked(l.get("ucs"), "rock UCS", positive=True)
                l["rqd"] = checked(l.get("rqd"), "RQD", 0, 100)
                if "rock_factor" not in l and "unit_toe" not in l and not l.get("closed_joints"):
                    raise ValueError(
                        "Confirm closed/widely spaced joints or supply rock_factor or unit_toe"
                    )
            if kind == "effective":
                if "c" not in l:
                    raise ValueError(
                        "Enter effective cohesion c explicitly for effective stress soil"
                    )
                for field in ("beta", "Nc", "Nq"):
                    if field not in l:
                        raise ValueError(f"Effective stress soil requires {field}")
            for key in (
                "beta",
                "Nc",
                "Nq",
                "unit_shaft",
                "unit_toe",
                "n60",
                "rock_factor",
                "K",
                "ks_ratio",
            ):
                if key in l:
                    l[key] = checked(l[key], key)
            for field, lo, hi in [
                ("phi_tip", 0, 55),
                ("loss", 0, 1),
                ("alpha", 0, 1),
                ("delta_ratio", 0, 1.4),
                ("ocr", 1, math.inf),
            ]:
                if field in l:
                    l[field] = checked(l[field], field, lo, hi)
            l.update(
                top=top, bot=top + h, thickness=h, gamma=g, gamma_sat=gs, phi=a, c=c, kind=kind
            )
            out.append(l)
            top += h
        if top < self.L - 1e-8:
            if not extend:
                raise ValueError("Pile extends below the specified soil profile")
            self._warn(f"Last stratum extrapolated from {top:g} ft to {self.L:g} ft.")
            if (
                self.gwt_depth is not None
                and self.L > self.gwt_depth
                and out[-1]["gamma_sat"] <= self.GAMMA_W
            ):
                raise ValueError("Extrapolated saturated unit weight must exceed water weight")
            out[-1].update(bot=self.L, thickness=self.L - out[-1]["top"])
        return out

    @classmethod
    def from_borings_data(
        cls,
        borings_data,
        boring_id,
        pile_diameter,
        embedded_length,
        *,
        count_basis="auto",
        **kwargs,
    ):
        """Use measured layers where supplied. Otherwise prefer N60 to field N.
        N160 alone cannot be substituted for the N60 in the Peck correlation.
        """
        if boring_id not in borings_data:
            raise ValueError(f"Unknown boring {boring_id}")
        data = borings_data[boring_id]
        if data.get("pile_layers"):
            return cls(pile_diameter, embedded_length, layers=data["pile_layers"], **kwargs)
        depths = data.get("depths", [])
        codes = data.get("soil types", data.get("soil_types", []))
        if count_basis == "auto":
            count_basis = "n60" if data.get("n60_values") else "supplied"
        if count_basis not in ("n60", "supplied"):
            raise ValueError("Choose corrected N60 or supplied counts treated as N60")
        counts = data.get("n60_values" if count_basis == "n60" else "n_values", [])
        if not depths or len(counts) != len(depths) or len(codes) != len(depths):
            raise ValueError(
                "Each depth requires a soil code and selected count. N160 alone is insufficient."
            )
        samples, layers, notes = [], [], []
        if count_basis == "supplied":
            notes.append("Supplied counts treated as N60. Verify energy and equipment corrections.")
        weights = data.get("unit_weight_layers") or [
            (0, data.get("spt_settings", {}).get("unit_weight", 120))
        ]
        ws = [checked(z, "weight depth") for z, _ in weights]
        if ws[0] != 0 or any(b <= a for a, b in itertools.pairwise(ws)):
            raise ValueError("Weight layers must start at zero and strictly increase")
        last = 0.0
        for z, n, code in zip(depths, counts, codes):
            z, n = checked(z, "depth"), checked(n, "N60")
            if samples and z <= last:
                raise ValueError("Boring depths must strictly increase")
            if int(code) not in (1, 2, 3, 4):
                raise ValueError(
                    "For fines or cohesive strata enter measured pile layers and select a soil model."
                )
            samples.append((z, n))
            if z == 0:
                continue
            upper = 40 if kwargs.get("method") == "nordlund" else 45
            angle = min(upper, peck(min(75, n)))
            if kwargs.get("method") != "aashto" and (n > 75 or peck(min(n, 75)) > upper):
                notes.append(f"SPT correlation bounded at {z:g} ft. Verify N60 and measured phi.")
            cuts = [last] + [w for w in ws if last < w < z] + [z]
            for a, b in itertools.pairwise(cuts):
                layers.append(
                    dict(
                        thickness=b - a, phi=angle, gamma=weights[bisect_right(ws, a) - 1][1], n60=n
                    )
                )
            last = z
        if not layers:
            raise ValueError("Provide at least one sample below grade")
        if last < embedded_length and kwargs.get("extend", True):
            notes.append(f"SPT properties extrapolated from {last:g} ft to {embedded_length:g} ft.")
            cuts = [last] + [w for w in ws if last < w < embedded_length] + [embedded_length]
            for a, b in itertools.pairwise(cuts):
                layers.append(
                    dict(layers[-1], thickness=b - a, gamma=weights[bisect_right(ws, a) - 1][1])
                )
        pile = cls(pile_diameter, embedded_length, layers=layers, spt=samples, **kwargs)
        for note in notes:
            pile._warn(note)
        return pile

    def _effective_stress_at(self, z):
        gw = self.gwt_depth if self.gwt_depth is not None else math.inf
        stress = 0.0
        for l in self.layers:
            a, b = max(self.grade, l["top"]), min(z, l["bot"])
            stress += max(0, min(gw, b) - a) * l["gamma"]
            stress += max(0, b - max(a, gw)) * (l["gamma_sat"] - self.GAMMA_W)
        return stress

    def _layer_at(self, z, side="below"):
        for l in self.layers:
            if z < l["bot"] - 1.0e-8 or (side == "above" and abs(z - l["bot"]) < 1.0e-8):
                return l
        return self.layers[-1]

    def _tip_layer(self):
        if any(abs(l["bot"] - self.L) < 1.0e-8 for l in self.layers[:-1]):
            self._warn(f"Toe on layer boundary. Using soil {self.tip_side} the interface.")
        return self._layer_at(self.L, self.tip_side)

    def _plugged(self, layer, toe):
        if self.shape != "open_pipe":
            return True
        if self.plug != "auto":
            return self.plug == "plugged"
        # Driven Theory table 1
        if layer["kind"] == "clay":
            return self.stage != "driving"
        if toe and self.stage != "driving":
            return True
        return (self.L - max(self.grade, self.head)) / self.D >= 30

    def _average_n(self, a, b, layer, toe=False):
        if not self.spt:
            if not toe:
                return layer["n60"]
            if b > self.layers[-1]["bot"]:
                self._warn(
                    "SPT toe window truncated by available data. Verify below-toe conditions."
                )
            lengths = [(max(0, min(b, l["bot"]) - max(a, l["top"])), l) for l in self.layers]
            if any(h > 0 and "n60" not in l for h, l in lengths):
                raise ValueError("Provide N60 throughout the toe averaging window")
            return sum(h * l["n60"] for h, l in lengths if h > 0) / sum(h for h, _ in lengths)
        if toe:
            if a < self.spt[0][0] or b > self.spt[-1][0]:
                self._warn(
                    "SPT toe window truncated by available data. Verify below-toe conditions."
                )
            a, b = max(a, self.spt[0][0]), min(b, self.spt[-1][0])
            if a > b:
                raise ValueError("No SPT data in toe influence zone")
        zs, ns = zip(*self.spt)
        cuts = [a] + [z for z in zs if a < z < b] + [b]
        if b - a < 1e-8:
            return interpolate(a, zs, ns) if len(zs) > 1 else ns[0]
        if len(zs) == 1:
            return ns[0]
        vals = [interpolate(z, zs, ns) for z in cuts]
        return sum((v + w) * (y - x) / 2 for v, w, x, y in zip(vals, vals[1:], cuts, cuts[1:])) / (
            b - a
        )

    def _adhesion(self, l):
        su = l["c"]
        alpha = l.get("alpha", self.alpha)
        if alpha is not None:
            return alpha * su
        if self.method == "nordlund":
            condition = l.get("adhesion", self.adhesion)
            origin = max(self.grade, self.head)
            if condition != "general":
                origin = max(origin, l["top"])
            penetration = min(l["bot"], self.L) - origin
            ratio = penetration / self.D
            # Driven Theory table 1 uses the long-pile adhesion curve
            # for driving an unplugged pipe in cohesive soil.
            if self.stage == "driving" and not self._plugged(l, False):
                ratio = 40.0
            return tomlinson(su, ratio, condition, self.steel)
        return su * min(1.0, max(0.5, 1.0 - (su - 500) / 3000))

    def _shaft(self, l, sv, a, b):
        kind, angle = l["kind"], l["phi"]
        if "unit_shaft" in l:
            return l["unit_shaft"], "specified"
        if kind == "rock":
            return rock_shaft(l["ucs"], l["rqd"]), "Williams-Pells"
        if kind == "effective":
            return l["beta"] * sv, "beta effective"
        if kind == "clay":
            return self._adhesion(l), "Tomlinson" if self.method == "nordlund" else "alpha (clay)"
        if self.method == "aashto":
            if kind != "sand":
                raise ValueError("SPT AASHTO requires sand")
            return aashto_shaft(self._average_n(a, b, l)), "AASHTO SPT"
        adhesion = self._adhesion(l) if kind == "mixed" else 0.0
        if self.method == "nordlund":
            family = "h" if self.shape == "h" else "pipe" if self.pipe else "concrete"
            v = (
                self.material_area
                if self.shape == "h" or not self._plugged(l, False)
                else self.tip_area
            )
            kd, cf, ratio = nordlund_shaft(angle, v, family, l.get("delta_ratio", self.ratio))
            if not 0.0093 <= v * 0.3048**2 <= 0.93:
                self._warn("Nordlund displacement outside K chart. End ordinate used.")
            return adhesion + kd * cf * sv * sin(radians(angle * ratio)), "Nordlund"
        k = l.get("K", self.K)
        if k is None:
            s = sin(radians(angle))
            k0 = min((1 + s) / (1 - s), (1 - s) * l.get("ocr", 1.0) ** s)
            k = (
                self.K_DRIVEN
                if self.pile_type == "driven"
                else l.get("ks_ratio", self.ks_ratio) * k0
            )
        friction = sv * k * tan(radians(angle * l.get("delta_ratio", self.delta_ratio)))
        return adhesion + friction, "mixed" if kind == "mixed" else "beta/K (sand)"

    def skin_friction_capacity(self):
        if self.helices:
            from pile_special import helical_capacity

            return helical_capacity(self)[0]
        cuts = {self.head, self.L, self.scour, self.soft, self.drag, self.grade}
        if self.gwt_depth is not None:
            cuts.add(self.gwt_depth)
        cuts.update(l["bot"] for l in self.layers)
        if self.method == "aashto":
            cuts.update(z for z, _ in self.spt)
        cuts = sorted(x for x in cuts if self.head <= x <= self.L)
        rows = []
        for a, b in itertools.pairwise(cuts):
            if b - a < 1.0e-9:
                continue
            m = (a + b) / 2
            l = self._layer_at(m)
            sv = self._effective_stress_at(m)
            plugged = self._plugged(l, False)
            perimeter = self.perimeter + (0 if plugged else pi * self.inner)
            if m < self.scour or self.drag <= m < self.soft:
                f, label = 0.0, "excluded"
            else:
                f, label = self._shaft(l, sv, a, b)
                f = min(f, self.shaft_limit)
                if m < self.drag:
                    f, label = -f, "drag " + label
                if self.stage == "driving":
                    f *= 1 - l.get("loss", 0)
            area = perimeter * (b - a)
            rows.append(
                dict(
                    top=a,
                    bot=b,
                    thickness=b - a,
                    sigma_v=sv,
                    f_s=f,
                    area=area,
                    Q=f * area,
                    method=label,
                    plugged=plugged,
                )
            )
        positive = sum(max(row["Q"], 0) for row in rows)
        drag = -sum(min(row["Q"], 0) for row in rows)
        return dict(Q_s=positive - drag, positive=positive, drag=drag, layers=rows)

    def end_bearing_capacity(self):
        if self.helices:
            from pile_special import helical_capacity

            return helical_capacity(self)[1]
        l = self._tip_layer()
        sv = self._effective_stress_at(self.L)
        plugged = self._plugged(l, True)
        area = self.tip_area if plugged else self.material_area
        nq = None
        kind = l["kind"]
        phi = l.get("phi_tip", l["phi"])
        if "unit_toe" in l:
            q, mode = l["unit_toe"], "specified"
        elif kind == "rock":
            q = l["ucs"] * l["rock_factor"] if "rock_factor" in l else rock_toe(l["ucs"], phi)
            mode = "rock socket"
        elif kind == "clay":
            q, mode = l.get("Nc", self.NC_STAR) * l["c"], "undrained"
        elif kind == "effective":
            nq = l["Nq"]
            q, mode = l["Nc"] * l["c"] + nq * sv, "effective c-phi"
        elif self.method == "aashto":
            n = self._average_n(max(0, self.L - self.D), self.L + 2 * self.D, l, True)
            q, mode = aashto_toe(n), "AASHTO SPT"
        elif self.method == "nordlund":
            at, nq, limit = nordlund_toe(phi, (self.L - max(self.head, self.grade)) / self.D)
            q, mode = min(at * nq * sv, limit), "Nordlund"
            if phi < 31.25 or phi > 43.8:
                self._warn("Toe limit outside plotted angle range. End ordinate used.")
        else:
            nq = l.get("Nq", self.Nq_star)
            if nq is None:
                nq = bearing_factor(phi)
            q, mode = sv * nq, "Ks/delta"
            if self.method == "classic":
                q = min(q, 0.5 * self.PA * nq * tan(radians(phi)))
                mode = "classic capped"
            elif not math.isfinite(self.toe_limit):
                self._warn(
                    "Ks/delta has no user toe limit. Check unit resistance against design limits."
                )
        q = min(q, self.toe_limit)
        return dict(
            Q_p=q * area,
            q_p=q,
            Nq_star=nq,
            sigma_v_tip=sv,
            tip_area=area,
            mode=mode,
            plugged=plugged,
        )

    def pile_weight(self):
        length = self.L - self.head
        water = 0 if self.gwt_depth is None else max(0, self.L - max(self.head, self.gwt_depth))
        return (
            length * self.material_area * self.pile_gamma
            - water * self.displaced_area * self.GAMMA_W
        )

    def calculate_capacity(self, fs=None):
        fs = self.fs if fs is None else checked(fs, "safety factor", positive=True)
        extra = {}
        if self.helices:
            from pile_special import helical_capacity

            skin, bearing, extra = helical_capacity(self)
            up = extra["gross_uplift"]
        else:
            skin, bearing = self.skin_friction_capacity(), self.end_bearing_capacity()
            up = skin["positive"] * self.uplift_ratio
        qs, qp, w = skin["Q_s"], bearing["Q_p"], self.pile_weight()
        comp, tension = qs + qp - w, up + w
        if comp <= 0 or tension <= 0:
            self._warn("Nonpositive net resistance. Check loads and buoyancy before use.")
        return dict(
            Q_s=qs,
            Q_p=qp,
            W=w,
            Q_gross=qs + qp,
            Q_ult_comp=comp,
            Q_ult_tension=tension,
            Q_allow_comp=comp / fs,
            Q_allow_tension=tension / fs,
            skin_friction=skin,
            end_bearing=bearing,
            fs=fs,
            stage=self.stage,
            method=self.method,
            gwt_depth=self.gwt_depth,
            warnings=list(self.warnings),
            **extra,
        )

    def compression_capacity(self, fs=None):
        return self.calculate_capacity(fs)["Q_allow_comp"]

    def tension_capacity(self, fs=None):
        return self.calculate_capacity(fs)["Q_allow_tension"]

    def load_transfer(self, **kwargs):
        from pile_special import load_transfer

        return load_transfer(self, **kwargs)

    @classmethod
    def analyze_model(cls, model):
        """Run a JSON-compatible pile model and its optional transfer case."""
        if not isinstance(model, dict):
            raise ValueError("Model must be an object with pile inputs")
        values = model.copy()
        transfer = values.pop("transfer", None)
        pile = cls(**values)
        result = pile.calculate_capacity()
        if transfer is not None:
            result["transfer"] = pile.load_transfer(**transfer)
        return result

    def print_results(self, fs=None):
        """Print a formatted summary of the pile capacity calculation."""
        r = self.calculate_capacity(fs)
        K = 1000.0  # lb -> kips for display

        print("=" * 70)
        print("PILE GEOTECHNICAL CAPACITY  (Imperial)")
        print("=" * 70)
        print("\nGeometry & Inputs:")
        print(f"  Pile type / shape:          {self.pile_type} / {self.shape}")
        print(f"  Diameter / width (D):       {self.D:.2f} ft")
        print(f"  Embedded length (L):        {self.L:.2f} ft")
        print(f"  Perimeter / tip area:       {self.perimeter:.2f} ft / {self.tip_area:.3f} ft^2")
        gwt = "dry" if self.gwt_depth is None else f"{self.gwt_depth:.1f} ft"
        print(f"  Groundwater table:          {gwt}")
        print(f"  Method / stage:            {self.method} / {self.stage}")
        for message in r["warnings"]:
            print("Warning -", message)
        print(f"  Factor of safety:           {r['fs']:.2f}")

        print("\nSkin Friction (per layer):")
        print(f"  {'top':>6} {'bot':>6} {'sv(psf)':>9} {'fs(psf)':>9} {'Q(kip)':>8}  method")
        for ly in r["skin_friction"]["layers"]:
            print(
                f"  {ly['top']:6.1f} {ly['bot']:6.1f} {ly['sigma_v']:9.0f} "
                f"{ly['f_s']:9.1f} {ly['Q'] / K:8.1f}  {ly['method']}"
            )
        print(f"  Q_s (total skin friction):  {r['Q_s'] / K:8.1f} kips")

        b = r["end_bearing"]
        print("\nEnd Bearing:")
        print(f"  Mode:                       {b['mode']}")
        if b["Nq_star"] is not None:
            print(f"  Nq*:                        {b['Nq_star']:.2f}")
        print(f"  sigma_v' at tip:            {b['sigma_v_tip']:.0f} psf")
        print(f"  q_p:                        {b['q_p']:.0f} psf")
        print(f"  Q_p (end bearing):          {r['Q_p'] / K:8.1f} kips")

        print(f"  Gross resistance:           {r['Q_gross'] / K:8.1f} kips")
        print("\nEffective pile weight:")
        print(f"  W:                          {r['W'] / K:8.1f} kips")

        print("\nGoverning Allowable Capacity:")
        print(f"  COMPRESSION  Q_ult = Q_s + Q_p - W = {r['Q_ult_comp'] / K:8.1f} kips")
        print(
            f"               Q_allow (FS={r['fs']:.1f})       = {r['Q_allow_comp'] / K:8.1f} kips"
        )
        print(f"  TENSION      Q_ult                 = {r['Q_ult_tension'] / K:8.1f} kips")
        print(
            f"               Q_allow (FS={r['fs']:.1f})       = {r['Q_allow_tension'] / K:8.1f} kips"
        )
        print("=" * 70)

    # ------------------------------------------------------------------ #
    # Interactive CLI
    # ------------------------------------------------------------------ #
    def run(self):
        """Interactive terminal flow: prompt geometry + layers, then report."""
        print_header("Pile Geotechnical Capacity Calculator")
        try:
            path = input("Pile model JSON file (blank for basic form): ").strip()
            if path:
                import json

                with open(path, encoding="utf-8") as stream:
                    print(json.dumps(self.analyze_model(json.load(stream)), indent=2))
                return
            D = prompt_float(f"Pile diameter/width D (ft) [{self.D}]: ", self.D)
            L = prompt_float(f"Embedded length L (ft) [{self.L}]: ", self.L)
            pile_type = input("Pile type (driven/drilled) [driven]: ").strip() or "driven"
            shape = input("Shape (circular/square) [circular]: ").strip() or "circular"
            gwt_raw = input("Groundwater depth (ft, blank = dry): ").strip()
            gwt = float(gwt_raw) if gwt_raw else None
            fs = prompt_float(f"Factor of safety [{self.fs}]: ", self.fs)

            n_layers = int(prompt_float("Number of soil layers [1]: ", 1))
            layers = []
            for i in range(max(1, n_layers)):
                print(f"\n-- Layer {i + 1} --")
                thickness = prompt_float("  Thickness (ft) [10]: ", 10.0)
                gamma = prompt_float("  Unit weight gamma (pcf) [120]: ", 120.0)
                phi = prompt_float("  Friction angle phi (deg; 0 = clay) [30]: ", 30.0)
                c = prompt_float("  Cohesion / c_u (psf) [0]: ", 0.0)
                layers.append({"thickness": thickness, "gamma": gamma, "phi": phi, "c": c})
            pile = type(self)(D, L, layers, pile_type, shape, gwt_depth=gwt, fs=fs)
            pile.print_results()
        except (OSError, TypeError, ValueError, KeyError) as exc:
            print(f"Invalid pile model - {exc}")


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Run a pile model (inputs and results in ft and lb)"
    )
    parser.add_argument("model", type=argparse.FileType("r"))
    print(
        json.dumps(
            PileGeotechnicalCapacity.analyze_model(json.load(parser.parse_args().model)), indent=2
        )
    )
