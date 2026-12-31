"""Translate a completed stage into plot fields, warnings and structural actions."""

import numpy as np

from fem_flow import retention
from gui import cad


def flow_fields(site, state, old, warnings):
    xy = state["mesh"].xy
    options = site["analysis"]
    fields = {"head": state["head"], "psi": state["head"] - xy[:, 1]}
    if options["flow"] == "darcy" and fields["psi"].min() < -1e-6:
        warnings.append(
            "Negative pressure head in saturated flow. Check Richards flow."
        )
    if options["flow"] == "line" and options["drains"]:
        warnings.append(
            "With drawn water, internal drains fix excess pressure at zero. A flow solution is required to apply their prescribed total head."
        )
    if options["flow"] == "line" and any(
        b["kind"] in ("head", "flux") for b in site["conditions"]
    ):
        warnings.append("Drawn water line selected. Flow boundaries ignored.")
    if old and not np.array_equal(old["mesh"].xy, xy):
        warnings.append(
            "Mesh changed. History was interpolated. Check transfer sensitivity."
        )
    return fields


def mechanical_fields(s, state, fields, mechanics, warnings):
    mesh, options = state["mesh"], mechanics.options
    flow, dynamics = mechanics.flow, mechanics.dynamics
    if any(
        on and cad.kind(key) == "wall" and s[key]["q"]
        for key, on in s["enabled"].items()
    ):
        warnings.append(
            "Wall calculator surcharge is excluded. Use an explicit surface load for FEM."
        )
    if not options["interaction"] and any(s["enabled"].values()):
        warnings.append(
            "Member stiffness off. Pile shear and footing pressure still apply."
        )
    fields.update(
        settlement=-12 * state["u"][:, 1],
        step=-12 * (state["u"] - mechanics.initial)[:, 1],
        lateral=12 * state["u"][:, 0],
        excess=state["excess"],
        pore=mechanics.pressure + state["excess"],
        vertical=-state["stress"][:, 1],
        horizontal=-state["stress"][:, 0],
        shear=state["stress"][:, 3],
        plastic=state["plastic"],
    )
    if flow is not None:
        fields["relative_k"] = flow.factor
        fields["saturation"] = retention(mesh, state["head"])[2]
        warnings.append(
            "Richards–Biot solves total head directly. Excess is zero by convention. Head, internal drain and flux boundaries control drainage."
        )
    if mesh.radial:
        fields["hoop"] = -state["stress"][:, 2]
    if options["suction"]:
        fields["effective_pressure"] = fields["pore"]
        fields["pore"] = 62.4 * fields["psi"] + state["excess"]
    if state["heated"]:
        fields["temperature"] = state["temperature"]
        if options["thermal"] == "freezing":
            fields["ice_fraction"] = np.clip(-state["temperature"], 0.0, 1.0)
        if mechanics.iterate_heat:
            from fem_thermal import vapor_density

            fields["vapor"] = 1000 * vapor_density(state["temperature"], fields["psi"])
    mechanics.materials.save_history(mechanics.law, state, fields)
    if dynamics:
        fields["pga"] = dynamics.peak
        if options["motion_secondary"]:
            fields["pga_secondary"] = dynamics.peak_other
        fields["velocity"] = state["velocity"][:, dynamics.axis]
    if not options["suction"] and fields["pore"].min() < -0.01:
        warnings.append(
            "Negative combined pressure. Check saturation and pressure oscillations."
        )
    if mechanics.finite:
        fields["volume_ratio"] = mechanics.volume_ratio
    elif np.max(abs(state["u"])) > 0.02 * np.ptp(mesh.xy[:, 1]):
        warnings.append("Large displacement. Check small-strain validity.")


def strength_reduction(body, state, fields, reduction_law, options, check, warnings):
    # The elastic predictor balances current loads, member forces and
    # fixed pressures. Only incremental member stiffness enters the trials.
    from fem_reduction import search

    ssr, mechanism, movement = search(
        body,
        state["stress"],
        body.internal(state["stress"]),
        reduction_law,
        options,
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
        warnings.insert(0, "The strength bracket includes unity. Refine the analysis.")
    if any(t["status"] == "uncertain" for t in ssr["trials"]):
        warnings.append(
            "Some trials remain inconclusive. Review movement and repeat at a higher iteration ceiling."
        )
    if not options.get("confirm_flow") and any(
        t["status"] == "flow" and t["iterations"] < options["iterations"]
        for t in ssr["trials"]
    ):
        warnings.append(
            "Flow was detected early. Confirm to the full iteration ceiling for slow mechanisms."
        )
    if any(
        t["status"] == "flow" and t["factor"] == ssr["upper"] and t["movement"] <= 0.01
        for t in ssr["trials"]
    ):
        warnings.append(
            "Movement at the upper limit is at most 1% of the model height. Slow redistribution can mimic failure. Check the mechanism and repeat with a higher ceiling."
        )
    if ssr["factor"] is None:
        warnings.append(
            "Strength reduction unresolved. Inspect trial evidence and refine mesh or increase iterations."
        )
    if ssr["upper"] is None:
        warnings.append("No sustained flow observed. Map shows the last trial only.")
    return fields, ssr


def member_actions(state, contact, ties, warnings):
    members = state["members"]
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
    return actions
