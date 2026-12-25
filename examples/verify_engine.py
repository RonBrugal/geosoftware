"""Independent checks for geo freeware. Run python -m examples.verify_engine."""

import numpy as np

from fem_dynamics import G, Newmark, modes, response_spectrum
from fem_sensitivity import study
from gui import stages
from gui.site_model import initial_site
from gui.site_results import section_mesh
from section_fem import Body, SoilLaw


def column(order=2, **options):
    s = initial_site(False)
    s.update(x=[0, 20], ground=[10, 10], water=[0, 0], borings={"B-1": 5})
    s["layers"][0].update(
        bottom=[0, 0],
        nu=0.25,
        E=200,
        c=200,
        phi=30,
        gamma=120,
        sat=130,
        ss=1e-5,
        k=0.0001,
    )
    s["analysis"].update(
        mesh=16,
        order=order,
        coupled=False,
        steps=1,
        weight=False,
        initial="zero",
        base="y",
    )
    s["analysis"].update(options)
    return s


def load(s, q):
    s["conditions"] = [
        {"kind": "load", "left": 0, "right": 20, "value": float(q), "end": float(q)}
    ]


def dynamic_column(order=2):
    """Shear-only fixed-free column. Vertical DOFs suppressed throughout."""
    s = column(order)
    mesh, _, _ = section_mesh(s, 16, order=order)
    fixed = np.zeros_like(mesh.xy, dtype=bool)
    fixed[:, 1] = True
    fixed[mesh.base] = True
    v = np.ones(len(mesh.cells))
    law = SoilLaw(v * 200000, v * 0.25, v * 0, v * 0, False)
    body = Body(mesh, law, fixed, np.ones(len(mesh.xy), bool), v, v)
    return body, Newmark(body, 120 * v, s["analysis"])


def checks():
    for radial in (False, True):
        for order in (1, 2, 4):
            s = column(order, radial=radial)
            load(s, 1000)
            fields = stages.run(s)[0]["fields"]
            geometry = "Axisymmetric" if radial else "Plane strain"
            yield f"{geometry}, {(order+1)*(order+2)//2} nodes", "in", 0.5, max(
                fields["settlement"]
            ), 1e-8

    s = column(finite=True)
    # Compression to a stretch of 0.9. P22 is the applied nominal stress.
    load(s, 80000 * (1 - 0.9**2 - np.log(0.9)) / 0.9)
    f = stages.run(s)[0]["fields"]
    yield "Finite elasticity, nominal load", "in", 12.0, max(f["settlement"]), 1e-7
    s = column(thermal="steady", temp_top=30.0)
    f = stages.run(s)[0]["fields"]
    yield "Linear thermal gradient, confined uplift", "in", 120 * 10 * 1e-5 * 1.25 / 0.75, -min(
        f["settlement"]
    ), 1e-6
    s = column(plastic="creep", ramp=0.0, days=30.0, steps=5)
    load(s, 1000)
    yield "Kelvin creep at one retardation time", "in", 0.5 * (
        1 + 0.25 * (1 - np.exp(-1))
    ), max(stages.run(s)[0]["fields"]["settlement"]), 1e-7
    s = column(
        coupled=True,
        weight=True,
        initial="gravity",
        flow="richards_biot",
        change_k=True,
        steps=2,
    )
    s["water"] = [10.0, 10.0]
    load(s, 1000)
    r = stages.run(s)[0]
    yield "Sealed Richards–Biot column", "ft", 10 + 1000 / (62.4 + 240000 * 1e-5), max(
        r["fields"]["head"]
    ), 1e-7
    body, dynamic = dynamic_column()
    hz, _ = modes(dynamic.K, dynamic.M, body.free, 1)
    yield "Shear column, first mode", "Hz", np.sqrt(80000 * G / 120) / 40, hz[0], 0.002
    psa = response_spectrum(np.ones(501), 0.002, [1.0], 0.0)
    yield "Undamped oscillator, acceleration step", "g", 2.0, psa[0], 1e-5
    s = column(1)
    load(s, 1000)
    result = study(
        s,
        {("layers", 0, "E"): (100, 400), ("layers", 0, "nu"): (0, 0.4)},
        {"z": lambda records: max(records[0]["fields"]["settlement"])},
        corners=True,
    )
    yield "Vertex study, maximum settlement", "in", 1.2, result["ranges"]["z"][1], 1e-7


if __name__ == "__main__":
    failures = []
    print("| Check | Unit | Reference | geo freeware | Absolute difference |")
    print("|---|---|---:|---:|---:|")
    for label, unit, ref, result, tol in checks():
        print(
            f"| {label} | {unit} | {ref:.9g} | {result:.9g} | {abs(result-ref):.3g} |"
        )
        if not np.isclose(result, ref, atol=tol, rtol=0):
            failures.append(label)
    if failures:
        raise SystemExit(f"Outside acceptance limits {failures}")
