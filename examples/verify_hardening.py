"""Material-point paths from PLAXIS 2D 2026.1 Material Models Manual chapter 17.

Run python -m examples.verify_hardening. The uniform specimen is integrated
directly with the staged solver's stress return, without spatial discretization.
"""

import numpy as np
from scipy.optimize import brentq

from fem_hardening import HardeningSoil, SoftSoil
from gui.site_model import soil

KPA = 20.88543423  # psf


def triaxial(increments=60, undrained=False):
    """Table 17-1. Fixed radial pressure or constant volume, Figures 17-2 and 17-4."""
    if increments < 6 or increments % 6:
        raise ValueError("Choose a positive multiple of six increments.")
    stress = -100 * KPA * np.array([[1.0, 1.0, 1.0, 0.0]] * 3)
    for i, (name, phi, psi, k) in enumerate(
        [("Loose", 30, 0, 0.5), ("Medium", 35, 5, 0.43), ("Dense", 40, 10, 0.36)]
    ):
        E = (20 + 10 * i) * KPA
        m = soil(name, "sand", [], 0)
        m.update(
            nu=0.2,
            E_50=E,
            E_ur=3 * E,
            E_oed=E,
            p_ref=100 * KPA,
            pc=100 * KPA,
            k_nc=k,
            phi=phi,
            dilation=psi,
        )
        sig = stress[i : i + 1]
        law = HardeningSoil(sig, m)
        axial = (0.03 if undrained else 0.06) / increments

        def increment(radial):
            return np.array([[radial, -axial, radial, 0.0]])

        for j in range(increments):
            radial = (
                0.5 * axial
                if undrained
                else brentq(
                    lambda r: law.integrate(sig, increment(r))[0][0, 0] + 100 * KPA,
                    -axial,
                    2 * axial,
                    xtol=1e-13,
                )
            )
            sig0 = sig
            sig = law.integrate(sig0, increment(radial))[0]
            law.commit(sig0, increment(radial))
            if (j + 1) % (increments // 6) == 0:
                angle = np.sin(np.radians(phi))
                yield name, (j + 1) * axial, 200 * angle / (1 - angle), (
                    sig[0, 0] - sig[0, 1]
                ) / KPA, 100 + sig[0, 0] / KPA


def compression(increments=16):
    """Drained case A, Tables 17-7 and 17-8. Uniform midpoint overburden."""
    m = soil("Clay", "clay", [], 0)
    m.update(
        nu=0.15,
        lambda_star=0.10,
        kappa_star=0.02,
        mu_star=0.005,
        phi=30,
        c=KPA,
        k_nc=0.5,
        pop=50 * KPA,
    )
    overburden = 19 * 0.01 / 2
    stress = -KPA * overburden * np.array([[0.5, 1.0, 0.5, 0.0]])
    law = SoftSoil(stress, m, creep=True, dt=1.0 / increments)
    eps = 0.0
    previous = 0.0

    def step(q, dt):
        nonlocal eps, stress
        law.dt = dt

        def strain(v):
            return np.array([[0.0, -v, 0.0, 0.0]])

        def error(v):
            return law.integrate(stress, strain(v))[0][0, 1] + (overburden + q) * KPA

        d = brentq(error, -0.03, 0.08, xtol=1e-13)
        eps += d
        sig = law.integrate(stress, strain(d))[0]
        law.commit(stress, strain(d))
        stress = sig

    for j in range(7):
        q = 10 * 2**j
        for t in np.linspace(previous, q, increments + 1)[1:]:
            step(t, 1 / increments)
        previous = q
        yield j + 1, q, 10 * eps, -stress[0, 0] / KPA
    # Independent continuation from phase 7 for Figure 17-26.
    old = stress, eps, law.history.copy()
    for dt in np.diff(np.r_[0.0, np.geomspace(0.01, 100.0, increments * 2)]):
        step(640.0, dt)
    yield 107, 640.0, 10 * eps, -stress[0, 0] / KPA
    stress, eps, law.history = old
    law.refresh(stress)
    for q in np.linspace(640, 80, increments * 4 + 1)[1:]:
        step(q, 1 / (increments * 4))
    yield 8, 80.0, 10 * eps, -stress[0, 0] / KPA


def isotropic():
    """Material Models Tables 17-10 through 17-12. Compression is negative."""
    m = soil("Clay", "clay", [], 0)
    m.update(
        nu=0.15,
        lambda_star=0.10,
        kappa_star=0.02,
        phi=30,
        c=KPA,
        k_nc=0.5,
        pc=100 * KPA,
    )
    direction = np.array([[1.0, 1.0, 1.0, 0.0]])
    stress = -100 * KPA * direction
    law = SoftSoil(stress, m)
    total = 0.0
    for pressure, reference in (
        (1000, -0.235),
        (100, -0.188),
        (1000, -0.235),
        (10000, -0.471),
    ):

        def residual(e):
            return law.integrate(stress, e * direction / 3)[0][0, 0] + pressure * KPA

        e = brentq(residual, -0.25, 0.05)
        strain = e * direction / 3
        sig = law.integrate(stress, strain)[0]
        law.commit(stress, strain)
        stress = sig
        total += e
        yield pressure, reference, total


if __name__ == "__main__":
    print("Table 17-12 pressure (kPa), reference and calculated volumetric strain")
    for p, ref, value in isotropic():
        print(f"{p:6} {ref:.3f} {value:.6f}", flush=True)
    for sealed in (False, True):
        print(
            "Table 17-1",
            "constant volume" if sealed else "drained",
            "axial strain, drained envelope, q and excess pressure (kPa)",
        )
        for name, strain, value, calc, excess in triaxial(undrained=sealed):
            print(
                f"{name:10} {strain:.3f} {value:8.3f} {calc:8.3f} {excess:8.3f}",
                flush=True,
            )
    print(
        "Table 17-8 plus unloading branch. Day, load (kPa), settlement (mm), horizontal stress (kPa)"
    )
    for day, q, s, h in compression():
        print(f"{day:3} {q:6.1f} {s:8.4f} {h:8.3f}", flush=True)
