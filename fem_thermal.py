"""Transient heat transport and thermo-poroelastic loads in ft, days, Btu and K."""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from section_fem import assemble


def temperature(
    mesh,
    old,
    conductivity,
    capacity,
    top,
    base,
    dt=None,
    flux=None,
    source=0.0,
    latent=None,
    freezing_range=1.0,
    nodal_source=0.0,
):
    """Galerkin diffusion, backward Euler storage, optional groundwater advection.

    Latent heat per bulk volume is released linearly between 0 and -freezing_range °C.
    Source is heat input per unit volume per day. Sides are insulated by default.
    """
    n = len(mesh.xy)
    if dt is not None and (dt <= 0 or not np.isfinite(dt)):
        raise ValueError("Positive heat transport time step required.")
    if np.any(np.asarray(conductivity) <= 0) or np.any(np.asarray(capacity) <= 0):
        raise ValueError("Positive conductivity and heat capacity required.")
    local = (mesh.B.transpose(0, 2, 1) @ mesh.B) * (mesh.volume * conductivity)[
        :, None, None
    ]
    if flux is not None:
        # Volumetric heat capacity of water 62.4 lb/ft³ × 1 Btu/lb/°F × 1.8 °F/K.
        v = 112.32 * np.asarray(flux)
        directional = np.einsum("ei,eij->ej", v, mesh.B)
        local += mesh.lump[:, :, None] * directional[:, None, :]
        # Streamline diffusion for convection dominated elements.
        speed = np.linalg.norm(v, axis=1)
        length = 2 * speed / np.maximum(abs(directional).sum(1), 1e-30)
        tau = np.maximum(0.5 * speed * length - conductivity, 0) / np.maximum(
            speed**2, 1e-30
        )
        local += np.einsum("e,ei,ej->eij", mesh.volume * tau, directional, directional)
    A = assemble(local, mesh.cells, mesh.cells, (n, n))

    def lump(values):
        return np.bincount(
            mesh.cells.ravel(),
            (mesh.lump * np.broadcast_to(values, mesh.area.shape)[:, None]).ravel(),
            minlength=n,
        )

    rhs = lump(source) + nodal_source
    if dt is not None:
        m = lump(capacity) / dt
        A += diags(m)
        rhs += m * old
    u = np.array(old, float)
    u[mesh.top] = top
    u[mesh.base] = base
    free = np.setdiff1d(np.arange(n), np.r_[mesh.top, mesh.base])
    if latent is None:
        u[free] += spsolve(A[free][:, free], (rhs - A @ u)[free])
    else:
        if dt is None or freezing_range <= 0 or np.any(np.asarray(latent) < 0):
            raise ValueError(
                "Freezing requires nonnegative latent heat, a transition range and transient transport."
            )
        L = lump(latent) / dt

        def residual(x):
            latent_change = np.clip(x / freezing_range, -1, 0) - np.clip(
                old / freezing_range, -1, 0
            )
            return (A @ x + L * latent_change - rhs)[free]

        for _ in range(60):
            f = residual(u)
            norm = np.linalg.norm(f)
            if norm < 1e-10 * max(1, np.linalg.norm(rhs), np.linalg.norm(L)):
                break
            d = L / freezing_range * ((u < 0) & (u > -freezing_range))
            step = spsolve((A + diags(d))[free][:, free], -f)
            for fac in 0.5 ** np.arange(18):
                trial = u.copy()
                trial[free] += fac * step
                if np.linalg.norm(residual(trial)) < norm:
                    u = trial
                    break
            else:
                raise ArithmeticError(
                    "Freezing front failed to advance. Reduce step size."
                )
        else:
            raise ArithmeticError("Heat balance failed to converge.")
    if not np.all(np.isfinite(u)):
        raise ArithmeticError("Singular temperature system.")
    return u


def thermal_load(mesh, delta, linear, porosity, fluid_expansion, wet):
    """Isotropic free strain and fluid content source, expansion inputs per K."""
    if hasattr(mesh, "qpoints"):
        ids = mesh.mesh.get_trifinder()(*mesh.qpoints.T)
        N = 1 / 3 + np.einsum(
            "eij,ei->ej", mesh.B[ids], mesh.qpoints - mesh.xy[mesh.cells[ids]].mean(1)
        )
        change = (N * delta[mesh.cells[ids]]).sum(1)
    else:
        change = delta[mesh.cells].mean(1)
    strain = (change * linear)[:, None] * np.array([1.0, 1.0, 1.0, 0.0])
    # Unit Biot coefficient. Solid and pore fluid expansion both enter continuity.
    alpha = (
        3 * linear * (getattr(mesh, "biot", 1.0) - porosity)
        + porosity * fluid_expansion
    )
    source = mesh.lump * (wet * alpha)[:, None] * delta[mesh.cells]
    return strain, np.bincount(mesh.cells.ravel(), source.ravel(), minlength=len(delta))


def vapor_density(temperature, pressure_head):
    """Scientific Manual (5-5 to 5-7). kg/m³, head in ft and temperature in °C."""
    kelvin = np.asarray(temperature) + 273.15
    if np.any(kelvin <= 0.0):
        raise ValueError("Absolute temperature must be positive.")
    humidity = np.exp(
        np.minimum(pressure_head, 0.0) * 0.3048 * 9.80665 / (461.5 * kelvin)
    )
    return humidity * 1e-3 * np.exp(19.891 - 4974 / kelvin)


def vapor_balance(m, porosity, head, T, old_head, old_T, dt):
    """Vapour content change plus divergence, in equivalent ft³ of liquid.

    Millington–Quirk gas diffusivity. No vapour transfer through external
    surfaces. The associated latent heat appears in the energy equation.
    """
    from fem_flow import retention

    z = m.xy[:, 1]

    def content(h, temp):
        air = porosity[:, None] * (1 - retention(m, h)[2][m.cells])
        density = vapor_density(temp, h - z) / 1000.0
        stored = np.bincount(m.cells.ravel(), (m.lump * air * density[m.cells]).ravel())
        return stored, air, density

    current, air, rho = content(head, T)
    previous = content(old_head, old_T)[0]
    free_air = 2.12e-5 * 86400 / 0.3048**2 * (1 + T[m.cells].mean(1) / 273.15) ** 1.8
    d = free_air * np.maximum(0.0, air.mean(1)) ** (10 / 3) / porosity**2
    grad = np.einsum("eij,ej->ei", m.B, rho[m.cells])
    divergence = np.einsum("e,eij,ei->ej", m.volume * d, m.B, grad)
    return current - previous + dt * np.bincount(m.cells.ravel(), divergence.ravel())


def coupled_step(body, state, flow, force, dt, imposed, a, prop):
    """Iterate temperature, transport, displacement and head to a common end state."""
    from fem_flow import retention

    m = body.mesh
    old_T = state["temperature"]
    old_head = flow.old
    T = old_T.copy()
    h = flow.initial.copy()
    factor = None
    freezing = a["thermal"] == "freezing"
    porosity = flow.porosity
    liquid = retention(m, old_head)[2][m.cells].mean(1)
    initial_ice = np.clip(-old_T, 0.0, 1.0)

    def solve(strain, fluid, *, accept):
        return body.increment(
            state["stress"],
            force,
            state["excess"],
            dt,
            strain=strain,
            fluid=fluid,
            imposed=imposed,
            richards=flow,
            commit=accept,
        )

    for iteration in range(40):
        if factor is None:
            flow.set_temperature(T, freezing)
            flow.evaluate(h, np.zeros(body.n * 2), 0.0)
            factor = flow.factor
        vapor = vapor_balance(m, porosity, h, T, old_head, old_T, dt)
        flux = factor[:, None] * m.darcy_flux(h)
        new = temperature(
            m,
            old_T,
            prop("heat_k"),
            prop("heat_c"),
            a["temp_top"],
            a["temp_base"],
            dt,
            flux,
            latent=8990.0 * porosity * liquid if freezing else None,
            nodal_source=-vapor * 62.4 * 1050 / dt,
        )
        if iteration:
            new = 0.75 * new + 0.25 * T
        saturation = retention(m, h)[2][m.cells].mean(1)
        strain, fluid = thermal_load(
            m,
            new - old_T,
            prop("expansion") * 1e-6,
            porosity,
            a["water_expansion"] * 1e-6,
            saturation,
        )
        fluid -= vapor
        if freezing:
            change = np.clip(-new, 0.0, 1.0) - initial_ice
            ice_source = m.lump * (0.09 * liquid * porosity)[:, None] * change[m.cells]
            fluid += np.bincount(m.cells.ravel(), ice_source.ravel())
        flow.set_temperature(new, freezing)

        _, _, head, _, _, _ = solve(strain, fluid, accept=False)
        error = max(
            np.max(abs(head - h)),
            np.max(abs(new - T)),
            np.max(abs(factor - flow.factor)),
        )
        if error < 1e-7:
            result = solve(strain, fluid, accept=True)
            state["temperature"] = new
            return result
        h, T, factor = head, new, flow.factor
    raise ArithmeticError(
        "Thermo-hydro-mechanical iteration failed to converge. Reduce the time step."
    )
