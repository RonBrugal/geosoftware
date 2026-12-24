"""Pure matplotlib drawing routines — one per calculator.

Each function draws onto a caller-supplied Axes, so the same routine serves both
the embedded GUI canvas and standalone scripts. No Figure creation, saving, or
printing happens here — that stays with the caller.
"""
import math

import numpy as np
import matplotlib
from matplotlib.patches import Rectangle


def draw_logspiral(ax, lp, result, n_show=12):
    """Draw the log-spiral passive trial wedges, highlighting the critical one.

    Ported from the body of _draw_logspiral.py so the script and the GUI share a
    single drawing routine. Geometry parameters come from `lp`; the swept trials
    and critical solution come from `result`.

    Args:
        ax: matplotlib Axes to draw on.
        lp: a LogSpiralEarthPressure instance.
        result: dict returned by lp.calculate_critical_passive().
        n_show: number of trial wedges to sample for legibility.
    """
    H_wall = lp.H
    phi = lp.phi

    Pp_crit = result["Pp_critical"]
    d_crit = result["critical_d"]

    trials = [
        t
        for t in result["trials"]
        if "error" not in t and math.isfinite(t["Pp"]) and t["Pp"] > 0
    ]
    grade = math.tan(lp.beta_rad)
    if not trials:
        theta = math.pi/2 - lp.phi_rad - lp.alpha_rad
        x = H_wall / (math.tan(theta) - grade)
        ax.plot([0, 0], [0, -H_wall], color="black", lw=3)
        ax.plot([0, x], [0, x*grade], color="saddlebrown")
        ax.fill([0, 0, x], [0, -H_wall, x*grade], color="tan", alpha=.35)
        ax.plot([0, x], [-H_wall, x*grade], color="royalblue", label="Failure plane")
        ax.set_title("Straight Rankine limit")
        ax.set_aspect("equal")
        ax.legend()
        return

    # Sample ~n_show trials evenly across the range plus the critical trial,
    # so the figure stays legible while still showing the full sweep.
    idx_sample = sorted(
        set(np.linspace(0, len(trials) - 1, n_show).round().astype(int).tolist())
    )
    i_crit = min(range(len(trials)), key=lambda k: abs(trials[k]["d"] - d_crit))
    if i_crit not in idx_sample:
        idx_sample = sorted(idx_sample + [i_crit])
    sampled = [trials[i] for i in idx_sample]
    i_crit_in_sample = idx_sample.index(i_crit)

    tan_phi = math.tan(lp.phi_rad)
    alpha = lp.alpha_rad

    def spiral_xy(tr, N=240):
        Ox, Oy = tr["O"]
        r_start = tr["r_B"]
        theta_start = math.radians(tr["theta_B_deg"])
        delta_theta = math.radians(tr["spiral_sweep_deg"])
        xs, ys = [], []
        for i in range(N + 1):
            th = theta_start + delta_theta * (i / N)
            r_i = (
                r_start
                if abs(tan_phi) < 1e-9
                else r_start * math.exp((th - theta_start) * tan_phi)
            )
            xs.append(Ox + r_i * math.cos(th))
            ys.append(Oy + r_i * math.sin(th))
        return xs, ys

    # Bounds across all sampled trials
    all_x = [0.0]
    all_y = [0.0, -H_wall]
    for tr in sampled:
        xs, ys = spiral_xy(tr)
        all_x += xs + [tr["intersection"][0]]
        all_y += ys + [tr["intersection"][1]]
        Ox, Oy = tr["O"]
        all_x.append(Ox)
        all_y.append(Oy)
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)

    # Rankine line extended both directions (above ground + into soil)
    t_pos = x_max / math.cos(alpha) * 1.05
    t_neg = max(0., max(tr["d"] for tr in sampled)) * 1.10
    rk_xs = [-t_neg * math.cos(alpha), t_pos * math.cos(alpha)]
    rk_ys = [t_neg * math.sin(alpha), -t_pos * math.sin(alpha)]

    # Ground surface + hatch
    gx = np.array([0., max(tr["intersection"][0] for tr in sampled)*1.1])
    ax.plot(gx, gx*grade, color="saddlebrown", lw=1.2)
    ax.fill_between(gx, gx*grade, gx*grade+.03*H_wall, color="none",
                    edgecolor="saddlebrown", hatch="///", linewidth=0.)
    y_min, y_max = min(y_min, gx[-1]*grade), max(y_max, gx[-1]*grade)

    # Wall
    ax.plot([0, 0], [0, -H_wall], color="black", lw=4, zorder=6, label="Wall")

    # Rankine line (both sides)
    ax.plot(rk_xs, rk_ys, color="royalblue", lw=1.3, ls="--",
            label=fr"Rankine line ($\alpha = {math.degrees(alpha):.1f}^\circ$)")

    # Colormap across sampled trials (matplotlib >= 3.9 API)
    cmap = matplotlib.colormaps["viridis"].resampled(len(sampled))

    F_arrow_scale = 2.8
    delta_rad = lp.delta_rad
    y_Pp = -2 * H_wall / 3  # Pp applied at H/3 above base

    for k, tr in enumerate(sampled):
        xs, ys = spiral_xy(tr)
        x_R, y_R = tr["intersection"]
        Ox, Oy = tr["O"]
        color = cmap(k)
        is_crit = k == i_crit_in_sample
        lw = 2.8 if is_crit else 1.3
        alpha_ln = 1.0 if is_crit else 0.7
        label = f"d={tr['d']:.2f}  $P_p$={tr['Pp']:,.0f}" + (
            "  (critical)" if is_crit else ""
        )

        ax.plot(xs, ys, color=color, lw=lw, alpha=alpha_ln, label=label, zorder=4)
        ax.plot([x_R, x_R], [y_R, x_R*grade], color=color, lw=0.9, ls=":", alpha=0.6, zorder=3)
        ax.plot([Ox], [Oy], "o", color=color, ms=4, zorder=5)
        ax.plot([x_R], [y_R], "o", color=color, ms=4, zorder=5)

        # Pp value label near R
        ax.annotate(f"{tr['Pp']:,.0f}", xy=(x_R, y_R),
                    xytext=(x_R + 0.25, y_R - 0.15), fontsize=8, color=color,
                    fontweight="bold")

        # Force arrow per trial, vertically staggered for visibility
        y_arrow = y_Pp + (k - (len(sampled) - 1) / 2) * 0.42
        ax.annotate("",
                    xy=(F_arrow_scale * math.cos(delta_rad),
                        y_arrow - F_arrow_scale * math.sin(delta_rad)),
                    xytext=(0, y_arrow),
                    arrowprops=dict(arrowstyle="->", color=color,
                                    lw=2.4 if is_crit else 1.0,
                                    alpha=1.0 if is_crit else 0.55))

    # Shade the critical wedge lightly
    crit = sampled[i_crit_in_sample]
    xs_c, ys_c = spiral_xy(crit)
    x_R_c, y_R_c = crit["intersection"]
    wedge_x = [0.0, 0.0] + xs_c + [x_R_c, 0.0]
    wedge_y = [0.0, -H_wall] + ys_c + [x_R_c*grade, 0.0]
    ax.fill(wedge_x, wedge_y, color="tan", alpha=0.20, zorder=1, label="Critical wedge")

    # Wall key points
    ax.plot([0], [0], "ko", ms=6, zorder=7)
    ax.plot([0], [-H_wall], "ko", ms=6, zorder=7)
    ax.annotate("A (top of wall)", (0, 0), xytext=(0.4, 1.6), fontsize=11,
                fontweight="bold")
    ax.annotate("B (bottom of wall)", (0, -H_wall), xytext=(0.4, -H_wall - 0.6),
                fontsize=11, fontweight="bold")

    ax.plot([0], [y_Pp], "s", color="black", ms=6, zorder=7)
    ax.annotate("Soil weight component at H/3", xy=(0, y_Pp), xytext=(0.4, y_Pp + 0.2),
                fontsize=9, color="black")

    if lp.q:
        # Surcharge q arrows along ground
        for xq in np.arange(0.5, x_max - 0.5, max(1.5, (x_max - 0.5) / 12)):
            ax.annotate("", xy=(xq, 0), xytext=(xq, 0.9),
                        arrowprops=dict(arrowstyle="->", color="gray", lw=0.6, alpha=0.55))
        ax.text(x_max / 2 - 1.5, 1.15, f"q = {lp.q:g} (surcharge)", color="gray",
                fontsize=10)

    # Info box
    info_text = (
        f"INPUTS\n"
        f"  H={H_wall:g},  $\\gamma$={lp.gamma:g},  $\\varphi$={phi:g}$^\\circ$\n"
        f"  c={lp.c:g},  $\\delta$={lp.delta:g}$^\\circ$,  q={lp.q:g}\n\n"
        f"SEARCH SWEEP\n"
        f"  trials  : {len(trials)}  (showing {len(sampled)})\n"
        f"  d range : {trials[0]['d']:.2f} to {trials[-1]['d']:.2f}\n"
        f"Pp envelope across sweep:\n"
        f"  min Pp = {min(tr['Pp'] for tr in trials):>10,.0f}\n"
        f"  max Pp = {max(tr['Pp'] for tr in trials):>10,.0f}\n\n"
        f"CRITICAL\n"
        f"  d_crit  = {d_crit:.3f}\n"
        f"  $P_p^{{crit}}$  = {Pp_crit:,.0f}  /unit length"
    )
    ax.text(0.012, 0.985, info_text, transform=ax.transAxes, fontsize=10,
            va="top", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="lightyellow",
                      edgecolor="goldenrod", lw=1.2))

    ax.set_aspect("equal")
    ax.set_xlim(x_min - 2.0, x_max + 6.0)
    ax.set_ylim(y_min - 1.5, max(y_max, 2.0) + 1.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        f"Log-spiral passive wedges — {len(trials)} trials swept "
        f"(d from {trials[0]['d']:.2f} to {trials[-1]['d']:.2f}), showing "
        f"{len(sampled)} (H={H_wall:g}, $\\varphi$={phi:g}$^\\circ$, "
        f"$\\delta$={lp.delta:g}$^\\circ$)"
    )
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95,
              title="Sampled trial wedges")
    ax.grid(True, ls=":", alpha=0.4)


def draw_bearing(ax, params, result):
    """Footing cross-section + bearing-capacity term breakdown.

    Args:
        ax: matplotlib Axes.
        params: input dict with B, D, gwt_depth, qu, qa.
        result: dict from BearingCapacity.calculate_ultimate_bearing_capacity().
    """
    B = params["B"]
    D = params["D"]
    gwt = params["gwt_depth"]

    # View window scaled to the footing.
    x_half = max(2.0 * B, 4.0)
    y_bottom = -(D + 1.5 * B)

    # Soil block + ground hatch
    ax.fill_between([-x_half, x_half], [0, 0], [y_bottom, y_bottom],
                    color="navajowhite", alpha=0.5, zorder=0)
    ax.axhline(0.0, color="saddlebrown", lw=1.5, zorder=2)
    ax.fill_between([-x_half, x_half], [0, 0], [0.4 * B, 0.4 * B], color="none",
                    edgecolor="saddlebrown", hatch="///", linewidth=0.0, zorder=2)

    # Footing block (width B, base at depth D)
    foot_h = 0.45 * B
    ax.add_patch(
        Rectangle((-B / 2, -D), B, foot_h, facecolor="lightgray",
                  edgecolor="black", lw=1.6, zorder=4)
    )
    ax.plot([-B / 2, B / 2], [-D, -D], color="black", lw=2.5, zorder=5)

    # Bearing pressure arrows (qu) under the footing
    for xq in np.linspace(-B / 2 * 0.8, B / 2 * 0.8, 5):
        ax.annotate("", xy=(xq, -D - 0.5 * B), xytext=(xq, -D),
                    arrowprops=dict(arrowstyle="->", color="firebrick", lw=1.4))

    # Dimension annotations
    ax.annotate("", xy=(-B / 2, 0.2 * B), xytext=(-B / 2, -D),
                arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.0))
    ax.text(-B / 2 - 0.15 * x_half, -D / 2, f"D = {D:g}", rotation=90,
            va="center", ha="center", color="dimgray")
    ax.annotate("", xy=(-B / 2, -D - 0.05 * B), xytext=(B / 2, -D - 0.05 * B),
                arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.0))
    ax.text(0, -D - 0.18 * B, f"B = {B:g}", va="top", ha="center", color="dimgray")

    # Groundwater table (if in view)
    if y_bottom < -gwt < 0.4 * B:
        ax.axhline(-gwt, color="royalblue", lw=1.2, ls="--", zorder=3)
        ax.text(x_half * 0.98, -gwt, "  GWT", color="royalblue", va="bottom",
                ha="right", fontsize=9)

    # Result / term breakdown box
    qu = params["qu"]
    qa = params["qa"]
    info = (
        f"qu  = {qu:,.0f}\n"
        f"qa  = {qa:,.0f}  (FS={params['FS']:g})\n\n"
        f"terms (qu):\n"
        f"  c·Nc·F  = {result['term1_cohesion']:,.0f}\n"
        f"  q·Nq·F  = {result['term2_surcharge']:,.0f}\n"
        f"  ½γB·Nγ·F= {result['term3_self_weight']:,.0f}\n\n"
        f"          c       q       γ\n"
        f"N  {result['Nc']:7.2f} {result['Nq']:7.2f} {result['Ngamma']:7.2f}\n"
        f"s  {result['sc']:7.2f} {result['sq']:7.2f} {result['sgamma']:7.2f}\n"
        f"d  {result['dc']:7.2f} {result['dq']:7.2f} {result['dgamma']:7.2f}\n"
        f"i  {result['ic']:7.2f} {result['iq']:7.2f} {result['igamma']:7.2f}\n"
        f"b  {result['bc']:7.2f} {result['bq']:7.2f} {result['bgamma']:7.2f}\n"
        f"g  {result['gc']:7.2f} {result['gq']:7.2f} {result['ggamma']:7.2f}"
    )
    ax.text(0.012, 0.985, info, transform=ax.transAxes, fontsize=9, va="top",
            ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                      edgecolor="goldenrod"))

    ax.set_aspect("equal")
    ax.set_xlim(-x_half, x_half)
    ax.set_ylim(y_bottom, 1.2 * B)
    ax.set_xlabel("x")
    ax.set_ylabel("elevation")
    ax.set_title("Shallow foundation — general bearing capacity")
    ax.grid(True, ls=":", alpha=0.3)


def draw_lateral_pressure(ax, depths, pressures, mode, resultant, z_crit):
    """Lateral earth-pressure distribution vs depth.

    Args:
        ax: matplotlib Axes.
        depths: list of depths (ft), increasing downward.
        pressures: lateral pressure at each depth (psf).
        mode: 'active' or 'passive' (for labels/colors).
        resultant: (P, z_bar) total thrust and depth of its line of action.
        z_crit: tension-crack depth (ft) for the active case, else None.
    """
    color = "indianred" if mode == "active" else "seagreen"
    y = [-z for z in depths]

    ax.plot(pressures, y, color=color, lw=2.0, zorder=4,
            label=f"{mode.capitalize()} pressure σ")
    ax.fill_betweenx(y, 0, pressures, color=color, alpha=0.25, zorder=2)
    ax.axhline(0.0, color="saddlebrown", lw=1.5)
    ax.axvline(0.0, color="black", lw=1.0)

    if z_crit and z_crit < max(depths):
        ax.axhline(-z_crit, color="gray", ls=":", lw=1.2)
        ax.text(0, -z_crit, f"  z_crit = {z_crit:.2f}", color="gray",
                va="bottom", fontsize=9)

    P, z_bar = resultant
    ax.annotate("", xy=(0, -z_bar),
                xytext=(max(pressures) * 0.6 if pressures else 1.0, -z_bar),
                arrowprops=dict(arrowstyle="->", color=color, lw=2.2))
    ax.text(max(pressures) * 0.62 if pressures else 1.0, -z_bar,
            f"  P = {P:,.0f}\n  @ {z_bar:.2f} below top", color=color,
            va="center", fontsize=9)

    ax.set_xlabel("lateral pressure σ (psf)")
    ax.set_ylabel("elevation below top of wall (ft)")
    labels = {"shoring": "Caltrans apparent active pressure",
              "strip": "Caltrans strip surcharge", "fhwa": "FHWA anchored sand"}
    ax.set_title(labels.get(mode, f"Rankine {mode} earth pressure distribution"))
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, ls=":", alpha=0.4)


def draw_slope(ax, model, search, *, colors=(), region_colors=()):
    """Slope profile with the critical slip circle and slices.

    Args:
        ax: matplotlib Axes.
        model: an OrdinaryMethodOfSlices (or subclass) instance (geometry).
        search: dict from search_critical_circle() (has 'critical').
    """
    H = model.H
    L = model.L_slope
    crit = search["critical"]
    if crit is None:
        ax.text(
            0.5,
            0.5,
            "No valid slip surface found",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    x1, x2 = crit["x_entry"], crit["x_exit"]
    ground = model.ground or [
        (min(-0.4 * L, x1 - 2), 0.0),
        (0.0, 0.0),
        (L, H),
        (max(1.4 * L, x2 + 2), H),
    ]
    gx, gy = zip(*ground)
    ax.plot(gx, gy, color="saddlebrown", lw=2, label="Ground")
    xs = np.linspace(x1, x2, 500)
    for i, mode in enumerate(search.get("modes", [])[1:], 2):
        ax.plot(
            *zip(*mode["path"]), "--", lw=1, label=f"Mode {i} • FS {mode['FS']:.3f}"
        )
    if "seepage" in search:
        section, steps = search["seepage"]
        psi = steps[-1]["pressure_head"]
        if psi.min() < 0 < psi.max():
            ax.tricontour(
                section.mesh, psi, levels=[0], colors="royalblue", linestyles="dashed"
            )
    if "path" in crit:
        ys = np.interp(xs, *zip(*crit["path"]))
    else:
        ys = crit["yc"] - np.sqrt(
            np.maximum(0.0, crit["R"] ** 2 - (xs - crit["xc"]) ** 2)
        )
    top = [model.surface_y(x) for x in xs]
    ax.fill_between(xs, ys, top, color="crimson", alpha=0.15)
    ax.plot(xs, ys, color="crimson", label=f"Slip surface • FS {crit['FS']:.3f}", zorder=5)
    if colors:
        ax.scatter([x1,x2],[ys[0],ys[-1]],color="crimson",s=25,zorder=6)
    ax.plot([x2, x2], [ys[-1], top[-1]], color="crimson")
    for sl in crit["slices"][::2]:
        x = sl["x_mid"]
        ax.plot([x, x], [sl["base_y"], model.surface_y(x)], color="gray", lw=0.5)
    if model.crack_water:
        ax.plot([x2, x2], [ys[-1], ys[-1] + model.crack_water], color="royalblue", lw=3)
    for left, right, q, *end in model.surcharges:
        for x in np.linspace(left, right, 6):
            pressure = q + (end[0] - q) * (x - left) / (right - left) if end else q
            if pressure > 0:
                y = model.surface_y(x)
                ax.annotate(
                    "",
                    xy=(x, y),
                    xytext=(x, y + 0.17 * H * pressure / max(q, *end, 1.0e-12)),
                    arrowprops=dict(arrowstyle="->", color="darkorange"),
                )
    for d in model.supports:
        a = np.radians(d.get("angle", 0))
        ax.plot(
            [d["x"], d["x"] + d["length"] * np.cos(a)],
            [d["y"], d["y"] - d["length"] * np.sin(a)],
            color="darkgreen",
        )
    for result in crit.get("support_results", []):
        ax.plot(result["x"], result["y"], "o", color="darkgreen", ms=4)
    for left, right, elevation in model.ponds:
        lo, hi = max(left, gx[0]), min(right, gx[-1])
        if lo < hi:
            water = np.unique(
                np.r_[np.linspace(lo, hi, 300), [x for x in gx if lo < x < hi]]
            )
            bottom = np.interp(water, gx, gy)
            ax.fill_between(
                water,
                bottom,
                elevation,
                where=bottom < elevation,
                interpolate=True,
                color="royalblue",
                alpha=0.18,
            )
    for x, y, force, angle in model.reinforcement:
        if force > 0:
            a = np.radians(angle)
            ax.annotate(
                "",
                xy=(x, y),
                xytext=(x - 0.2 * H * np.cos(a), y + 0.2 * H * np.sin(a)),
                arrowprops=dict(arrowstyle="->", color="darkgreen"),
            )
    grid = np.linspace(gx[0], gx[-1], 200)
    lower = min(min(ys), min(gy)) - 0.2 * H
    if colors and len(colors) == len(model.layers):
        floor = model.layers[-1].get("bottom_elev", lower)
        lower = min(lower, floor)
        top_edge = np.interp(grid, gx, gy)
        for i, color in enumerate(colors):
            bottom_edge = ([model._levels(x)[i] for x in grid]
                           if i < len(colors)-1 else lower)
            ax.fill_between(grid, bottom_edge, top_edge, color=color, alpha=.55, zorder=0)
            top_edge = bottom_edge
    for i,r in enumerate(getattr(model,"regions",[])):
        color=region_colors[i] if i<len(region_colors) else "#b58f78"
        ax.fill(*zip(*r["points"]),facecolor=color,edgecolor="#534335",lw=1,zorder=1.8)
    if model.water_line or model.gwt_depth is not None:
        ax.plot(grid, [model._water_elev(x) for x in grid], "b--", label="Water")
    for i in range(len(model.layers) - 1):
        ax.plot(
            grid,
            [
                model._levels(x)[i]
                if model._levels(x)[i] < model.surface_y(x)
                else np.nan
                for x in grid
            ],
            color="tan",
        )
    ax.set_ylim(lower, max([max(gy)] + [z for _, _, z in model.ponds]) + H * 0.35)
    ax.set_aspect("equal")
    ax.set_xlabel("x (ft)")
    ax.set_ylabel("elevation (ft)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)


def draw_tieback(ax, gov):
    """Horizontal bar chart of tieback capacity modes, governing one highlighted.

    Args:
        ax: matplotlib Axes.
        gov: dict from TiebackAnchorCapacity.governing_capacity().
    """
    modes = gov["modes"]
    names = list(modes.keys())
    caps = [modes[k] for k in names]
    gov_mode = gov["governing_mode"]
    colors = ["crimson" if n == gov_mode else "steelblue" for n in names]

    y = np.arange(len(names))
    ax.barh(y, caps, color=colors, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    for yi, cap in zip(y, caps):
        ax.text(cap, yi, f" {cap:,.0f} kips", va="center", fontsize=9)

    if "applied_load" in gov:
        ax.axvline(gov["applied_load"], color="black", ls="--", lw=1.5,
                   label=f"Applied = {gov['applied_load']:,.0f} kips ({gov['status']})")
        ax.legend(loc="lower right", fontsize=9)

    ax.set_xlabel("allowable axial capacity (kips)")
    ax.set_title(f"Tieback anchor — governs: {gov_mode} "
                 f"({gov['governing_capacity']:,.0f} kips)")
    ax.grid(True, axis="x", ls=":", alpha=0.4)


def draw_settlement(ax, profile, total_ft):
    """Cumulative immediate settlement vs depth under a mat foundation.

    Args:
        ax: matplotlib Axes.
        profile: list of dicts from MatFoundationSettlement.calculate_settlement().
        total_ft: total settlement (ft) from get_total_settlement().
    """
    if not profile:
        ax.text(0.5, 0.5, "No settlement data", ha="center", va="center",
                transform=ax.transAxes)
        return

    depths = [profile[0]["top_depth"]] + [p["depth"] for p in profile]
    per_layer_in = [p["settlement"] * 12.0 for p in profile]  # ft -> in
    cum_in = [0.0]
    running = 0.0
    for s in per_layer_in:
        running += s
        cum_in.append(running)

    y = [-d for d in depths]
    ax.plot(cum_in, y, color="darkblue", lw=2.0, marker="o", ms=4, zorder=4,
            label="Cumulative settlement")
    ax.fill_betweenx(y, 0, cum_in, color="cornflowerblue", alpha=0.25)
    ax.axhline(0.0, color="saddlebrown", lw=1.5)

    info = (f"Total settlement\n  = {total_ft * 12.0:,.3f} in\n  = {total_ft:,.4f} ft")
    ax.text(0.97, 0.04, info, transform=ax.transAxes, fontsize=10, va="bottom",
            ha="right", family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                      edgecolor="goldenrod"))

    ax.set_xlabel("cumulative settlement (in)")
    ax.set_ylabel("depth below ground (ft)")
    ax.set_title("Mat foundation — immediate (elastic) settlement")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=9)


def draw_rigid_settlement(ax, footing, result):
    """Transverse section through the center. Downward movement is positive."""
    span = footing.span_ft
    # Concentrate samples near the edge where the surface slope is steep.
    edge = span / 2
    right = edge + span * np.linspace(0, 1, 101)**2
    x = np.r_[-right[::-1], right]
    w = result["settlement_in"]
    y = w * footing.surface_ratios(x)
    ax.axhline(0, color="#738496", ls="--", lw=1, label="Initial surface")
    ax.fill_between(x, 0, y, color="#e5f0f5")
    ax.plot(x, y, color="#25728a", lw=2, label="Soil surface")
    ax.plot([-edge, edge], [w, w], color="#173451", lw=6, solid_capstyle="butt",
            label="Rigid base")
    for side in (-edge, edge):
        ax.plot([side, side], [0, w], color="#738496", ls=":", lw=1)
    ax.annotate(f"{w:.4g} in", (0, w), xytext=(0, -17), textcoords="offset points",
                ha="center", color="#173451", weight="bold")
    scale = w or 1
    ax.set_ylim(scale * 1.23, -scale * 0.08)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Distance from center along short axis (ft)" if footing.radius_ft is None
                  else "Distance from center along diameter (ft)")
    ax.set_ylabel("Downward movement (in)")
    ax.set_title("Rigid footing — surface settlement")
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    ax.grid(axis="y", ls=":", alpha=0.4)


def draw_liquefaction(ax, result, fs_cap=3.0):
    """Factor-of-safety-against-triggering vs depth.

    Args:
        ax: matplotlib Axes.
        result: dict from Liquefaction.analyze_boring().
        fs_cap: clip large calculated values and show their numeric label.
    """
    rows = result.get("rows", [])
    status_color = {"liquefiable": "crimson", "marginal": "darkorange", "safe": "green"}

    plotted = False
    for r in rows:
        fs = r.get("FS")
        if fs is None:
            continue
        z = r["depth_ft"]
        st = r["status"]
        color = status_color.get(st, "gray")
        x = min(fs, fs_cap)
        ax.plot([x], [-z], "o", color=color, ms=8, zorder=5)
        if fs > fs_cap:
            ax.annotate(f"{fs:.2f}", (x, -z), xytext=(-12, 0),
                        textcoords="offset points", fontsize=8, color="gray",
                        va="center")
        plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "No calculated safety factors",
                ha="center", va="center", transform=ax.transAxes)

    ax.axvline(1.0, color="crimson", ls="--", lw=1.3, label="FS = 1.0 (trigger)")
    ax.axvline(1.3, color="darkorange", ls=":", lw=1.3, label="FS = 1.3 (marginal)")

    gwt = result.get("gwt_depth_ft")
    if gwt is not None:
        ax.axhline(-gwt, color="royalblue", lw=1.2, ls="-.", label="GWT")

    ax.set_xlim(0, fs_cap * 1.05)
    ax.set_xlabel("factor of safety against triggering")
    ax.set_ylabel("depth below ground (ft)")
    method = "imported stresses" if result.get("stress_source") else f"PGA={result['amax_g']:.3f}g"
    ax.set_title(f"Liquefaction FS — {result.get('boring_id', '')} (M={result['M_w']:.1f}, {method})")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, ls=":", alpha=0.4)


def draw_footing_settlement(ax, schmertmann, bb, times):
    """Settlement vs time for both sand-footing methods (Schmertmann & B-B).

    Args:
        ax: matplotlib Axes.
        schmertmann: dict from FootingSettlementSand.calculate_schmertmann()
            (or {'error': ...}); may carry 'settlement_by_time_in'.
        bb: dict from calculate_burland_burbridge() (same shape).
        times: tuple of times (years) used for the analysis.
    """
    plotted = False

    def _series(res, color, label, marker):
        nonlocal plotted
        if not isinstance(res, dict) or "settlement_by_time_in" not in res:
            return
        sbt = res["settlement_by_time_in"]
        xs = list(times)
        ys = [sbt.get(t, 0.0) for t in xs]
        ax.plot(xs, ys, color=color, lw=2.0, marker=marker, ms=6, label=label,
                zorder=4)
        # annotate the long-term value
        ax.annotate(f"{ys[-1]:.2f} in", (xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9,
                    color=color)
        plotted = True

    _series(schmertmann, "darkblue", "Schmertmann (1978)", "o")
    _series(bb, "seagreen", "Burland-Burbridge (1985)", "s")

    if not plotted:
        msg = "No settlement computed"
        for r in (schmertmann, bb):
            if isinstance(r, dict) and "error" in r:
                msg = r["error"]
                break
            if isinstance(r, dict) and "note" in r:
                msg = r["note"]
                break
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes,
                wrap=True)
        return

    ax.set_xscale("log")
    ax.set_xlabel("time since construction (years, log scale)")
    ax.set_ylabel("settlement (in)")
    ax.set_ylim(bottom=0)
    ax.set_title("Footing on sand — settlement vs time (creep)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.4)


def draw_pile_capacity(ax, result):
    """Pile shaft through soil layers with skin-friction and end-bearing actions.

    Args:
        ax: matplotlib Axes.
        result: dict from PileGeotechnicalCapacity.calculate_capacity(), whose
            'skin_friction' carries per-layer rows and 'end_bearing' the tip data.
    """
    if "transfer" in result:
        t = result["transfer"]
        fig = ax.figure
        fig.clear()
        left, right = fig.subplots(1, 2, sharey=True)
        left.plot([f/1000 for f in t["force"]], t["depth"], color="teal")
        right.plot([u*12 for u in t["displacement"]], t["depth"], color="darkorange")
        left.set_ylabel("Depth (ft)")
        left.invert_yaxis()
        left.set_xlabel("Internal compression (kip)")
        right.set_xlabel("Downward displacement (in)")
        for panel in (left,right):
            panel.grid(alpha=.3)
        return
    if "plates" in result:
        plates = result["plates"]
        for row in plates:
            z = row["depth"]
            ax.barh(z, row["compression"]/1000, height=.3, color="teal")
            ax.barh(z, -row["uplift"]/1000, height=.3, color="darkorange")
        ax.axvline(0, color="black", lw=.8)
        ax.set_yticks([row["depth"] for row in plates])
        ax.invert_yaxis()
        ax.set_title("Governing plate or interplate cylinder force")
        ax.set_xlabel("Uplift (−) and compression (+), kip")
        ax.set_ylabel("Helix depth (ft)")
        return
    rows = result["skin_friction"]["layers"]
    if not rows:
        return
    L = rows[-1]["bot"]
    # Plot the signed unit resistance so thin sublayers and drag remain legible.
    for row in rows:
        a,b = row["top"],row["bot"]
        color="firebrick" if row["f_s"]<0 else "teal"
        ax.barh((a+b)/2, row["f_s"]/1000, height=b-a, color=color, edgecolor="white", linewidth=.6)
    ax.axvline(0,color="black",lw=.9)
    gw=result.get("gwt_depth")
    if gw is not None and gw <= L:
        ax.axhline(gw,color="royalblue",ls="--",label="Groundwater")
        ax.legend()
    ax.set_ylim(L*1.03,-.03*L)
    ax.set_xlabel("Unit shaft resistance (ksf)  •  Negative values indicate drag")
    ax.set_ylabel("Depth below grade (ft)")
    ax.set_title(f"Axial resistance • {result['stage']}   |   Toe {result['Q_p']/1000:,.1f} kip")
    ax.grid(axis="x",alpha=.3)


def draw_lateral_pile(ax, result):
    """Four-panel lateral pile response: deflection, moment, shear, and p-y curves.

    Reclaims the host figure from `ax` to lay out a 2x2 grid (the single Axes the
    panel hands in is discarded by the figure clear).

    Args:
        ax: matplotlib Axes (only used to reach its Figure).
        result: dict from LateralPileCapacity.solve().
    """
    fig = ax.figure
    fig.clear()
    ax_y, ax_m, ax_v, ax_py = fig.subplots(2, 2).ravel()

    z = result["z"]
    depth = [-zi for zi in z]  # plot depth increasing downward

    # --- deflection ---
    ax_y.plot(result["y_in"], depth, color="darkblue", lw=2.0)
    ax_y.axvline(0.0, color="black", lw=0.8)
    ax_y.fill_betweenx(depth, 0, result["y_in"], color="cornflowerblue", alpha=0.25)
    ax_y.set_xlabel("deflection y (in)")
    ax_y.set_ylabel("depth (ft)")
    ax_y.set_title(f"Deflection  (head {result['head_fixity']})")
    ax_y.grid(True, ls=":", alpha=0.4)

    # --- bending moment ---
    mk = [m / 1000.0 for m in result["moment"]]  # lb-ft -> kip-ft
    ax_m.plot(mk, depth, color="firebrick", lw=2.0)
    ax_m.axvline(0.0, color="black", lw=0.8)
    ax_m.fill_betweenx(depth, 0, mk, color="lightcoral", alpha=0.25)
    ax_m.set_xlabel("moment M (kip-ft)")
    ax_m.set_ylabel("depth (ft)")
    ax_m.set_title("Bending moment")
    ax_m.grid(True, ls=":", alpha=0.4)

    # --- shear ---
    vk = [v / 1000.0 for v in result["shear"]]  # lb -> kip
    ax_v.plot(vk, depth, color="seagreen", lw=2.0)
    ax_v.axvline(0.0, color="black", lw=0.8)
    ax_v.fill_betweenx(depth, 0, vk, color="mediumseagreen", alpha=0.25)
    ax_v.set_xlabel("shear V (kip)")
    ax_v.set_ylabel("depth (ft)")
    ax_v.set_title("Shear")
    ax_v.grid(True, ls=":", alpha=0.4)

    if 'capacity' in result:
        sweep = result['capacity']
        points = sweep['curve']
        ax_py.plot([p['movement_in'] for p in points],
                   [p['load_lb']/1000 for p in points], 'o-', ms=3)
        if sweep['governing']:
            ax_py.axhline(sweep['allowable_lb']/1000, color='firebrick', ls='--',
                          label=sweep['governing'])
            ax_py.legend()
        ax_py.set_xlabel("head movement (in)")
        ax_py.set_ylabel("load (kip)")
        ax_py.set_title("Load–deflection curve")
        ax_py.grid(True, ls=":", alpha=.4)
    else:
        # --- p-y curves at sample depths ---
        for d, curve in sorted(result["p_y_curves"].items()):
            y_in = [yi * 12.0 for yi in curve["y"]]      # ft -> in
            p_klf = [pi / 1000.0 for pi in curve["p"]]   # lb/ft -> kip/ft
            ax_py.plot(y_in, p_klf, lw=1.8, label=f"z = {d:g} ft")
        ax_py.set_xlabel("deflection y (in)")
        ax_py.set_ylabel("soil reaction p (kip/ft)")
        ax_py.set_title("p-y curves")
        ax_py.grid(True, ls=":", alpha=0.4)
        ax_py.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        f"Lateral pile (p-y)  |  y_head = {result['y_head_in']:.3f} in   "
        f"M_max = {result['M_max'] / 1000.0:,.1f} kip-ft   "
        f"M_head = {result['M_head'] / 1000.0:,.1f} kip-ft",
        fontsize=10)


def draw_consolidation(ax, result):
    """Clay consolidation settlement vs log-time: primary, secondary, total.

    Shows only the ultimate primary bar when no time history is available.

    Args:
        ax: matplotlib Axes.
        result: dict from ConsolidationSettlement.calculate().
    """
    hist = result.get("time_history") or []

    if not hist:
        prim = result["S_primary_ultimate_in"]
        ax.bar(["Ultimate primary"], [prim], color="steelblue", zorder=3)
        ax.text(0, prim, f"{prim:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("settlement (in)")
        ax.set_title("Consolidation settlement (no time-rate; supply Cv)")
        ax.grid(True, axis="y", ls=":", alpha=0.4)
        return

    t = [h["time_years"] for h in hist]
    s_prim = [h["S_primary_in"] for h in hist]
    s_sec = [h["S_secondary_in"] for h in hist]
    s_tot = [h["S_total_in"] for h in hist]

    ax.plot(t, s_prim, color="steelblue", lw=1.8, marker="o", ms=4,
            label="Primary  U(t)·S_c")
    ax.plot(t, s_sec, color="darkorange", lw=1.8, marker="s", ms=4,
            label="Secondary (creep)")
    ax.plot(t, s_tot, color="firebrick", lw=2.4, marker="^", ms=5,
            label="Total")

    t1 = result.get("t_primary_years")
    if t1 and t1 <= t[-1]:
        ax.axvline(t1, color="gray", ls="--", lw=1.2)
        ax.text(t1, ax.get_ylim()[0], f" end of primary\n t1 = {t1:.2g} yr",
                color="gray", fontsize=8, va="bottom")

    if t[0] > 0:
        ax.set_xscale("log")
    ax.invert_yaxis()  # settlement grows downward
    ax.set_xlabel("time since loading (years)")
    ax.set_ylabel("settlement (in)")
    ax.set_title("Clay consolidation — settlement vs time")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    info = (f"At {result['service_time_years']:g} yr\n"
            f"Primary   = {result['S_primary_service_in']:.2f} in\n"
            f"Secondary = {result['S_secondary_in']:.2f} in\n"
            f"Total     = {result['S_total_in']:.2f} in")
    ax.text(0.012, 0.02, info, transform=ax.transAxes, fontsize=9, va="bottom",
            ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                      edgecolor="goldenrod"))
