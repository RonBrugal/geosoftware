# Stage analysis and verification

The stage solver is an engineering prototype for a two-dimensional section. Review loads, units, boundaries, material calibration, mesh convergence and the validity of each idealization. The analytical checks below cover selected mechanisms. Complex coupled projects still need independent verification.

## Workflow

1. Use **+ Stage** to copy conditions forward. Change grade and contacts explicitly for excavation or fill. Enable the members, loads and boundary conditions present in each stage. Use an initial stage without construction loads to establish a reference state.
2. Under **Soils**, set bulk and saturated weights in pcf, E in ksf, ν, drained strength, saturated isotropic conductivity in ft/day, specific storage in 1/ft and van Genuchten parameters α in 1/ft, n, residual and saturated volumetric water content. Older files receive example values for new properties. Replace them with measured or calibrated data.
3. Use **Objects** to assign axial stiffness EA in kip, bending stiffness EI in kip ft² and out-of-plane spacing in feet where available. Enter stiffness explicitly when changing section size. Wall and footing values are for a one-foot strip. Check for overlap and extend the drawn floor below all structural elements.
4. Use **+ BC** to draw total head and recharge spans along grade. Enter total head as an elevation. Recharge is per unit horizontal area, positive inward. Prescribed heads and applied surface water pressure are independent. Use **Pond** for an external pool and avoid duplicating loads.
5. Select **Stage analysis**. Each row controls one stage. Set groundwater mode, duration in days, number of equal intervals, nominal horizontal mesh divisions, constitutive law, member stiffness and excess pressure mode. Choose **Apply settings** to store edits without running. **Run flow only** and **Run deformation + flow** both apply edited settings and recompute the full sequence through the chosen stage. Cancel is checked between increments. A failed sequence does not publish partial results.
6. The lower table compares final field extrema by stage. Pick a stage to review its time history, warnings, residuals and any saved calculator output. Choose a map and click **View on model**. Hover for values. **Export** saves a PNG. Use **Save as** to preserve alternatives before modifying the model.

## What is carried forward

Gravity and the first drawn water line establish drained effective stress before member installation. Initial gravity movement is excluded from reported displacements. Subsequent solves retain effective stresses including out-of-plane stress, accumulated plastic multiplier, nodal displacement, hydraulic head, excess pressure and retained member deformation. A change of groundwater mode can replace the background head. A drained stage clears excess pressure.

Loads ramp between stage states over the specified steps. For a sudden load followed by consolidation, create a short loading stage and a separate hold stage with unchanged loads. Flow boundary changes act at the start of a stage. A fresh run rebuilds all preceding states. Saved field maps are for review and comparison.

Linear triangles follow ground and base with shared horizontal stations including hydraulic span endpoints. Vertical spacing is graded toward the drained top. Material assignment uses element centroids. Changing the domain or mesh uses linear nodal interpolation and containing-element stress and plastic history. New soil outside the previous mesh starts with zero stress and displacement and the drawn water head. Removed soil contributes no stiffness. This projection can introduce stress and water balance errors. Check refinement sensitivity after cuts, fills and material changes. Changing material properties in place retains history at that location.

## Hydraulic and mechanical assumptions

- **Water line** takes the specified elevation at each station. **Steady Darcy** assumes saturation. **Steady Richards** and **Transient Richards** use van Genuchten retention and Mualem conductivity with pore connectivity 0.5. Transient flow uses backward Euler steps starting from the preceding head or initial water line. All three flow solvers require at least one fixed head span. Unassigned faces are sealed. Hydraulic fluxes, storage and balance use feet and days.
- The background flow solution supplies positive pressure head times 62.4 pcf to mechanics. No suction strength credit is taken. Cells use saturated or bulk weight according to the sign of mean background pressure head. In **Biot** mode the solver solves incremental displacement and saturated excess pressure simultaneously with unit Biot coefficient, lumped storage, a pressure increment stabilization based on element mean projection, and implicit Darcy dissipation. Excess pressure drains at grade and nodes with nonpositive background pressure. **Drained** suppresses load-induced pressure. Deformation does not feed back into the Richards retention or conductivity law. The reported flow imbalance covers background groundwater.
- Mechanical calculations assume small strain and plane strain with a fixed base and side rollers. **Elastic** uses isotropic E and ν. **Drucker–Prager** uses the triaxial compression meridian, associated flow, perfect plasticity, a local radial return including the cone tip and Newton equilibrium iterations. With tension-positive mean stress p and von Mises stress q, yielding occurs at q + a p = b, where a = 6 sin φ′ / (3 − sin φ′) and b = 6 c′ cos φ′ / (3 − sin φ′). Associated flow can overpredict dilation. No hardening, tension cutoff, large-strain or creep model is included.
- **Bonded** embeds elastic Euler–Bernoulli piles, walls and footing beams through soil shape functions. The anchor is an axial two-ended bar connected at 32% of wall height. The truss can carry compression. No gap opening, slip, debonding, prestress, pullout, structural yielding or capacity cutoff is applied. New members start stress-free. Members with unchanged identifier, endpoints and stiffness retain deformation. Moving or resizing a member can reactivate it stress-free. Turning members **Off** removes stiffness while retaining footing and pile loads.
- All enabled objects participate regardless of individual calculator target. The footing applies gross vertical pressure along its base. Pile shear acts rightward, divided by out-of-plane spacing. Model excavation, member self-weight and wall surcharge explicitly. Strips, variable loads and ponds are additive. Pressure on a ponded surface acts normal to grade. Member forces in the report are peak nodal transfer magnitudes per section width, not section capacity checks.
- The separate slope stability, settlement and capacity calculators retain their own idealizations. The FEM does not automatically insert reinforcement or transient pore pressures into the limit-equilibrium slope search.

## Fields and saved projects

Positive settlement is downward. Negative settlement is heave. Stage settlement is the increment since the previous stage. Positive lateral displacement is rightward. Effective normal stresses are compression-positive. Shear is in the station and elevation axes. Yielded cells count elements with accumulated plastic multiplier above 1e-10, including prior yielding. Combined pressure adds saturated excess pressure to nonnegative background water pressure. Flow maps use background total and pressure head.

Nodal results show element-average colors and interpolated cursor values. White contours use equal intervals within each field range. Stress and plastic multiplier are constant per element. The color scale is individual to each map. Compare numerical values across stages.

Version 3 project files include the stage settings, final field arrays, increment summaries, member transfer forces, warnings, and the latest successful overlay and text per linked calculator per stage. Imported files, local form overrides and plot windows are excluded. Changed inputs clear affected results and downstream history. Shared samples, corrections and changes to the common station grid can invalidate all stages. Opening older projects supplies example hydraulic, stiffness and analysis settings. Save under a new name for compatibility.

## Verification

Run `python -m pytest -q tests/test_construction.py` from the project root. Cases include constrained compression and unloading, pressure dissipation, plastic return and tangent checks, beam modes and center stiffness, embedded member activation, transient head carryover, excavation and the graphical save/reopen workflow.

### Single-drainage consolidation

A 10 ft wide, 10 ft deep saturated elastic section has E = 200 ksf, ν = 0.25, k = 0.001 ft/day and specific storage = 0.00001/ft. Apply 1,000 psf uniformly over 0.001 day and hold. The constrained modulus M is 240,000 psf, giving a drained settlement of 0.5000 in. Compare the mean top nodal settlement and mean base pressure with the one-dimensional single-drainage series averaged over the loading ramp. The coefficient of consolidation is k / (62.4 / M + specific storage) in ft²/day.

The example below uses nominal mesh 30, 10 loading increments and 40 increments per subsequent hold of 1, 10 and 1,000 days. The automated regression also checks a coarser time schedule.

| Elapsed days | Analytical settlement (in) | FEM (in) | Analytical base excess (psf) | FEM (psf) |
|---:|---:|---:|---:|---:|
| 0.001 | 0.020723 | 0.021175 | 962.963 | 962.964 |
| 1.001 | 0.123102 | 0.123255 | 962.502 | 962.082 |
| 11.001 | 0.357178 | 0.356018 | 448.626 | 453.464 |
| 1,011.001 | 0.500000 | 0.500000 | ≈0 | 0.000286 |

The largest relative settlement difference in this table is about 2.2% at the end of the rapid ramp. Using only one loading step gave 0.021857 in at that time, about 5.5% high. Day 11 base pressure is about 1.1% high with the finer schedule. Refine time steps and mesh separately. These differences do not establish an error bound for slopes, plasticity, hydraulic transitions or structural interaction.
