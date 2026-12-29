# Geo Freeware 3D FEM comparison

**The original comparison scores are unchanged.** The new calculations improve the rock pit estimates and identify two unstable swept slopes under the stated assumptions. They also expose large settlement errors, sensitivity to integration step size and underprediction of cyclic pore pressure. **Do not rely on the new models for design without independent verification.**

[Topic inventory and sources](examples/fem3d_six/coverage.csv) · [RS3 and PLAXIS measurements](examples/fem3d_six/comparison.csv) · [XSLOPE dedicated cases](examples/fem3d_six/xslope_updated.csv) · [Additional archives](examples/fem3d_six/archive_updated.csv) · [All runs](examples/fem3d_six/) · [Previous report](FEM3D_REPEAT.md)

## What was compared

Geo Freeware was rerun against the project inventory of 175 RS3 and 17 PLAXIS 3D topics, 23 published XSLOPE strength reduction variants and 132 XSLOPE archives. The references are manual values, analytical solutions, archived outputs and graph estimates. No RS3, PLAXIS or XSLOPE executable was run. The inventory includes reduced models and diagnostics. Original geometry or sufficient data to reproduce every full 3D project were unavailable.

| Comparison group | Previous within 5% | Updated within 5% | Maximum absolute difference |
|---|---:|---:|---:|
| RS3 selected and reduced outputs | 120/128 | 120/128 | 15.25% |
| PLAXIS 3D selected and reduced outputs | 41/41 | 41/41 | 3.19% |
| XSLOPE published plane-strain variants | 21/23 | 21/23 | 9.24% |
| XSLOPE dedicated RS2 archives | 15/21 | 15/21 | 16.61% |
| Additional XSLOPE section estimates | 33/105 | 33/105 | 94.71% |
| Prismatic slope reconstructions, two orientations per case | 4/58 | 4/58 | 235.99% |
| Added joint end sections | — | 4/10 | 44.43% |
| Added zoned rock reconstructions | — | 0/4 | 57.58% |
| Added adaptive sand footing readings | — | 1/24 | 77.55% |
| Added direct undrained readings | — | 0/38 | 74.13% |
| Added calibrated cable force readings | — | 4/14 | 19.18% |

The 473 previous paired measurements reproduce to rounding precision. The updated comparison has 563 paired RS3 and PLAXIS measurements. Of 192 topics, 21 RS3 diagnostics still lack paired values. The inventory consists of 30 selected-output topics, 22 reduced models, 65 sections, 71 diagnostics, two timing proxies and two project mesh diagnostics. The PLAXIS measurements cover 16 selected or reduced models, with one further timing proxy. Multiple quantities, stages, mesh orientations or calibrations belong to the same problem. These counts cannot be combined into an overall accuracy rate.

Signed differences use 100 × (computed − reference) / |reference|. Only matching scalar quantities are scored. The matching XSLOPE values are saved factors of safety (FS). The 132 archives include 21 dedicated cases, 105 additional FS estimates, three Spencer comparisons used for context and three seismic acceleration comparisons. The 23 SSRM variants form a separate set. These are plane-strain checks. The additional section models have approximations in water levels, loading and reinforcement.

**Stability reversals.** The XSLOPE comparisons have 11 predictions above unity against FS below unity. Nine exceed the 5% tolerance. RS2-1 (+3.08%) and RS2-16 (+4.23%) meet the numerical threshold but remain provisional because mesh or modeling error has not been ruled out. In the older reconstructed 3D slope pairs, cases 7, 26 and 29, Extruded 45 and Swept 16 still have at least one apparently stable result against an unstable reference. Retain these flags even where an independent check indicates failure.

## New joint comparisons

| RS3 joint | Published FS | Geo Freeware | Difference |
|---|---:|---:|---:|
| 7 | 0.78 | 0.943 | +20.86% |
| 8 | 1.14 | 1.646 | +44.43% |
| 9 | 1.30 | 1.441 | +10.88% |
| 10 | 1.90 | 2.127 | +11.94% |
| 11 | 1.31 | 1.277 | -2.49% |
| 12 | 1.59 | 1.623 | +2.08% |
| 13 | 0.74 | 0.839 | +13.32% |
| 14 | 1.17 | 1.215 | +3.83% |
| 15 | 1.00 | 1.004 | +0.39% |
| 16 | 1.44 | 1.623 | +12.71% |

These are reduced plane-strain calculations, including unyielding blocks for 7, 8 and 10. The full 3D contact iteration for Joint 13 remains unresolved. Earlier simplified footing paths and one 3D 6 mesh also retain solver failures. The automated suite passed 540 tests. The tests check implementation behavior and do not establish accuracy against the engineering references.

## Six development priorities

### 1. Slope stability

The new [stress and motion checks](fem3d_bounds.py) use independent fields on both tetrahedral orientations. The static calculation uses piecewise linear symmetric stresses, cell equilibrium, traction continuity across faces and surface supports. Yield is checked at each vertex. The motion calculation uses continuous quadratic velocities, consistent gravity loads and vertex quadrature of the associated plastic dissipation. These are numerical bounds for a dry, small-strain, associated Mohr–Coulomb idealization with zero tension. They assume correct geometry, kinematics and supports. They have solver tolerances and are unsuitable as guarantees for an actual site or another constitutive model.

| RS3 case | Published FS | Previous two diagonal estimates | Static estimates¹ | Motion estimates¹ | Combined numerical range |
|---|---:|---|---|---|---|
| Swept 16 | 0.640 | 0.791 and 1.132 | 0.653 and 0.639 | 0.896 and 1.453 | **0.653–0.896** |
| Swept 17 | 0.560 | 0.818 and 0.979 | 0.110 and 0.458 | 0.927 and 1.109 | **0.458–0.927** |

¹ Feasible static endpoint and upper motion endpoint for each orientation. For each geometry use the greatest static lower estimate and least motion upper estimate. These estimates use different trial spaces. No midpoint or favorable endpoint was counted as a successful prediction. Maximum normalized static equilibrium error was below 4 × 10⁻¹⁰ and maximum strength excess was below 7 × 10⁻⁶. Numerical feasibility tolerance was 10⁻⁵. [Raw brackets](examples/fem3d_six/bounds.csv)

Both combined ranges lie below 1. The Swept 16 reference is slightly below the range. Swept 17 includes the reference but remains too wide for a precise prediction. The original mesh-dependent results remain visible in the comparison.

### 2. Nonlinear integration

`fem3d_paths.adaptive_path` compares one equilibrium step to two half steps from the same committed state. Rejected increments are bisected and the accepted state uses the two half steps. Relative and absolute tolerances apply to a user-selected response or displacement field. This is local integration control. It cannot establish convergence of the entire path.

For RS3 Stress 10, the original fixed one- and ten-increment paths gave 0.483 and 0.696 in at 30 psi. The adaptive paths used the ten-increment project mesh and graph series with a footing settlement monitor and 0.0001 in absolute tolerance. At 1% and 0.25% relative tolerance the predictions were **0.635 and 0.674 in** vs about **0.460 in** (+38.23% and +46.76%). All 15 stages completed. Just 1/12 and 0/12 graph readings were within 5%. The adaptive paths still differ by about 6% at 30 psi. Check the unloading rule, initial horizontal stress, confinement floor and embedment before relying on this analysis. [Load increments and errors](examples/fem3d_six/steps.csv)

### 3. Coupled consolidation

`Solid.consolidate` now accepts `k=None` for zero Darcy flow, including the zero-storage mixed formulation, and supports consecutive static phases using the prior final state as `initial`. It returns fluid and force residuals. A closed phase can be followed by opening drains. This continuation requires the same solid and restating any prescribed nonzero displacements.

Both native RS3 Consolidation 5 projects contain 33 load stages. I used the published corner connectivity, regenerated quadratic midpoints and assumed mechanical restraints. The direct branch enforces no drainage. The earlier rapid ramp allows drainage at the top. Reference settlements were read separately from open and filled markers in Figure 5-3.

| Branch at 4.83 kPa | Geo Freeware | RS3 graph | Difference |
|---|---:|---:|---:|
| Direct, project mesh | 59.5 mm | 137.2 mm | −56.67% |
| Direct, structured mesh | 35.5 mm | 137.2 mm | −74.13% |
| Rapid ramp, project mesh | 62.2 mm | 134.5 mm | −53.77% |
| Rapid ramp, structured mesh | 47.4 mm | 134.5 mm | −64.76% |

No branch matched any of its 19 graph readings within 5%. Flow was zero in the closed run. Substantial settlement sensitivity remains near collapse. Further work should check localization, nonassociated plastic flow, restraints and mesh density. [Direct results](examples/fem3d_six/direct.csv) · [Rapid ramp](examples/fem3d_six/scaled.csv)

### 4. Rock materials and discontinuities

The 3D limit solver accepts cell-specific Hoek–Brown constants. A Boolean `rock_mask` selects rock cells, leaving the remaining cells with Mohr–Coulomb strength. The signed margin relaxes the yield surfaces in a trial solve and the zero-margin point recovers the target laws. The [new pit studies](examples/fem3d_six/zones.csv) use Tables 30.1 and 31.1 for strengths and unit weights. I estimated elevations from the section drawings and changed the zoning and out-of-plane geometry together. The improvements cannot be attributed solely to the solver.

| RS3 case | Reference FS | Earlier one-unit model | Zoned FS | Zoned error |
|---|---:|---:|---:|---:|
| 3D 30 | 1.030 | 3.461 | 1.529–1.623 | +48.5 to +57.6% |
| 3D 31 | 2.430 | 5.132–5.211 | 2.080–2.104 | −14.4 to −13.4% |

The open pit uses a weak central band occupying one-third of the assumed plan width. The coal mine has three strength zones, with pinch-outs in the coal and overburden. All 30 previously missing slope projects still rely on reconstructed geometry.

The [joint trace solver](fem3d_traces.py) extracts the minimum-y face of each selected project, separates joint segments at corners and midsides, and maintains continuous crack tips. For elastic blocks it solves rigid-body equilibrium with unilateral frictional contacts. Yielding rock uses quadratic plane strain, with a common strength margin on the matrix and joint limits. These checks omit out-of-plane deformation, large rotations and project-specific joint variability. The earlier gravity and local sliding results remain in the raw runs. [Joint results](examples/fem3d_six/traces.csv)

### 5. Structural interaction

`Solid.solve(member_active=...)` supports stress-free installation, removal and replacement of discrete members. `BondedBeam` accepts a biaxial moment limit and a tabulated `BondEnvelope` for distributed bond force, unloading and irreversible slip. Idealized bending uses changes of slope between straight segments. It excludes torsional yielding and large rotations.

For RS3 Stress 14 I used the published limestone stiffness and 250 mm embedment. The mean of the field-test limits in Figure 14.2 estimates the distributed bond response. I prescribed the plotted head displacements and compared the resulting loads against the separate RS3 curve. The experiment informed calibration. The host extent and restraint are estimates. Both 10 and 20 segments gave 2/7 forces within 5%. At 40.1 mm, both gave 98.74 kN vs 120 kN (−17.72%). This model cannot reproduce the proprietary variable-stiffness grouting law from the available parameters. [Pull-out results](examples/fem3d_six/bond.csv)

### 6. Cyclic mobility and laboratory testing

The new `CyclicMobility` law combines parallel frictional sliders, confinement-dependent shear stiffness, contraction and dilation after phase transformation in one shear direction. The momentum and continuity equations use the trial shear response and its volumetric derivative. Confinement uses the last accepted pore pressure. This lag, a 1% effective stress floor and the single-axis assumption limit predictions close to liquefaction.

I transferred the remolded Wildlife silty sand calibration from the NCHRP 2024 supplement, Table C-17, to the separate intact specimen in Figure D-4, p. 194. The intact curve was excluded from fitting. I assumed 43 kPa initial effective stress, 34° friction, 27° phase transformation, 4° dilation, 12 sliders and the previous cube stiffness and storage. These are assumed transfer parameters. The prescribed successive strain cycles use normalized time with no intermediate drainage. [Results](examples/fem3d_six/mobility.csv)

| End cycle | Shear strain amplitude | Intact graph pressure ratio | Geo Freeware, 16 steps per cycle |
|---:|---:|---:|---:|
| 10 | 0.010% | 0.03 | 0.070 |
| 20 | 0.0316% | 0.16 | 0.197 |
| 30 | 0.100% | 0.54 | 0.422 |
| 40 | 0.316% | 0.89 | 0.681 |
| 80 | 1.000% | 0.96 | 0.848 |

All five stage endpoints exceeded 5% relative error. The first reading is close to zero, making its relative error especially sensitive to graph resolution. At cycle 80 the prior contraction-only model gave 0.933. The new model gave 0.809 with eight steps per cycle and 0.848 with sixteen. It underpredicts peak pressure development. Field triggering and lateral spreading remain unverified.

## Reproducing the runs

Run from the project root with Python 3.11 or later, SQLite deserialization and the repository dependencies. Supply the [downloaded RS3 archives](examples/fem3d_audit/archive_sources.txt), [XSLOPE archives](examples/fem3d_six/archive_links.txt) and the [pinned XSLOPE checkout](https://github.com/njones61/xslope/tree/ebe98702b4332a25f8b8dba665806751fe268ae7). This checkout supplies source inputs. Vendor software, downloaded projects and reference PDFs are excluded from the package.

```sh
python -m examples.run_fem3d_six --models /path/to/RS3-zips --archives /path/to/xslz --xslope /path/to/checkout --jobs 4
python -m examples.audit_fem3d_six
python -m pytest -q
```

The first command recomputes the [manifest](examples/fem3d_six/runs.txt). The second rebuilds comparisons from raw output. The recorded run distributed individual archive and joint cases across processes and combined them by unique case. The audit checks the previous case inventory and the added studies. The [failure log](examples/fem3d_six/failures.txt) retains numerical failures from the diagnostic paths. The automated tests include homogeneous specimens, an inclined sliding block, an undrained column with subsequent drainage, cyclic tangents, adaptive state rollback, installation and hinge equilibrium.
