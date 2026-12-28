# Geo Freeware 3D FEM verification audit

**Partial verification.** Geo Freeware ran independent models based on the published problems. No commercial executable was run. The references include closed-form solutions, values printed in manuals and readings from graphs. The results do not establish equivalence to either commercial solver.

## Coverage

The [inventory](examples/FEM3D_COVERAGE.csv) links each item to its manual. It counts one entry per top-level problem or PLAXIS 3D topic, including topics that contain multiple variants. The PLAXIS list uses Bentley's 2026 verification cases that identify 3D as a product. The [RS3 catalogue](https://www.rocscience.com/help/rs3/verification-theory/verification-manuals) includes shared slope manuals where some examples report only Slide3 results. Index documents were deduplicated. This is a count of published topics, not independent 3D runs.

| Source | Selected outputs | Reduced model | Timing proxy | Diagnostic only | Unrun | Total |
|---|---:|---:|---:|---:|---:|---:|
| PLAXIS 3D | 9 | 6 | 1 | 1 | 0 | 17 |
| RS3 stress, joints, dynamics, consolidation and groundwater | 16 | 8 | 1 | 2 | 43 | 70 |
| Shared slope manuals | 0 | 0 | 0 | 6 | 98 | 104 |
| Total | 25 | 14 | 2 | 9 | 141 | 191 |

The [130 measurements](examples/FEM3D_COMPARISON.csv) include 40 baseline measurements reproduced within 6 × 10⁻¹⁷ in their respective units. The previous 10 topics expanded to 41 with numerical outputs. Six slope IDs use three shared cross sections. The three footing trials and slope trials have separate [diagnostic histories](examples/FEM3D_DIAGNOSTICS.txt).

Signed difference = 100 × (computed − reference) / |reference|. Of 80 selected-output measurements, 75 differed by less than 5%. For 48 reduced-model measurements, 47 differed by less than 5%. Some rows reuse the same model at several times, locations or mesh densities. These counts are descriptive. They do not imply a probability of accuracy or a design acceptance threshold. The two timing proxies compare different events and are excluded.

## What changed

- The independent 3D editor adds XYZ terrain interpolation, bonded axial bars, plane restraints and saturated head boundaries by stage. Terrain must span the footprint and stretches layers vertically from the base. Pressure patches still require horizontal exposed faces. On terrain, bar endpoints and restraint elevations must coincide with physical mesh nodes. Bars use the original geometry, so activating a bar after deformation can introduce force immediately. Flow needs a fully active mesh and supplies stage-end pressures in one direction.
- The Python API adds lofted sections and annular meshes, displacement projections, static residual backtracking, rigid ties in consolidation, local undrained pressure increments, saturated transient diffusion with storage and mixed retention curves. See tests/test_fem3d_extensions.py for inputs.
- Surface integration replaces equal nodal weighting when integrated=True on split_plane. Optional sliding searches a planar face mesh with fixed normal. Normal bonding and cohesion are available. Large rotations and a general evolving fracture network remain outside this formulation.
- AxialPile condenses internal axial motion with capped shaft transfer and a compression-only capped toe. This is separate from the elastic lateral beam-pile model. The two models do not jointly resolve lateral yielding, gapping and nonlinear axial group interaction.
- Finite strain Mohr–Coulomb and Hoek–Brown use logarithmic elastic strain, Kirchhoff stress and a numerical tangent. This procedure excludes contact and structures. The HSsmall correction delays primary shear return while the small-strain stiffness is active. The cyclic sand extension uses all shear components for reversal. These are engineering approximations. Small-strain unit tests do not validate cyclic liquefaction predictions.
- Linear histories accept initial displacement, impedance boundaries and nodal springs. Nonlinear earthquake runs accept a free_field(t) callback returning velocities and equivalent forces. The user must supply those histories. Beam strip dynamics include consistent mass.

## Numerical results and interpretation

| Problem | Finding |
|---|---|
| PLAXIS elastic cube, MC and HS | Elastic displacements and shear reproduce to roundoff. MC failure stress is 6.46410 kPa. HS compression and extension failure stresses differ by at most 0.0082%. Only the failure envelope was checked. |
| PLAXIS dam and ground response | Dominant crest frequencies 2.9 and 6.4 Hz match at 0.1 Hz spectral resolution. Ground response checks the first frequency only, about 1.50 Hz. |
| PLAXIS beam, plates and anchors | Equivalent strip beam differences ≤0.111%. Plate support shear differs by up to 2.894%. The anchor tests recover the imposed 200 and 752 kN limits with fixed ground. They do not independently predict capacity or validate prestress. |
| PLAXIS groundwater and effective stress | Earth dam flow 0.00056344 vs 0.000546 m³/s (+3.19%). Assumed coarse soil van Genuchten α=2.24, n=2.286, residual/saturated contents 0.02/0.40 and toe outlet. Well tests cover total discharge and steady Thiem heads only. Bishop stresses differ by ≤0.014%. Modified borehole increments differ by ≤1.38% and equivalent undrained local strains by ≤2.71%. Wet applied traction and the full stress paths remain unchecked. |
| RS3 joint 1–3 | Both four- and ten-node elements agree within 0.019% with 1.6 mm compression, 24.5 mm self-weight movement and 0.9375 mm bonded opening. The ten-node self-weight result is 24.4955 mm after face integration. |
| RS3 stress 1–3 | At 0.3 m radius the 2 m domain underpredicts half-space settlement by 15.25%. The 20 m domain reduces that difference to 3.01%. Cylindrical opening closure differs by ≤1.72% and yield radius by 1.17%. |
| RS3 stress 15–16 | At 1 mm head movement the fixed-ground pile gives 271.43 vs 282 kN and 493.43 vs 502 kN with toe resistance. The plate check uses the printed 100 MPa load and equation. The figure differs in scale by about 1,000. See FEM3D.md for the conflict. |
| RS3 consolidation 1–2 | Largest differences 3.79% and 3.04%. The second occurs late in Mandel dissipation at 0.002588 vs 0.002511 kPa. |
| RS3 groundwater | Dupuit maximum head 4.247 vs 4.46 m, location 4 vs 4.25 m. Under-dam head at x=24 m is 0.5006 vs about 0.45 m (+11.25%) and at x=40 m is 0.0750 vs 0.08 m (−6.20%). Graph precision matters at low head. Cylinder, radial well and transient diffusion samples differ by at most 2.18%. |
| RS3 dynamics 1–6 | Period difference 0.226%. Cases 2–4 check beam frequencies only. For case 5 the peak and RMS errors over 1 second are below 0.001% with and without damping. Mass, spring and forcing per metre are scaled by the 0.1 m width. Case 6 half-step time 0.1575 vs 0.16 s. |
| Lamb wave timing | PLAXIS peak 0.565 s vs estimated travel plus pulse midpoint 0.612 s. RS3 Dynamics 7 peak 0.710 s vs stated arrival 0.620 s. The apparent −7.62% and +14.52% differences mix peak and arrival definitions. Compare matched traces and amplitude before drawing conclusions. For RS3 6–7 the model uses 20,000 and 50,000 kPa respectively to follow the stated wave speeds despite the printed MPa units. |

## Unresolved capacity and slope results

Quadratic elements with symmetry constraints produced the following **last reactions**. Ultimate pressures require a demonstrated failure mechanism or stable plateau and mesh refinement. The circular sections have a small inner cutoff at 0.001 times footing radius.

| Trial | Published limit, kPa | Last pressure, kPa | Displacement, m | Interpretation |
|---|---:|---:|---:|---|
| PLAXIS circular | 232.74 | 285.90 | 0.500 | Still rising |
| RS3 stress 4 strip | 514 | 548.67 | 0.11557 | Ill-conditioned at the next increment |
| RS3 stress 5 circular | 2,010 | 2,395.14 | 0.300 | Still rising |

Extruded trials use a 50 m width with plane-strain ties, E=30 MPa, ν=0.3, zero dilation, centroid layer assignment and eight vertical intervals. Horizontal spacing was 2.5 and 1.25 m. The brackets measure where the nonlinear iterations stopped converging. They cannot be used as factors of safety.

| Shared slope IDs | Published RS3 FS | Numerical convergence bracket |
|---|---|---|
| Extruded 1–2 | 1.06 | 1.172–1.188 on both meshes |
| Extruded 3–4 | 1.44 and 1.35 | 1.625–1.641 on both meshes |
| Extruded 5–6, horizontal coefficient 0.15 | 1.01 | 1.063–1.078 on coarse mesh. Fine mesh failed even at 0.5. |

Priorities are to establish a mesh-converged failure mechanism and continuation method for footings and slopes, then reconstruct discontinuities, weak seams and support geometry, and compare synchronized dynamic and hydraulic histories. The unrun cases comprise stress 6–14, joints 4–16, dynamics 8–10, consolidation 3–5, groundwater 4–13 and 19–23, extruded 7–46, all 26 swept examples and all 32 fully 3D slopes. See the inventory for titles and gaps. No numerical conclusion applies to those cases.

## Reproduction

Run from the repository root with project dependencies installed. Use one BLAS thread for reproducible timings. The first two commands print CSV rows. The last two model drivers print diagnostic traces. The coverage table records the model scope separately.

```sh
export OPENBLAS_NUM_THREADS=1
python -m examples.verify_fem3d > baseline.csv
python -m examples.verify_fem3d_extended > extended.csv
python -m examples.compare_fem3d_runs baseline.csv extended.csv results
python -m examples.verify_fem3d_footings
python -m examples.verify_fem3d_slopes
python -m pytest -q
```
