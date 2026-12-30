# Geo Freeware verification update

See the [subsequent 2D FEM and slope comparison](FEM_SECTIONS.md) for the updated calculations.

**The 3D valley and pile results improved. Settlement, triggering time and the simplified sand-footing paths still have large errors.** The refined 2D slopes reproduced the previous calculations. For engineering review, prioritize cases where predicted and reference factors of safety fall on opposite sides of unity.

[Detailed FEM values](examples/fem_five/comparison.csv) · [SLOPE/W and Slide2 methods](examples/fem_five/slope.csv) · [Limit-equilibrium coverage](examples/fem_five/slope_inventory.csv) · [Solver failures](examples/fem_five/solver.log)

I reran Geo Freeware on the available verification models. The comparison uses manual tables, plot readings, analytical solutions and archived XSLOPE results. I did not run commercial software or XSLOPE itself. This is the project's available benchmark inventory, not a complete reproduction of every vendor example.

## PLAXIS 2D and RS2

The same 17 Pruska problems have published factors for PLAXIS and RS2. Seven also have XSLOPE entries. I used quadratic six-node triangles, 30 divisions, tensile strength equal to cohesion and up to 2,000 iterations for **every** refined case. The [refined results](examples/fem_five/refined.csv) match the previous [record](examples/PLAXIS_REFINED.csv). The different product columns share the same Geo Freeware predictions.

| Comparison | Within 5% | Mean absolute percent difference | Largest absolute difference |
|---|---:|---:|---:|
| PLAXIS 2D slopes | 13/17 | 3.67% | 9.21% |
| RS2 slopes | 16/17 | 2.12% | 6.68% |
| XSLOPE shared slopes | 6/7 | 2.49% | 5.90% |
| RS2 strip displacement, figure readings | 13/14 | 1.02% | 8.90% |

| Slope | Geo FS | PLAXIS | Difference | RS2 | Difference |
|---|---:|---:|---:|---:|---:|
| 57-3 | 0.672 | 0.710 | −5.37% | 0.690 | −2.63% |
| 58-1 | 0.328 | 0.350 | −6.25% | 0.330 | −0.57% |
| 58-4 | 0.867 | 0.820 | +5.75% | 0.830 | +4.48% |
| 58-5 | 0.672 | 0.740 | −9.21% | 0.720 | −6.68% |

Case **56-4** remains accepted per the user's instruction. It gave 1.0391 versus 0.99 in PLAXIS (+4.96%) and 1.05 in RS2. All other cases with Geo FS above one against a reference below one require a difference strictly below 5% and evidence that a modeling or calculation error has been ruled out. Counts within 5% are descriptive, independent of engineering acceptance.

**Sensitivity.** At 800 iterations with the benchmark tensile cutoff, 15/17 factors resolved at [16 divisions](examples/fem_five/fem16.csv) and 16/17 at [30 divisions](examples/fem_five/fem30.csv). Nonconvergence alone is not a failure mechanism. The [element-order study](examples/fem_five/orders.csv) retains retries and the [zero-tension study](examples/fem_five/zero.csv) resolved 12/17 at 16 divisions. For 58-5, the default quadratic result of 0.734 fell to 0.672 on refinement. No result was selected based on proximity to a reference.

**RS2 stress problem 5.** At 0.50 MPa the maximum displacement was 40.416 mm against about 40.50 mm. The sole miss was 0.261 versus 0.240 mm at 0.01 MPa, a 0.021 mm difference that is sensitive to graph reading. The check stops below the 0.514 MPa Prandtl limit. It does not assess post-collapse response.

**PLAXIS material tests.** Drained Hardening Soil deviator stress at 1% axial strain was 127.8, 181.5 and 242.2 kPa against approximate readings of 140, 195 and 260 kPa for loose, medium and dense sand. All three drained envelope calculations agree at 6%. Constant-volume dense sand at 1% gave 143.4 versus about 153 kPa and excess pressure 50.1 versus about 47 kPa. The four Soft Soil isotropic strains were within 2.4% of Table 17-12. Day-7 clay settlements were 3.058 and 3.147 mm versus about 3.15 and 3.20 mm. At day 107 the two results were 3.375 and 3.380 mm against about 3.40 mm. The 13 analytical checks passed. Material points and FEM specimens test different parts of the engine.

[Material points](examples/fem_five/hardening.txt) · [Drained oedometer](examples/fem_five/drained.csv) · [Consolidating oedometer](examples/fem_five/consolidated.csv) · [Analytical checks](examples/fem_five/engine.txt)

## XSLOPE

The [published strength-reduction problems](examples/fem_five/ssrm.csv) ran at four resolutions. I retained the preceding comparison's rule of using the final level, with [matched weak-band guides](examples/fem_five/seams.csv) for the two Griffiths r = 0.2 cases. The 21 dedicated RS2-format archives and 111 additional archives together cover all 132 saved projects. The XSLOPE calculations are plane-strain analyses, including the thin extruded representations.

| Group | Within 5% | Mean absolute percent difference | Largest absolute difference |
|---|---:|---:|---:|
| Published strength reduction | 21/23 | 2.41% | 9.24% |
| Dedicated RS2 archive FS | 15/21 | 4.63% | 16.61% |
| Additional section FS estimates | 33/105 | 14.34% | 94.71% |
| Seismic coefficient vs XSLOPE | 0/3 | 9.51% | 12.45% |
| Same seismic coefficient vs RS2 | 1/3 | 6.03% | 10.65% |

The published misses were Hammah Hoek–Brown (1.274 versus 1.166) and Torggler 3b without a pile (1.130 versus 1.064). Among the dedicated archives, RS2-4 gave 1.950 versus 1.672. The additional 111 files produced 105 FS estimates, three Spencer context comparisons and three critical seismic coefficients. The Spencer rows compare different methods and are excluded from the main FS counts.

**Safety reversals.** Eleven XSLOPE archive estimates exceeded one with saved values below one. RS2-1 (+3.08%) and RS2-16 (+4.23%) meet the numerical part of the acceptance rule. Both remain flagged until a model or implementation error is excluded. Nine other cases exceed the discrepancy limit. These are RS2-29-clay, RS2-30-split, RS2-62a, RS2-62b, RS2-62c, RS2-14, RS2-31c, RS2-31b and RS2-50. For RS2-29-clay the model gave 1.590 versus 0.997. The largest error in the other direction was RS2-P4-VP69, 0.105 versus 1.981.

The section estimates can omit surcharge, support, staged construction or ponding, or use substitute zones and restraints. Several use saved pore pressures. Treat them as diagnostics. Resolving a plane-strain section does not reproduce all source project settings. [First-pass inputs and exclusions](examples/fem_five/archive.csv) · [Split-joint models](examples/fem_five/split.csv) · [Special cases](examples/fem_five/retries.csv) · [Source topology](examples/fem_five/corridor.csv) · [Seismic checks](examples/fem_five/seismic.csv)

## SLOPE/W and Slide2

I separately ran the combined limit-equilibrium suite covering the 47 SLOPE/W entries in Chapter 2 and 111 Slide2 entries. The principal comparison counts numerical FS rows from the baseline group (called “earlier” in the CSV), figures and reconstructions. Every group was rerun. This excludes component, cross-check and sensitivity rows. One problem can have several methods and trial paths.

| Reference | Problems with primary FS | Within 5% | Median absolute difference | Rows with warnings |
|---|---:|---:|---:|---:|
| SLOPE/W | 35 | 75/96 | 1.00% | 48 |
| Slide2 | 98 | 257/306 | 0.90% | 154 |

The full file includes other metrics such as probability of failure, strength, seismic coefficients and forces. Including all FS sensitivities and component checks yields 84/109 and 263/322 respectively. These broader fractions mix different comparison bases. The Slide2 78 toe circle failed closure. Slide2 106 lacks the numerical soil, pile and layout information required for the combined suite. The inventory documents partial checks and unavailable inputs.

**Weak layer.** SLOPE/W 2.9 and Slide2 9 share a reconstructed slope with a thin inclined seam. Local Morgenstern–Price search gave 1.050 versus 0.689 and 0.720. A separate [5,000-candidate block search](examples/fem_five/weak.csv) with 320-slice follow-up gave 0.699 (+1.50% and −2.87%). It recovered the below-unity classification. All three block methods retained contact warnings, including base tension. The alternate search is a diagnostic and does not replace the unfavorable original rows. Slide2 40, 97 and 98 also gave primary results above one with references below one and errors greater than 5%. Slide2 63 crossed by about 1% with a tensile warning.

## Five development priorities

These five problems came from the [preceding 3D review](FEM3D_DIAGNOSTICS.md). The 2D engine and its inputs were held fixed. Improvements in a 3D path do not transfer automatically to a separate 2D calculation.

### 1. Undrained strip settlement

The simplified RS3 Consolidation 5 check previously continued the load ramp to 20 kPa. The published model stops at 4.83 kPa. The corrected 33-stage rapid ramp now finishes at 47.36 mm on the coarse mesh, roughly 65% below the 134.53 mm plot reading. The deliberately extended ramp remains available as an overload test. The direct and rapid reference values differ.

The quadratic mixed solver now supports a strictly incompressible path. It removes the skeleton bulk penalty from the deviatoric response while retaining the compatible divergence in the displacement–pressure coupling. This path assumes a closed system, unit Biot coefficient, zero starting stress and no plastic volume change. A separate optional B-bar formulation averages volumetric strain over each tetrahedron. The pressure coupling retains the full displacement gradient. Both options are experimental.

| Graded, sealed strip at 4.83 kPa | Edge settlement | Difference from 137.25 mm |
|---|---:|---:|
| Previous effective-stress model | 65.88 mm | −52.0% |
| [Strictly incompressible Mohr–Coulomb](examples/fem_five/isochoric.csv) | 62.62 mm | −54.4% |
| [Undrained Tresca sensitivity](examples/fem_five/tresca.csv) | 69.14 mm | −49.6% |
| [Strictly incompressible Tresca sensitivity](examples/fem_five/iso_tresca.csv) | 61.91 mm | −54.9% |

Tresca uses the ideal plane-strain intercept c′ cos φ′. The [B-bar study](examples/fem_five/bands.csv) failed to finish either ramp. The last full pressure stages were 3.75 kPa sealed and 3.90 kPa rapid. No terminal result is inferred from a failed run. The incompressible Mohr–Coulomb center settled 162.60 mm and the loaded-area mean was 159.46 mm. Section 5.3 specifies the end of the strip, so those values are sensitivity checks only. The edge displacement remains unreliable near collapse. The standard formulation remains the default.

### 2. Valley stability

The [reconstructed valley](examples/verify_fem3d_embankment.py) uses half the domain, transverse symmetry, the valley banks, a sloped core and a continuous pressure field. The pressure break is at y = 111.5 m according to Figure 1.3. The shell and core follow element faces. The quadrature includes reservoir tractions on wet exterior faces. Each of the four material volumes stays constant as the mesh changes.

| RS3 3D 1 | Elements | FS | Difference from 1.340 |
|---|---:|---:|---:|
| Earlier refined reconstruction | 666 | 2.219 | +65.6% |
| New model | 426 | 1.608 | +20.0% |
| New model | 792 | 1.537 | +14.7% |
| New model | 1,332 | 1.546 | +15.3% |
| Drained downstream sensitivity | 426 | 1.860 | +38.8% |

The primary reconstruction assumes material 2 in foundation and banks, 3 in the core, 4 in the upstream shell and undrained material 1 downstream. The actual project assignments and groundwater field are unconfirmed. The new [finest bracket](examples/fem_five/valley.csv) is 1.5410–1.5500. A small change between the last two meshes does not eliminate model uncertainty.

### 3. Pile–soil interaction

[ShaftSoil](fem3d_transfer.py) adds nonlinear lateral and axial springs. The cover follows the inclined ground surface. Stiffness grows with the square root of cover and each spring saturates against a local passive or adhesion-and-friction limit. The tributary length is split at the slip surface before computing reactions. The soil inputs are c′ = 20 kPa, φ′ = 18°, γ = 20 kN/m³. I retained the assumed 10 m free-ended shaft, 5,000/5,000/10,000 kN/m² spring tangents at 1 m cover, and interpreted the published motions as mm. The group multiplier and adhesion factor are both one. No spring was fitted to the reference forces.

Against RSPile resultants in Table 32.3, the median absolute error fell from 41.8% to 29.4%. The count within 5% rose from 1 to 3 of 31. Pile 20 fell from 127.43 to about 47.5 kN against 19.78 kN, still about 140% high. Piles 10 and 30 have only 0.01 m of moving length. The model severely underpredicts both responses. Doubling the divisions from 100 to 200 changed the resultants by less than 0.4%. Group interaction, ground movement and the slip surface still need independent inputs. This is a prescribed-motion calculation for the 31 intersected piles. [Force history and balance](examples/fem_five/piles.csv)

### 4. Liquefaction triggering

The mixed solver can now use current pressure during Newton iterations, including pore pressure derivatives in equilibrium and continuity, with a line search and cutbacks. The separate stress-controlled element calculation uses a sliding branch when all shear sliders reach their limits. The staged fit holds the remolded cycle exponent fixed and refits two parameters using the first four intact D-4 stages. The 80-cycle reading is a later stage of the same specimen, and D-5 is a different specimen. The calibration stages are excluded from independent comparisons.

* NCHRP D-4 at cycle 80 gave ru = 0.894 against about 0.96, previously 0.848. The single-axis and 45° horizontal paths agree to rounding. The updated result is still about 6.9% low.
* NCHRP D-5 shows roughly 12 kPa stress amplitude. Figure C-10 normalizes CSR 0.2 by 62 kPa total stress. Applying 12.4 kPa with the assumed initial effective stress of 43 kPa gave ru = 0.429 at cycle one and 0.970 at cycle two. The second-cycle peak strain reached 2.67%, below the measured threshold of 3.75%. The test liquefied during cycle one. The model is late.
* At the former 8.6 kPa amplitude, the revised model gave ru = 0.189 at cycle one and 0.288 at cycle two. Changing input amplitude accounts for part of the difference. [Both stress amplitudes, time resolution checks and staged fits](examples/fem_five/mobility.csv)

### 5. Nonlinear convergence

* The static line search evaluates contact, joints and embedded members against the last committed history. Joint 13 equilibrated in nine iterations at a residual of 2.33 × 10⁻¹⁴. All four joint checks completed.
* The optional conic solver retry changes scaling and regularization after a solver failure. It preserves the acceptance tolerances. The approximate 3D 6 section returned FS 0.609 and 0.425 on 175 and 344 triangles against 0.510. The refined result is 16.7% low. The two meshes span the reference, which does not make either result accurate.
* Conventional load control still stops on the simplified Stress 10 sand strip at about 5 psi. The new arc-length continuation supports Duncan–Chang stiffness, history and tied displacements. Each model completed 160 equilibrium increments. Peak pressures over the traced paths were 4.76 psi flexible and 5.79 psi rigid. Neither path reached the 15–30 psi published comparisons. A numerical stop or apparent peak alone does not establish collapse capacity.

[Load-control and retry log](examples/fem_five/recovery.csv) · [Arc-length histories](examples/fem_five/arc.csv) · [Unfinished paths](examples/fem_five/solver.log)

## Sources and reproduction

The [PLAXIS comparison](ENGINE_COMPARISON.md) links to the 2026.1 material and scientific manuals. The [2D verification notes](STAGE_ANALYSIS.md) link to the RS2 Stress and Slope Part II manuals. XSLOPE uses the [pinned public checkout](https://github.com/njones61/xslope/tree/ebe98702b4332a25f8b8dba665806751fe268ae7) and the [132 project URLs](examples/fem3d_diagnostics/archive_links.txt). The 3D checks use the [RS3 sources](examples/fem3d_audit/archive_sources.txt), [pile input table](examples/fem3d_diagnostics/piles_input.csv) and NCHRP 2024 site-response supplement, Table C-17 and Figures C-9, C-10, D-4 and D-5.

From the repository root, install the project requirements and place the reference inputs in separate directories. The new output directory must be unused. The runner calls the bundled FEM examples sequentially. The recorded run distributed independent cases over processes and joined the refined data by case identifier. The combined SLOPE/W and Slide2 scripts are separate from this FEM command.

```sh
python -m examples.run_fem_five --models /path/to/RS3-zips --archives /path/to/xslz --xslope /path/to/xslope --out /tmp/verification-output
python -m examples.audit_fem_five
python -m pytest -q
```

The audit rebuilds the bundled comparison from the saved calculations. Signed differences use 100 × (Geo Freeware − reference) / |reference|. The percentage band uses absolute differences. The suite passed 568 automated tests, including 14 new checks. The project is still a research and screening tool for these problems. Independent verification is needed before design use.
