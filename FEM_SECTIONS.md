# Geo Freeware | 2D FEM and slope verification

See the [updated RS2, Slide2 and XSLOPE comparison](FEM_REVERSALS.md) for the subsequent runs and review of factors crossing one.

**The largest improvement was in the 105 additional XSLOPE sections.** The number within 5% rose from 33 to 68, and mean absolute percentage difference fell from 14.34% to 4.62%. Restoring loads, material zones and mesh detail accounts for part of the change. The shared PLAXIS and RS2 slopes and the separate limit-equilibrium comparisons were unchanged.

**The most consequential remaining issue is an overestimate across FS = 1.** Eight of 95 additional RS2 comparisons place Geo above unity when the reference is below. The largest such difference is the reinforced wall in RS2-50, at 1.082 against 0.930. Review the mechanism, model inputs and equilibrium before using a flagged result for design.

[All 349 FEM and related comparisons](examples/fem_sections/comparison.csv) · [Group statistics](examples/fem_sections/summary.csv) · [Safety crossings](examples/fem_sections/crossing_review.csv) · [Slope methods](examples/fem_sections/slope.csv) · [Slope statistics](examples/fem_sections/slope_summary.csv)

## Results at a glance

The figures below count numerical comparisons. A method or load step can yield a separate comparison for one problem. The same Geo Freeware calculation may have multiple reference values. Mean and maximum are absolute percentage differences. Previously unpaired references are marked with a dash.

| Comparison | Previous within 5% | Now within 5% | Mean | Maximum |
|---|---:|---:|---:|---:|
| PLAXIS 2D, shared Pruska slopes | 13/17 | 13/17 | 3.67% | 9.21% |
| RS2, same slopes | 16/17 | 16/17 | 2.12% | 6.68% |
| RS2, strip displacement readings | 13/14 | 13/14 | 1.02% | 8.90% |
| RS2, additional published factors paired with reconstructed sections | — | 63/95 | 4.78% | 18.13% |
| PLAXIS, Torggler slopes | — | 3/4 | 4.58% | 8.13% |
| PLAXIS, sand stresses and pore pressures at 1% strain | 4/9 | 4/9 | 4.29% | 6.98% |
| XSLOPE, published strength-reduction models | 21/23 | 21/23 | 2.42% | 9.24% |
| XSLOPE, dedicated RS2-format projects | 15/21 | 16/21 | 3.97% | 7.47% |
| XSLOPE, additional section estimates | 33/105 | 68/105 | 4.62% | 15.57% |
| SLOPE/W, primary limit-equilibrium methods | 75/96 | 75/96 | 3.38% | 52.37% |
| Slide2, primary limit-equilibrium methods | 257/306 | 257/306 | 2.67% | 45.81% |

### Safety review

Case **56-4 remains accepted** under the user's instruction. Geo gave 1.0391 versus PLAXIS 0.99 (+4.96%) and RS2 1.05. Elsewhere a result above one against a reference below one requires both a discrepancy strictly under 5% and an explanation that rules out a calculation or modeling error. I have kept these crossings under review, including those within the numerical tolerance.

| RS2 problem | Geo FS | RS2 FS | Difference |
|---|---:|---:|---:|
| 1 | 1.004 | 0.990 | +1.40% |
| 14 | 1.035 | 0.980 | +5.63% |
| 24b | 1.004 | 0.950 | +5.67% |
| 30, exclusions | 1.035 | 0.970 | +6.72% |
| 31b | 1.020 | 0.980 | +4.03% |
| 50 | 1.082 | 0.930 | +16.35% |
| 54, 10 kN/m | 1.004 | 0.920 | +9.12% |
| Part IV VP60 | 1.012 | 0.980 | +3.24% |

Against **saved XSLOPE** values, the number of above-unity reversals across the 21 + 105 project factors fell from 11 to eight. These now affect 1, 14, 16, 24b, 30-split, 31b, 31c and 50. The two sets overlap. Industry references sometimes differ materially. For example, RS2-6 gives Geo 0.815 against RS2 0.690 (+18.13%) but against XSLOPE 0.792 (+2.89%). Agreement with one reference cannot be extended to another.

### Effect of using the original mesh

I repeated 11 selected Mohr–Coulomb models on their [original triangle connectivity](examples/fem_sections/topology.csv) after seeing crossings or differences above 14% on the initial sweep. I used every original-mesh result for these cases. The [paired mesh comparison](examples/fem_sections/mesh_comparison.csv) preserves the remeshed predictions. These targeted repeats assess mesh sensitivity and are not an independent validation sample.

| Model | Remeshed Geo | Original mesh Geo | Saved XSLOPE | Published RS2 |
|---|---:|---:|---:|---:|
| 4, unconstrained Talbingo dam | 1.950 | 1.737 | 1.672 | 1.880 |
| Part IV VP6, constrained ring | 2.755 | 2.421 | 2.210 | 2.150 |
| 37, artesian toe | 1.340 | 1.035 | 1.016 | 1.000 |
| 37, toe excluded | 1.562 | 1.309 | 1.272 | 1.250 |
| Part IV VP64 | 2.755 | 2.430 | 2.406 | 2.370 |

For 37, the 12,908-triangle unconstrained model and the 13,646-triangle exclusion model admit different failure mechanisms. The unconstrained reference is Part IV case 1a, reported here for context. Part II gives inconsistent table and graph values. Only the exclusion case is in the 95 RS2 pairs. The presence of artesian pressure, a narrow search zone or a shallow failure at the toe warrants local mesh refinement and inspection of the failure location.

## Where Geo Freeware differs

### The shared PLAXIS and RS2 slope set

The 17 [refined Pruska solutions](examples/fem_sections/refined.csv) use six-node triangles, 30 divisions, a tensile cutoff equal to cohesion and a 2,000-iteration budget. All 17 resolved. Factors were unchanged from the preceding comparison. These are the four results more than 5% away from at least one of the two programs.

| Case | Geo FS | PLAXIS | Difference | RS2 | Difference |
|---|---:|---:|---:|---:|---:|
| 57-3 | 0.672 | 0.710 | −5.37% | 0.690 | −2.63% |
| 58-1 | 0.328 | 0.350 | −6.25% | 0.330 | −0.57% |
| 58-4 | 0.867 | 0.820 | +5.75% | 0.830 | +4.48% |
| 58-5 | 0.672 | 0.740 | −9.21% | 0.720 | −6.68% |

At the lower 800-iteration budget, 15 of 17 resolved at [16 divisions](examples/fem_sections/fem16.csv), 16 at [30 divisions](examples/fem_sections/fem30.csv) and 12 with [zero tension](examples/fem_sections/zero.csv). For 58-5, the standard 16-division factor of 0.734 fell to 0.672 on refinement. An exhausted iteration budget does not establish collapse. The [element-order study](examples/fem_sections/orders.csv) retains the retries.

### Section geometry, groundwater and reinforcement

- **Soft ground under surcharge.** For RS2-29 clay, the previous estimate of 1.590 fell to 0.997 after restoring the missing load and resolving the mesh. The saved XSLOPE value is 0.997 and RS2 reports 0.99. The bracket of 0.995–1.000 reaches unity. A separate displacement calculation at 24 divisions gave 0.992 with a wider bracket of 0.969–1.016. Treat this as borderline.
- **Strength-reduction zones.** In RS2-23 the outer clay zones remain elastic. Reproducing that assignment raised the earlier 0.229 to 1.152 against 1.112 in XSLOPE and 1.12 in RS2. For 64l without seismic loading, applying the two elastic rock assignments changed this run's unpartitioned 0.615 to 1.371, still high against RS2's 1.22. For VP69 the earlier 0.105 rose to 2.183 versus 1.981 in XSLOPE. The fine variant gave 2.071 versus RS2's 1.94.
- **Matric suction.** Using original nodal pressures, the soil's suction-strength angle and a cap on suction, 28a–c produced 1.901, 1.784 and 1.614 against RS2's 1.64, 1.55 and 1.41. The errors remain about 14–16% high. These checks import pressure fields. They cannot validate the underlying transient unsaturated flow solution.
- **Nailed wall.** VP60 gave 1.012 against the saved 1.009 and RS2's 0.98. The support capacity calculation accounts for bond length, end anchorage, spacing and rupture. The crack, restrained soil and staged deformation assumptions still differ.
- **Geotextile wall.** The [problem 54 sensitivity](examples/fem_sections/wall.csv) changed sheet strength only, holding the tensile cutoff fixed. The paper and workbook use 11.6 kN/m and give a Geo factor of 1.098. With the 10 kN/m strength reported for the shipped RS2 model, Geo gave 1.004 against 0.92. The lower bracket is 1.000. The RS2 comparison uses 10 kN/m. The XSLOPE comparison uses its workbook. The jointed wall and the vendor's facing do not have identical kinematics.
- **Seismic loading.** Critical horizontal coefficients for 68a–c were 0.138, 0.439 and 0.163 against RS2's 0.125, 0.413 and 0.161. Only 68c was within 5% of RS2. None was within 5% of the three XSLOPE factors. These are coefficients, distinct from FS.

### Thin weak layers and dilation

Problem 62 uses three widths of the same slope with a 0.5 m weak layer. The reference factors depend on the dilation assumption. The displacement runs use zero dilation. The associated results come from limit analysis. These two algorithms and their meshes differ, so the gap cannot be attributed to dilation alone.

| Right boundary | Uniform Geo, zero dilation | Local Geo, zero dilation | PLAXIS / RS2, zero dilation | Local Geo, associated | PLAXIS / RS2, associated |
|---|---:|---:|---:|---:|---:|
| 28 m | 1.047 | 0.859 | 0.86 / 0.88 | 0.878 | 0.97 / 0.98 |
| 20 m | 1.016 | 0.828 | 0.85 / 0.89 | 0.878 | 0.97 / 0.98 |
| 12 m | 1.000 | 0.797 | 0.82 / 0.81 | 0.878 | 0.94 / 0.93 |

The uniform column uses 24 divisions. The two local targets are 0.4 m for displacement and 0.2 m for limit analysis. Only the local zero-dilation results put all three widths within 5% of PLAXIS. All three associated estimates are low by over 5% against both programs. The three similar factors represent one family of mechanisms.

The 23 published XSLOPE strength-reduction cases still miss Hammah Hoek–Brown (1.274 versus 1.166) and Torggler 3b without its plate (1.130 versus 1.064). The latter also misses Torggler's PLAXIS result of 1.045. The plate case gave 1.804 compared with 1.725 in PLAXIS. A factor-of-safety match does not verify plate bending or shear.

### Stress, settlement and material tests

- **RS2 strip load.** At 0.50 MPa Geo calculated 40.416 mm compared with about 40.50 mm. The only miss was 0.261 versus about 0.240 mm at 0.01 MPa. The 0.021 mm difference is sensitive to reading the figure. The checks end below the 0.514 MPa Prandtl limit.
- **Hardening Soil.** The [material-point calculations](examples/fem_sections/hardening.txt) now give 130.2, 183.9 and 245.4 kPa for loose, medium and dense drained sand at 1% axial strain. Earlier values were 127.8, 181.5 and 242.2 kPa. The approximate PLAXIS graph readings are 140, 195 and 260 kPa. All three are still 5.6–7.0% low. In constant volume, dense sand gives deviator stress of 144.8 versus about 153 kPa and excess pressure of 50.1 versus about 47 kPa. All three 6% drained strengths agree with the analytical envelope.
- **Soft Soil.** All four isotropic strain values were within 2.4% of Table 17-12. At seven days the [drained](examples/fem_sections/drained.csv) and [consolidating](examples/fem_sections/consolidated.csv) specimens gave 3.058 and 3.147 mm against about 3.15 and 3.20 mm. At day 107, results were 3.375 and 3.380 mm against about 3.40 mm. The [16-step drained](examples/fem_sections/drained16.csv) and [16-step consolidating](examples/fem_sections/consolidated16.csv) repetitions gave 3.375 and 3.380 mm at day 107.

## SLOPE/W and Slide2

The [inventory](examples/fem_sections/slope_inventory.csv) contains 47 SLOPE/W problems and 111 Slide2 problems. All 47 SLOPE/W problems and 110 Slide2 problems produced at least one numerical check. The [508 method and component rows](examples/fem_sections/slope.csv) contain 506 numerical pairs. All numerical entries reproduced the earlier values. Some are reconstructions, sensitivity studies or partial checks. The primary FS counts cover the historical, figure-based and reconstructed slope methods. Other rows include strength, forces, probability and seismic coefficients.

| Manual | Problems with primary FS | Primary FS within 5% | Median absolute difference | Primary rows with warnings |
|---|---:|---:|---:|---:|
| SLOPE/W | 35 | 75/96 | 1.00% | 48 |
| Slide2 | 98 | 257/306 | 0.90% | 154 |

- **Weak layer.** The local Morgenstern–Price search gave 1.050 versus 0.689 in SLOPE/W 2.9 and 0.720 in Slide2 9. A separate [5,000-candidate search](examples/fem_sections/weak.csv) gave 0.699 at 320 slices. It failed the strict admissibility check because of base tension. It is a diagnostic and does not replace the local search.
- **Rapid drawdown.** The second-stage Bishop estimates in Slide2 97 and 98 were 1.047 versus 0.823 and 1.051 versus 0.931, respectively. The circles and stage geometry were reconstructed. Both overestimates reverse the conclusion at unity.
- **Incomplete results.** Slide2 106 lacks sufficient soil, pile and arching parameters for the Ito–Matsui calculation. In Slide2 78 other circles ran, but the printed toe circle did not close both equilibrium equations. A [separate check](examples/fem_sections/toe.csv) at 30–200 slices showed a moment-only factor of 1.194–1.195 versus 1.200. The normalized residual force remained at least 0.153% and never changed sign on the sampled admissible range. The Spencer value remains blank.

## Remaining development priorities

1. Resolve the wall and weak-layer safety reversals with displacement-based interface slip, facing deformation, staged reinforcement and independent mechanism checks. A force capacity by itself does not determine the mobilized force.
2. Validate the coupled groundwater history for the suction and rapid-drawdown cases. Check transient pressure and strength paths before comparing a final FS.
3. Improve adaptive localization and distinguish competing shallow and deep mechanisms. Confirm the critical surface as well as convergence of the factor on successive meshes.
4. Check early-strain hardening and constant-volume stress paths against numerical stress–strain data. The present graph readings carry uncertainty.
5. Keep 3D validation separate. This work targeted 2D FEM and slope stability. It does not resolve the earlier 3D concerns about rapid undrained settlement, valley localization, pile groups, cyclic triggering or post-peak sand-footing paths.

## What changed in the calculation engine

- Hardening Soil now solves shear and compression hardening together when the yield surfaces interact. A bounded Newton correction checks the two plastic multipliers and preserves committed history during trial steps. The optional maximum void ratio limits dilatancy in shear and at failure. The default of zero keeps that cutoff disabled.
- The plane-strain displacement solver can now run strength reduction on conforming triangular meshes with individual material fields, independent dilation, signed quadratic nodal pressures and capped suction strength. It checks equilibrium before reducing strength, distinguishes sustained movement from an exhausted iteration budget and reports the equilibrium and flow bounds. A faster plane-strain principal stress calculation was checked against the spectral return map, including repeated principal stresses.
- The section limit solver integrates partial loads on quadratic edges, including changes in load direction, pressure sign and water level. The archive reader handles multiple applied load segments, vertical seismic data in different workbook versions, saturated unit weights, boundary restraints and separate elastic, held-strength and reduced-strength regions. A local mesh refinement function carries the parent material into each child triangle.
- Bonded axial reinforcement can be limited by tensile capacity, spacing, development from either end and end anchorage. The benchmark import distinguishes an elastic skin from soil of the same name. The split-interface tests retain the original joint connectivity.

The input readers and new section studies run through Python. The maximum void ratio is also exposed in the material editor. These changes do not add a native commercial project importer or expose every verification setting in the GUI.

## Scope and reproducibility

I ran Geo Freeware against published factors, approximate graph readings, analytic checks and saved project results. I did not execute PLAXIS, RS2, XSLOPE, Slide2 or SLOPE/W. The inventory covers the available project benchmarks. It cannot establish parity with a complete commercial verification library. Some checks use common geometries, material points, limit analysis, plane strain extruded through a thin section, or limit equilibrium. Counts across series are not independent and should not be added into an overall pass rate.

The [earlier comparison](FEM_FIVE.md) is the baseline for paired values. The new runs retain the 17 Pruska slope settings, including 56-4. The [PLAXIS notes](ENGINE_COMPARISON.md) and [RS2 notes](STAGE_ANALYSIS.md) link to the underlying manuals. The [archive list](examples/fem3d_diagnostics/archive_links.txt) identifies the 132 XSLOPE files. The separate [RS2 reference table](examples/section_references.csv) uses the [pinned RS2 transcription](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/rs2.md). Problem 62 is from the two dilation tables there. The [SSRM transcription](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/ssrm.md) gives the Torggler PLAXIS values. Results paired with saved XSLOPE factors are labeled separately from RS2.

The [section audit](examples/audit_section_update.py) checks inventory and pairs values by case. The [source runs](examples/fem_sections/source.csv) retain rejected attempts. Mesh rules use geometry, published assignments and previous safety crossings. No rule selects the smallest difference from a target.

1. Run all 21 [dedicated archives](examples/fem_sections/xslope.csv) at their scheduled mesh densities. Use the highest density per case before the original-mesh checks. Run the other 111 files as 98 standard sections, 10 [split-interface sections](examples/fem_sections/split.csv) and three [seismic coefficients](examples/fem_sections/seismic.csv). Three of the 98 have only Spencer results and are shown separately.
2. Replace the three incomplete interpolations of the problem 28 surface pressure with [original-node calculations](examples/fem_sections/suction.csv). For problem 29 clay, use the original mesh. For the two VP69 variants use density 18 with original search-area coordinates. Keep the [mesh sensitivity data](examples/fem_sections/study.csv).
3. Use [published elastic material assignments](examples/fem_sections/partitions.csv) for six models. Rerun five [previous crossings](examples/fem_sections/crossings.csv) with 30 divisions. For the other eligible coarse sections below 175 triangles, increase density using a square-root area estimate targeting 450 triangles, capped at 36 divisions. Use the [second mesh](examples/fem_sections/density.csv) even when agreement deteriorates. The target is approximate. Mesh independence is not established.
4. Use the [local zero-dilation runs](examples/fem_sections/local.csv) for the saved XSLOPE factors in problem 62. Compare [associated flow](examples/fem_sections/band.csv) with its own published values. Keep the [uniform mesh runs](examples/fem_sections/flow.csv) for sensitivity.
5. For the 11 follow-up models above, use the entire original triangle mesh. Keep the other results in their respective raw files. For 54, the comparison uses the sheet strength reported for each source.
6. For the [23 published SSRM models](examples/fem_sections/ssrm.csv), take level 3 except for the two Griffiths r = 0.2 cases. As previously, use the finest [matched seam guides](examples/fem_sections/seams.csv) for those two.

From the repository root, install the project requirements, check out XSLOPE at the linked revision and supply the external archive directory. Use a new output path. Independent cases may run concurrently. The recorded run repeated the six water cases with the final boundary integration. A separate full element-order run matched all 39 rows assembled using the shared mesh calculations.

```sh
python -m examples.run_section_update --archives /path/to/xslz --xslope /path/to/xslope --out /tmp/section-check --workers 4
python -m examples.audit_section_update /tmp/section-check
python -m pytest -q
```

The separate SLOPE/W, Slide2 and weak-layer scripts are included in the accompanying source package. Its README gives their commands. The [analytical tests](examples/fem_sections/engine.txt) cover displacement, creep, thermal, flow and dynamics components. The regression run passed 590 tests with one test-plugin deprecation warning.
