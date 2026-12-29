# Geo Freeware 3D FEM verification comparison

**Do not rely on these slope results for design.** In RS3 Swept 16, reversing the mesh diagonal changed the calculated factor of safety (FS) from 0.791 to 1.132 against a published 0.640. Both solves reached equilibrium. A small residual alone gives no assurance that the predicted failure mechanism is correct.

[192 topics and manuals](examples/fem3d_repeat/coverage.csv) · [473 measurements](examples/fem3d_repeat/comparison.csv) · [Mesh ranges](examples/fem3d_repeat/mesh_ranges.csv) · [Dedicated XSLOPE](examples/fem3d_repeat/xslope_updated.csv) · [Additional XSLOPE](examples/fem3d_repeat/archive_updated.csv) · [Raw runs](examples/fem3d_repeat/) · [Previous comparison](FEM3D_CHECK.md)

## Results

I reran Geo Freeware against the published and archived inputs in the repository inventory. This covers 175 RS3 and 17 PLAXIS 3D topics, 23 XSLOPE SSRM variants and 132 XSLOPE archives. No vendor or XSLOPE executable was run. The comparison includes partial models, diagnostics, analytical solutions and multiple observations per model. All seven development areas received changes. Full reproduction of every original problem remains open.

| Evidence | Previous within 5% | Current within 5% | Largest absolute difference |
|---|---:|---:|---:|
| RS3 selected and reduced outputs | 120/128 | 120/128 | 15.25% |
| PLAXIS 3D selected and reduced outputs | 41/41 | 41/41 | 3.19% |
| XSLOPE SSRM plane strain | 21/23 | 21/23 | 9.24% |
| XSLOPE dedicated RS2 archives | 15/21 | 15/21 | 16.61% |
| Additional XSLOPE section FS, approximate | 27/84 | 33/105 | 94.71% |
| Estimated RS3 sections against section targets | 3/29 | 3/29 | 267.31% |
| New prismatic 3D slope runs, two orientations per profile | — | 4/58 | 235.99% |
| New weak-plane and liner runs | — | 0/6 | 40.55% |
| New toe-graded runs | — | 0/4 | 76.91% |

The first four scores are unchanged. The additional archive set gained 21 FS comparisons, six within tolerance. The prior 343 measurements reproduce to roundoff. The 130 additional observations comprise 62 foundation readings and 68 slope runs. Signed difference is 100 times the computed value minus the reference, divided by the absolute reference. The rows above cover different evidence and should not be pooled.

* **RS3 and PLAXIS 3D.** There are 30 selected-output topics, 22 reduced models, 65 sections, 71 diagnostics, two timing proxies and two native mesh diagnostics. The latter replace two incomplete loading paths. Of the 192 topics, 32 RS3 diagnostics have no paired measurement in the comparison table. Consult the raw runs and coverage notes for these. RS3 selected and reduced outliers include Groundwater 1 and 3 and Stress 1 and 13. PLAXIS agreement covers selected quantities from 16 topics, with one additional timing proxy.
* **Reconstructed slopes.** Of 34 paired runs, 20 had a bracket envelope under 5% wide and clear of unity. Only 3D 23 met the reference tolerance in both orientations. Two envelopes include unity. Five pairs gave at least one apparently stable result against an unstable reference (3D 7, 26 and 29, Extruded 45 and Swept 16). The discrepancies combine input uncertainty and calculation error.
* **XSLOPE.** Of 132 archives, 21 dedicated and 105 additional archives yielded a comparison to a saved FS. Three more had only Spencer limit-equilibrium targets and three used critical acceleration instead of FS. RS2-68a/b/c differed by +12.45%, +8.87% and +7.20% from XSLOPE. The 23 published SSRM variants are a separate set. All these section checks have plane-strain limitations.
* **Unity crossings.** Among the 44 dedicated and 105 additional XSLOPE FS comparisons, 11 calculated FS values exceeded 1 against references below 1. Nine missed by more than 5%. RS2-1 (1.0163 vs 0.9859, +3.08%) and RS2-16 (1.0195 vs 0.9781, +4.23%) fall below the requested 5% threshold. They count in numerical agreement but remain provisional because mesh sensitivity or model simplification could explain the reversal.

The automated suite passed 525 tests. During the batch run a temporary shell wrapper reported errors after writing several files. The output inventories, stages and prior observations were checked independently. The archive batch was computed in parts and merged by unique filename. The retained solver failures are listed separately.

## What changed in the seven development areas

1. **Mesh sensitivity.** The new `mesh_envelope` combines both strength reduction brackets and flags a range touching unity or at least 5% wide relative to its lower limit. Two orientations are a screening test. They cannot establish convergence. In Swept 16 a toe-graded quadratic mesh gave FS 0.791 or 1.132 depending on the diagonal, versus 0.640 published and 0.854 in the prior adaptive run. Swept 17 gave 0.818 and 0.979 versus 0.560. Keep both orientations when assessing a design.
2. **Rock, anisotropy and strain softening.** The 3D stress solver now handles a homogeneous Hoek–Brown power cone with a signed strength margin, and spatially varying weak-plane normals and strengths. The displacement solver can soften Mohr–Coulomb cohesion and friction with accumulated plastic shear displacement. Band width defaults to the cube root of cell volume. This regularization does not ensure mesh independence. In 3D 20 two joint sets in one assumed rock unit gave FS 0.750–0.858 vs Slide3 GLE 1.165. In 3D 22 the one-unit foliation test gave 1.739–1.829 vs 1.301. Neither reconstructs the full angular strength law or zoning. One rock unit for cases 30 and 31 gave 3.461 vs 1.030 and 5.132–5.211 vs 2.430.
3. **Soil and structure interaction.** Axial cable forces in 3D and split joints, axial bars and ties in quadratic plane strain now enter global equilibrium with strength constraints. All ten split sections returned global FS. Only RS2-49 was within 5%. RS2-50 changed the conclusion from 0.998 to 1.082 (+8.41%). The submerged weight approximation for RS2-53 and crest surcharge for RS2-54 gave errors of +5.08% and +5.84%. The ideal plastic section models omit bending, progressive bond loss and the full sequence of support activation.
4. **Nonlinear loading and post-peak response.** Static arc-length continuation followed a shear test from peak strength near 3 down to residual 1. That analytical check is separate from the foundation comparisons. The original reduced loading paths still have [failures](examples/fem3d_repeat/failures.txt). The two revised foundation runs below complete their prescribed schedules. Neither establishes general post-peak footing accuracy.
5. **Cyclic pore pressure.** An empirical accumulated shear history model was tested in prescribed shear on a sealed quadratic cube. The NCHRP Site Response Guidelines supplement (2024, Table C-17, pp. 175–176) supplies repeated tests on remolded Wildlife silty sand at 43 kPa effective stress. Three calibration points were excluded from scoring. After ten cycles at 0.0316%, 0.316% and 0.5% strain, predicted excess pressure ratios were 0.180, 0.651 and 0.740 vs 0.132, 0.810 and 0.860. All missed by over 5%. This is one laboratory series with symmetric loading. Field triggering, fabric evolution, static bias and lateral spreading remain unvalidated.
6. **Geology and water.** The mesh generator lofts triangulated footprints with irregular horizons, holes and pinch-outs. Section retries use archived pressures where available, an upper branch for folded water lines, inclined base restraints and selective strength reduction. Retaining source triangle topology in RS2-64b changed the coarse corridor result from 19.184 to 6.125 vs 6.096 (+0.49%). Geometry, pressure interpolation and boundary choices remain material uncertainties. Archived pressures do not independently test groundwater flow.
7. **Benchmark reproduction.** The 30 previously missing slope topics now each have a paired 3D sensitivity calculation. For 29, coarse quadratic prismatic domains use the [estimated profiles](FEM3D_CHECK.md), assumed widths, layer fractions and hydraulic conditions. For landfill 3D 2 a normalized profile with a horizontal basal weak plane gave 1.577 and 1.595 vs Slide3 GLE 1.137. The side and cohesive liners are omitted. Cases 20 and 22 also have separate weak-plane pairs. Missing original site surfaces, strength fields and construction stages prevent exact reproduction of all 30. The source column distinguishes RS3 from Slide3 GLE. The earlier section checks use different targets and remain separate.

## Foundation curves

The revised runs use embedded project data in the [published project archives](examples/fem3d_audit/archive_sources.txt). All reference settlements are estimates from figures. Precision near 5% should be interpreted accordingly.

* **RS3 Stress 10** used 11,792 linear tetrahedra including a stiff embedded footing, nonlinear elastic Duncan–Chang soil and 15 load stages through 37.5 psi. Initial gravity stresses, lateral restraints and minimum confinement are assumptions. At 30 psi one increment per stage gave 0.483 in vs about 0.460 in (+4.97%). Ten increments gave 0.696 in vs 0.460 in (+51.38%). Only 5/12 and 0/12 points respectively were within 5% of the curves in Fig. 10.2. Load increment dependence is unresolved.
* **RS3 Consolidation 5** used 7,940 tetrahedra with original corners, regenerated quadratic midpoints, assumed restraints and top drainage. The 33-stage rapid ramp ends at 4.83 kPa. Edge settlement was 62.2 mm vs approximately 134.5 mm in Fig. 5-3 (−53.77%). A structured comparison gave 47.4 mm (−64.76%). Neither curve was within 5% at any of 19 sampled pressures. The direct undrained branch remains unverified.

## Reproduction

Use Python 3.11+ with SQLite deserialization, repository requirements, Clarabel and Triangle. The [manifest](examples/fem3d_repeat/runs.txt) lists output files, module suffixes and arguments. With the [RS3 archives](examples/fem3d_audit/archive_sources.txt), [XSLOPE files](examples/fem3d_repeat/archive_links.txt) and [pinned XSLOPE checkout](https://github.com/njones61/xslope/tree/ebe98702b4332a25f8b8dba665806751fe268ae7) available locally, run from the repository root. The first command recomputes the numerical results and replaces the repeat tables after audit. The second rebuilds tables from existing outputs only.

```sh
python -m examples.run_fem3d_repeat --models /path/to/RS3-zips --archives /path/to/xslz --xslope /path/to/checkout --jobs 4
python -m examples.audit_fem3d_repeat
```

See [SSRM](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/ssrm.md), [RS2](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/rs2.md) and [Rocscience examples](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/rocscience.md) for the XSLOPE references. External programs and source projects are excluded from the package.
