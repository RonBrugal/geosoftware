# Geo Freeware 3D FEM verification update

**Do not rely on the current 3D slope results for design.** In Swept 16, changing from four-node to ten-node tetrahedra changed the adaptive safety factor from 1.096 to 0.854. The published value is 0.640. The choice of mesh can reverse the stability conclusion.

[Coverage and sources](examples/fem3d_check/coverage.csv) · [343 measurements](examples/fem3d_check/comparison.csv) · [XSLOPE](examples/fem3d_check/xslope_updated.csv) · [Additional archives](examples/fem3d_check/archive_screen.csv) · [Raw runs](examples/fem3d_check/) · [Earlier review](FEM3D_REVIEW.md)

## What was rerun

Geo Freeware used the project's existing inventory of 175 RS3 and 17 PLAXIS 3D topics. Targets come from the manuals, analytical solutions and archived XSLOPE results. No vendor or XSLOPE executable was run. Multiple measurements can belong to one topic and some topics share models. The counts below measure numerical agreement for different kinds of evidence. They cannot be combined into a validation rate.

| Comparison | Within 5% | Largest absolute difference | Change |
|---|---:|---:|---|
| RS3 selected and reduced outputs |120/128|15.25%|Unchanged. Outliers in Groundwater 1 and 3 and Stress 1 and 13|
| PLAXIS 3D selected and reduced outputs |41/41|3.19%|Unchanged|
| XSLOPE SSRM plane strain |21/23|9.24%|19/23 before fitting the weak-layer mesh|
| XSLOPE RS2 archive subset |15/21|16.61%|Unchanged|
| Additional XSLOPE section diagnostics |27/84|94.71%|Single coarse mesh setting|
| Newly estimated RS3 sections |3/29|267.31%|Compared with section targets only|

Signed difference is 100 times the computed value minus the reference, divided by the absolute reference. A crossing from reference FS below 1 to computed FS above 1 requires less than 5% difference and an error review. RS2-1 (1.0163 vs 0.9859, +3.08%) meets the numerical condition. Its coarser meshes exceeded 5%, so the crossing remains under review. All five such crossings in the new RS3 sections and eight in the additional archives exceed 5%.

There are 30 selected-output topics, 22 reduced models, 65 section-only topics, 71 diagnostics, two timing proxies and two incomplete topics. The 30 formerly unrun topics moved into diagnostics. **None of those 30 has a complete original 3D solution.** Coverage includes the previous classification for each topic.

## Seven development areas

1. **Adaptive refinement.** Longest-edge refinement uses deviatoric strain rate, retains parent cells and rebuilds loads and constraints. Two consecutive small changes (2.5% tolerance) away from unity are required. With zero tension, Swept 16 T10 improved from 0.894 to 0.854 (+33.39%) and reached the level limit. Swept 17 improved from 0.840 to 0.827 vs 0.560 (+47.64%). The latter satisfied the mesh criterion despite substantial bias. Its T4 result was 0.979. See adaptive.csv.
2. **Independent displacement-based strength reduction.** Each trial starts from the same state with dilation capped at reduced friction. Failed iterations are recorded separately. For an illustrative movement limit of 0.20, the E1, E3 and E5 brackets were 1.135–1.153, 1.584–1.602 and 1.045–1.063. These are threshold tests. Physical collapse requires independent checks on the deformation mechanism, threshold and boundaries.
3. **Thin layers.** Layered terrain grids preserve thin zones with independent subdivisions. Matched mesh guides changed Griffiths 3 at strength ratio 0.2 from 0.528 to 0.510 (target 0.500), and its thin variant from 0.604 to 0.564 (target 0.560). These are plane-strain tests. The remaining dedicated XSLOPE differences over 5% are RS2-4, 11, 19, 57a, 58c5, 59, hammah_hb1 and torggler_3b_nopile.
4. **Cyclic pore pressure.** Coupled Newmark mechanics and backward-Euler drainage include optional Byrne contraction at shear reversals, fixed during the Newton correction, and optional stiffness damping. Closed and draining synthetic tests balanced fluid to within 7 × 10⁻¹⁷ volume units. The implementation starts at zero pressure and has restricted material and element support. Cyclic plasticity, contact, piles and field liquefaction response need further validation. Separate horizontal loading tests gave critical coefficients 0.1383, 0.4387 and 0.1630 for RS2-68a/b/c versus XSLOPE 0.123, 0.403 and 0.152 and RS2 0.125, 0.413 and 0.161. These are static seismic coefficients.
5. **Reinforcement and interfaces.** Flexible bonded beams gained radial plastic slip alongside axial transfer and bending. At 64 segments the cantilever and axial transfer checks differed by −2.33% and −1.44%. Ten split-joint archives supplied normal traction and reduction factors for a local shear-limit check. Aggregate errors reached 4.27%, with large individual point discrepancies. Neither whole-slope joint response nor pile-group interaction is established.
6. **Nonlinear continuation.** Prescribed generalized movement with rollback reached 0.16 m at 5.248 kPa for the Consolidation 5 geometry. This changes the loading path. The original pressure path stopped beyond 5 kPa. Stress 10 stopped after 5 psi and a bonded rigid strip reached 5.469 psi at 0.620 in, short of 25–30 psi. A full post-peak curve remains unavailable. Joint 13 and the second 3D 6 mesh also had numerical failures. See failures.txt, control.csv and strip.csv.
7. **Terrain and geology.** Seven-section resampling gave T10 FS 0.661 for 3D 13 versus 0.970 (−31.90%). Assuming radial relief from the Mount St Helens central section gave 3.446, 1.972, 2.224 and 1.200 versus 2.23, 1.56, 1.54 and 1.05 for 3D 14–17. Terrain, pressure interpolation and side boundaries remain important uncertainties.

## The 30 missing examples

The profiles runner estimates outlines from plotted sections, generally using eleven samples, assumed vertical layer fractions and approximate water positions. It extrudes them to a nominal quarter-width span except for E39, E44, E45 and E46 (300, 100, 264 and 200 respectively). Maximum gravity residual was 8.2 × 10⁻¹⁵. This checks equilibrium on the assumed geometry only. 3D 2 uses a normalized side view without lining and has no FS comparison.

For 29 profiles the finer section result is compared with RS2 or Slide2 GLE. Only 3D 14, 15 and 23 were within 5%. 3D 7 gave 1.579 vs 0.710 and E45 gave 1.314 vs 0.734. The model uses simplified isotropic strengths for 20 and 22, a single Hoek–Brown mass for 30–31 and reduced material descriptions for E45–46. Missing site surfaces, interfaces, strength curves, hydraulic fields and construction history prevent isolating solver error. The four radial sensitivities above reuse topics and do not add to the inventory.

## XSLOPE archive coverage

Of 132 unique archives, 21 belong to the dedicated RS2 subset. Of the remaining 111, 79 returned section FS and five returned ponding sensitivities. The other 27 comprise ten split joints, six without saved FS (including three with seismic comparisons), nine without a valid bracket, one missing seepage field and one nonmonotone water surface. That leaves 14 without even a secondary comparison. The section screen includes partial surcharge, hydrostatic load, archived pressure and strength approximations. Supports, stages and external water loads may differ. Its residual checks gravity only. The 23 SSRM examples form a separate published series.

## Reproduction

Run `python -m examples.audit_fem3d_check` from the repository root to regenerate the comparison from saved results. Run `python -m pytest -q` for the automated tests. The recorded suite passed 509 tests.

For fresh numerical solves see [run manifest](examples/fem3d_check/runs.txt). Each line gives the output filename, module suffix and arguments. Run `python -m examples.verify_fem3d_SUFFIX ARGS` and redirect stdout to the listed file under examples/fem3d_check. For main omit the underscore and suffix. Preserve stderr for failures. Substitute MODELS with the downloaded [vendor archives](examples/fem3d_audit/archive_sources.txt), ARCHIVES with the directory of [XSLOPE files](examples/fem3d_check/archive_links.txt) and XSLOPE with the [source checkout](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/ssrm.md). External model files are excluded. The archive screen retains the latest attempt per archive after retries. See the prior review for dependencies and method scope.
