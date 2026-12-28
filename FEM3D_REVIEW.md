# Geo Freeware 3D FEM review with XSLOPE

**Do not rely on the 3D slope predictions for design.** Changing element order or tensile strength can move the predicted safety factor across unity. A converged equilibrium residual alone does not establish solution accuracy.

[192-topic inventory and sources](examples/fem3d_review/coverage.csv) · [305 measurements](examples/fem3d_review/comparison.csv) · [XSLOPE comparisons](examples/fem3d_review/xslope_comparison.csv) · [Raw results](examples/fem3d_review/) · [Previous report](FEM3D_UPDATE.md)

## Scope of the rerun

Geo Freeware was run against published reference values, including analytical targets and some Slide3 results in the RS3 manuals. No commercial executable or XSLOPE solver was run. A topic can cover multiple models and a calculation can support multiple topics. The inventory is the project's existing manual catalogue, not a count of independent solutions.

| Evidence | RS3 | PLAXIS 3D |
|---|---:|---:|
| Selected outputs |21|9|
| Reduced model |15|7|
| Timing proxy |1|1|
| Section only |65|0|
| Diagnostic |41|0|
| Interrupted |2|0|
| Unrun |30|0|

Of the 154 previously attempted topics, two still stop during loading. Eight of the remaining 38 received partial calculations, bringing the attempted count to 162. None of those eight qualifies as full 3D verification. In the selected-output and reduced-model groups, 120/128 RS3 and 41/41 PLAXIS observations with defined percentage differences were within 5%. The largest absolute differences were 15.25% and 3.19% respectively. The eight larger discrepancies are in RS3 Groundwater 1 and 3 and Stress 1 and 13. This screen excludes the problematic slope diagnostics. It weights topics with multiple observations more heavily. The tables use 100 × (Geo − reference) / reference. A blank percentage is excluded.

## Six development areas

1. **Slope strength reduction.** Corrected the footprints of Swept 16 and 17. The conic solver can hold gravity fixed while maximizing a strength margin, with a tensile limit reduced alongside cohesion and the tangent of friction. An unsuccessful solve does not establish collapse. Quadratic tetrahedra and zero tensile resistance change the failure classification in both bends. Neither the geometry nor the tension assumption is independently confirmed. These are associated limit calculations, with no displacement history.
2. **Nonlinear convergence.** Added backtracking and optional consolidation substepping with rollback. Stress 10 reaches 5 psi, previously 3.125 psi, of 25 psi requested. Consolidation 5 stops after 5 kPa. Consolidation 6 completes three associated ramps to 5, 10 and 15 kPa. Its slow nonassociated branch remains untested. The second section mesh for 3D 6 failed numerically. See failures.txt and core.csv.
3. **Joints.** JointNetwork supports local orientations, opening, reclosure, slip and weakening with equilibrium redistribution. The additional nonlinear runs converged for Joint 14–16. Joint 13 failed with a residual of about 0.064. Ten elastic joint mesh checks do not independently validate the contact law.
4. **Reinforcement.** BondedBeam couples independent beam nodes to soil with bending and a degrading slip law. The synthetic pullout run balanced the axial reaction and bond sum, peaking at 55.10 kN in the sampled history and softening to 12 kN. This is an internal check. Pile group effects and field calibration remain open.
5. **Cyclic response.** ByrnePressure uses reversals of one engineering shear component to accumulate contraction. Solid.earthquake applies the resulting pressure with one step of lag. The imposed history reaches a pressure ratio of 0.977. The constant modulus and absence of dissipation limit the model. Analytical and synthetic checks do not establish liquefaction performance against measured records.
6. **Coverage.** Added 43 volumetric gravity checks, terrain reconstruction, direct Hoek–Brown mass parameters, and the section comparisons below. The gravity checks use assumed elastic properties (E = 50,000 in model stress units and ν = 0.3) and a span of 50 for E21. They test load assembly and equilibrium. Section safety factors remain separate.

## Slope results that affect interpretation

| Manual case and model | Geo FS | Reference | Difference |
|---|---:|---:|---:|
| Swept 16, quadratic zero tension |0.894|0.640|+39.71%|
| Swept 17, quadratic zero tension |0.840|0.560|+50.04%|
| 3D 11, quadratic end cut |0.636|0.470|+35.3%|
| 3D 13, linear catchment |1.653|0.970|+70.45%|
| 3D 13, quadratic catchment |0.679|0.970|−30.05%|
| Extruded 38, fixed wedge |0.279|0.288|−2.97%|
| Extruded 40, dry section |0.955|1.010|−5.47%|
| Extruded 41, full reservoir |0.892|0.920|−3.05%|
| Extruded 42, retained pressure |0.618|0.650|−4.94%|
| Extruded 43, layered section |0.694|0.790|−12.12%|

Swept 16 and 17 previously gave 2.662 and 1.269. Linear tetrahedra on corrected geometry give 1.566 and 1.462 without cutoff and 1.193 and 1.229 with zero tension. The quadratic zero-tension results above still differ materially. For 3D 13, seven sections and water elevations from Tables 13.1–13.2 were interpolated and sampled coarsely. The element-order reversal requires further spatial refinement.

The eight additions include the wedge (Slide3 Bishop target), sections 40–43, the catchment, a valley with assumed zoning (3D 1) and a sector without piles (3D 32). The latter two have gravity checks only. Sections 40–42 assume SI from the drawings given inconsistent unit labels. The drawdown approximation retains internal pressure without transient flow. Section 43 uses approximate layer ordering.

**Still unrun** are Extruded 39 and 44–46, plus 3D 2–5, 7, 9–10, 12 and 14–31. Terrain, material boundaries, loading or support details are insufficient for defensible reproductions from the inputs located. The 30 checks in inputs.csv each exercise one published material under synthetic loading. They cannot supply a slope safety factor.

## XSLOPE

The [XSLOPE SSRM verification page at the tested revision](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/ssrm.md) supplies the target values for nine examples, expanded to 23 variants. See the [XSLOPE FEM implementation](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/xslope/fem.py) for its plane-strain displacement and equilibrium criteria. The second series uses 21 selected dry Mohr–Coulomb models from [XSLOPE's RS2 archive](https://xslope.org/en/latest/verification/rs2/). The reference in this series is the saved XSLOPE FS, not the RS2 value. Variants are correlated and the two series should not be interpreted as independent 3D validations.

Geo Freeware remeshes archive boundaries and material regions, solves gravity on a constrained unit-thickness quadratic tetrahedral mesh, then integrates collapse on the common quadratic plane-strain section. The dedicated examples use section calculations directly, including piezometric loading, polygonal weak layers and a power-cone Hoek–Brown envelope for the homogeneous Hammah slope. The Torggler plates impose rigid bonded translation and rotation. This omits the published finite bending flexibility. These methods and element types differ from XSLOPE. The lower and upper columns bracket a numerical search on a particular mesh. They do not bound the true FS.

SSRM levels 0 and 1 use density 13 before and after adaptive refinement. Levels 2 and 3 repeat this at density 28. Archive cases use densities 10, 16 and 28, with 42 for the first four and 54 for RS2-1. The summary selects the highest completed level or density per configuration regardless of agreement.

| XSLOPE series | Within 5% | Median absolute difference | Largest absolute difference |
|---|---:|---:|---:|
| RS2 archive | 15/21 | 4.25% | 16.61% (RS2-4) |
| SSRM | 19/23 | 2.30% | 9.24% (hammah_hb1) |

RS2-1 gives 1.0163 against 0.9859 (+3.08%). The numerical gap is below 5%, but a modeling error cannot be excluded given mesh dependence. Keep this reversal under review. The Griffiths weak-layer ratio 0.4 moved from 1.009 on level 1 to 0.995 on level 3 against 0.960. Its intermediate level 2 gave 1.049. The original Griffiths and Lane FE value cited by XSLOPE is 1.05. Agreement depends on the chosen reference as well as discretization.

## Reproduction

Install requirements.txt and use the [previous runner list](FEM3D_UPDATE.md#reproduction) for the existing tests. Use examples/fem3d_review as the output directory for this review. The command below with --review reads the checked-in runs, so reproducing the summary does not require external models. For fresh solves, download the files in examples/fem3d_review/xslope_sources.txt into one directory preserving filenames and check out the linked XSLOPE revision separately. Original vendor projects and XSLOPE workbooks are excluded. Use the [RS3 archive links](examples/fem3d_audit/archive_sources.txt) for the models directory. Inspect stderr for failed solves. Run each command from the repository root.

```sh
python -m pytest -q
python -m examples.verify_fem3d_inputs > examples/fem3d_review/inputs.csv
python -m examples.verify_fem3d_volumes > examples/fem3d_review/volumes.csv
python -m examples.verify_fem3d_terrain > examples/fem3d_review/terrain.csv
python -m examples.verify_fem3d_terrain quadratic > examples/fem3d_review/terrain_q.csv
python -m examples.verify_fem3d_bends cutoff > examples/fem3d_review/cap.csv
python -m examples.verify_fem3d_bends quadratic coarse > examples/fem3d_review/nocap.csv
python -m examples.verify_fem3d_bends quadratic cutoff coarse > examples/fem3d_review/qcap.csv
python -m examples.verify_fem3d_bends quadratic cutoff > examples/fem3d_review/qfull.csv
python -m examples.verify_fem3d_interaction > examples/fem3d_review/interaction.txt
python -m examples.verify_fem3d_interaction /path/to/models > examples/fem3d_review/nonlinear.csv
python -m examples.verify_fem3d_xslope /path/to/archives > examples/fem3d_review/xslope.csv
python -m examples.verify_fem3d_ssrm /path/to/xslope > examples/fem3d_review/ssrm.csv
python -m examples.audit_fem3d --review
```
