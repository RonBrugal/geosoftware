# Geo Freeware 3D FEM comparison

**Partial verification. Two reconstructed 3D bends predict stability where RS3 predicts failure. Do not rely on the new slope calculations for design.** Published values and analytical solutions were compared with independent Geo Freeware calculations. Neither commercial application was run.

[All topics and manual links](examples/fem3d_audit/coverage.csv) · [Numerical comparisons](examples/fem3d_audit/comparison.csv) · [Raw runs](examples/fem3d_audit/) · [Earlier methods and scope](FEM3D_AUDIT.md)

## Coverage

The inventory covers 175 RS3 manual entries and 17 Bentley PLAXIS 3D topics. It includes the newly identified RS3 Consolidation 6. Each topic can contain many variants. An entry may share geometry or a calculation with other entries.

| Evidence | RS3 | PLAXIS | Of the previous 141 unrun |
|---|---:|---:|---:|
| Selected reference outputs |21|9|5|
| Reduced model with numerical reference |15|7|5|
| Timing proxy comparing different events |1|1|0|
| Section only |61|0|55|
| Diagnostic only |37|0|36|
| Stopped during loading |2|0|2|
| Unrun |38|0|38|

The old 50 topics were revisited. Of 141 previously unrun, 103 now have at least a partial calculation or a related baseline. Only ten of these supplied new selected-output or reduced-model comparisons. The other 93 include 55 section baselines, 36 diagnostics and two interrupted load paths. The 42 section definitions in verify_fem3d_limits.py are shared across 66 topics. Five also have separate 3D diagnostics.

**Unrun** RS3 2D-Extruded 38–46 and 3D 1–5, 7, 9–10, 12–32. The public [RS3 verification catalogue](https://www.rocscience.com/help/rs3/verification-theory/verification-manuals) yielded 57 archive links. The slope manual download columns did not provide the native slope models. Full topography, internal boundaries, imposed slip surfaces, support layouts or constitutive data have yet to be reconstructed for these entries. Some shared examples report only Slide3 results. Full reproduction would benefit from the native projects or dimensioned sections, alignments, pressure fields and staged inputs.

## Numerical comparison

The comparison file contains 290 observations. For the 169 percentage comparisons in the first two categories, 120 of 128 RS3 observations and 41 of 41 PLAXIS observations fall within 5%. The largest absolute differences are 15.25% and 3.19% respectively. These counts include repeated measurements, theoretical solutions and reduced models. They exclude 48 Ferris heads, two timing proxies, 61 section results and ten diagnostic values. The counts do not measure the percentage of verified problems. Percentage differences use 100 times the signed difference divided by the magnitude of the reference.

| Quantity | Geo Freeware | Reference | Difference |
|---|---:|---:|---:|
| RS3 Stress 4 strip capacity, kPa |516.81|514|+0.55%|
| RS3 Stress 5 circular capacity, kPa |2040.57|2010|+1.52%|
| PLAXIS Circular capacity, kPa |229.89|232.74|−1.22%|
| RS3 Groundwater 10 inflow, m³/s |0.000060716|0.000060708|+0.012%|
| RS3 Groundwater 10 exit height, m |4.75|5.00|−5.00%|
| RS3 Dynamics 9 peak at 20.5 m, m |1.03631e−7|1.03595e−7|+0.035%|
| Extruded 1 and 2 section FS |1.040|1.06|−1.9%|
| Extruded 3 and 4 section FS |1.408|1.44 / 1.35|−2.2% / +4.3%|
| Extruded 5 and 6 seismic section FS |1.004|1.01|−0.6%|
| Swept 15 reconstructed 3D FS |0.878|0.74|+18.7%|
| Swept 16 reconstructed 3D FS |2.662|0.64|+315.9%|
| Swept 17 reconstructed 3D FS |1.269|0.56|+126.6%|
| Swept 18 reconstructed 3D FS |1.076|1.71|−37.1%|
| 3D 11 end cut, linear / quadratic FS |0.717 / 0.636|0.47|+52.5% / +35.3%|

The three footing results use a rigid smooth platen with associated flow and symmetry. The separate 3D displacement histories remain in load_history.txt. The PLAXIS circular result is also 1.90% above the analytical 225.60 kPa. The two above-unity reversals in Swept 16 and 17 exceed the user's 5% rule. No acceptance waiver was applied. The sharp turns use an assumed 10 m offset to the left, normal end rollers, a fixed base and free side faces. The reported 90° result changed from 2.994 to 2.662 after refinement. The coarser alignment gave 2.397 with rollers and 4.508 with restrained horizontal ends. Geometry, support sensitivity, linear tetrahedron locking and the associated-flow assumption need investigation. The small equilibrium residuals do not demonstrate spatial convergence. In 3D 11 the quadratic refinement failed. The first profile in 3D 6 also failed on its second mesh.

The eight differences above 5% in the selected and reduced percentage subset came from the 2 m Stress 1 domain (three), Groundwater 1 peak location (one), Groundwater 3 graph readings (two), and Stress 13 bolt shear (two). Stress 1 at r=0.3 m changes from −15.25% to −3.01% with a 20 m domain. The maximum absolute Ferris error was 0.00303 ft or less using assumed English units. Relative errors are omitted for this series because some heads approach zero. Lamb and RS3 Dynamics 7 compare peak times with arrival times. Their differences of −7.62% and +14.52% cannot be interpreted as wave-speed errors.

## Eight development areas

1. **Material response and load paths.** Six-component Modified Cam Clay, incremental Duncan–Chang stiffness, cutback and independent associated Mohr–Coulomb collapse analysis. Stress 7 normally consolidated strains agree within 0.81%. Stress 10 reached 3.125 psi of 25 psi before an ill-conditioned tangent. Cutback cannot trace a descending branch. Stress 6 checks initial yield only.
2. **Strength reduction.** Full 3D semidefinite principal-stress constraints and frictional plane constraints, plus planar and axisymmetric conic sections. The solver divides cohesion and the friction tangent by F and brackets unity capacity or zero section yield margin. The reported FS is the bracket midpoint. This is an associated limit analysis with no tensile cutoff. Brackets measure bisection precision. They are not rigorous spatial bounds. Collapse velocity is distinct from displacement. A failed solve supplies no safety factor.
3. **Discontinuities.** Node-star splitting for intersecting T4 faces, joint stiffness and traction recovery, multiple ubiquitous planes and separate direct-shear softening. Joint 7–16 use tagged internal faces, corner-linearized meshes, first material and joint properties and elastic gravity demand. The area or face fraction over strength is not a global failure criterion. Joint 5–6 recover input law parameters. General frictional separation and progressive redistribution through a network remain unverified.
4. **Reinforcement.** Directional links include prestress, gaps, yield caps and irreversible slip. The fixed-ground bolt option tests shaft shear. Stress 12 smears restraint and Stress 14 assumes bond stiffness. Group pullout, debonding and bending interaction still need independent validation. Extruded 22 omits pile support and the nailed swept baselines omit nails.
5. **Hydromechanics.** Nonlinear coupled quadratic displacement and linear pressure elements support MC and Hoek–Brown updates, sources and prescribed drain pressures. Tabulated retention, seepage face switching and an optional uncoupled conductivity tangent extend Richards flow. Consolidation 5 stopped after the 5 kPa sample. Consolidation 6 completed associated 5, 10 and 15 kPa ramps to Tv=0.01 and holds to Tv=10. The slow nonassociated branch is outstanding. Groundwater uses the first archive variant, reconstructed boundaries and corner meshes, with remeshing for 13 and 19. Ditches 12–13 converged with the tangent but the entire bottom drained. Groundwater 10 uses the 2 m downstream stage. Other stages remain unverified.
6. **Dynamics.** A layered, rigid-base SH free-field callback supplies velocities and tractions for aligned vertical sides. The existing cyclic sand and local undrained pressure options remain simplified. No independent cyclic pore-pressure validation was achieved. Dynamics 8 uses two shear columns, 9 spherical symmetry and 10 a rigid strip with assumed imperial dimensions. These tests do not establish full 3D radiation or liquefaction accuracy.
7. **Mesh and terrain.** Mitered polyline sweeps, local support frames and conforming marked-edge bisection with parent IDs extend the mesh API. Rebuild boundaries after refinement. History transfer, distant self-intersections and automated meshing of complex geological surfaces remain open.
8. **Verification workflow.** Local archive readers, repeatable runners, raw histories, source links and per-topic classifications. These are Python APIs. No GUI integration was added. The 38 missing geometries and partial benchmarks prevent a claim of parity.

## Reproduction

Use Python 3.11 or later with SQLite deserialization and the repository requirements. The new conic and triangulation dependencies are Clarabel and Triangle. Review Triangle's licensing before redistribution. From the repository root, run the commands below. The last command regenerates the tables from the checked-in raw CSV files. To replace inputs, redirect each runner's standard output to its matching file in examples/fem3d_audit and inspect stderr for failed stages. The quadratic cut can terminate after its first row. The optional model directory must contain the original ZIPs named in archive_sources.txt. Vendor files are excluded from the distribution.

```sh
python -m pytest -q
python -m examples.verify_fem3d
python -m examples.verify_fem3d_extended
python -m examples.verify_fem3d_core
python -m examples.verify_fem3d_footings
python -m examples.verify_fem3d_slopes
python -m examples.verify_fem3d_limits footings
python -m examples.verify_fem3d_limits
python -m examples.verify_fem3d_cut
python -m examples.verify_fem3d_cut quadratic
python -m examples.verify_fem3d_bends
python -m examples.verify_fem3d_bends coarse
python -m examples.verify_fem3d_bends coarse fixed
python -m examples.verify_fem3d_waves
python -m examples.verify_fem3d_networks /path/to/models
python -m examples.verify_fem3d_water /path/to/models 4 5 6 7 8 9 10 11 12 13 19 20 21 22
python -m examples.verify_fem3d_water aquifer
python -m examples.audit_fem3d
```
