# Geo Freeware 3D FEM • six development priorities

Geo Freeware reran 175 RS3 and 17 PLAXIS 3D verification topics. Eight readings moved inside 5% of the published reference and four moved outside. The net gain was four readings. Significant stability and settlement errors remain. Independent engineering checks are necessary before design use.

## Comparison

| Group | Previous within 5% | Updated within 5% |
|---|---:|---:|
| RS3 selected and reduced | 125/128 | 125/128 |
| RS3 remaining diagnostics and sections | 100/540 | 103/540 |
| RS3 combined | 225/668 | 228/668 |
| PLAXIS 3D selected and reduced | 41/41 | 41/41 |
| PLAXIS 3D Lamb timing proxy | 0/1 | 1/1 |
| Combined percentage readings | 266/710 (37.5%) | 270/710 (38.0%) |

All 758 baseline predictions reproduced the previous [verification update](FEM3D_PROGRESS.md). The [side-by-side table](examples/fem3d_priorities/updated.csv) applies the new configurations to 122 readings, regardless of outcome, with 636 remaining on the repeated configuration. The last columns identify the previous value, its error, the selected option and whether a numeric reading was obtained. All 758 readings are present. Signed error is 100 × (computed − reference) / |reference|. The 48 Groundwater 23 head readings are assessed in absolute units only, with maximum error 0.003024 ft.

Each topic can contain multiple measurements, approximations and model variants. All relative readings met 5% in 71 of 174 RS3 topics with relative comparisons, down from 72, and 17 of 17 PLAXIS topics, up from 16. The PLAXIS count includes one approximate timing comparison. This is the repository inventory of published checks. Geo Freeware performed the calculations. The proprietary applications were not run. Several comparisons use reduced models, analytical solutions or graph estimates. These totals cannot be interpreted as general probabilities of accuracy.

## Safety review

[38 readings across 18 topics](examples/fem3d_priorities/unity.csv) cross unity in either direction, previously 37 across 19 topics. Of these, 19 across nine topics predict FS ≥ 1 where the reference is below 1, previously 21 across ten topics. The smallest error in this direction is 13.03%, so none qualifies for the under-5% exception. Affected RS3 topics are 3D 7, 10, 13, 17, 26 and 30, 2D-Extruded 45 and 2D-Swept 16 and 17. The 3D 30 section comparison remains particularly poor at 3.232 against 0.880. An approximate section through a single rock unit cannot establish the stability of the original 3D slope.

## Results by development priority

### 1. Strength reduction and failure localization

The solver can now evaluate Davis equivalent associated strengths for a specified dilation angle at each trial factor. For the reconstructed prisms, Mohr–Coulomb materials use zero dilation as a sensitivity assumption. Rock models retain the original strength criterion. Water pressures are evaluated at integration points. The second mesh bisects the longest edges in the top 12% of cells by volume-integrated deviatoric strain rate and rebuilds the supports, gravity and pressure. The calculated shear centroid and participation fraction describe the computed mechanism. These are small-strain limit calculations, with no post-failure displacement prediction.

| 58 reconstructed prism readings | Within 5% | Median absolute error |
|---|---:|---:|
| Previous calculation | 4 | 30.18% |
| Revised formulation on original meshes | 9 | 31.10% |
| Revised formulation after one refinement | 8 | 29.19% |

The updated table uses the refined series for both diagonals. A single refinement is insufficient to establish convergence. Some published references are Slide3 GLE results where RS3 values were unavailable. Approximate terrain, layers, water and transverse extent limit the comparison. For example, both orientations of 3D 26 gave FS 1.074 against 0.95. See [localized.csv](examples/fem3d_priorities/localized.csv).

### 2. Mixed displacement and pore-pressure calculation

Each mixed Newton trial can integrate the skeleton response in local strain substeps, propagating the derivative of every plastic correction. The line search uses the same stress update. Both graded grids completed all 33 pressure stages for each drainage condition with two local substeps.

| Consolidation 5 at 4.83 kPa | RS3 figure | Previous graded | Two substeps | Reflected mesh |
|---|---:|---:|---:|---:|
| Sealed edge settlement | 137.25 mm | 65.88 mm | 66.17 mm | 73.16 mm |
| Rapid edge settlement | 134.53 mm | 77.40 mm | 77.57 mm | 75.50 mm |

[Original orientation](examples/fem3d_priorities/substep.csv) and [reflected orientation](examples/fem3d_priorities/reflected.csv) use the same edge gauge. Reflection reverses the diagonal of a graded grid. The four-triangle crossed grids that failed in the earlier sensitivity study remain unverified. Both new grids miss all 38 plotted readings by more than 5%. The severe localization and large cumulative plastic strains limit the small-strain model.

### 3. Lateral pile–soil–pile interaction

The new [group solver](fem3d_group.py) assembles the pile and host displacement unknowns into one equilibrium problem. It interpolates host movements at shaft stations, uses biaxial lateral resistance and axial friction, and transfers equal and opposite forces through a common elastic soil mesh. Tests check load transfer to an unloaded neighbor and the fixed-host limit. Each pile is a free-ended beam. Prescribed ground movement drives these calculations. They do not determine the failure surface, model pile caps or solve nonlinear yielding in the surrounding continuum.

RS3 3D 32 compares Slide3 and RSPile. The study uses the 31 tabulated orientations, slip depths, imposed motions and RSPile resultants. Head positions, host stiffness and the absolute movement field are insufficiently specified. The supplemental fan layout uses a common head elevation, radii starting at 15 m, a 10 m pile length and assumed elastic host properties. These assumptions prevent a direct reproduction. The 40-division model with 3 m radial spacing and E = 30 MPa gave 4/31 within 5%, with a 24.79% median absolute error. Changing spacing to 4 m or stiffness to 60 MPa gave 25.39% and 25.52% median errors. The [sensitivity runs](examples/fem3d_priorities/group.csv) remain separate from the comparable isolated-beam series, which gave 3/31 and a 26.43% median error.

### 4. Nonlinear sand response

The new Duncan–Chang option distinguishes the stiffness cap from the loading history. It tracks the maximum of the mobilized stress ratio times the confinement ratio raised to 0.25. The path index can continue beyond the stiffness cap. Using a clipped index as confinement falls can incorrectly activate the much stiffer unloading branch. The index and exponent are modeling assumptions. This method does not add a failure surface or post-peak plasticity to the nonlinear elastic model.

For RS3 Stress 10 at 30 psi, the figure reading is approximately 0.4595 in. With eight load subincrements and three midpoint corrections, settlement changed from 0.5692 in to 0.4983 in (+8.45%). With two load subincrements it was 0.4874 in (+6.08%). The alternative clipped history gave 0.1636 in with eight subincrements. Across both pressure curves only 1/24 revised values meets 5%, versus 2/24 before. See [path.csv](examples/fem3d_priorities/path.csv) and [state.csv](examples/fem3d_priorities/state.csv). The separate simplified plastic strip still fails under load control. Its failure is recorded in core.csv.log and strip.csv.log.

### 5. Cyclic mobility and triggering

The optional biaxial model retains potential dilation during an excursion, avoiding repeated attenuation during a hold. It can stop at a pressure ratio threshold independently of the strain threshold. A scalar fluid balance with slider inversion recovers difficult stress-controlled increments. The NCHRP D-4 check uses the first four stages for fitting. At cycle 80 the computed pressure ratio is 0.894 versus about 0.96. This later stage belongs to the same specimen.

In the separate D-5 test, the 12.4 kPa amplitude and assumed initial effective confinement of 43 kPa give a pressure ratio of 0.95 at 1.986 cycles at both 32 and 128 samples per cycle. Peak strain at five cycles was 2.72% at the finer resolution. The test reached 3.75% in the first cycle. The model misses the observed strain trigger. [Pressure and strain runs](examples/fem3d_priorities/excursion.csv) and [staged checks](examples/fem3d_priorities/stages.csv) are outside the two vendor totals.

### 6. Dynamic wave propagation and absorbing boundaries

The dynamic solver now supports consistent integration of normal and shear dashpot forces on triangular T4 and T10 faces, along with a preconditioned iterative acceleration solve. The Lamb studies use three-dimensional quarter domains, consistent mass, average-acceleration Newmark stepping, a triangular load pulse and a surface receiver at 50 m. The RS3 load is integrated over a quarter disk. PLAXIS uses the amplified point force and Rayleigh damping. The numerical input uses 50,000 kPa, consistent with the PLAXIS reference and the observed travel time. RS3 Dynamic Table 7.1 labels 50,000 as MPa, a factor of 1,000 inconsistent with that travel time.

| Peak time at 50 m | Previous | 2.5 m grid | 1.25 m grid | 0.625 m grid | Timing target |
|---|---:|---:|---:|---:|---:|
| PLAXIS Lamb | 0.565 s | 0.5875 s | 0.60875 s | 0.620 s | 0.61157 s |
| RS3 Dynamics 7 | 0.710 s | 0.590 s | 0.5375 s | 0.56125 s | ~0.620 s |

The finest two grids use 0.00125 s increments. The coarse grid uses 0.0025 s. Changing just the impedance integration left the coarse peak times unchanged. Mesh refinement and load representation also changed from the previous setup. The RS3 peak changes sign across grids and the PLAXIS amplitude is still mesh-sensitive. These timing comparisons use absolute displacement peaks against estimated Rayleigh timing and a reported wave arrival, respectively. They establish neither amplitude accuracy nor negligible reflection. See [ten histories summarized](examples/fem3d_priorities/waves_summary.csv).

## Reproduction and scope

The [topic inventory](examples/fem3d_priorities/topics.csv) links to reference sources. External RS3 model archives are listed in examples/fem3d_audit/archive_sources.txt and must be supplied separately. Install the repository requirements, then run the following from its root with a new output directory.

```sh
python -m examples.run_3d_priorities /path/to/RS3-zips /tmp/new-3d-results
python -m examples.audit_3d_priorities
python -m pytest -q
```

The second command rebuilds the report tables from the checked-in calculation files. The inherited audit uses historical XSLOPE inputs for separate consistency checks. XSLOPE results are excluded. The code and test changes are available in the workspace. The 627 automated tests passed, with one dependency deprecation warning. Unit tests establish implementation behavior, not design suitability.
