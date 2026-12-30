# Geo Freeware 3D FEM verification update

Geo Freeware reproduced the previous 758 readings and evaluated six development areas. The revised configurations bring 276 of 710 relative comparisons within 5%, up from 270. The primary safety concern is **13 false-stable readings in six slope problems**. Independent analysis remains necessary for design.

## What was compared

The [topic table](examples/fem3d_revision/topics_new.csv) covers the repository inventory of 175 RS3 and 17 PLAXIS 3D topics and includes reference links. The [paired results](examples/fem3d_revision/comparison_new.csv) retain the earlier measurement labels and show the new configuration separately. Geo Freeware ran the calculations. Vendor outputs came from published tables, plots, analytical benchmarks and available project inputs. Several tests use approximated geometry, mechanical analogues or reduced dimensions. Counts include multiple readings and mesh variants per problem.

| Relative comparisons | Earlier within 5% | Revised within 5% |
|---|---:|---:|
| RS3 selected and reduced | 125/128 | 125/128 |
| RS3 diagnostics and other comparisons | 103/540 | 109/540 |
| RS3 total | 228/668 | 234/668 |
| PLAXIS selected and reduced | 41/41 | 41/41 |
| PLAXIS wave timing proxy | 1/1 | 1/1 |
| Combined | 270/710 (38.0%) | 276/710 (38.9%) |

All relative readings met 5% for 72 of 174 RS3 topics with relative results, previously 71, and 17 of 17 PLAXIS topics. The remaining RS3 topic has 48 Groundwater 23 readings near zero. Maximum absolute error was 0.003024 ft. Signed error is 100 × (computed − reference) / |reference|. Of 758 readings, 73 use revised configurations and 685 use the repeated model. Six moved inside 5% and none moved outside. Two RS3 groundwater topics account for the three selected deviations, at 4.00 versus 4.25 m for Groundwater 1 and 0.4904 versus 0.45 m and 0.0732 versus 0.08 m for Groundwater 3.

## Safety review

[Crossings of FS 1.0](examples/fem3d_revision/unity_new.csv) fell from 38 to 32 readings across 15 topics. The subset with Geo Freeware FS ≥ 1 and reference FS < 1 fell from 19 to 13, affecting RS3 3D 10, 13 and 17, 2D-Extruded 45 and 2D-Swept 16 and 17. The smallest discrepancy in that direction was 13.55%, above the requested strict 5% exception. In 2D-Swept 17 the calculated FS was 1.462 versus 0.560. The largest relative discrepancy in the inventory is the 3D 22 section, FS 3.583 versus 1.095.

## Six development areas

### 1. Slope geometry and strength reduction

The revised examples use profiles read from RS3 figures 7.2, 26.2 and 30.2. Case 7 uses Table 7.1 materials, the published water coordinates shifted to the local section origin, internal pressures and integrated external ponding. Case 26 has lowered flanks and weathered rock over bedrock. Case 30 uses a central Mohr–Coulomb band and Hoek–Brown rock on the sides. The section follows the weak material. Cross sections, extent, pit shape and the assumed central third of the width are approximations. The actual lofted mine and landslide surfaces remain unavailable.

| RS3 case | Earlier FS, both diagonals | Revised FS | RS3 |
|---|---:|---:|---:|
| 7 | 1.667 / 1.649 | 0.807 / 0.817 | 0.780 |
| 26 | 1.074 / 1.074 | 0.980 / 0.994 | 0.950 |
| 30 | 3.408 / 3.408 | 1.211 / 1.227 | 1.030 |

The [first refinement](examples/fem3d_revision/horizons.csv) left a bracket spanning unity for 26. [Tighter reduction](examples/fem3d_revision/tight.csv) and [additional refinement](examples/fem3d_revision/horizon_detail.csv) use two mesh refinements and 0.002 FS tolerance for 7, both 3D orientations of 26 and the section of 30. Other revised slopes use one refinement and 0.022 tolerance. The 30 section changed from 3.232 to 0.986 against RS2 0.880. Nine slope readings improved from zero to four within 5%. Mesh dependence and inferred boundaries still limit interpretation.

### 2. Undrained footing

The [alternating mesh](examples/fem3d_revision/alternate.csv) changes preferred shear directions while preserving the edge gauge and all 33 stages per drainage case. At 4.83 kPa sealed displacement rose from 66.17 to 78.25 mm against 137.25 mm. Rapid displacement rose from 77.57 to 82.48 mm against 134.53 mm. All 38 plotted comparisons missed 5%. An independent positive eight-point tetrahedral rule exact for cubics gave [65.28 mm sealed](examples/fem3d_revision/cubic.csv). The rapid cubic run lost equilibrium after 3.75 kPa, including a [retry with half steps](examples/fem3d_revision/half.csv) and up to ten cutbacks. Both failed endpoints are excluded from the alternate integration study. Neither was extrapolated. Large local plastic strains and strong mesh dependence remain.

### 3. Pile group interaction

Incremental loading now supports yielding in the host and an optional nonrotating cap with equal global head translations and free rotations. A regression test exercises plastic flow and cap equilibrium. In the synthetic RS3 3D 32 fan with c = 20 kPa and friction angle 18°, no host integration point yielded. [Free heads](examples/fem3d_revision/free.csv) remained at 4/31 within 5% with median absolute percentage error 24.79%. The [cap sensitivity](examples/fem3d_revision/group_cap.csv) gave 3/31 and 29.05%. In the capped case the individual net shaft loads are balanced by cap reactions. Missing surveyed pile geometry, stiffness and head conditions prevent a unique reconstruction. The original isolated pile comparisons remain in the inventory.

### 4. Nonlinear sand

[Step doubling](examples/fem3d_revision/doubling.csv) compares full and half steps on the entire displacement increment and commits only accepted half-step histories. The two former fixed step counts are compared with 4% and 2% local tolerances, respectively. These integration tolerances are independent of agreement with RS3. At 30 psi the results were 0.4935 and 0.4927 in versus 0.4595 in. Agreement improved from 1 to 2 of 24 readings, while median absolute error increased from 14.07% to 14.31%. Loading history and stiffness assumptions remain consequential.

### 5. Cyclic mobility

The solver now replays measured stress histories with automatic bisection and optional irreversible stiffness reduction based on accumulated contraction. [NCHRP supplement Figure D-5](examples/wla_d5.csv) was sampled at 100 intervals per cycle. Effective stress of about 61 kPa is inferred from the peak and reported CSR 0.2. Table D-1 site wave speeds are sensitivities with assumed unit weight 18.4 kN/m³. The pressure fit uses the earlier D-4 stages. D-5 pressure was withheld. The text reports first-cycle liquefaction and a second-cycle device limit of 3.75% shear strain.

At 147 m/s and degradation exponent 0.5 the calculated peak pressure ratio was only 0.072 versus about 0.96 plotted. The 74 m/s sensitivity reached 3.75% at cycle 1.69 with two substeps. The [range of responses](examples/fem3d_revision/record_summary.csv) demonstrates dependence on unmeasured specimen stiffness and assumed degradation. This independent study is outside the vendor score.

### 6. Wave propagation

A sparse projection constrains a 3D sector to radial and vertical motion. [Convergence runs](examples/fem3d_revision/sector_summary.csv) retain consistent mass and impedance. At 0.15625 m spacing and 0.000625 s time steps, the largest absolute displacement at 50 m occurred at 0.621875 s for RS3 versus approximately 0.620 s, previously 0.56125 s. PLAXIS timing changed from 0.620 to 0.626875 s against a theoretical 0.61157 s. Both are timing proxies. The RS3 peak magnitude changed from 4.51 to 5.33 micrometres with the last mesh refinement. Amplitude convergence remains unproven. The reduction assumes rotational symmetry. The [full 3D controls](examples/fem3d_revision/waves_summary.csv) are retained. As before, the model uses 50,000 kPa to match the travel time despite the conflicting MPa label in RS3 Dynamic Table 7.1.

## Solver warnings

The repeated legacy [core](examples/fem3d_revision/core.csv.log) and [strip](examples/fem3d_revision/strip.csv.log) experiments logged equilibrium failures at residuals of 3.02 × 10⁻⁵ and 7.13 × 10⁻⁶. The separate [cubic](examples/fem3d_revision/cubic.csv.log) and [half-step](examples/fem3d_revision/half.csv.log) strip runs also stopped early. The paired inventory contains 758 numerical comparisons. It does not include every attempted sensitivity endpoint. Failed trials receive no credit.

## Reproduction

Use the external RS3 archives listed in examples/fem3d_audit/archive_sources.txt, project dependencies and a fresh output directory.

```sh
python -m examples.run_3d_revision /path/to/RS3-zips /tmp/revision
python -m pytest -q
```

Append --audit to regenerate comparison tables from completed outputs. Keep the previous examples/fem3d_priorities directory for the repeatability check.
