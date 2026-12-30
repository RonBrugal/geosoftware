# Geo Freeware 3D FEM verification update

The revised models improve point-load displacement and rockbolt stress. Significant discrepancies remain in slope stability, bearing response, lateral pile forces and cyclic triggering. These results do not establish general agreement with RS3 or PLAXIS 3D.

## Coverage and comparison

Geo Freeware reran the repository’s 175 RS3 and 17 PLAXIS 3D topics against published references. The proprietary applications were not run. Several topics are represented by analytical reductions, figure readings, approximate sections or diagnostic alternatives. Multiple readings may come from one example.

| Comparison group | Reference rerun within 5% | Revised within 5% | Topics with all percentage readings within 5% |
|---|---:|---:|---:|
| RS3 selected and reduced | 120/128 | 125/128 | 33/35 |
| RS3 other comparisons | 98/540 | 100/540 | 39/139 |
| RS3 all relative comparisons | 218/668 | 225/668 | 72/174 |
| PLAXIS 3D selected and reduced | 41/41 | 41/41 | 16/16 |
| PLAXIS 3D Lamb timing proxy | 0/1 | 0/1 | 0/1 |
| PLAXIS 3D all relative comparisons | 41/42 | 41/42 | 16/17 |

Of 758 pairs, 710 have percentage comparisons. Groundwater 23 has 48 Ferris readings in feet, with maximum absolute error 0.00303 ft rounded up. The RS3 selected and reduced group includes this additional absolute-only topic. The largest PLAXIS selected or reduced error is 3.19%. The Lamb peak at 0.565 s is 7.62% earlier than the estimated Rayleigh timing of 0.612 s. These are different timing measures.

[Revised results](examples/fem3d_progress/revised.csv) include the original rerun in adjacent columns. The revised model replaces 68 readings across five complete series or configurations, including unfavorable changes. These are the 2 m core in Stress 1, Stress 13, Groundwater 3, the repeated midpoint calculations in Stress 10 and the 31 pile forces in 3D 32. The other 690 readings remain as rerun. The [original comparison](examples/fem3d_progress/comparison.csv), [source inventory](examples/fem3d_progress/coverage.csv) and historical diagnostic tables preserve the baseline. Use [summary.csv](examples/fem3d_progress/summary.csv) for revised counts. Signed error is `100 × (computed − reference) / |reference|`. Counts use absolute errors at or below 5%.

## Safety-critical discrepancies

[37 FS comparisons across 19 topics](examples/fem3d_progress/crossings.csv) change sides of unity. In 21 readings across ten topics Geo Freeware gives FS at or above 1 against a reference below 1. None is strictly within 5%, so none qualifies for the user’s exception. The affected RS3 examples are Extruded 45, Swept 16 and 17, and 3D 7, 10, 13, 17, 26, 29 and 30. Some readings come from alternative sections of one model. The largest relative error is a simplified 3D 30 section at 3.232 versus 0.880 (+267.3%). Its target is a section comparison. A full 3D safety factor was unavailable. Only 4 of 58 reconstructed prism readings and 4 of 10 joint trace readings are within 5%.

## What changed

* **Point load, RS3 Stress 1.** The 2 m finite domain had a fixed base and free sides. The new exterior continues the elastic medium radially with displacement proportional to inverse distance. At 0.1, 0.2 and 0.3 m, errors fell from 5.46%, 10.31% and 15.25% to 0.45%, 0.32% and 0.32%. The 20 m control is unchanged. This static boundary approximation requires a star-shaped domain. It does not absorb waves.
* **Rockbolt, RS3 Stress 13.** Axial bars now transfer distributed load through the same deformable host stiffness matrix. A rotationally constrained tetrahedral sector uses the hole and bar radii, bolt stiffness, bond stiffness, pull force and rock elasticity in Tables 13-1 and 13-2. The maximum bolt-side shear discrepancy from Farmer’s equation at the four stations fell from 8.05% to 1.23%. See rockbolt.csv for both interface radii, two discretizations and two assumed outer boundaries. The revised series uses 240 intervals and the 1.2 m outer radius. The 0.6 m length and fixed far boundaries are modeling assumptions. Shared-host coupling here is linear and axial.
* **Confined seepage, RS3 Groundwater 3.** Used all 2,015 tetrahedra from the archive, with a mid-thickness traverse 4 m deep. Four of six readings are within 5%. At x = 24 m the result is 0.490 m versus about 0.450 m. At x = 40 m it is 0.073 m versus about 0.080 m. Values read from the figure have limited precision. Groundwater 1 also misses the RS3 location of the maximum head, 4.00 versus 4.25 m. The reduced Dupuit calculation is close to the analytical location of 3.99 m in Table 1-2.

## Five earlier limitations

1. **Undrained strip, RS3 Consolidation 5.** At 4.83 kPa the archived mesh gave 59.47 mm sealed and 62.19 mm rapid against approximately 137.25 and 134.53 mm at the edge. The crossed grids subdivide each section rectangle symmetrically and refine both sides of the footing edge. The coarser and finer crossed meshes lost equilibrium after 3.90 and 3.60 kPa sealed, and after 4.05 and 4.20 kPa rapid, respectively. The original graded mesh completed both paths at 65.88 and 77.40 mm. See crossed.csv and fine.csv for the accepted histories. Small strains and localized plastic flow limit interpretation. No centreline reading replaces an edge reading.
2. **Valley, RS3 3D 1.** Boundary pressures are integrated on clipped surface triangles and the interior pore field is sampled at tetrahedral integration points. With estimated zoning and a prescribed phreatic line, the three meshes yield FS 1.617, 1.537 and 1.546 against 1.34. The last result is 15.3% high. The water treatment alone did not resolve this discrepancy. These alternative geometries are separate studies.
3. **Inclined piles, RS3 3D 32.** The two lateral spring directions now share an elliptical resistance limit. The 200-division isolated beams give 3 of 31 forces within 5% of the RSPile column of Table 32.3. Median absolute error is 26.4%. Halving imposed motion at the slip plane gives 8 of 31 and 18.0%, retained as a sensitivity. Length and spring constants are assumed. The two very shallow intersections are especially sensitive. The lateral calculation does not resolve a common failure surface and group displacement field. The manual compares Slide3 with RSPile here.
4. **Cyclic triggering.** The supplemental NCHRP D-5 calculation now subdivides failed increments and large strain changes, and brackets a first threshold crossing if one occurs. With 12.4 kPa amplitude, assumed 43 kPa effective confinement and 128 steps per cycle, the pressure ratio reaches 0.988 by cycle five, while peak strain reaches only 2.72%. At 32 steps it reaches 2.78%. Both miss the observed 3.75% strain criterion during cycle one. A high pressure ratio alone is insufficient. This separate specimen check is excluded from vendor counts.
5. **Sand strip, RS3 Stress 10.** Three relaxed stiffness corrections from the same committed state reduce the eight-subincrement 30 psi settlement from 0.608 to 0.569 in versus approximately 0.460 in. Error remains +23.9%. Two subincrements give 0.556 in. Only 2 of 24 corrected readings meet the 5% band. Small force residuals do not demonstrate constitutive convergence. A separate simplified surface strip completes 30 psi with nonlinear elasticity, but omits the embedded stiff footing and predicts over 2 in. The plastic load-control path still stalls. Neither simplified result is used as a replacement for the archived model.

## Reproduction

The repository contains the calculations and published targets. Download the RS3 model archives listed in examples/fem3d_audit/archive_sources.txt separately. Source links and topic scope are recorded in coverage.csv. From the repository root, install the project requirements and use the following commands. The destination of a new analysis must be unused.

```sh
python -m examples.run_3d_progress --models /path/to/RS3-zips --out /tmp/geo-3d-new --jobs 4
python -m examples.run_3d_progress
python -m pytest -q
```

The second command rebuilds the comparison from the saved runs. The shared audit also checks historical XSLOPE files in a temporary folder. Those results are excluded from this comparison. Solver warnings and incomplete attempts remain part of the record. All 612 automated tests passed. They check implementation behavior. Independent checks are still necessary before design use.
