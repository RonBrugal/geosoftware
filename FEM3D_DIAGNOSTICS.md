# Geo Freeware 3D FEM verification update

**The largest unresolved errors concern valley stability, pile forces, cyclic pore pressure and undrained settlement.** The code now computes numerical comparisons for all 21 previously unpaired topics. Of their 116 readings, 43 fall within 5% of a published or plotted reference. Multiple graph points, piles, model assumptions and mesh levels belong to the same problem. This fraction describes those readings only. Independent checks are still necessary for design.

[21-topic results](examples/fem3d_diagnostics/diagnostics.csv) · [New pairs](examples/fem3d_diagnostics/added.csv) · [Full comparison](examples/fem3d_diagnostics/comparison.csv) · [Manuals and scope](examples/fem3d_diagnostics/coverage.csv) · [XSLOPE](examples/fem3d_diagnostics/xslope_updated.csv) · [Additional archives](examples/fem3d_diagnostics/archive_updated.csv) · [Previous report](FEM3D_SIX.md)

## Scope and comparison

I ran Geo Freeware on the repository inventory of 175 RS3 and 17 PLAXIS 3D topics, 23 XSLOPE strength reduction variants and 132 XSLOPE archives. Reference data came from published manuals, analytical solutions, saved results and readings from figures. I did not run the RS3, PLAXIS or XSLOPE executables. Several manuals describe multiple variants of one topic. The inventory includes selected outputs, reduced models, plane-strain sections, time proxies and reconstructed geometries. A numerical comparison for a topic establishes only the scope shown in the inventory.

| Same comparison group | Previous within 5% | Current within 5% | Largest absolute difference |
|---|---:|---:|---:|
| RS3 selected and reduced outputs | 120/128 | 120/128 | 15.25% |
| PLAXIS 3D selected and reduced outputs | 41/41 | 41/41 | 3.19% |
| XSLOPE published strength reduction | 21/23 | 21/23 | 9.24% |
| XSLOPE dedicated RS2 archives | 15/21 | 15/21 | 16.61% |
| XSLOPE additional section estimates | 33/105 | 33/105 | 94.71% |
| Reconstructed 3D prisms, two orientations | 4/58 | 4/58 | 235.99% |

The original 563 paired measurements reproduce to rounding precision. The expanded RS3 and PLAXIS table contains 758 pairs across 192 topics. Signed differences use 100 × (Geo Freeware − reference) / |reference|. The 5% counts use absolute differences and exclude rows without a percentage, including the 48 aquifer readings assessed in absolute units. A graph estimate within a few percent of a target can lie inside the reading uncertainty. The XSLOPE benchmarks use plane strain. The archive group includes 21 dedicated cases and 111 further files with 105 FS comparisons, three contextual Spencer comparisons and three seismic checks. Their support, load and water assumptions are documented separately.

**Stability classifications.** Of 11 XSLOPE reversals from below unity to above it, 9 miss the numerical threshold. RS2-1 (+3.08%) and RS2-16 (+4.23%) meet the numerical criterion. A computed FS above one against a reference below one may be accepted only where the difference is strictly under 5% and an error has been ruled out. The two close reversals still merit review. Earlier reconstructed slope cases 7, 26, 29, Extruded 45 and Swept 16 retain flagged results. I did not count a favorable endpoint of a stability interval as a point prediction.

## All 21 previous diagnostics

The last columns show the largest absolute percentage discrepancy for each topic with the associated computed and reference values. Units and selected outputs differ across rows. Use the [individual readings](examples/fem3d_diagnostics/added.csv) for the complete record.

| RS3 topic | Within 5% | Largest discrepancy | Measured response | Geo Freeware | Reference |
|---|---:|---:|---|---:|---:|
| 3D 1 | 0/5 | 107.2% | linear (FS) | 2.7764 | 1.34 |
| 3D 32 | 1/31 | 544.2% | pile 20 (kN) | 127.43 | 19.78 |
| Consolidation 3 | 3/6 | 42.6% | top drain=True normalized time 0.001 (ratio) | 0.057401 | 0.1 |
| Consolidation 6 | 0/9 | 41.0% | q=15 kPa Tv=10 edge (m) | 0.25832 | 0.438 |
| Dynamics 8 | 4/6 | 7.6% | 20 kPa bottom (m) | 0.2368 | 0.22 |
| Dynamics 10 | 1/4 | 26.6% | peak ratio a0=2.5 relative to 0.5 (ratio) | 0.3412 | 0.46512 |
| Groundwater 4 | 0/1 | 72.6% | drain release height (m) | 0.12045 | 0.44 |
| Groundwater 5 | 1/1 | 1.1% | minimum pressure head (m) | -0.21144 | -0.20922 |
| Groundwater 6 | 1/3 | 11.8% | pressure head at depth 6 (m) | 1.4539 | 1.3 |
| Groundwater 7 | 3/3 | 1.6% | total head x=0.7 z=0.3 (m) | 0.46247 | 0.47 |
| Groundwater 8 | 1/1 | 0.1% | maximum total head (m) | 0.34738 | 0.3472 |
| Groundwater 9 | 1/1 | 0.7% | homogeneous dam inflow (m3/s) | 2.2842e-05 | 2.2997e-05 |
| Groundwater 11 | 0/1 | 10.3% | release height (m) | 17.467 | 19.464 |
| Groundwater 12 | 3/3 | 0.5% | center head at depth 20 (m) | 23.419 | 23.3 |
| Groundwater 13 | 3/3 | 2.8% | center head at z=10 (m) | 10.282 | 10 |
| Groundwater 19 | 0/1 | 11.8% | phreatic elevation x=26 at 58978800 s (m) | 5.8213 | 6.6 |
| Groundwater 20 | 6/8 | 5.6% | slope total head x=40 at 70761600 s (m) | 5.3833 | 5.7 |
| Groundwater 21 | 5/12 | 36.9% | surface pressure head x=3 at 680400 s (m) | -0.26486 | -0.42 |
| Groundwater 22 | 2/9 | 17.5% | total head x=1.6 depth=0.2 at 31 s (m) | 0.48284 | 0.585 |
| Stress 9 | 6/6 | 4.6% | top drain=True normalized time 0.1 (ratio) | 0.35048 | 0.335 |
| Stress 12 | 2/2 | 3.3% | bonded wall closure (mm) | 24.181 | 25 |

### Interpreting the new comparisons

* **Groundwater.** 26 of 47 readings are within 5%. The calculations use the first published variant for each topic. I corrected the horizontal barrier and wetted step in 5, the thin fine-sand layer and submerged slope in 7 and 22, and the no-drain condition in 20. The transient dam studies start from a steady 4 m reservoir. The first dam uses an idealized toe drain and a remeshed profile. Case 6 uses an approximate logarithmic interpolation of Function A in Figure 6-2. Cases 4 and 5 still use a substitute retention curve for the proprietary Simple law. The 0.120 m exit height in 4 versus 0.440 m is sensitive to the drain geometry and which surface nodes are active. The 9 reference is the RS2 flow annotation printed in the RS3 manual. Case 19 uses a visually estimated phreatic elevation. The other head profiles include mid-width interpolation in the tetrahedra. Geometry, approximate storage curves, T4 corner interpolation and time step size limit accuracy. [Queries and figure references](examples/fem3d_diagnostics/queries.csv)
* **Stress and consolidation.** Stress 9 uses only the strip, measured relative to the initial undrained state with and without surface drainage. Stress 12 compares radial displacements at the tunnel wall for end-anchored and bonded bars. Consolidation 3 uses the archived 5 m depth and stage scale of 12,261 s per dimensionless time unit after the initial 1 s. Table 3.1 lists H = 1 m. The degree of consolidation uses edge settlement relative to an undrained start and a late drained solution. Consolidation 6 compares the associated ramp and hold at three pressures and three time factors. The varying-rate nonassociated branch remains outside this comparison.
* **Dynamics.** Dynamics 8 compares top and bottom peak displacement magnitudes in the first 5 s from reduced shear columns with a slipping contact. For Dynamics 10, the manual mixes metric and imperial quantities and the force amplitude is unclear. I compared peak magnitude ratios at four frequencies, normalized to the 0.5 frequency-ratio case. This leaves absolute machine movement unverified.
* **Valley and pile group.** The next sections document the assumption-sensitive valley factor and individual forces from 3D 32. Its published force targets come from RSPile in the 3D verification manual. The matching Slide3 values are also included.

## Six development areas

### 1. Constitutive stress integration

[Duncan–Chang](fem3d_paths.py) now has an optional local midpoint tangent, a smooth transition between loading and unloading, pressure-dependent stiffness and a globally equilibrated predictor and corrector. The correction uses a trial mid-increment stress and commits only the accepted maximum stress level. The original start-of-step algorithm remains available. The local Newton approach stalled on this project, so the new comparison uses the global predictor and corrector with the same gravity preload. These options apply to the nonlinear elastic branch.

For Stress 10, the new two- and eight-increment paths produced 0.5745 and 0.6080 in at 30 psi against approximately 0.4595 in. The earlier adaptive calculation at the tighter tolerance produced 0.6743 in. Only 2/24 new points fell within 5%, compared with 1/24 on the prior adaptive paths. The substep dependence and sensitivity to assumed initial stress remain substantial. [Load paths](examples/fem3d_diagnostics/midpoint.csv)

### 2. Undrained plasticity

[The mixed solver](fem3d.py) can tie pressure unknowns across an extrusion as well as displacement components. This removes a null pressure mode encountered when only the displacements were tied. A cap on the local plastic multiplier increment triggers load and time bisection before committing the step. A volume participation ratio tracks concentration of accumulated plastic flow. It does not give a physical shear-band thickness. The new test uses graded quadratic tetrahedra, enforces plane strain and limits the plastic multiplier increment to 0.05. I compare the edge, the location specified in the manual. The center is retained for sensitivity.

| Consolidation 5 at 4.83 kPa | Previous project mesh | New graded edge | Center | Graph edge | Edge error |
|---|---:|---:|---:|---:|---:|
| Direct | 59.5 mm | 65.9 mm | 160.1 mm | 137.2 mm | -51.99% |
| Rapid | 62.2 mm | 77.4 mm | 139.3 mm | 134.5 mm | -42.47% |

None of the 38 graded edge readings fell within 5%. The largest accepted local plastic increment was 0.0468. The effective participating volume fraction at 4.83 kPa was 2.37% and 2.18% for the direct and rapid cases, respectively. Concentration near collapse persists. This check changes mesh, constraint treatment and stepping together. The discrepancy remains unresolved. [Load, localization and residual data](examples/fem3d_diagnostics/bands.csv)

### 3. Spatial discontinuities

[The rigid block solver](fem3d_blocks.py) separates through-going facets, enforces force and moment balance per block and computes frictional strength reduction with unilateral normal contact and circular shear limits. It supports prescribed finite block rotations and translations and checks the resulting gaps. Rotation invariance and eccentric moments are tested. Published gravity comparisons start in the original configuration. They omit deformable blocks, new contacts after large sliding, propagation of partial cracks and dynamic block motion.

| RS3 Joint | Reference FS | Earlier end section | Spatial FS | Difference |
|---|---:|---:|---:|---:|
| 7 | 0.78 | 0.943 | 0.940 | +20.53% |
| 8 | 1.14 | 1.646 | 1.649 | +44.69% |
| 10 | 1.9 | 2.127 | 2.124 | +11.79% |

The added dimension changed these results very little. Variations in support conditions, deformability and allowed contact motion require further study. The deformable 3D Joint 13 calculation remains a separate unresolved case. [Spatial results](examples/fem3d_diagnostics/blocks.csv)

### 4. Slope stability convergence

[Adaptive refinement](fem3d_bounds.py) targets regions of high strain rate and rapid variation in the motion or dual stress calculation. It rebuilds loads and restraints and retains the tightest feasible endpoint on each side. These are numerical estimates for an associated, dry, zero-tension idealization with solver tolerances.

| Swept case | Reference FS | Earlier range | Refined range | Width reduction |
|---|---:|---:|---:|---:|
| 16 | 0.64 | 0.653–0.896 | 0.667–0.875 | 14.3% |
| 17 | 0.56 | 0.458–0.927 | 0.458–0.885 | 8.9% |

The intervals sit below unity, consistent with failure. The Swept 16 reference is outside the refined interval. For Swept 17 the first static refinement had a numerical error. Reducing the marked fraction to 3.5% and retrying the cone solve with adjusted scaling and regularization allowed both levels to finish. The new static estimates were weaker than the initial one, so the lower endpoint did not improve. [All levels](examples/fem3d_diagnostics/fronts.csv)

**RS3 3D 1.** I added continuous corner-pressure integration at the quadratic solid's Gauss points, with separate reservoir tractions. Cell-average pressure with linearly varying external tractions produced FS 0.114. Continuous pressure gave 2.776 with undrained Material 1 and 2.282 using its drained parameters. Holding the linear pressure field and zoning fixed, refinement from 420 to 512 to 666 tetrahedra changed FS from 2.776 to 2.642 to 2.219 against 1.340. This is a large model sensitivity, with no evidence of convergence. The simplified valley section, layer assignment and water surface require reconstruction from project data. [Pressure sensitivity](examples/fem3d_diagnostics/valley.csv) · [Mesh history](examples/fem3d_diagnostics/valley_refined.csv)

### 5. Structural load transfer

[GroutRock](fem3d_interaction.py) includes prescribed effective confinement, constrained radial dilation, friction, decaying cohesion, irreversible slip and unloading along the embedded member. For Stress 14 I used the 48 mm borehole, 19 mm cable and 250 mm embedment. I estimated radial stiffness and dilation length from the experimental midpoint curve, assuming 35° friction, 5° dilation, 25 mm cohesion decay length and 50% residual cohesion. The RS3 curve was excluded from the fit. The cases with 0 and 0.25 MPa initial confinement gave 98.68 and 105.25 kN at 40.1 mm against 120 kN. Overall, 4/14 readings were within 5%, the same count as the earlier tabulated model. Prescribed confinement does not follow evolving normal stress in the host. [Pullout data](examples/fem3d_diagnostics/grout.csv)

**3D 32.** The [spatial beam calculation](fem3d_transfer.py) resolves both bending axes and axial force from the motion in Table 32.4. I used the 1 × 0.5 m section and 22 GPa modulus, took movements in mm and measured sliding depth along each shaft. I assumed a 10 m free-ended beam and distributed transverse and axial spring stiffnesses of 5,000 and 10,000 kN/m². Slope-dependent soil reactions, interaction between piles and nonlinear spring curves are missing. The 31 intersected piles have 1/31 resultants within 5%, with a median absolute difference of 41.8%. Pile 20 yielded 127.43 kN against 19.78 kN. Doubling the segment count from 100 to 200 changed the resultants by at most 0.041%. Discretization alone does not explain the differences. The manual gives no force for the 14 nonintersecting piles. [Inputs](examples/fem3d_diagnostics/piles_input.csv) · [Forces](examples/fem3d_diagnostics/piles.csv)

### 6. Liquefaction and independent laboratory checks

[BiaxialMobility](fem3d_interaction.py) uses two horizontal shear components, shared circular slider limits and a path-length measure for contraction. The solver assembles coupled shear and pore-volume derivatives. The fitted remolded Wildlife material from NCHRP 2024 Supplement Table C-17 is unchanged. The intact tests were held out. Initial effective stress is assumed to be 43 kPa with 34° friction, 27° phase transformation and 4° dilation.

* Under the Figure D-4 staged strain history, uniaxial and rotated diagonal loading both gave an end-cycle pressure ratio of 0.848 at cycle 80 against about 0.96. The elliptical sensitivity path gave 0.641 with no paired reference.
* The independent Figure D-5 intact stress-controlled test liquefied in its first cycle at CSR 0.2 and exceeded 3.75% strain in the second. The model gave a first-cycle pressure ratio of 0.112 and second-cycle peak strain of only 0.096%, even at 128 samples per cycle. It missed triggering. The material transfer, lagged effective stress and pressure floor need review before using this law for triggering predictions.

[Laboratory and directional results](examples/fem3d_diagnostics/orbits.csv)

## Reproduction

Use the [RS3 archives](examples/fem3d_audit/archive_sources.txt), [XSLOPE inputs](examples/fem3d_diagnostics/archive_links.txt) and [pinned XSLOPE checkout](https://github.com/njones61/xslope/tree/ebe98702b4332a25f8b8dba665806751fe268ae7) with the repository dependencies, Python with SQLite deserialization and the project root on the Python path. The package excludes vendor projects, manuals and vendor executables.

```sh
python -m examples.run_fem3d_diagnostics --models /path/to/RS3-zips --archives /path/to/xslz --xslope /path/to/checkout --jobs 4
python -m examples.audit_fem3d_diagnostics
python -m pytest -q
```

The [manifest](examples/fem3d_diagnostics/runs.txt) records each run. For this rerun I distributed archive cases across processes and combined results by archive key. I reran affected cases after solver or input changes. The [failure log](examples/fem3d_diagnostics/failures.txt) records unresolved solver paths. Earlier simplified loading paths, the deformable Joint 13 solve and one 3D 6 slope mesh still have failures. An alternate run does not resolve a failure of the original formulation. The automated suite passed 554 tests, including 14 new checks. Numerical regression tests do not establish field accuracy or full product equivalence.
