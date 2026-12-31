# 3D limit equilibrium in Geo Freeware

**Experimental slope screening only.** This version predicts stability in some cases where Slide3 predicts failure. Check geometry, loads, pore pressures, discretization and the slip surface independently before using a factor of safety (FS) in a design.

## Desktop

Run `python main.py`. Choose a stage, select **LEM 3D** and open **Column search**. Set the finite width perpendicular to the section, the method, surface family, column count and search samples. Choose **Calculate**. Drag the plot to orbit. Color measures vertical depth below grade. **View on model** shows the sampled cross-section with the largest slide area. The label gives its Y coordinate. The saved project retains that trace and report. Recalculate to regenerate the 3D view.

The desktop sweeps the selected stage's current ground, layer boundaries and polygonal material regions. It uses the water line, pond elevations, strips, linearly varying vertical pressure conditions and enabled footing pressures at grade. Footings are centered at Y = 0. The default transverse extent is half the section length. Check that the width includes the loads and that the column centers resolve them. The desktop uses feet, pounds, pcf and psf. Verify that positive horizontal seismic coefficients act in the intended **force** direction.

A cylinder spans the whole width without end resistance. Use a sphere or ellipsoid for a finite slide. An altered ellipsoid also varies the transverse power. Try more samples and a finer grid. Report changes with resolution. An equilibrium residual checks force or moment balance for the selected trial. It cannot establish that the search found the lowest FS.

Use **Analysis** to choose static loading, B-bar rapid drawdown, Duncan–Wright–Wong (DWW), transient Richards flow or Latin hypercube sampling (LHS). For water-level changes draw a pond first. A positive drop lowers the pool. The transient study uses four time increments after the step, fixed Gardner water contents of 0.06 and 0.36 and specific storage of 0.00003/ft. The probability study varies one layer’s friction angle using a truncated normal distribution. It plots the nominal surface. Each random trial uses a reduced search.

Select **Noncircular refinement** to vary the shell locally and permit rotation. Choose **Weak horizon** to follow the selected band. The strength selector applies to one layer counted from the top. Hoek–Brown requires UCS in psf. Bedding uses the joint strength within 5° and returns to intact strength at 10°. Layer-specific controls need bands without polygon overrides. A nonzero **Sweep radius** bends a banded section in plan and is incompatible with polygon overrides or support rows. Enable **Member resistance** only after checking the modeled row spacing, movement and limits. The desktop makes rows from enabled pile and anchor objects. A smaller positive site pullout or plastic moment limit also caps the corresponding reaction. The calculation excludes wall resistance.

## Theory and implementation

The calculation follows the method of columns in [Rocscience's Slide3 overview](https://static.rocscience.cloud/assets/verification-and-theory/Slide3/3D-Limit-Equilibrium-Slope-Stability.pdf), especially equations 1–7 and its references to Huang, Tsai & Chen (2002) and Cheng & Yip (2007). See also the [DeepEX slope analysis](https://www.deepexcavation.com/en/resources/deepex-theory-methods/slope-stability-analysis) and [Bishop slice theory](https://www.deepexcavation.com/en/resources/deepex-theory-methods/slope-stability-method-of-slices-bishop). The latter assumes circular arcs. Bishop on a general surface is an approximate 3D moment extension and depends on the selected moment center.

- Use horizontal X and Y, vertical Z positive up. For base elevation b, use upward unit normal n proportional to (−bₓ, −bᵧ, 1). For horizontal unit slide direction d, resisting unit tangent t is proportional to (−dₓ, −dᵧ, −d·∇b). Base area A equals plan area divided by n_z.
- Integrate column weights and mass moments through the soil horizons, splitting dry and saturated thickness. Base pore force U equals A times pore pressure from positive hydrostatic head or Ru times vertical overburden. Pond pressure is normal to the terrain. Horizontal inertia acts at the weight centroid. External horizontal-force offsets are included in the overturning moments.
- With total normal force N and mobilized resistance S, use F S = c′A + max(N − U, 0) tan φ′. Friction is zero in effective tension. By default the solver caps upward shear when the cohesive intercept would induce total tension. For a local equation N = N₀ − bS with b > 0, the default cap is max(N₀, 0) / b. The effective option uses max(N₀ − U, 0) / b. The other choices retain cohesion or reject any effective tension. A shear cap cannot remove tension already present at zero shear. Check the fractions in tension and capped. These rules do not simulate contact opening or load redistribution.
- Let H be the applied horizontal force and W the total downward force. The horizontal imbalance is R = N n_h + S t_h + H. Vertical imbalance V = N n_z + S t_z − W. Simplified methods set V = 0. Janbu balances the sums of both components of R. Bishop balances the two overturning moments about the surface center. Each solves for F and slide azimuth.
- Spencer uses V = λₓRₓ + λᵧRᵧ. For GLE, integrate the horizontal imbalances along rows and columns. Multiply cumulative interface forces by λ times a half-sine spanning the occupied cells, then difference adjacent vertical interface forces. Iterate the cumulative term to consistency. For each direction i the contribution is λᵢ[f_right Rᵢ + (f_right − f_left) E_left]. The two full methods balance both horizontal components and both overturning moments. They solve for F, azimuth and the two intercolumn slopes. Symmetric sections allow a reduced system with a final check of every required residual. Torsional equilibrium and a full internal traction field are outside this formulation.
- Reject empty or disconnected footprints, model-base penetration, singular normal/shear equations and non-equilibrating roots. Accepted normalized equilibrium residuals are at most 10⁻⁶. Forces are scaled by total vertical force and moments by that force times a characteristic length. An admissible root can still contain local tensile bases or unverified intercolumn thrusts.
- Search uses scrambled Sobol points and trials at changes of grade, followed by local Nelder–Mead refinement. The initial ranking uses projected Janbu when requested, otherwise projected Bishop. Final method roots are solved on a shortlist. Extra candidates are attempted for missing methods. Surfaces can differ between methods. For complex terrain, `search_plan` repeats the search with the axes interchanged. This bounded search can miss narrow, deep or oblique mechanisms. Changing the requested method set can change the shortlist.

### Python example

```python
from lem3d import section, search

grid = section(
    [(20,25), (30,25), (50,35), (70,35)], [(3,19.6,20)],
    width=50, base=20, shape=(120,80),
)
for method, result in search(grid, ("Bishop","Spencer","GLE"),
                             family="sphere", samples=768, keep=10).items():
    print(method, result.fs, result.azimuth, result.error)
```

`Grid.build` accepts scalar fields, arrays or functions of X,Y. Shape specifies (nx, ny) while arrays use (ny, nx). Soil tuples contain cohesion, friction angle in degrees, unit weight and optionally saturated unit weight, ordered from the surface downward. Interfaces may pinch out. The code clips each to the preceding boundary and model bottom. Check input ordering. `grid.columns` accepts a base DEM, an analytical (z, dz/dx, dz/dy) function or a rotated `Ellipsoid`. Specify a moment center for general bases. A strength callback can replace the local basal parameters. `supports` supplies (start, end, force) triples for a single crossing per straight segment. A prescribed active force acts at the nearest intersected column base. The force is in global coordinates with positive Z upward.

### Six extensions

1. **Noncircular and weak-layer search.** Pass `freeform=3` for three coordinate sweeps on three smooth radial perturbations, starting from up to five leading basins. Use `seams=(1,)` to test floors at 4% and 50% of the second layer's thickness. Derivatives come from the same bilinear field. Control locations and the original moment center stay fixed. Neither local refinement nor a shortlist guarantees the global minimum.
2. **Steep bases and convergence.** Set `grid.tension` to `total`, `limited`, `retain` or `reject`. Additional equilibrium starting points address steep end columns without loosening the residual test. The E23–26 reconstruction integrates side resistance at rest using K₀ = 1 − sin φ and spreads the two end contributions over the rows. This is a prismatic approximation.
3. **Terrain and bends.** `lem3d_geometry.loft` interpolates transverse profiles by normalized station. `swept_section` maps terrain and horizons by a plan station function. The examples include straight rays, mitered corners, fillets and radial alignment. Overhangs and multiple slip elevations at a single plan location remain outside the column formulation.
4. **Discrete reinforcement.** Pass `Reinforcement([Member(...)])` or `BeamRow([BeamPile(...)])` from `lem3d_materials`. A member needs a single crossing bracketed between head and toe. Resolve the imposed slip along and across each shaft. Axial resistance is limited by stiffness and prestress, yield, stable-side bond and moving-side bond plus head restraint. Lateral resistance is limited by stiffness, shear, bearing over either side and moment divided by the fixity arm. The optional beam model solves each intersected pile on distributed springs with a supplied movement vector and transfers the opposite reaction to the nearest column. Pile group effects and a coupled displacement solution remain open.
5. **Nonlinear and directional strength.** `Soil(..., law=...)` accepts generalized Hoek–Brown, power law, tabulated or bedding envelopes. Recompute tangents at effective normal stress N′/A until relative shear strength changes by less than 10⁻⁶. Hoek–Brown uses Mohr circle tangency under the generalized principal stress criterion. Bedding uses the weakest orientation-weighted envelope, with azimuth counterclockwise from +X. Layer zoning, stress history and strength gradients must still be checked separately.
6. **Water history and reliability.** `lem3d_stages` separates external pool pressure from internal head. B-bar subtracts a fraction of removed water load from pore pressure. DWW solves the initial stress path, the undrained case and the governing lower drained or undrained strength on each finalist. It requires linear envelopes and measured R parameters for design studies. Other layers drain immediately. Richards flow uses a terrain-fitted tetrahedral mesh and transfers nonnegative pressures at trial bases. It uses the highest wet zone for unit weights and omits suction strength and deformation feedback. `lem3d_reliability.reliability` supports independent truncated normal, lognormal, gamma and uniform variables. It can re-search per draw, evaluate a supplied set of candidate surfaces, or fit a quadratic model to log FS with independent training draws. The reported probability bounds assign unresolved draws first to survival and then to failure. They are not statistical confidence limits.

## Reproduction

The targets come from published tables. Geo Freeware ran independently without proprietary solvers or native vendor projects. See the [previous run](examples/lem3d/baseline.csv), [new results and assumptions](examples/lem3d/comparison.csv), [reference data](examples/lem3d/references.json) and [grid checks](examples/lem3d/grid_study.csv).

```sh
export OPENBLAS_NUM_THREADS=1
python -m examples.verify_lem3d --jobs 4
python -m examples.verify_lem3d_water
python -m examples.verify_lem3d_probability
python -m examples.verify_lem3d_fan
python -m examples.verify_fem3d_piles --nonlinear --coupled > examples/lem3d/pile_forces.csv
python -m pytest tests/test_lem3d.py tests/test_lem3d_advanced.py
```

Main settings are 768 Sobol samples, seed 42, ten shortlisted surfaces plus refinements and typically 120 × 80 columns. Fixed bases and the DeepEX checks use separate settings. Repeat the following with `--n 60` and `--n 180` and a different file name. The center column in the grid study comes from the main run.

```sh
python -m examples.verify_lem3d E1 E3 E5 E8 E10 E17 E21 E23 E24 E25 E26 E38 X1N X1R X3N X3R --jobs 3 --n 60 --out grid60.csv
```

## Slide3 comparison

Compare one main deterministic FS for every listed method per problem. Differences are 100 × (Geo FS / published FS − 1). The numerical threshold is an absolute difference strictly below 5%. The count includes close crossings. Review the mechanism and inputs separately before accepting any crossing. Medians exclude missing solves. A missing solve prevents full case agreement.

| Published manual | Cases | Solved before → now | Within 5% before → now | Cases within 5% on every method | Median absolute difference |
|---|---:|---:|---:|---:|---:|
| [E · Extruded](https://static.rocscience.cloud/assets/verification-and-theory/Slide3/Slope-Stability-Verification-2D-Extruded.pdf) | 46 | 152 → 160 | 60 → 84 | 12 → 19 | 6.46% → 4.66% |
| [S · Swept](https://static.rocscience.cloud/assets/verification-and-theory/Slide3/Slope-Stability-Verification-2D-Swept.pdf) | 26 | 78 → 78 | 15 → 23 | 2 → 5 | 30.72% → 18.00% |
| [D · 3D terrain](https://static.rocscience.cloud/assets/verification-and-theory/Slide3/Slope-Stability-Verification-3D.pdf) | 32 | 124 → 124 | 26 → 38 | 3 → 5 | 19.69% → 11.28% |
| **Total** | **104** | **354 → 362** | **101 → 145** | **17 → 29** | **13.61% → 8.20%** |

Of the previous 354 results, 238 moved closer, 87 moved farther away and 29 stayed unchanged at six decimals. Eight became solvable. Changes to input reconstruction and search both affect this comparison.

**Closer inputs.** E1–6, E8–11, E14, E17, E19, E21, E38, S7, S15 and S18 use dimensioned sections or a prescribed wedge. Agreement improved from 31 to 43 of 56 methods and from 7 to 12 of 18 complete cases. Median absolute difference fell from 4.28% to 1.865%. The other 86 cases rely on partial reconstructions. Their median fell from 20.46% to 10.60%, with 102 of 306 within 5%. These results cannot establish accuracy on the actual mine, dam or supported slope.

| Case | Method | Published | Previous | Updated | Difference |
|---|---|---:|---:|---:|---:|
| E1 | Spencer | 1.037 | 1.038858 | 1.038191 | +0.115% |
| E6 | GLE | 0.998 | 1.060552 | 1.060552 | +6.268% |
| E11 | Janbu | 0.341 | 0.483807 | 0.410692 | +20.438% |
| E17 | Bishop | 0.988 | 1.047982 | 1.008463 | +2.071% |
| E23 | Spencer | 1.261 | No root | 1.309389 | +3.837% |
| E26 | GLE | 1.131 | No root | 1.071372 | -5.272% |
| E38 | Janbu | 0.288 | 0.279450 | 0.279450 | -2.969% |
| S15 | Janbu | 1.225 | 1.699119 | 1.199212 | -2.105% |
| S26 | Bishop | 0.834 | 1.342595 | 1.438896 | +72.530% |
| D13 | Spencer | 0.961 | 1.701042 | 0.910442 | -5.261% |
| D13 | Janbu | 0.985 | 0.984890 | 0.734861 | -25.395% |
| D30 | Bishop | 0.999 | 2.534209 | 1.017451 | +1.847% |
| D31 | Spencer | 2.085 | 3.209727 | 3.047591 | +46.167% |
| D32 | Spencer | 2.522 | 4.830701 | 7.482541 | +196.691% |

**Crossings and mesh sensitivity.** There are 45 crossings of 1.0 over 17 cases, down from 55 over 19 cases. Geo Freeware gives FS above 1 while Slide3 gives FS below 1 on 30 rows, down from 38. Of these, 24 differ by at least 5%, down from 36. The six closer upward crossings are E2 GLE, E17 Bishop/GLE/Spencer, D24 Bishop and D30 Bishop. E6 GLE is the only larger upward crossing in the closer-input group. E17 Bishop gives 0.99049, 1.00846 and 0.96188 at n = 60, 120 and 180. E26 GLE still fails at n = 60. E38 matches the independent planar value tan(32°) / √5. On D13 both the loft and search changed. Spencer is closer while Janbu is farther away. E45 lacks a silt-clay zone and the full stress-history model. S26 remains sensitive to the assumed foundation and sweep extent.

### Additional comparisons outside the 362 rows

**E42.** The main CSV uses the static table 42.4.1. The [water study](examples/lem3d/stages.csv) separately checks table 42.5.1 at n = 72. Spencer FS for empty conditions is 0.68392 against 0.608. Rapid drawdown gives 0.68019 for B-bar = 1 and 0.64779 for DWW against 0.606. In method order Bishop, Janbu, Spencer and GLE, DWW differs by +21.94%, +16.33%, +6.90% and +13.52%. The R envelopes assume 15 and 35 kPa with zero friction for layers 2 and 3. The water line and materials are approximate.

The transient study uses 36 × 4 × 14 flow divisions, K = 0.1 m/day, Gardner α = 0.12/m, θᵣ = 0.06, θₛ = 0.36 and storage 0.0001/m. These are assumed hydraulic inputs. Reservoir levels were 34, 17 and 0 m on days 1, 2 and 3, then held at zero. Spencer FS reached 0.676 on day 2 and 0.863 on day 20. The published RS3 strength reduction factors are provided only for context.

**D32.** The published center (13, 33, 33) and reported symmetry are difficult to reconcile. The main reconstruction places 45 piles at assumed radial stations, with 12 intersections. Its 7.483 Spencer FS is far above 2.522. The separate [beam study](examples/lem3d/fan.csv) uses the 31 reported movement vectors. At 3.5 m spacing the printed center intersects 6 of those 31 piles. A hypothetical symmetric center (13, 13, 33) intersects 29 with a mean absolute intersection depth error of 0.127 m and gives Spencer 3.461. Neither is validated. The [standalone force study](examples/lem3d/pile_forces.csv) uses tabulated depths and movements. At 200 beam divisions median absolute force differences are 25.43% from Slide3 and 26.43% from RSPile. Only 4 and 3 piles respectively are within 5%. These prescribed-depth forces are independent of the main FS calculation.

**[Probability studies](https://static.rocscience.cloud/assets/verification-and-theory/Slide3/Response-Surface-Verification-Examples.pdf).** The [results](examples/lem3d/probability.csv) use five trial surfaces generated independently for each example, 100/1,000/1,000 evaluation draws and 20/40/70 training draws. The PDF lacks complete input models. The substitute sections use an assumed slope, D18 with the upper rock randomized, and an approximate pit without the ore zone. All 2,100 draws produced results. Agreement between the two Geo techniques does not validate these geometries.

| Study | Published direct PF | Geo direct PF | Published response PF | Geo response PF |
|---|---:|---:|---:|---:|
| 1 · Janbu | 15% | 64% | 18% | 65% |
| 2 · Bishop | 0.3% | 0% | 0.2% | 0% |
| 3 · GLE | 8.4% | 56.8% | 8.6% | 57.2% |

## DeepEX

Six of ten comparisons now fall within 5%, up from four. The median absolute difference decreased from 5.38% to 1.20%.

The [public slope examples](https://www.deepexcavation.com/post/slope-stability-examples) give 2D slice results. Each was run forward and mirrored. The program uses a one-unit-wide cylinder with one transverse row and 360 columns. GLE with a half-sine represents Morgenstern–Price (MP). The examples provide a check of the constant-width limit only. No comparable public finite-width DeepEX 3D LEM suite was identified.

| Example | Method | Published normal / reversed | Geo normal / reversed | Difference normal / reversed |
|---|---|---:|---:|---:|
| [X1 dry](https://www.deepexcavation.com/post/simple-slope-example-no-pore-pressures) | Bishop | 0.978 / 0.994 | 0.98619 / 0.98619 | +0.84 / −0.79% |
| [X2 tension crack](https://www.deepexcavation.com/post/simple-slope-with-tension-crack) | Bishop | 1.618 / 1.614 | 0.57167 / 0.57167 | −64.67 / −64.58% |
| X2 tension crack | MP | 1.555 / 1.536 | 0.57079 / 0.57079 | −63.29 / −62.84% |
| [X3 loaded, wet](https://www.deepexcavation.com/post/slope-stability-example-with-pore-pressures) | Spencer | 0.693 / 0.693 | 0.69711 / 0.70195 | +0.59 / +1.29% |
| [X4 layered](https://www.deepexcavation.com/post/slope-stability-example-non-homogeneous-stratigraphy) | GLE | 1.378 / 1.384 | 1.36864 / 1.36864 | −0.68 / −1.11% |

X2 table C.1 gives c′ = 3 kPa, φ′ = 10° and γ = 20 kN/m³. Its printed formula gives 0.358 m. The drawn zone is 35 − 31.1297 = 3.8703 m. Using that zone depth as a vertical cut instead gives 0.63544 Bishop and 0.63521 GLE. Neither interpretation reproduces the published result. No material parameters were fitted to the target. X3 uses the tabulated piezometric line, the two strip loads and a composite surface following an inclined weak zone. Its normal Spencer result varies from 0.69711 to 0.70823 in the grid study.
