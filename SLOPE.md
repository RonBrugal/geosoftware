# Slope stability

Use **Slope Stability** in the desktop app. Choose a method, set the slope height and face angle from horizontal, and select a water condition. **Dry** and **Depth at 0 ft** have different meanings. The latter places water at grade. Set the water condition to **Water line** to try the following example with Spencer, a 20 ft slope and a 30° face. Paste the JSON into **Profile, layers, loads and slip paths**.

```json
{
  "ground": [[-20,0],[0,0],[34.64,20],[70,20]],
  "water_line": [[0,0],[35,10],[70,10]],
  "layers": [
    {"boundary":[[0,0],[40,4]],"gamma":120,"gamma_sat":125,"c":300,"phi":30},
    {"bottom_elev":-20,"gamma":125,"c":450,"phi":22}
  ],
  "surcharges": [[37,49,200]],
  "entry_range": [-20,2],
  "exit_range": [34.64,65],
  "max_depth_below_toe": 15
}
```

Clear the advanced inputs with `{}`. For a specified noncircular base, remove the three search constraints and add `"path": [[0,0],[12,1],[28,8],[42,20]]`. The panel evaluates that path once. Use the noncircular search below to compare multiple seeds and refine their vertices. The text menu provides basic inputs.

## Coordinates, materials and forces

* Use feet, pcf, psf and lb/ft in the panel. The solver accepts any consistent units. Supply `gamma_w=9.81` for kN and m. The default is 62.4 pcf. All forces act per unit width.
* Set the toe at (0, 0), with x increasing uphill and y up. Profiles have strictly increasing x. With custom ground, set compatible H and slope angle for search scaling. Set explicit `xc_range` and `yc_range` for offsets, benches and deep failures. Use finite ground to bound a section. The default has level extensions.
* List layers from top to bottom with a horizontal `bottom_elev` or piecewise `boundary`. The last material continues downward. Use the depth limit to prevent a search below the modeled base. The material at a base midpoint supplies its shear strength. A nonnegative `c_gradient` increases cohesion per length below `c_datum` (default 0). Supply saturated unit weights per layer. Slice weights integrate vertical intervals at each midpoint.
* Water lines and material boundaries extend horizontally beyond their end coordinates. Water pressure is unit weight of water times vertical head, clamped at zero. Optional `inclined_water` multiplies head by the squared cosine of the local line angle. In Python `ru` overrides hydrostatic pressure with ru times soil weight divided by slice width. A water line still controls saturated weight.
* **Pressure samples** uses `pressure_points` as triples of x, y and pressure. Use independent, noncollinear data. The default `pressure_interpolation` is `"thin_plate"` and extrapolates outside the samples. With `"linear"`, a base midpoint outside the convex hull invalidates the trial. Suction is ignored unless the layer supplies a suction angle via `phi_b`. Supply bulk weights consistent with the grid since samples do not define a saturation surface.
* Surcharges are downward pressures over horizontal intervals given as [left, right, pressure] or [left, right, pressure at left, pressure at right]. Positive kh acts downhill and positive kv acts upward on soil weight. The horizontal inertia acts at midheight. The vertical crack ends the upper side of the mass. Its water depth is measured from its base and cannot exceed crack depth.
* `reinforcement` contains [x, y, force, angle] for each prescribed force. Positive angles point down from positive x in degrees. Only forces applied within the sliding mass contribute. The plotted arrows indicate directions. Verify bond, pullout, structural strength, mobilization and actual intersection separately.

## Calculation and review

```python
from slope_stability import SpencerMethod
model = SpencerMethod(20, 30, cohesion=300, num_slices=80)
search = model.search_critical_circle(entry_range=(-15, 2), exit_range=(35, 65))
circle = model.analyze_circle(15, 45, 50)
path = [(0, 0), (12, 1), (28, 8), (42, 20)]
trial = model.analyze_surface(path)
local = model.refine_surface(path, move_ends=False, iterations=300)
ranking = model.search_surfaces([path, [(0, 0), (20, 2), (42, 20)]])
```

* Entry is the lower x contact and exit the upper x contact. A single entry coordinate such as (0, 0) forces toe passage. `min_depth` tests the greatest sampled vertical slice height. `max_depth_below_toe` tests the actual arc relative to elevation zero. Circular search adds face arcs and local refinement to the grid. Widen ranges, refine slices, inspect critical geometry and try alternative mechanisms. Local optimization can stop at the iteration limit. Inspect `refinement_converged` separately from equilibrium. No global minimum guarantee is provided.
* Ordinary and simplified Bishop require circles. For Ordinary, `ordinary_pressure="base"` subtracts u times base length from the projected normal load. The `"vertical"` option projects the vertical resultant u times slice width. The latter gives a closer match to Slide2 Problem 21 case 2. Friction is zero under negative effective normal force. Cohesion remains active. Review tensile forces and the line of thrust independently.
* Janbu defaults to corrected. Set `janbu_corrected=False` for the raw force solution. The factor uses base sag divided by chord length. The correction changes the reported safety factor after solving raw equilibrium. Modified Swedish assumes a constant interslice inclination, defaulting to the slope angle. For M–P choose `force_function` as `"half-sine"`, `"constant"` or a piecewise function of horizontal distance normalized from 0 to 1.
* Bishop checks moment equilibrium. Simplified Janbu and Modified Swedish check horizontal force. Spencer and M–P require both. Residuals are normalized by the sum of vertical loads and absolute horizontal loads, with moment additionally divided by the larger of span and radius. Invalid solutions have no FS. The search excludes failed roots and normalized residuals above 1e-7. A closed solution can still imply tensile interslice forces, an unrealistic mechanism or invalid search bounds.
* This is a 2D limit equilibrium model. The extensions below require independent engineering checks. Review tension warnings, trial rejections, failure geometry, sign conventions, and sensitivity to discretization before interpreting a result.

Run `python -m pytest -q`. The regression suite includes [Slide2](https://static.rocscience.cloud/assets/verification-and-theory/Slide2/Slide_SlopeStabilityVerification.pdf) Problems 1, 21, 44 and 78, analytical planes, external equilibrium, loading and search constraints. See also the [Seequent verification manual](https://files.seequent.com/GeoStudio/Manuals/Slope%20Stability%20Verification%20Manual.pdf).

## External water and reinforcement

The advanced JSON settings and the Python constructor both accept `ponds` and `supports`. The water line drives pore pressure and saturated weight. Each pond entry [left, right, level] adds the external hydrostatic load on the submerged part of the ground. Include both when needed. Adjacent ponds must have disjoint interiors. Avoid double counting water by applying submerged weights with these forces.

For example, in the desktop app choose Bishop, H = 20 ft, a 45° face, and Water line.

```json
{
  "water_line": [[-10, 4], [40, 4]],
  "ponds": [[-10, 20, 4]],
  "supports": [
    {"x": 10, "y": 10, "length": 30, "angle": 10, "capacity": 18000,
     "free": 6, "bond": 1200, "spacing": 4, "mode": "passive"}
  ]
}
```

* Define the head at (x,y). The support runs toward increasing x, with positive angle downward. Set angle to 90 and force_angle to 0 for horizontal resistance from a vertical pile. Forces act at the slip intersection. Specify capacity per member and spacing out of plane. A member that misses the base or has no stable embedment gives no resistance. Check the number of intersections.
* Active force acts at its full calculated value. Passive force enters equilibrium divided by FS. Use Bishop or a force method for passive supports. The returned `support_results` include governing limits before FS scaling. In each result, `limits` are per member and `force` is per unit width.
* `bond` is force per unit bonded length. `free` excludes a length from the head. For geosynthetics, `friction` is the interface coefficient and `adhesion` is stress. Both faces contribute using 16 midpoints and effective overburden. `facing` limits the connection plus available moving-side bond or interface resistance. Omit it for an unlimited connection. Set zero for an unanchored end.
* Additional limits include `shear`, `moment` divided by `lever`, and the product of `stiffness` and prescribed `displacement`. These are force limits. No coupled bending, displacement compatibility or pile group interaction is solved.
* A horizontal helical anchor can include `"helix": {"plates":[3,4,5],"diameter":0.2,"shaft":0.1,"c":15,"phi":35,"effective_stress":90,"head":80}`. Distances are along the anchor from its head. The equal-diameter, uniform-stress calculation checks shallow, cylindrical and individual bearing on both sides, plus tensile capacity. The head resistance here is per anchor.
* A vertical continuous wall can include `"wall_pressure":[[0,0],[1,125]]` for a triangular horizontal pressure from head to tip. Use spacing 1. The portion above the cut is integrated to its centroid. Supply a structural capacity per width. Use `slope_mechanics.wall_thrust` to report the uncapped force and depth below the head.

## Strength envelopes

Each material still needs gamma, phi and a lower boundary. A power envelope `"power":[a,b,c0,shift]` overrides c and phi with shear stress c0 + a (max(0, effective normal stress) + shift)^b. Use consistent stress units for a. Exponent b lies in (0, 1]. The implicit equilibrium solution uses a positive-stiffness branch. Check behavior near zero normal stress.

Alternatively, `"directional":[[-30,163,39],[-5,10,35],[5,10,35],[30,163,39]]` gives signed base angle, cohesion and friction angle. The end values extend outside the table. With `"dip_profile":[[0,40],[30,20]]` angles are relative to local bedding. Dip changes in steps at each x. Interpolation is linear in c and angle by default. Set `"directional_interpolation":"strength"` to interpolate tan(phi). The table overrides the cohesion gradient.

## Python analyses

```python
from slope_stability import BishopSimplifiedMethod
from slope_water import rapid_drawdown
from slope_analysis import critical_acceleration, newmark, multimodal, reliability

slope = BishopSimplifiedMethod(100, 18.435, gamma=124.8, cohesion=312,
    phi=30, num_slices=50, ground=[(0,0),(300,100),(373,100)])
arc = (87.28, 319.953, 318.831)
stages = rapid_drawdown(slope, arc, 100, 0, method="b_bar")
modes = multimodal(slope, limit=3, separation=20, max_depth_below_toe=0)
ky = critical_acceleration(slope, arc)
motion = newmark([0.0, 0.5, -0.3, 0.0], 0.02, ky, g=32.174)

def factor(c):
    return BishopSimplifiedMethod(40, 26.565, phi=20, cohesion=c).analyze_circle(20,70,80)["FS"]

sample = reliability(factor, {"c":{"mean":600,"sd":100,"bounds":[0,1200]}},
                     samples=1000, seed=36)
```

* Use `rapid_drawdown` on a fixed circle without other water settings or capacity-based supports. The horizontal pool covers the modeled face. Initial saturated weights are held fixed. B-bar reduces the initial pore pressure by the local loss of external water pressure times `b_bar`. The two-stage option uses the R envelope directly. The three-stage option uses the Duncan–Wright–Wong procedure described below.
* `multimodal` seeds separate local circle searches and groups candidates by distance in entry, exit and lowest circle elevation. Different candidates can be part of the same failure mechanism. Inspect `refinement_converged`. A small residual proves equilibrium only.
* `critical_acceleration` brackets FS = 1 by varying horizontal acceleration on one circle. Zero denotes failure at rest or incipient sliding. The one-way rigid Newmark model uses piecewise constant intervals, downhill acceleration in g and time in seconds. The default acceleration of gravity gives metres. If velocity remains positive, provide the remaining record and any desired deceleration interval. No site response or flexible sliding mass model is included.
* `reliability` accepts normal, lognormal and uniform marginals using mean and standard deviation. Normal bounds truncate the parent distribution. Optional correlation is on latent Gaussian values in dictionary order. For a vector of FS values the minimum governs, and any unsolved value rejects the entire realization. Review valid and rejected counts. Pf is the fraction below one among solved draws, with a 95% Wilson interval for sampling uncertainty. Beta uses (mean FS − 1)/SD. Log beta uses mean and SD of log FS. Probability-derived beta uses the inverse normal CDF. Spatial correlation and random-field generation must be supplied separately.

### Darcy groundwater

```python
from slope_water import DarcyMesh
mesh = DarcyMesh([[0,0],[1,0],[1,1],[0,1]], [[0,1,2],[0,2,3]], kx=1e-6)
flow = mesh.solve({0:2, 3:2, 1:1, 2:1})
pressure = mesh.pressures(flow["head"], gamma_w=9.81)
```

For an actual slope, cover the entire section with counterclockwise triangles and assign the returned callable to `model.pressure_field` on an otherwise dry model. Prescribe total heads by node and use consistent bulk weights. Unspecified edges are impermeable unless loaded by nodal rates. Conductivity can be set per cell in the horizontal and vertical directions. Transient backward Euler steps need storage and previous heads with a positive time step. Check head and flux convergence under mesh refinement and reaction balance. DarcyMesh assumes saturated conductivity. For a moving water table use RichardsMesh below. Use `signed=True` and a layer `phi_b` only when a defensible suction field is available. Negative pressure then contributes apparent cohesion equal to suction times tan(phi_b).

### Unsaturated seepage

Select **Richards seepage** and paste the following advanced inputs for a small example with Spencer, a 20 ft slope, 30° face and no crest crack. The two triangles here demonstrate the input format. Use a conforming mesh with much smaller elements for analysis.

```json
{
  "path": [[0,0],[12,1],[28,8],[42,20]],
  "seepage": {
    "mesh": {
      "nodes": [[-10,-10],[60,-10],[60,25],[-10,25]],
      "triangles": [[0,1,2],[0,2,3]],
      "kx": 0.5, "storage": 0.00001
    },
    "curves": [{"kind":"vg","alpha":0.3,"n":2,"theta_r":0.05,"theta_s":0.4}],
    "steps": [
      {"heads":[[0,0],[3,0],[1,10]]},
      {"heads":[[0,0],[3,0],[1,6]],"dt":1}
    ]
  }
}
```

The panel uses the last step for stability and draws the zero-pressure contour. The water settings control pore pressure. Supply appropriate soil weights and external pond forces separately. Use Python for larger meshes, since the panel solves on the UI thread.

```python
from slope_seepage import RichardsMesh, VanGenuchten
mesh = RichardsMesh([[0,0],[1,0],[1,1],[0,1]], [[0,1,2],[0,2,3]],
                    1e-6, VanGenuchten(0.64,4.65,0.05,0.4), storage=1e-5)
steady = mesh.solve({0:1,3:1,1:0.2}, seepage=[2])
next_step = mesh.solve({0:0.8,3:0.8,1:0.2}, seepage=[2],
                       previous=steady["head"], dt=3600)
pressure = mesh.pressures(next_step["head"], gamma_w=9.81, signed=True)
```

* Use consistent length and time units. Heads are elevations plus pressure heads. Positive nodal sources inject volume per time per unit width. Integrate an edge flux over its length and split it between end nodes. Set at least one prescribed head. Unloaded free edges are sealed. Candidate seepage nodes can discharge at zero pressure or stay closed under suction. Keep them separate from prescribed heads.
* Use scalar or cellwise saturated `kx` and `ky`. Supply a single law or a sequence with zero-based `material` indices by cell. The available laws are `VanGenuchten` with Mualem conductivity, m = 1 − 1/n and default pore connectivity 0.5, exponential `Gardner`, and `Tabulated(suction, relative_k, theta)`. In the panel use `vg`, `gardner` and `table`. Alpha is inverse length. Suction is positive pressure-head magnitude starting at zero. Divide suction stresses by water unit weight. Relative conductivity interpolates logarithmically and water content linearly. Table ends are held constant. A missing water-content table permits steady flow only.
* Linear triangles use conductivity at centroid pressure. Backward Euler with modified Picard iterations conserves lumped changes of water content. Specific storage adds compression per length across all heads by default. Use `saturated_storage_only=True` to apply that term only above zero pressure. Each step specifies its complete boundary conditions. Start transient steps from previous total heads. In the panel supply an initial steady step or an `initial` vector.
* Inspect `flux` per cell, `reactions` at constrained nodes (positive inward), `storage_rate`, `balance` (net inflow less storage rate), `residual_l1`, `iterations` and `seepage_nodes`. The head correction must fall below `tol` in length units and the summed free-node flow residual must pass a relative check with a roundoff allowance. ArithmeticError means no accepted solution. For sharp curves reduce `relaxation` and increase `max_iter`, refine the mesh or reduce the time step. Check sensitivity and mass balance independently. There is no hysteresis, deformation feedback, automatic rainfall runoff model or adaptive spatial mesh.

### Duncan–Wright–Wong rapid drawdown

Select **Rapid drawdown** with Bishop, 110 ft height, 20° nominal angle, 135 pcf, zero cohesion, 30° friction and 100 slices. These inputs reproduce the USACE EM 1110-2-1902 Appendix G section with uniform slice widths.

```json
{
  "ground":[[0,0],[222,74],[312,110],[400,110]],
  "drawdown":{"circle":[169.5,210,210],"initial":103,"final":24,
              "method":"three_stage","r_envelope":[1200,16]}
}
```

For each slowly draining Mohr–Coulomb layer give the consolidated-undrained total strength envelope `r_envelope=[cR,phiR]` globally or by layer. Mark freely draining layers with `drained=true`. Assign drainage by material, including above the pool. The high-pool solution supplies effective normal stress and mobilized shear. Equations G-7 through G-12 interpolate between isotropically consolidated undrained strength and drained failure strength using Kc and Kf. The second stage applies that undrained strength after unloading. The third compares it to drained resistance evaluated using the second-stage total normal stress and final water pressure, then resolves equilibrium with the governing parameters.

Inspect `result["third"]["slices"][i]["stress_path"]` for the stress ratios, endpoints, interpolation fraction and governing condition on each poorly drained base. Compression is positive. An undefined ratio due to a noncompressive principal stress uses the lower endpoint and raises a warning. A ratio beyond failure is limited to the failure endpoint and flagged. Review tensile forces, warning slices and all three stage results before interpreting FS. A single call to rapid_drawdown follows one circle. The stage search below compares multiple complete histories.

In Python pass nonnegative pressure callables via `initial_pressure` and `final_pressure` to replace hydrostatic base pressures. Use `mesh.pressures(head, gamma_w)` for these. Initial weights still follow the high pool. External reservoir loads follow the given levels. The method assumes fixed geometry and does not simulate coupled stress–flow deformation.

### Noncircular modes

Select Spencer, Janbu, Morgenstern–Price or Modified Swedish. Try **Dry** with a 20 ft slope, 30° face, 100 psf cohesion and these advanced inputs.

```json
{
  "noncircular": {
    "entry_range":[-15,2], "exit_range":[35,65], "floor":-14,
    "paths":[[[0,0],[12,1],[28,8],[42,20]]],
    "vertices":5, "samples":60, "iterations":150,
    "limit":3, "separation":6, "seed":42
  }
}
```

In Python use `slope_analysis.noncircular_multimodal(model, **options)`. Supply known mechanisms and weak-layer paths in `paths`, including seeds made by `polyline_seed(model, solved_circle, vertices=9)`. A Latin hypercube generates additional daylight points, depth, skew and knot positions. Set `samples=0` for supplied seeds alone. The search refines up to twice the mode limit independently with Nelder–Mead, then rechecks separation by endpoint distances and RMS elevation differences over normalized span. It retains superior input paths. Optional controls include `convex` for nondecreasing segment inclination, `max_angle` in degrees, `min_width` per segment and `min_depth` measured at slice midpoints.

Check `critical`, `modes`, `rejected`, `seed_FS` and `refinement_converged`. A result may be a retained seed or the best feasible point at the iteration limit. Tensile effective normals and interslice forces are screened out by default. Use `allow_tension=True` only to diagnose excluded mechanisms. Rejecting these paths can increase the apparent minimum considerably. Examine potential cracking, vary the geometry and repeat with independent seeds. Mode spacing does not establish independent failure mechanisms or guarantee a global minimum.

### Flow units, adaptive time steps and calibration

Use `section_discharge(flow, nodes, model_time="s", report_time="min")` from `slope_seepage` for signed discharge at fixed-head and seepage nodes. Positive means outward. Select one control boundary and include each node once. The result is per unit width unless a positive `width` is supplied. Use the time unit of the entered conductivity for `model_time`. Time options are `s`, `min`, `h` and `day`. Length units stay unchanged. Applied nodal sources are accounted for separately in the balance.

```python
from slope_seepage import Gardner, RichardsMesh, section_discharge
section = RichardsMesh([[0,0],[1,0],[1,1],[0,1]], [[0,1,2],[0,2,3]],
                        1e-6, Gardner(1.0,0.05,0.4))
a = section.solve({0:1, 3:1, 1:0.2}, seepage=[2])
b = section.advance(a["head"], 3600, {"heads":{0:0.8, 3:0.8, 1:0.2},
                    "seepage":[2]}, head_error=0.001)
q = section_discharge(b, [1,2], model_time="s", report_time="min")
```

For the desktop panel, add `"head_error":0.001` to a transient step. This compares a full backward Euler step with two half steps and accepts the half-step results if the maximum head difference is within the specified length tolerance. Failed nonlinear solves also trigger subdivision. The default limit is ten halvings. Exceeding the limit raises an error. Check `substeps`, total `storage_change` and integrated `volume_error`. Flux, reactions and balance are instantaneous values at the final substep. A Python boundary function may return a new dictionary at each elapsed time. End an interval at every discontinuous boundary change.

In Python, `fit_hydraulics(predict, measured, initial, bounds, uncertainty=1.)` takes a forward solver callback that maps a positive parameter vector to observations in measured order. Give finite lower and upper parameter arrays. The objective is the sum of squared residuals divided by squared observation uncertainties. Inspect convergence, Jacobian rank and condition number, and `at_bound`. Keep validation times separate. A fitted laboratory or field model still needs independent validation.

### Stage-specific drawdown search

In the panel's Rapid drawdown example, replace the single circle with a grid or list of circles. Supply the following as the value of the `drawdown` key.

```
{"initial":103, "final":24, "r_envelope":[1200,16],
 "circles":[[169.5,210,210]], "crack_depths":[5.5,11],
 "grid":{"xc_range":[110,230],"yc_range":[130,290],"n_centers":4,
         "n_radii":4,"min_depth":11,"max_depth_below_toe":0},
 "iterations":16}
```

In Python use `slope_water.search_drawdown(model, **options)`. When no grid is specified, explicit circles alone seed the search. With neither, the normal high-pool circle grid supplies candidates. The high-pool grid selects connected uphill spans with solvable initial equilibrium. Refinement checks the allowed geometry and replays each circle through all stages. Use `iterations=0` to evaluate only the seeds. The governing final circle and its complete history appear under `critical` and `stages`. Each `critical_by_stage` entry retains its own circle, crack depth, history, factor and refinement status. Never propagate consolidation stresses between different circles.

Trial crack depths supplement the model's starting depth. Use only geologically justified depths. Pool pressure acts on the vertical crack up to the waterline, including excess head when submerged. The water level follows the reservoir immediately. Entrapped water needs a separate model. The search excludes stress warnings by default, including undefined DWW ratios. Earlier stages of a rejected trial may still govern earlier-stage minima. A low FS on an excluded path warrants investigation. `allow_tension=True` retains flagged paths for diagnosis. Compare fixed-surface results, bounds, grids and slice counts. The minimum can increase sharply after screening.

### Cracking and bedding in noncircular searches

The `noncircular` options also accept the following controls.

* `crack_depths` adds candidate depths at the right endpoint, rebuilding the final segment and recalculating geometry and forces for each. Keep prescribed water depth below each crack depth. Review the selected depth and critical path. Cracks are hypotheses, not predicted fractures.
* `bedding` provides a guide with `profile_points` and lists of `entries`, `exits`, `starts`, `ends` and optional vertical `offsets`. For each ordered combination the trial follows the mapped seam from start to end, preserving intermediate corners. Use separate material boundaries and directional strength parameters for the physical bedding. Refinement can leave the guide.
* `resolve_layers=true` splits the polyline at material crossings and dip changes. `confirm_slices` specifies a larger nominal count. Both meshes must pass the selected checks. The finer FS ranks paths and `coarse_FS` records the first result. Recheck the winning path at another density.
* `check_crest=true` checks the limiting shear demand at zero side traction directly at a dry, static, unloaded Mohr–Coulomb crack. A negative margin implies tensile force close to the face. This check excludes pore fields, surface loads, inertia and support forces. Unsupported conditions raise an error.
* `refinement="pattern"` polls both coordinate directions, halving the step after a sweep with no improvement. The stopping resolution is 0.0005 times the model height. One iteration is a complete sweep. A false convergence flag means that the iteration limit was reached or an unrefined seed was retained. The default remains Nelder–Mead.

### Additional verification controls

* In the slope panel, Corps 1 and 2 and Lowe–Karafiath use prescribed interslice thrust inclinations. Sarma in the panel uses vertical slices. For inclined wedge faces use `slope_wedges.sarma(wedges, sides)` in Python. Supply angles, shear directions, strengths and integrated water forces as specified in its docstring. Check tensile contacts. The solver does not optimize interface angles.
* For Ordinary compare `FS_other_pressure` on the same circle before changing the pressure convention. The minimum under the other convention requires a new search. With scattered pressure samples set `pressure_extrapolation="reject"` to prevent spline evaluation outside the sample hull. The default warns.
* For noncircular searches try `noncircular_multimodal(model, track_layers=True, swarm_steps=15, particles=20, **bounds)` with entry and exit ranges. This adds layer guides and particle swarm exploration. Compare multiple seeds, crack depths, refinement flags and finer slices. For drawdown try `search_drawdown(model, starts=3, **options)`. Inspect `lowest_excluded` in both searches. A higher screened minimum can hide a plausible failure mechanism. Resolve stress warnings before design use.
* A layer can include `"hoek_brown":{"sci":10000,"gsi":45,"mi":10,"disturbance":0.2}` with intact strength in model stress units. Keep the standard layer fields. Optional `"joints":[[20,5,2,18]]` specifies dip, angular half-width, cohesion and friction angle. Angles are degrees. Check the weakest applicable plane against the intact envelope.
* A vertical pile can use `ito_diameter` with larger center spacing, angle 90, mode passive and a structural capacity per pile. Use consistent units. Inspect the intersection and governing force. The critical surface may bypass the pile. For prescribed movement, `series_stiffness` lists spring constants in force per length and `displacement` is in length units. The optional `py_interaction` object supplies movement in ft, moment_limit in lb-ft, shear_limit in lb and a pile dictionary for LateralPileCapacity. Use ft and lb throughout that model. The interaction assumes prescribed movement above the slip surface without feedback from global deformation.
* In slope_analysis, `reliability(..., latin=True)` uses stratified sampling. Map `spatial_field` samples into the model explicitly. Check `response_surface` predictions against direct evaluations near FS = 1 and review holdout errors. A fixed bank of slip surfaces can miss a different governing mechanism.
* `sliding_history(acceleration, dt, ky, reverse=None, period=None)` takes interval accelerations in g, times in seconds and dimensionless yield coefficients. Use a positive reverse threshold for two-way motion. An optional oscillator is linear and decoupled. Default displacement units are m. Use `seismic_envelope` to compare supplied circles and paths. Inspect failed roots.
* For benchmark reporting, `comparison_status(reference, computed, error_free=True)` may mark an upward crossing of 1 adequate only after independent error review and only for an absolute difference strictly below 5% of the reference. Omit error_free pending review. This rule never changes computed FS, failure probabilities or design criteria.

See tests/test_slope_extensions.py for executable examples.

### Contact checks and sensitivity studies

These controls are opt-in. Use the advanced JSON dialog or the corresponding Python keyword arguments. Keep geometry, loads, strengths and water pressures in consistent units.

* Set `resolve_contacts` to true in the slope model to insert circular slice boundaries at grade corners, stratum crossings and polygon edges. The final slice count can increase. This is useful at narrow facing blocks and dipping seams. Recheck the result at a higher density.
* Each converged section returns `contact_review`. It identifies zero-based indices of tensile bases and tested internal faces, the fraction of base length in tension, minimum effective normal stress, and whether all tensile bases form a single contiguous group at the crest. The side ratio is total thrust divided by sliding weight. Side screening uses the existing tolerance of 1e-7 of weight. Bishop and Ordinary do not independently establish interslice closure. Inspect the Sarma effective side forces separately. A clean review alone does not establish a physically valid thrust line.
* For a thin seam between two successive layer boundaries, try `"noncircular":{"entry_range":[20,43],"exit_range":[67.5,84],"seam_samples":450,"samples":0,"seed":42,"convex":true,"max_angle":75,"min_width":0.25,"refinement":"pattern","iterations":38,"confirm_slices":160,"mesh_tolerance":0.01,"audit_slices":320}` with 40 initial slices and matching model geometry. Seam coordinates preserve layer corners during the first refinement. The subsequent free search can leave the seam. The relative FS tolerance screens the initial and confirmation meshes. The independent audit repeats the contact checks on the finalists and excludes unstable solutions. Check the review flag, lowest excluded result and refinement status even if a minimum is returned. With `allow_tension` enabled results are diagnostic only.
* For a horizontal sheet, `facing_length` measures the distance along the reinforcement from the starting point on the front of the facing to the start of soil bond. Include this length in the total support length and provide a `facing` force limit. A cut within this length can transmit connection force. Verify that the block can develop it. For a sheet that cannot transmit force through the block, start at the back and omit this option. Compare both where contact is uncertain. Set `include_surcharge` to true for vertical surcharge carried by the overburden in the interface calculation. This assumes no lateral stress spreading.
* With interface friction or adhesion and a facing capacity, `distribute_bond` distributes axial force over the moving-side sheet and facing in proportion to available capacities. It conserves the resultant and moment. The optional anchored-side `pullout_law` has positive `axial_rigidity` (EA in force units), positive `slip_yield` and nonnegative imposed `slip` (both lengths). It solves axial elongation against 64 tributary elastic-perfectly plastic interface springs with a free tip. Input capacities are per support before division by spacing. This is a prescribed displacement model. Global sliding displacement and facing failure are not solved.
* In three-stage drawdown, `iterate_strength` revisits drained versus undrained strength with the updated normal loads until all branches stabilize. A cycling solution fails. If stress ratios are undefined, compare `endpoint="lower"` with the diagnostic `"upper"` sensitivity. Neither endpoint validates a noncompressive stress path. The search flags these paths. For a geologically justified opening, set `crack_limit` and optionally `crack_steps` in a strict drawdown search. A scan brackets the first observed admissible opening at each rejected seed and bisects that interval. Refinement can adjust both depth and circle. Each trial repeats all stages, including water thrust. Narrow admissible intervals may be missed. Check wider bounds, mesh density and the exclusion record.

For strict drawdown searches, specify `audit_slices` greater than the initial slice count. Each governing circle is replayed through its own stage on the finer mesh at unchanged daylight points and crack depth. The relative `mesh_tolerance` defaults to 0.01. A failed equilibrium, stress check or mesh comparison removes that minimum and records the reason under `audit_failures`. The program does not substitute a higher factor after audit failure. Trial counts refer to the initial search.
