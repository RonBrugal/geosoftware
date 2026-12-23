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

Clear the advanced inputs with `{}`. For a specified noncircular base, remove the three search constraints and add `"path": [[0,0],[12,1],[28,8],[42,20]]`. The panel evaluates that path once. Use the Python API below for multiple seeds and refinement. The text menu provides basic inputs.

## Coordinates, materials and forces

* Use feet, pcf, psf and lb/ft in the panel. The solver accepts any consistent units. Supply `gamma_w=9.81` for kN and m. The default is 62.4 pcf. All forces act per unit width.
* Set the toe at (0, 0), with x increasing uphill and y up. Profiles have strictly increasing x. With custom ground, set compatible H and slope angle for search scaling. Set explicit `xc_range` and `yc_range` for offsets, benches and deep failures. Use finite ground to bound a section. The default has level extensions.
* List layers from top to bottom with a horizontal `bottom_elev` or piecewise `boundary`. The last material continues downward. Use the depth limit to prevent a search below the modeled base. The material at a base midpoint supplies its shear strength. A nonnegative `c_gradient` increases cohesion per length below `c_datum` (default 0). Supply saturated unit weights per layer. Slice weights integrate vertical intervals at each midpoint.
* Water lines and material boundaries extend horizontally beyond their end coordinates. Water pressure is unit weight of water times vertical head, clamped at zero. Optional `inclined_water` multiplies head by the squared cosine of the local line angle. In Python `ru` overrides hydrostatic pressure with ru times soil weight divided by slice width. A water line still controls saturated weight.
* **Pressure samples** uses `pressure_points` as triples of x, y and pressure. Use independent, noncollinear data. The default `pressure_interpolation` is `"thin_plate"` and extrapolates outside the samples. With `"linear"`, a base midpoint outside the convex hull invalidates the trial. Suction is ignored. Supply bulk weights consistent with the grid since samples do not define a saturation surface.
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
* This is a 2D static or pseudo-static limit equilibrium model. It has no coupled seepage, external pond pressure, staged rapid drawdown, probability analysis, Newmark displacement prediction or automatic support design. Use independent engineering checks before design.

Run `python -m pytest -q`. The regression suite includes [Slide2](https://static.rocscience.cloud/assets/verification-and-theory/Slide2/Slide_SlopeStabilityVerification.pdf) Problems 1, 21, 44 and 78, analytical planes, external equilibrium, loading and search constraints. See also the [Seequent verification manual](https://files.seequent.com/GeoStudio/Manuals/Slope%20Stability%20Verification%20Manual.pdf).
