# Lateral pile analysis

The **Lateral Pile (p-y)** panel supports an SPT boring or a manual profile. Select **Manual layers** and **Edit layers, section and group** to use measured data. Enter layer thickness from ground level, total length from pile head, and the exposed length separately. The last soil layer continues to the toe. Groundwater is inherited from the boring by default. Manual profiles default to dry. Select **Depth below grade** and enter zero for water at grade. Enter bulk and saturated weights in pcf. Below water the calculation subtracts 62.4 pcf from the saturated weight, defaulting to the bulk weight if no saturated value is supplied. For already effective weights, select dry and provide the correct k explicitly.

Install the repository requirements, including SciPy for symmetric banded solves and root finding. Run the benchmark tests with `python -m pytest -q tests/test_lateral_pile.py`.

## Inputs and outputs

All Python lengths and displacements are ft unless a field names inches. Forces are lb, moments lb-ft, flexural rigidity lb-ft², stress psf, rotation rad, soil reaction lb/ft, friction angle degrees. Curve depths and load profiles start at the head. Soil layer and groundwater depths start at grade. Compression is positive. Lateral displacement, shear and motion of the soil share a positive direction. The moment convention is M = EI y″. Use a free head with a specified moment, or a fixed head with zero rotation. The toe has zero shear and moment. Use a movement-controlled head instead of specifying shear to obtain the required head force.

```python
from lateral_pile import LateralPileCapacity, LateralPileGroup

p = LateralPileCapacity(1, 40, EI=2e8, phi=35, gamma=120, gwt_depth=5, n_nodes=121)
responses = p.load_deflection([5000, 10000, 15000])
check = p.capacity(30000, service_limit_in=.12, rotation_limit=.01,
                   moment_limit=70000, shear_limit=22000, safety_factor=2)
print(check['limits_lb'], check['governing'], check['allowable_lb'])
group = LateralPileGroup([(p, 3, 1.), (p, 3, .7), (p, 3, .65)])
print(group.solve(lateral_load=50000)['y_head_in'])
```

These are illustrative inputs. Provide applicable project criteria and section capacities at the specified thrust. The panel's **Capacity sweep** uses the shear input as the search maximum. Zero disables an optional criterion. The example above gives approximately 10,040 lb at the movement limit and 19,238 lb at the bending limit. With the illustrative factor 2, bending governs at 9,619 lb.

- `load_deflection` and `capacity` add H times the optional eccentricity in ft to the constant free-head moment. They hold soil motion, distributed loads and thrust constant. Capacity brackets the first observed crossing of each criterion and refines with Brent's method. Increase steps to resolve nonmonotonic response. A numerical stop has no assigned capacity. Check `stop_reason`, `unreached` and the extent of `curve`.
- `service_lb` is the first movement or rotation limit. `ultimate_lb` is the lowest established nominal strength limit among selected bending, shear and applicable soil limits. A missing value means unresolved. `allowable_lb` is the lowest established service or factored strength load within the verified sweep. Strength safety factor defaults to 1. No code factors are inferred. For large second-order effects or changing load combinations evaluate the actual factored load cases separately.
- `plastic_limit(eccentricity)` is a rigid-plastic soil bound. For a free head minimize Σ wᵢ pᵢ,max |zᵢ − a| / |a + e| over nodal pivot depths a and pure translation. For fixed rotation only translation is admissible. The bound does not include pile yield or practical displacement limits. It is unavailable with thrust, distributed loads, imposed movements, cyclic or softening curves, or uncapped elastic soil. Constant applied moments are excluded from the sweep bound. Do not use this bound by itself as a design load.

## Layer properties

Pass dictionaries in `layers`, each with `thickness`, `model`, and the relevant properties. A single uniform layer can also use constructor parameters including `cohesion`. With no model, φ below 1° selects soft clay, otherwise API sand.

| Model | Required or optional parameters |
|---|---|
| api_sand, reese_sand | φ as `phi`, optional `k_py` in lb/in³. API uses tanh. Reese uses the initial ray, power branch and linear approach to the plateau. |
| soft_clay | Matlock with undrained `c` or `c_u`, `epsilon50` and global J (default 0.5). |
| stiff_clay, modified_stiff_clay | Welch–Reese dry clay, same clay inputs, optional average strength `ca`. Modified requires `k_py` to cap initial stiffness. |
| wet_stiff_clay | Reese submerged clay, same inputs plus `k_py`, static descending branch and residual. |
| elastic | `ks` in lb/ft² plus `ks_gradient` in lb/ft³ times depth. Include width in the constant where applicable. |
| custom | `py` as increasing [movement ft, p lb/ft] pairs from [0,0]. Interpolate linearly, hold final ordinate. |
| liquefied | Rollins liquefied sand, diameter at least 0.3 m. Diameter correction capped at 2.6 m. Reference curve capped at 15 kN/m or 150 mm before diameter correction. |

For `loading='cyclic'` the sand coefficients or Matlock backbone change. This is an envelope calculation. No hysteresis, cycle counting or pore-pressure evolution is modeled. Stiff clay requires a custom cyclic curve. Elastic, custom and liquefied curves use their specified law unchanged. Reese chart coefficients are interpolated approximations. Default k interpolates typical loose, medium and dense values over 28–32° and 35–39°. Specify measured k when possible.

The SPT path uses existing soil code correlations, preferentially N160, then N60 or field N. Codes 1–6 refer to granular and silty materials and do not supply undrained clay tests. Explicit `lateral_layers` on a boring supersede correlations. Screening rejects counts outside 0–50 or inferred angles above 50°. These are software guardrails, not a validated site-specific correlation. Check the layer inputs in the results. Unit-weight boundaries subdivide the source profile.

## Additional controls

- Use `georgiadis=True` to equate integrated ultimate resistance at each contact using homogeneous layer curves and 256 midpoint intervals. Water is evaluated at the virtual depth in each homogeneous profile. Use finite strength curves. Compare with actual depths where equivalent depths may not represent the field profile.
- `soil_movement` and `distributed_load` accept a scalar, nodal array, function of head depth, or [depth, value] pairs with linear interpolation and constant tails. The latter uses lb/ft. Use a callable for a step. Spring movement is pile deflection minus soil movement. Check node spacing and boundary alignment for abrupt profiles, especially peak shear near slip surfaces.
- `moment_curvature` accepts increasing [curvature 1/ft, moment lb-ft] pairs starting at zero, mirrored for negative curvature. It overrides EI. Use a section analysis at the given thrust. The solver rejects results beyond the supplied curve and checks positive tangent stiffness. This does not generate a reinforced-concrete interaction diagram.
- The dialog uses space-separated comma pairs, such as `0,0 0.01,300 0.2,1800` for a custom spring or `3,1 3,0.7 3,0.65` for three rows. Each group row uses count and p-multiplier. The Python group also allows a different zero-shear template for each row. Each pile translates with the common cap, with pinned or restrained heads. The total equals the sum of the resulting head forces. Use calibrated project multipliers. No automatic spacing factors, cap rotation, 3D torsion or axial redistribution are included.

## Numerical checks and references

The solver uses a symmetric five-diagonal finite difference system with curvature energy, second-order geometric stiffness, trapezoidal spring forces and secant updates. Very small relative movements use the same linear continuation through 1e−12 ft for solution and reporting. Force, moment, local section equilibrium, spring consistency, convergence and tangent stability are checked. Invalid responses raise `LateralAnalysisError`. Inspect the signed residuals and refine the mesh. These calculations apply to small slopes and a stable equilibrium branch.

The regression cases cover [RSPile 005](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/Verification-005.pdf), [RSPile 006](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/Verification-006.pdf), and [LPILE 2026](https://www.ensoftinc.com/products/lpile/doc/LPile%202026%20User%20Manual.pdf) Examples 13, 25 and the moment identity of 26. See the [RSPile lateral theory manual](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/RSPile-Laterally-Loaded-Piles-Theory-Manual.pdf), §§5.1–5.4, 5.7–5.8, 5.10 and 6 for spring equations, digitized charts and equivalent depths. The [RSPile group manual](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/RSPile-2018-Group-Verification.pdf) gives the illustrative row multipliers in Table 1-4.
