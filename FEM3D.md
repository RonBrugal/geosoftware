# Geo Freeware 3D finite elements

[Five 3D developments and the 2D reruns](FEM_FIVE.md)

[Previous 3D FEM comparison](FEM3D_DIAGNOSTICS.md) · [Earlier six studies](FEM3D_SIX.md) · [Prior comparison](FEM3D_REPEAT.md) · [Previous verification](FEM3D_CHECK.md) · [Prior XSLOPE review](FEM3D_REVIEW.md) · [Previous comparison](FEM3D_UPDATE.md)

[Updated 3D verification audit](FEM3D_AUDIT.md) · [Coverage](examples/FEM3D_COVERAGE.csv) · [Measurements](examples/FEM3D_COMPARISON.csv)

For a standalone staged 3D model, jump to the [independent editor](#independent-3d-editor).

## Try a footing

1. Run `main.py` in PyCharm. Edit the site section, materials, water line and current stage. Open **3D FEM** and click **Apply site** to refresh the panel after edits.
2. Check the transverse model width, center and loaded dimensions. The panel uses one enabled footing at grade or converts a strip into a finite patch. Enter the pressure manually if needed. The load acts vertically per horizontal projected area. The section repeats along Y. The sides restrain normal movement and the base is fixed.
3. Start with **Elastic load increment** and quadratic elements. Compare **Flexible pressure** with **Rigid • no rotation** on level grade. The rigid option ties vertical motion across the patch, including under uplift. It allows horizontal motion and cannot model separation.
4. Click **Run**. Drag to rotate the mesh. Select a different contour or the section at the patch center and run again. Deformation scale affects only the plot. **View on model** marks the peak on the site section. Save the analysis inputs separately for reproduction. Project saving does not preserve a complete 3D mesh, input overrides or solver history.
5. Check reaction balance, double the mesh density where possible, and expand the side and bottom distances independently. Repeat until the engineering quantity of interest stabilizes. The desktop panel caps quadratic meshes at 2,900 tetrahedra and linear meshes at 18,000. Sparse direct factorization may still consume substantial memory.

For the bundled Terrace study the default 10 ft square at 350 psf gives 35.000 kip applied, 35.000 kip reaction and 0.11104 in peak settlement at X = 72 ft and Y = 0 ft on 2,304 quadratic tetrahedra. This is a workflow check on a coarse mesh.

| Calculation | Interpretation |
|---|---|
| Elastic load increment | Drained movement from the surface load alone |
| Gravity + patch | Total elastic movement from an unstressed state with self-weight and hydrostatic pore pressure |
| Mohr–Coulomb after gravity | Incremental movement relative to gravity equilibrium, final effective stress and cumulative yield indicators |
| Saturated consolidation | Elastic response to a step load over the specified days, initially zero excess pressure, saturated throughout, top drained and remaining surfaces sealed. Requires flexible loading and quadratic elements |

The desktop uses ft, psf, pcf and days, converts E from ksf and reports displacement in inches. Material assignments follow the section mesh. Inspect thin polygons and sloping boundaries for loss of detail. The selected stage supplies geometry and properties. Embedment, other structures and prior stage history are excluded.

## Solver

`fem3d_mesh.py` accepts arbitrary conforming tetrahedral corner connectivity, structured boxes and swept triangular sections. Shared edge nodes give straight-sided ten-node elements with four symmetric integration points. Four-node elements have constant strain and one integration point. Quadratic face tractions use consistent integrated shape functions. The solver has three independent displacement components at every mechanical node. Use consistent units, Z upward, tensile stress positive and compressive water pressure positive. Component order is xx, yy, zz, xy, yz, zx with engineering shear strains.

```python
import numpy as np
from fem3d import Mesh, Solid

m = Mesh.box([0, 1], [0, 1], [0, 1])
x, y, z = m.xyz.T
fixed = np.column_stack((x == 0, y >= 0, z == 0))
top = (m.vertices[m.faces, 2] == 1).all(axis=1)
force = m.traction(top, [0, 0, -1])
soil = Solid(m, E=1000, nu=0.25)
r = soil.solve(force, fixed)
print(-1000 * r.displacement[z == 1, 2].mean())  # 0.9375 mm
```

- Static equilibrium uses small strains, sparse assembly and incremental Newton iterations. Supply scalar or per-cell properties. Set `strength={"phi":30, "c":1, "dilation":0, "tension":0}` for Mohr–Coulomb or `strength={"model":"hb", "ucs":25, "mi":8, "gsi":45, "disturbance":0}` for generalized Hoek–Brown. The stress update operates in principal axes with a rotated tangent. Total stress equals effective stress minus Biot coefficient times pressure on the diagonal.
- Use `solve(..., previous=r, active=mask, steps=10)` for phases on the same mesh. Supply absolute force and prescribed displacement targets every phase, including `soil.gravity(mask)` where needed. Inactive cells lose stress. Newly activated cells start stress-free. Specify pore pressure at corners. The result stores effective stress and pressure at integration points. Bonded bars use pairs of mechanical node IDs and axial rigidity EA. Disjoint groups of free DOFs in `ties` share increments.
- `reduce_strength` runs independent trials from a converged phase. Check deformation and failure mechanisms. Nonconvergence alone cannot establish a safety factor.
- `flow` solves steady saturated Darcy flow with prescribed total heads, corner sources and optional axis-aligned anisotropy. `consolidate` uses coupled quadratic displacement and linear excess pressure, backward Euler time integration and zero-pressure drains. Refine time increments near load changes.
- `modes` and `history` use an elastic consistent mass matrix with density derived from unit weight divided by gravity. Time history uses average-acceleration Newmark integration with optional Rayleigh damping. These and advanced phase controls are Python APIs.

## Reproducible verification

Run `python -m examples.verify_fem3d` from the project root. [Saved results](examples/FEM3D_RESULTS.csv) report 100 × (computed − reference) / |reference|. Run `python -m pytest -q` for regression tests. These are independent reproductions of selected published checks. No commercial solver was executed.

| Reference and quantity | Geo Freeware | Comparison |
|---|---:|---|
| PLAXIS biaxial elastic cube, (ux, uz) in mm | (−0.9375, 0.3125), (0.3125, −0.9375), (−0.625, −0.625) | All six match at published precision |
| PLAXIS shear strain magnitude | 0.0025 | Matches 0.0025 |
| PLAXIS Mohr–Coulomb axial failure stress | 6.464102 kPa | 6.4641 kPa reference |
| RS3 Dynamics 1, first vertical period | 0.25542 s | −0.23% vs 0.256 s |
| RS3 Consolidation 1, settlement at Tv = 1 | 34.432 mm | +0.97% vs plotted 34.1 mm, −0.46% vs analytical 34.589 mm |
| RS3 Stress 1, surface settlement, 2 m domain | 0.1369, 0.06495, 0.04092 mm/MN | −5.46%, −10.31%, −15.25% vs half-space |
| Expanded 20 m domain | 0.1427, 0.07075, 0.04683 mm/MN | −1.46%, −2.30%, −3.01% vs half-space |

The PLAXIS cases use a 1 m cube with E = 1,000 kPa, ν = 0.25 and no weight. The compression checks restrain transverse strain. For failure, maintain 1 kPa confinement and impose displacement to identify the capacity plateau with c = 1 kPa and φ = 30°. The column period check restricts motion to vertical. Consolidation uses a 10 m column, E = 200 kPa, ν = 0.3, k = 0.01 m/s, a 1 kPa ramp ending at Tv = 0.0001 and 40 graded layers. The largest difference from the ramp-integrated Terzaghi series is +3.79% at the first sample.

The point-load comparison uses a quarter model with symmetry planes and a vertically restrained bottom, E = 20,000 MPa and ν = 0.3. Surface settlement is normalized to 1 MN at radii 0.1, 0.2 and 0.3 m. The analytical reference is P(1−ν²)/(πEr). The expanded run changes both domain size and outer mesh grading. The singular loaded node is excluded.

RS3 Groundwater 3 uses a 40 m by 10 m foundation swept over a unit width with 0.25 m section spacing and linear tetrahedra. Prescribed heads are 5 m upstream through x = 8 m and 0 m downstream from x = 20 m. All other boundaries are impermeable. Uniform conductivity cancels from the head solution. Reference heads are approximate readings of the RS3 markers in Fig. 3-5 at 4 m depth. Small plotted heads make percentage differences sensitive to reading precision.

| X (m) | RS3 plot (m) | Computed (m) | Difference (m) | Difference (%) |
|---:|---:|---:|---:|---:|
| 0 | 4.49 | 4.474 | −0.016 | −0.35 |
| 8 | 3.86 | 3.836 | −0.024 | −0.62 |
| 16 | 1.87 | 1.954 | +0.084 | +4.49 |
| 24 | 0.45 | 0.501 | +0.051 | +11.25 |
| 32 | 0.14 | 0.143 | +0.003 | +2.31 |
| 40 | 0.08 | 0.075 | −0.005 | −6.20 |

## Independent 3D editor

In **3D FEM**, choose **Open 3D blocks and construction stages…**. This opens a separate model, initially the example from `examples/3d-stages.json`. It does not modify the 2D site. Use **Save as…** inside the dialog to keep the model in JSON. The file stores the inputs. Reopen and rerun to regenerate contours.

1. **Blocks** defines adjoining, axis-aligned volumes in XYZ. Material inputs are in ksf for E, pcf for total unit weight and psf for cohesion. Use separate blocks for different unit weights. Split a volume into adjoining pieces before assigning a local excavation.
2. **Stages** lists the complete set of active blocks in each phase. Reorder rows with the arrows. Omitted blocks are removed. Added or reactivated elements start stress-free. Enter an absolute gravity multiplier, water elevation and number of increments. The water line sets internal hydrostatic pore pressure. External water tractions must be addressed separately. The bottom is fixed and the outer sides have normal rollers.
3. **Loads** assigns one or more rectangular vertical pressures to a named stage at a specified elevation. The whole footprint must be exposed. Re-enter sustained loads in every applicable stage.
4. Choose target spacing and element order. **Refine near loads** halves the spacing of grid intervals adjoining a patch boundary across all phases. This preserves connectivity during excavation and construction. **Preview** displays the active volumes. **Run stages** solves in sequence using elasticity or Mohr–Coulomb. Select a stage and field to review the surface contours. Editing inputs clears stale results.

**Terrain** accepts XYZ points spanning the footprint. **Bars** and **Restraints** specify bonded axial members and additional plane restraints by stage. **Flow** assigns saturated boundary heads on a fully active mesh. See [the audit](FEM3D_AUDIT.md) for restrictions.

The bundled example removes a 4 ft cap and applies 500 psf over 80 ft². The final support reaction increases from 1,036.8 to 1,076.8 kip, consistent with a 40 kip patch. Peak downward movement during loading is 0.06771 in on the default linear mesh. This is a regression check, not a mesh-converged design settlement.

## Advanced Python procedures

These calculations are accessed through Python. For runnable inputs see `tests/test_fem3d_advanced.py` and `examples/verify_fem3d.py`.

| Capability | Entry point | Formulation and boundaries |
|---|---|---|
| Hardening Soil and HSsmall | `Solid(..., strength=spec)`, model `hs` or `hss` | Principal-stress shear and cap return, pressure-scaled stiffness and optional strain memory with reversal. Shared with the section solver, extended to six components. One advanced parameter set per solid. |
| Soft Soil and creep | `ss` or `ssc`, then `solve(..., days=...)` | Logarithmic volumetric response, compressive cap and time hardening. Elapsed days are split equally across load steps. Set positive duration for creep. |
| Frictional separation | `mesh.split_plane(2, z, kn=..., kt=..., mu=...)` | Returns new mesh and contact object for `Solid(..., contacts=...)`. Rebuild all masks. Matching node pairs with tributary areas, normal and tangential penalty stiffness per unit area, compressive contact and Coulomb slip. Fixed normals. Use integrated=True for face quadrature and sliding=True for planar remapping. |
| Structural elements | `fem3d_structure.Structure` passed via `structure=` | Beam with axial, torsion and equal biaxial bending stiffness, triangular membrane plus Mindlin or discrete Kirchhoff bending. Set `membrane=False` for a plate and `thin=True` for Kirchhoff. Linear massless members, shared translations, condensed rotations. Check thin plate mesh convergence. |
| Embedded piles | `Structure.pile` | Member follows a soil node chain. Bonded head, independent beam DOFs and distributed elastic shaft, transverse and toe springs. For capped axial transfer use the separate AxialPile model. `forces(r.displacement)` recovers global member end forces and spring reactions. |
| Unsaturated flow | `Solid.richards` | Total head at corners, Gardner or van Genuchten–Mualem law, lumped mixed storage, modified Picard iterations. Use `steady=True` for equilibrium. Optional `mechanics=(fixed,load,previous)` iterates Bishop pressure and volumetric strain. `permeability_feedback=True` applies a Kozeny–Carman correction to conductivity using volume change. RetentionField permits different curves by corner. |
| Finite deformation | `Solid.finite(load, fixed, steps=...)` | Total Lagrangian compressible neo-Hookean continuum with consistent tangent, prescribed motions and dead forces. Returns Cauchy stresses and volume ratios. MC and HB use a separate logarithmic plasticity formulation. Excludes contact, structures and follower loads. |
| Earthquake histories | `Solid.earthquake(fixed,g,dt,acceleration,...)` | Relative displacement under uniform XYZ base acceleration starting at zero. Nonlinear equilibrium per Newmark step. Optional Rayleigh damping and normal/shear impedance dashpots on selected exterior faces. Accelerations in length/time². Free-field boundary histories must be supplied externally. |

For advanced models use one consistent stress unit for all moduli and stresses (prefer kPa or psf because shared pressure regularization uses a one-unit floor). Specify `phi`, `c`, `nu` and `pc`. HS also needs `p_ref`, `E_50`, `E_ur` and `E_oed`. HSsmall needs `G_0` and `gamma07`. SS requires `lambda_star` and `kappa_star`. SSC adds `mu_star`. Retain the previous result to carry history. The elastic E and ν passed to Solid supply the reference impedance and damping stiffness.

## Additional verification and limitations

The earlier baseline file contains 40 comparisons, including the 31 earlier checks. The original results changed by less than 1e−12 in their reported units. See the latest audit for expanded coverage. The separate unit tests exercise rigid rotation, restrained creep, shear memory, friction, pile springs, cantilever bending, hydraulic balance, dynamic equilibrium and the editor.

| New check | Computed | Reference and interpretation |
|---|---:|---|
| PLAXIS 3D HS triaxial compression | −372.8592 kPa | −372.85 kPa, 0.0025% absolute difference |
| PLAXIS 3D HS triaxial extension | −26.0579 kPa | −26.06 kPa, 0.0082% absolute difference |
| RS3 Groundwater 14, infiltration at top | −0.841437 m | −0.841435 m analytical pressure head |
| RS3 Groundwater 14, exfiltration at top | −1.188530 m | −1.188535 m analytical pressure head |
| RS3 Stress 16, 8, 16 and 32 divisions per side | 219.678, 221.278 and 221.673 m | 221.804 m from Eq. 16.1 at the stated load. Errors decrease from 0.96% to 0.059%. |

**Triaxial stress path.** The [PLAXIS Hardening Soil example](https://docs.bentley.com/LiveContent/web/PLAXIS%20Verification%20Cases-v2026/Help/en/5_VerificationCases/topics/Soil-Elastoplastic/Triaxial-test-Hardening-Soil.html) uses a 1 m cube at 100 kPa confinement. Both branches restart from that state. Geo Freeware uses prescribed axial strain and equal lateral motion to follow the symmetric path to the failure plateau. The manual uses force targets beyond failure. The comparison checks the failure envelope only. Hardening parameters include assumed ν = 0.2, Rf = 0.9 and initial pc = 100 kPa. Larger extension increments gave singular iterations. The reported extension run uses 100 increments. Check sensitivity before relying on a computed path.

**Unsaturated flow.** RS3 Groundwater 14 uses a 1 m column, 2 mm square cross section assumed, Ks = 0.00864 m/day, α = 1/m and top flux ±0.000864 m/day. Four samples at 0.5 and 1 m above the water table compare against the Gardner expression in §14.2. The checks address steady flow. Transient two-way coupling is covered only by internal balance tests.

**Plate scale conflict.** RS3 Stress 16 specifies a 10 m square, thickness 0.1 m, E = 200 GPa, ν = 0.3 and 100 MPa pressure. Using those inputs in the printed linear plate equation yields a center displacement near 222 m. Fig. 16.3 shows roughly 0.22 m. A pressure of 100 kPa would produce that scale, but the intended load could not be confirmed. The CSV uses the stated pressure and Eq. 16.1, with an isolated, axis-aligned simply supported plate. The result is a linear stiffness check far outside physical small-deflection validity. It cannot establish agreement with the RS3 graph.

**Remaining scope.** See [the latest audit](FEM3D_AUDIT.md) for current limitations and comparison results.

## Manual references

- Seequent [PLAXIS 3D Scientific Manual](https://files.seequent.com/PLAXIS/Manuals/PLAXIS_3D/English/PLAXIS_3D_4_Scientific%20Manual.pdf), chapters 2–5 and §§6.4.1–6.4.3, and [Material Models Manual](https://files.seequent.com/PLAXIS/Manuals/PLAXIS_3D/English/PLAXIS_3D_3_Material%20Models%20Manual.pdf).
- PLAXIS verification cases [biaxial compression](https://docs.bentley.com/LiveContent/web/PLAXIS%20Verification%20Cases-v2026/Help/en/5_VerificationCases/topics/Soil-Elastic/Bi-axial-compression-test-LE.html), [shearing](https://docs.bentley.com/LiveContent/web/PLAXIS%20Verification%20Cases-v2026/Help/en/5_VerificationCases/topics/Soil-Elastic/Bi-axial-shearing-test-LE.html) and [Mohr–Coulomb](https://docs.bentley.com/LiveContent/web/PLAXIS%20Verification%20Cases-v2026/Help/en/5_VerificationCases/topics/Soil-Elastoplastic/BiAxComp-MC.html).
- Rocscience [RS3 theory manuals](https://www.rocscience.com/help/rs3/verification-theory/theory-manuals), Elastic Models, Elastoplastic Constitutive Equations and Mohr-Coulomb Model.
- RS3 verification manuals [Stress](https://static.rocscience.cloud/assets/verification-and-theory/RS3/RS3-Stress-Verification.pdf), [Dynamics](https://static.rocscience.cloud/assets/verification-and-theory/RS3/RS3-Dynamic-Verification-SM-AS-final.pdf), [Consolidation](https://static.rocscience.cloud/assets/verification-and-theory/RS3/RS3-Consolidation-Verification.pdf) and [Groundwater](https://static.rocscience.cloud/assets/verification-and-theory/RS3/RS3-Groundwater-Verification.pdf).
