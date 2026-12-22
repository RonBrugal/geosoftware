# Single-pile axial capacity

This calculator estimates geotechnical resistance for one pile. Use independent engineering checks for design. The open pipe verification D6 has substantial unresolved differences (about −40% ultimate, +30% driving). Do not rely on automatic plugging for design. The program does not evaluate structural strength, group efficiency, cyclic degradation, wave-equation drivability or settlement acceptance criteria.

## Running a model

In **Pile Geotechnical Capacity**, choose a shared SPT boring, **Measured layers**, or **Full model / examples**. The last option opens an editable JSON input in the panel. The full model supplies all settings including geometry, water and soil. Select an example under `examples/piles` and click **Run**. The measured table accepts clay, sand, mixed and effective-stress layers. Use the full model for rock, helix geometry or nonlinear transfer curves.

CLI option 13 accepts a JSON path or a basic interactive model. From the repository root, this also writes all components and diagnostic warnings to the terminal.

```sh
python pile_capacity.py examples/piles/B3b-ultimate.json
python pile_capacity.py examples/piles/Axial-0.0025.json
python -m pytest -q tests/test_pile_capacity.py
```

Python uses the same fields as JSON.

```python
from pile_capacity import PileGeotechnicalCapacity

pile = PileGeotechnicalCapacity(
    pile_diameter=1, embedded_length=50, shape="square",
    method="nordlund", adhesion="sand_over_clay",
    stage="ultimate", gwt_depth=0, local_scour=5,
    layers=[dict(thickness=25, gamma=120, phi=33, phi_tip=38, loss=.10),
            dict(thickness=25, gamma=110, su=2800, loss=.40)])
r = pile.calculate_capacity()
print(r["Q_gross"]/1000, r["Q_ult_comp"]/1000, r["warnings"])
```

## Input conventions

All Python and JSON dimensions are in ft, areas ft², unit weights pcf, strengths and modulus psf, angles degrees, forces lb. The desktop labels inch-based section inputs and displays kip. Grade is depth zero. `embedded_length` is **toe depth from grade**. `head_depth` optionally offsets the pile head downward. Strength, resistance and load signs are positive in compression except the signed shaft rows. Negative friction reduces compression resistance.

- `gwt_depth` omitted or null means dry. Zero means water at grade. Each layer has `thickness`, bulk `gamma` and optional `gamma_sat`. Saturated weight defaults to bulk. Stress below water uses saturated weight minus 62.4 pcf. Shaft integration splits at soil boundaries, water, scour, soft and drag depths. `tip_side` chooses the layer below (default) or above an exact interface. Set `extend=false` to reject a short profile. Otherwise verify the extrapolation warning.
- Use `kind="clay"` with `su`, or φ below 1° and `c` for undrained soil. Default toe is 9 Su. `kind="sand"` uses `phi` and optional `phi_tip`. Mixed soil adds α c to the shaft friction while retaining the frictional toe. For effective cohesion use `kind="effective"`, `c`, `beta`, `Nc` and `Nq`. This uses β σ′ for shaft and Nc c′ + Nq σ′ for toe. Choose strengths appropriate to the drainage assumption.
- `from_borings_data` uses `pile_layers` if present. Otherwise select `count_basis="n60"` for energy-corrected counts or `"supplied"` to explicitly assume the supplied counts are N60. The Python default auto prefers N60 and warns on fallback. Normalized (N1)60 alone is rejected. Use measured layers for fines and clay. Granular codes 1–4 use the Peck relation 27.1 + 0.3 N60 − 0.00054 N60², bounded at N60 = 75 and φ = 45° (40° for Nordlund). Check flagged high counts. Unit weights follow the boring's weight layers or its uniform setting, default 120 pcf. The water level for the pile is an independent stage input.
- Cross sections are `circular`, `square`, `open_pipe`, `closed_pipe` or `h`. Supply pipe `wall_thickness` or H-section `flange_width` and `steel_area`. The H depth is the diameter input. H uses a box perimeter and box toe. Solid defaults are 150 pcf and steel 490 pcf. Override via `pile_gamma`. Water displacement uses material area for flooded open sections and full outside area for sealed pipe. An empty sealed pipe can have negative effective weight. Include fill, cap or other loads separately.
- `plug="auto"` implements the driven manual table 1 stage/soil rules, with 30 treated as plugged at the sand threshold. Unplugged piles use internal and external shaft perimeters at equal unit friction and an annular toe if unplugged there. Plugged piles use outside friction and gross toe. `"plugged"` or `"unplugged"` forces that condition on both. Review internal friction and plug behavior independently.

## Methods and stages

- `classic` retains the simple K method and Meyerhof toe cap. Default K is 1 for driven and K0 for bored. Classical clay adhesion decreases linearly from 1 to 0.5 between 500 and 2,000 psf. Use `alpha` for a measured factor.
- `nordlund` with `pile_type="driven"` uses approximate readings of driven theory figures 1–11. Straight shafts only. Kδ uses log interpolation in displacement volume and linear interpolation over 25–40°. The interface ratio uses the pile family unless overridden by `delta_ratio`. Toe α and Nq use log ordinates over 20–45°. Unit toe limit and adhesion charts hold their end ordinates beyond the plotted range. Review chart limits manually. `adhesion` accepts `general`, `sand_over_clay`, `soft_over_clay` or `clay`. Special curves use penetration into the clay. The general chart uses depth to its base or toe. No tapered shaft analysis.
- `ks_delta` with `pile_type="drilled"` uses Ks/K0 via `ks_ratio`, per-layer `ocr`, and `delta_ratio` (default 0.8). Supply `Nq` by layer or global `Nq_star`. Otherwise the analytical Nq formula is used. No implicit classic toe cap. Choose project `toe_limit` and `shaft_limit` in psf. Optional `concrete_fc` caps shaft shear at 5% of cylinder strength.
- `aashto` with drilled installation uses the SPT equations in the bored manual section 8. Supply `spt` pairs of depth and N60. Interpolate counts along the shaft and average from 1D above to 2D below the tip. Provide data below the toe. A truncated window generates a warning. Alternatively enter constant `n60` per sand layer. The toe count is limited to 75. Apply a project-specific shaft limit where warranted.
- `kind="rock"` requires `ucs`, `rqd` (%) and a toe choice. Williams–Pells shaft adhesion uses the Wyllie approximation and interpolated mass factor. For Tomlinson–Woodward toe resistance enter `phi` and explicitly confirm `closed_joints=true` only for closed or widely spaced joints. Otherwise provide `rock_factor` times UCS or `unit_toe`. Specified `unit_shaft` and `unit_toe` override local soil equations, still subject to limits.
- `stage="restrike"` uses the intact soil profile. `"driving"` applies per-layer shaft `loss` fractions and driving plug rules. `"ultimate"` applies `long_scour` (removes overburden), then `local_scour` (removes only contact), or soft and drag zones. `soft_depth` and `drag_depth` are bottom depths from grade. Drag changes the sign once in overlapping zones. Specify stage water separately in each run.

## Special cases and outputs

- `helices` is an ordered array of [depth, diameter] pairs below grade. Use the classic shaft option, measured α for clay, and K and δ/φ for sand. Each interval uses the smaller of plate bearing and integrated cylindrical shear, with the last compression or first deep uplift plate added. The shallow uplift cylinder is used above the top plate when the depth is less than `height_factor` times its diameter (default 2). `helical_adhesion=false` excludes shaft adhesion above the first plate. Gross plate areas are used. Shaft weight excludes plate steel. No torsion or installation torque checks.
- `load_transfer` or JSON `transfer` takes axial `modulus`, `tz`, `qz`, optional `head_load`, `segments` and `settlement` intervals [top, bottom, movement]. Downward is positive. Each monotone curve contains [movement in ft, fraction mobilized] pairs from [0,0] to [positive movement,1]. The solver iterates toe displacement, marching upward with elastic EA, bilateral shaft friction and compression-only toe reaction. Forces exclude dead weight. Use imposed motion instead of a simultaneous drag deduction. Check mesh convergence. The model uses one normalized curve pair and piecewise constant soil movement.
- `Q_gross` is shaft plus toe, including signed drag. `Q_ult_comp` deducts effective weight. Straight pile uplift credits positive shaft times `uplift_ratio` plus effective weight. The program divides net capacities by `fs` for preliminary allowable forces. Evaluate permanent loads, drag loads, factors and combinations under the governing design standard separately.

## Sources

Rocscience [driven theory](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/RSPile-Driven-Theory-Manual.pdf), [bored theory](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/RSPile-Bored-Theory-Manual.pdf), [driven examples](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/Driven-Pile-Verification-Manual.pdf), [bored examples](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/Bored-Pile-Verification-Manual.pdf), [helical examples](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/RSPile-Helical-Pile-Verification-Manual.pdf) and [axial downdrag](https://static.rocscience.cloud/assets/verification-and-theory/RSPile/Verification-003.pdf). Example inputs illustrate assumptions in this implementation. They are not approved design parameters.
