# Retaining wall stability

Open **Retaining Wall Stability** in the desktop application or select **18** in the terminal. Use **Lateral Earth Pressure → Caquot–Kerisel passive** for the separate dry pressure diagram. The terminal uses SI and level grades. The desktop converts the entries when switching between SI and US customary units. Review rounding after conversion.

## Reproduce RSWall Example 18, wet case

Use SI units, total height 4 m, width 3 m, wall unit weight 23 kN/m³, no projecting slab and 0.6 m front cover. Use 19 kN/m³ above the water table and 20.81 kN/m³ below it, φ = 35° and δ = 20° on both sides, no surcharge and zero slope. Set **Base water** to **Average pressure**, with toe and heel heads 0.6 and 3.5 m. Use 9.81 kN/m³ for water, 20.5 kN/m³ for saturated foundation soil, φ = 35° and 35° base friction. Set **Passive credit** to 1 to reproduce the example. The default is zero. Full credit requires permanent cover and enough movement to mobilize it.

```python
from retaining_wall import Foundation, RetainingWall, Soil, WallSection, Water, global_stability

wall = RetainingWall(
    WallSection(height=4, width=3, gamma=23),
    Soil(gamma=19, phi=35, delta=20, gamma_sat=20.81),
    Foundation(phi=35, gamma_eff=20.5-9.81, base_delta=35),
    embedment=0.6, water=Water(toe=0.6, heel=3.5, method="average"),
    passive_fraction=1,
)
result = wall.analyze()
print(result["uplift"], result["passive"], result["fs_sliding"])
print(global_stability(wall, slices=160, grid=16))
```

The uplift is about 60.33 kN/m and the inclined passive soil force is 14.67 kN/m. Only its 13.79 kN/m horizontal component contributes directly to sliding resistance. The 5.02 kN/m upward component reduces effective foundation load. Front water is a separate force. RSWall Table 18.3 reports a passive force without stating its direction, so confirm the intended convention for other projects.

## Inputs and actions

- Use consistent lengths, unit weights and pressure units in Python. Angles are degrees. In ft, lb and psf, specify water weight in pcf. All forces are per unit length along the wall. Take the toe at x = 0, the heel at x = B and elevations z from the underside of the footing. Positive H points toward the toe and positive V acts downward.
- The total height includes the slab. The uniform stem width is B minus the toe and heel projections. A narrower crest tapers the front of the stem. Set both projections and slab thickness to zero for a gravity section. Tapered front stems cannot carry soil above the slab at the toe. The model includes concrete and the gross moist and saturated fill weights on a projecting footing.
- The external free body extends to vertical planes at the toe and heel. Pick appropriate interface angles for those planes. A vertical uniform surcharge acts behind the heel and optionally down on the heel. Assess load cases separately when favorable vertical loads can be absent. The active calculation uses a Coulomb coefficient, integrates effective overburden in the moist and submerged zones and adds the uniform surcharge at H/2. Dry inclined grades require a vertical face without a footing projection on that side.
- Use `wall.analyze(extra=[Action("Pier", v=100, x=1.2), Action("Brake", h=8, z=4)])` after importing `Action` to add loads. The general `check_base(width, actions, foundation)` interface accepts a complete list of actions, including specified uplift and soil forces. It adds no loads automatically. Additional actions used for the base check do not enter the separate deep-circle screen.

## Passive resistance

`caquot_kerisel(phi, delta, beta)` in caquot_kerisel.py reads the full-friction coefficient on a log scale and interpolates the reduction table bilinearly. The numerical data come from Caltrans Trenching and Shoring Manual, July 2025, Figure 4-20. Compare FHWA-IF-99-015 Figure 17. Positive beta rises into the resisting soil. Delta is the positive magnitude. The table applies to a vertical plane and granular soil. The horizontal coefficient is the inclined coefficient times cos δ. Example 8-1 uses the direct chart product, while 7-3 projects it horizontally. The desktop shows both.

The digitization covers φ from 10° to 45° at 2.5° increments and β/φ from −0.9 to 1. Off-chart corners are unavailable. The reduction table extends to δ/φ = 0.7 and is interpolated to R = 1 at full friction. Check critical readings independently. This chart is separate from the Appendix A composite log spiral. The level, single-layer horizontal profile is also available via `theory="caquot_kerisel"` and `calculate_pressure_profile("passive")`.

The integrated model applies a specified fraction to the inclined passive soil force. It caps that credit at the net force toward the toe. If front cover can be removed, run the appropriate excavation geometry and zero passive credit. Check toe and heel rotations separately. Reverse sliding is an equilibrium diagnostic for the prescribed loads. Recompute active and passive directions for an actual reversed loading case.

## Groundwater and foundation

- Water heads are measured above the underside at each end. Heads cannot exceed the corresponding grade. Use no Water object for dry conditions. Zero heads with a Water object mean water at base elevation. The model adds hydrostatic side forces and a separate base action. Set the foundation effective weight to saturated weight less water weight when the bearing zone is submerged. The desktop does that conversion.
- The default linear pressure gives U = γw B (ht + hh) / 2 at x = B (ht + 2hh) / [3 (ht + hh)]. The average option puts the same force at midwidth. For measured heads use `Water(0.6, 3.5, profile=((0, 0.6), (1, 0.2), (3, 3.5)))` with linear integration. The uplift factor is the net downward force before deducting base water divided by uplift. Down/up also includes other upward forces in the denominator. An infinite ratio denotes zero demand.
- Sliding resistance is base normal load times tan(base friction), plus adhesion over B′ and opposing forces. The toe restoring and overturning moments use the separate vertical and horizontal components of each force. The base resultant lies at x = (restoring − overturning) / net vertical force. Eccentricity is B/2 − x. The effective width B′ = B − 2|e| gives the bearing demand V/B′. Contact stress varies linearly across the full width within the middle third. Outside it, contact is triangular over three times the distance to the nearer edge. With no compression or a resultant outside the footprint, the calculator withholds contact and sliding results.
- Supply site-specific gross ultimate pressure or calculate a level strip resistance using Vesic factors, with Nγ = 2 (Nq + 1) tan φ. Supply effective foundation overburden separately, default zero. For inclined loads on a strip the exponents are 2 for iq and 3 for iγ. The vertical-only option supports examples using that idealization. A sloping front grade requires a separate ultimate pressure input. The bearing factor is gross ultimate divided by effective bearing demand. Do not substitute an allowable value for ultimate resistance.
- Select project-specific load combinations, movement assumptions and acceptance criteria. This static model applies no automatic LRFD factors.

## Global stability and limits

The optional Bishop simplified search considers deep circular arcs crossing the horizontal grades beyond both ends and passing below both base corners. It includes concrete, fill, uniform surcharge, and one homogeneous foundation. Pore pressures use the supplied head profile or linear interpolation between the heads. The average external uplift option affects the base check only. Water forces internal to the sliding mass are not added twice. Negative effective column weights are clipped, and a warning is given if this occurs on the reported arc.

The default search tries 1,100 circles and 80 nominal slices with splits at wall boundaries. Centers span −1.5H to B and 1.02H to 4H. Clearance under the farther corner spans 0.002H to 1.25H. Pass explicit `circles=[(xc, yc, radius), ...]` to test other surfaces. Grid minima are screening values. Check convergence and site-specific stratigraphy. Shallow, noncircular and layered failures, seepage, seismic actions, block and reinforcement internal stability, structural section design and settlements require separate evaluations.

## References

- [Caltrans Chapter 4, Figure 4-20](https://dot.ca.gov/-/media/dot-media/programs/engineering/documents/structureconstruction/ts/ts-chpt-4-a11y.pdf)
- [FHWA GEC 4, Figure 17](https://highways.dot.gov/sites/fhwa.dot.gov/files/FHWA-IF-99-015.pdf)
- [FHWA/TX-05/0-4485-1, Appendices A–C](https://library.ctr.utexas.edu/ctr-publications/0-4485-1.pdf)
- [RSWall verification manual v1.006](https://static.rocscience.cloud/assets/verification-and-theory/RSWall/RSWall-Verification-Manual-v1.006.pdf) and [theory, sections 2–4](https://static.rocscience.cloud/assets/verification-and-theory/RSWall/RSWall-Theory-Manual-v1.006.pdf)
