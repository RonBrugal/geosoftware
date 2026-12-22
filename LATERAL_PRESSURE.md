# Lateral pressure calculations

The desktop **Lateral Earth Pressure** panel takes ft, pcf, psf and degrees. Thrust is per foot along the wall. Depth and line of action are measured downward from the wall top. Use one consistent unit system in Python. The wedge defaults to water weight 62.4 pcf. Specify 9.81 kN/m³ for SI runs. Layer cohesion must be in the same pressure units as unit weight times length. When passing layers with cohesion in ksf and weight in pcf, set `layer_cohesion_in_ksf=True`.

## Desktop choices

- **Rankine active** gives the resultant along the fill and reports its horizontal projection for inclined ground. The dry theoretical tension zone is clipped. A slope steeper than the soil friction angle is rejected.
- **Rankine passive** assumes a smooth wall and level ground. Passive Bell pressure is Kp γ z + 2c √Kp.
- **Caltrans cohesive shoring** uses the full-height soil triangle with apparent Ka ≥ 0.25 per the 2025 Trenching and Shoring Manual §4-4. Evaluate water, wet cracks and construction loads separately.
- **Caltrans strip only** uses Eq. 5-1-2. The depth in the equation includes the height of the strip above the wall. The plot gives the incremental horizontal pressure. Check convergence of integrated thrust for narrow strips.
- **FHWA anchored sand** uses the GEC 4 Figure 24 apparent soil pressure diagram and an optional uniform vertical load. Provide one or two anchor depths. Select ground reaction only if the ground below the cut can supply it. The listed horizontal reactions are per foot. Multiply by spacing for the force per anchor and account for inclination separately.
- **Log-Spiral Passive Pressure** is a separate panel. The composite moment solution uses a curved surface and passive Rankine closing zone. Smooth level ground uses the straight limit. Sloping ground requires dry, cohesionless soil, zero surcharge and absolute slope less than φ. Positive slope rises into the soil. Compare sloping results independently with project-specific charts. Level cohesive and surcharge cases also require independent verification.

## Python API

```python
from lateral_earth_pressures import LateralEarthPressure, Strut
from soil_properties import Stratums_and_SoilProps as Layer

wall = LateralEarthPressure([Layer(10, 18, 33, 0)], 10, theory="fhwa",
                            struts=[Strut(2.5), Strut(6.25)])
z, p = wall.calculate_pressure_profile(num_points=1201)
reactions = wall.calculate_strut_reactions(z, p + 3.2, toe_support=True)
shear, moment = wall.calculate_shear_moment(z, p + 3.2, reactions)
```

The FHWA sand envelope requires support depths. It uses the upper and lower support gaps to preserve 0.65 Ka γ H². For layered apparent diagrams it uses averaged material properties. Check their applicability to the specific excavation. The last reaction is a toe row when `toe_support=True`, the default for FHWA. Other methods default to full tributary height assigned to struts. `reaction` is per support and `reaction_per_width` is per wall width. Shear and moment integrate this load system at the supplied sections. Tributary allocation enforces horizontal force balance only. A nonzero residual moment can remain. Verify structural equilibrium and fixity separately.

The profile's `theory="coulomb"` uses horizontal coefficients for each vertical, level layer with its own δ. Rough cohesive walls require an explicit wedge analysis. Use `construction_minimum=(72,10)` in ft and psf for a 72 psf floor on live line and strip pressures over the top 10 ft. The permanent uniform surcharge is separate. Default line and strip increments follow Caltrans §5-1. Choose `surcharge_method="elastic"` for free-field horizontal stresses. A finite strip and an infinite uniform surcharge have different boundary assumptions.

```python
beal = LateralEarthPressure([], 4)
wet = beal.calculate_coulomb_active_wedge(
    4, 19, 35, delta=20, gwt_depth=0.5, gamma_sat=20.81, gamma_w=9.81)
loaded = beal.calculate_coulomb_active_wedge(4, 19, 35, delta=20, surcharge=10)
```

The total-thrust methods accept a homogeneous planar wedge, angles in degrees and batter positive away from the fill. The separate boring-profile methods use radians. Vertical surcharge is per horizontal area. The wedge method adds the object's uniform load, surface strips and the call's surcharge. Avoid entering a load twice. Passive wedges reject line loads. An elevated strip is supported by the pressure profile only. Descending wet ground requires separate seepage analysis. The wedge solver evaluates actual forces at an adaptively refined critical angle. The historical quadratic fit field is now empty. Treat planar passive predictions at high δ with caution per Caltrans §4-3.03.

## Caquot–Kerisel and wall stability

The **Caquot–Kerisel passive** mode reads Caltrans Figure 4-20 for dry granular fill. The pressure diagram uses the horizontal projection of the inclined force. The **Retaining Wall Stability** calculator combines active and passive loads with groundwater, uplift, wall geometry, soil weights and base resistance. See [RETAINING_WALL.md](RETAINING_WALL.md) for units, assumptions, examples and limitations. Figure A-13 remains a separate composite log-spiral calculation.
