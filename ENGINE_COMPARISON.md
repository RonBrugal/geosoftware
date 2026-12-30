# geo freeware and PLAXIS 2D

[Updated results for PLAXIS 2D, RS2 and slope stability](FEM_FIVE.md)

## Engineering assessment

**Case 56-4 is accepted.** It carries no discrepancy flag. The published safety factor is 0.99. With 15 nodes, geo freeware gave 1.0156. Refining the six-node mesh from 16 to 30 divisions changed the estimate from 1.0781 to 1.0391. All values remain in the statistics. This comparison decision leaves the equilibrium tests and design safety checks unchanged.

**The refined slope series averaged 3.67% absolute difference.** Thirteen of the 17 safety factors fell within 5% of the published PLAXIS values. The four outside that band were 57-3 (−5.37%), 58-1 (−6.25%), 58-4 (+5.75%) and 58-5 (−9.21%). The 5% band is descriptive. The two original 16-division series averaged 4.60% with six-node elements and 4.43% with fifteen-node elements.

**Full calculation parity remains unverified.** The new soil models capture several published stress paths. In particular, the two axisymmetric clay specimens settled 3.375 and 3.380 mm after 107 days, near the 3.4 mm shown in Figure 17-25. Differences remain in intermediate loading, cyclic behavior, and combinations of deformation, contact and flow. The scope tables below distinguish working calculations, approximations and unsupported combinations.

## Scope and sources

I used Seequent’s PLAXIS 2D 2026.1 [Scientific Manual](https://files.seequent.com/PLAXIS/Manuals/PLAXIS_2D/English/PLAXIS_2D_4_Scientific%20Manual.pdf) for calculation theory and the [Material Models Manual](https://files.seequent.com/PLAXIS/Manuals/PLAXIS_2D/English/PLAXIS_2D_3_Material%20Models%20Manual.pdf) for constitutive laws. Seequent updates these links. The comparison covers the two-dimensional calculations, excluding CAD, file exchange and other drafting features. The slope references are PLAXIS results reproduced in [Rocscience’s RS2 Slope Stability Verification Part II](https://static.rocscience.cloud/assets/verification-and-theory/RS2/RS2_SlopeStabilityVerification_Part2.pdf), problems 56–58. No commercial solver was executed. Neither a common model name nor a passing regression test establishes numerical equivalence.

## Calculation coverage

| Manual topic | Starting capability | Added calculation capability | Remaining difference |
|---|---|---|---|
| Scientific §§2, 7.3. Continuum | Small-strain plane strain, linear and quadratic triangles | Axisymmetric weighting, hoop stress, annular loads, quartic 15-node triangles, imposed motion, neo-Hookean elasticity and corotated logarithmic plastic increments | Different integration and pressure interpolation. Finite strain is dry with a fixed reference grid and dead loads. No finite-strain interfaces or fully coupled updated mesh. |
| Scientific §§2.3–2.4, 9. Solution | Incremental return, sparse Newton and line search | Material and geometric derivatives, static cutbacks and spherical arc length with an augmented tangent in Python | Numerical local derivatives for new models. Continuation is limited to proportional paths. Staged solver uses load or displacement control. |
| Scientific §3 and Materials §19. Groundwater | Saturated Darcy, steady and transient Richards, van Genuchten–Mualem and surface spans | Rotated conductivity tensors, radial flux and storage, internal fixed-head vertical drains, coupled total head, suction and Kozeny–Carman update | No general interface flow, hysteresis or full drain and well boundary library. Internal fixed heads can supply water. |
| Scientific §4. Consolidation | Saturated excess-pressure equations and separate background flow | Material Biot coefficient, simultaneous unsaturated displacement and head, internal drains, contact, thermal source and time-step screening | Storage is specified separately. No complete set of undrained parameter conversions or automatic PLAXIS step selection. |
| Scientific §5. Heat | No staged temperature field | Conduction, water advection, thermal strain, pressurization, viscosity, Kelvin vapour density, vapour storage and diffusion, latent heat, pore-water freezing expansion and reduced hydraulic conductivity | Iterative coupling uses a freezing interval and empirical ice impedance. No general phase equilibrium, mobile air pressure, ice-dependent skeleton stiffness, ice lenses or segregated frost heave. |
| Scientific §§6.1–6.5. Dynamics | No staged inertia | Newmark, consistent mass including members, Rayleigh damping, sampled two-axis input, viscous edges, compliant base, elastic free-field columns, dynamic contact and effective-stress cyclic sand | Free-field sides require a fixed base. Secondary acceleration uses project data. No validated liquefaction resistance or general nonlinear free-field side columns. |
| Scientific §§6.6–6.8. Response | No staged modal or spectral utilities | Python functions for natural modes, pseudo-acceleration spectra and consistent Zangar added mass | Water loading requires an explicit wetted edge. No general fluid–structure interaction. |
| Scientific §§7.1–7.2, 7.5 and Materials §18. Structures | Bonded Euler–Bernoulli members, opening and slip, anchor pullout | Prestressed ties and grids, translational member mass, plastic moment hinges, pile shaft limits, toe bearing, and simultaneous pressure and contact equilibrium | No axial force–moment plastic interaction, separate soil faces, pile group reduction, explicit grout deterioration, rotational inertia or axisymmetric structural elements. |
| Scientific §8. Sensitivity | Individual scenario reruns | Endpoint scores, multiple response criteria, threshold selection and all selected vertices | Sampled vertices cannot guarantee an interior extremum. No general interval or global optimizer. |
| Stability calculations | Mohr–Coulomb strength reduction with frozen pressure | Higher-order and radial continuum, uniform Su and Hoek–Brown reduction, reproducible runs | Different failure criteria. Other material choices use the Mohr–Coulomb envelope. Contact, reinforcement and simultaneous unsaturated flow remain excluded. |

## Material model coverage

| Material Models Manual | geo freeware implementation | Remaining limitations |
|---|---|---|
| §§2–3. Initial state, elasticity and Mohr–Coulomb | Gravity, K₀, zero initialization, effective and undrained strengths, tension cutoff, nonassociated shear, gradients and material-specific laws. New cap models allow OCR or pre-overburden. | Drainage and strength basis are separate selections. No complete undrained A/B/C parameter conversion. |
| §4. Hoek–Brown | Generalized nonlinear 2002 envelope using UCS, mᵢ, GSI and disturbance, principal stress return and tension limit | Constant dilation. No complete rock parameter conversion or vendor validation. |
| §5. Jointed Rock | Transverse elastic anisotropy, shear and tension on up to three in-plane joint sets in Python. One set in the desktop. | Simplified elastic coupling and orientation convention. No arbitrarily oriented three-dimensional joints. |
| §§6–7. Hardening Soil and HSsmall | Hyperbolic primary loading, separate E₅₀, Eoed and Eur, confinement dependence, Rowe dilation, evolving cap, small-strain modulus decay and Masing reversal memory | Sequential surface projections, approximate K₀ calibration and vector reversal detector. No full principal-axis strain memory or void-ratio dilation cutoff. |
| §8. Modified Cam-Clay | Elliptical yield surface, associated flow, evolving preconsolidation pressure and void ratio, stress-dependent moduli | Start-of-step elastic stiffness, pressure floor, elastic initialization and step-size sensitivity. No guarantee of identical stress paths. |
| §§9 and 13. NGI-ADP and UDCAM-S | Plane-strain ADP strength ellipse, directional failure strains, depth gradients and log-cycle interpolation of supplied degraded laboratory parameters | Uses radial flow. No full cyclic contour accumulation, general stress rotations or automatic variable-amplitude conversion. |
| §§10–12. Advanced clays | Soft Soil logarithmic cap, permanent Soft Soil Creep, instantaneous and time-dependent Sekiguchi–Ohta relative stress, separate recoverable Kelvin unit | Compression-branch integration, simplified viscosity and fixed anisotropy axes. Time resolution and specimen preparation affect settlement. |
| §14. Concrete | Age-dependent stiffness and strength, compression hardening, two softening slopes, fracture-energy tension softening, creep and shrinkage | Fixed friction angle, sequential surfaces and approximate creep history. No shotcrete classes or complete confinement-dependent ductility. |
| §15. UBC3D-PLM | Cyclic sand uses pressure-dependent moduli, hyperbolic mobilisation, phase transformation, reversal densification and post-dilation stiffness reduction. Coupling generates pore pressure. | Uses stress-ratio minima in place of a translating secondary surface. No validated triggering or post-liquefaction prediction. |
| §16. User-defined materials | Python stress update and composite material dispatch | No PLAXIS user-material binary compatibility. |

## Material Models Manual checks

### Sand under triaxial compression

The material-point runner uses all three Table 17-1 sand parameter sets and an initial 100 kPa isotropic confinement. Drained tests maintain radial pressure. Constant-volume tests use lateral extension equal to half the axial compression increment and infer excess pressure from the change in effective radial stress. These are uniform specimen paths. No spatial mesh or commercial executable is involved. The intermediate references are approximate readings from Figures 17-2, 17-4 and 17-5. The failure envelope follows Equation 6-6.

| Sand | Drained q at 1% · figure / calculated | Constant-volume q at 1% · figure / calculated | Excess pressure at 1% · magnitude from figure / calculated | Drained envelope / calculated q at 6% |
|---|---:|---:|---:|---:|
| Loose | ≈140 / 127.8 | ≈88 / 89.3 | ≈43 / 41.7 | 200.0 / 200.0 |
| Medium | ≈195 / 181.5 | ≈111 / 108.9 | ≈49 / 49.9 | 269.0 / 269.0 |
| Dense | ≈260 / 242.2 | ≈153 / 143.4 | ≈47 / 50.1 | 359.9 / 359.9 |

All stresses are in kPa. The drained curves mobilize resistance more slowly than the published curves. The dense specimen's predicted excess pressure changes sign before 3% strain. Figure 17-5 ends its dense curve near zero at about 2.7%. Avoid extrapolating the numerical continuation beyond this point as measured behavior.

### Clay compression and creep

Two full 2D axisymmetric calculations follow Tables 17-7 to 17-9. The 10 mm specimen has a 20 mm model radius, a pre-overburden of 50 kPa, λ* = 0.10, κ* = 0.02 and μ* = 0.005. Load doubles from 10 to 640 kPa over seven days, followed by 100 days at 640 kPa. Case A ramps each load over a day under drained conditions. Case B applies each increase over 10⁻⁸ days with sealed edges and then consolidates for one day with top drainage. Specified k is 0.0001 m/day. Specific storage was set to 10⁻⁶ per ft. These choices approximate the manual's instantaneous steps and drainage assumptions.

| Phase | Published PLAXIS reading | geo freeware | Basis |
|---|---:|---:|---|
| Drained at day 7 | ≈3.15 mm | 3.058 mm | Figs. 17-24 and 17-25 |
| Consolidated at day 7 | ≈3.2 mm | 3.147 mm | Figs. 17-24 and 17-25 |
| Drained at day 107 | ≈3.4 mm | 3.375 mm | Fig. 17-25 |
| Consolidated at day 107 | ≈3.4 mm | 3.380 mm | Fig. 17-25 |
| Horizontal stress during loading at 80 kPa | ≈40 kPa | 38.84 kPa | Fig. 17-26, drained FEM |
| Horizontal stress at 640 kPa | ≈320 kPa | 320.15 kPa | Fig. 17-26, drained FEM |
| Horizontal stress after unloading to 80 kPa | ≈220 kPa | 223.62 kPa | Fig. 17-26, material-point branch from day 7 |

Doubling the time resolution from 8 to 16 steps per ramp or hold changed day-107 settlement to 3.3752 mm and 3.3797 mm. Day-7 drained settlement changed to 3.0463 mm. The specimen compressed by approximately a third of its height. The manual uses small-strain calculations for these two paths. Those strains exceed ordinary small-strain design assumptions. The updated-mesh curve C is outside this comparison.

The Soft Soil isotropic material-point test follows Tables 17-10 through 17-12. Both series reset strain at 100 kPa. The table gives numerical references, so the differences are more informative than estimates read from the figures.

| Path · kPa | Published volumetric strain | geo freeware | Magnitude difference |
|---|---:|---:|---:|
| 100 → 1,000 | −0.235 | −0.229950 | −2.15% |
| 1,000 → 100 | −0.188 | −0.184207 | −2.02% |
| 100 → 1,000 | −0.235 | −0.229950 | −2.15% |
| 1,000 → 10,000 | −0.471 | −0.460177 | −2.30% |

## Published slope comparisons

Pruska variants 56, 57 and 58 use heights of 7, 10.5 and 14 m. The benchmark uses E = 5,000 kPa, the published material variants, a dry section, zero dilation and tensile strength set to cohesion. The conversion and geometry are in [the benchmark definitions](examples/verify_fem.py). The two original series use a nominal horizontal mesh of 16 divisions, a target bracket half-width of 0.025 and 800 iterations per trial. Cases 56-5 and 57-6 with six-node elements required a repeat at 2,000 iterations. All attempts, including unresolved attempts, are retained in the [numerical results](examples/PLAXIS_SLOPES.csv).

The [refined series](examples/PLAXIS_REFINED.csv) runs all 17 cases with six-node elements, 30 divisions and a 2,000-iteration limit. All brackets resolved. Both the mesh and iteration limit changed. The 16-division worst differences were 10.09% and 12.90%.

Differences are 100 × (geo freeware / published PLAXIS − 1). The published values are rounded to two decimals. The computed factors are bracket midpoints, and extra decimal places identify those midpoints. The brackets describe the numerical search. Model uncertainty is additional.

| Case | Published PLAXIS | 6 nodes | Difference | 15 nodes | Difference | Refined 6 nodes | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| 56-1 | 1.22 | 1.2656 | +3.74% | 1.2109 | -0.74% | 1.2344 | +1.18% |
| 56-2 | 0.68 | 0.7031 | +3.40% | 0.6719 | -1.19% | 0.6719 | -1.19% |
| 56-3 | 1.65 | 1.7266 | +4.64% | 1.6484 | -0.09% | 1.6797 | +1.80% |
| 56-4 (accepted) | 0.99 | 1.0781 | +8.90% | 1.0156 | +2.59% | 1.0391 | +4.96% |
| 56-5 | 2.09 | 2.2109 | +5.79% | 2.0781 | -0.57% | 2.1328 | +2.05% |
| 57-1 | 0.44 | 0.4844 | +10.09% | 0.4531 | +2.98% | 0.4531 | +2.98% |
| 57-2 | 0.85 | 0.8359 | -1.65% | 0.7969 | -6.25% | 0.8281 | -2.57% |
| 57-3 | 0.71 | 0.7422 | +4.53% | 0.6719 | -5.37% | 0.6719 | -5.37% |
| 57-4 | 1.17 | 1.1797 | +0.83% | 1.0859 | -7.18% | 1.1172 | -4.51% |
| 57-5 | 0.97 | 0.9727 | +0.27% | 0.8906 | -8.18% | 0.9258 | -4.56% |
| 57-6 | 1.45 | 1.4922 | +2.91% | 1.3828 | -4.63% | 1.4258 | -1.67% |
| 58-1 | 0.35 | 0.3594 | +2.68% | 0.3281 | -6.25% | 0.3281 | -6.25% |
| 58-2 | 0.59 | 0.6484 | +9.90% | 0.6094 | +3.28% | 0.6172 | +4.61% |
| 58-3 | 0.53 | 0.5547 | +4.66% | 0.4844 | -8.61% | 0.5156 | -2.71% |
| 58-4 | 0.82 | 0.8984 | +9.57% | 0.8281 | +0.99% | 0.8672 | +5.75% |
| 58-5 | 0.74 | 0.7344 | -0.76% | 0.6445 | -12.90% | 0.6719 | -9.21% |
| 58-6 | 1.06 | 1.1016 | +3.92% | 1.0234 | -3.45% | 1.0703 | +0.97% |

### Sensitivity of case 58-5

The six-node result on the default mesh was close to 0.74. With 30 divisions it dropped to 0.671875. On the 15-node mesh increasing the trial limit to 2,000 raised the result from 0.644531 to 0.671875. Both follow-ups bracketed the transition at 0.65625–0.68750, their midpoint 9.21% below the published value. This is a reason to check the failure mechanism and constitutive assumptions before relying on a coarse result. Each series retains its own settings throughout.

## Analytical and numerical checks

The following checks are independent of the published PLAXIS slope results. Each uses its own acceptance tolerance in [verify_engine.py](examples/verify_engine.py).

| Check | Unit | Reference | geo freeware | Absolute difference |
|---|---|---:|---:|---:|
| Plane strain, 3 nodes | in | 0.5 | 0.5 | 7.77e-15 |
| Plane strain, 6 nodes | in | 0.5 | 0.5 | 1.02e-14 |
| Plane strain, 15 nodes | in | 0.5 | 0.5 | 4.06e-14 |
| Axisymmetric, 3 nodes | in | 0.5 | 0.5 | 7.11e-15 |
| Axisymmetric, 6 nodes | in | 0.5 | 0.5 | 3.33e-16 |
| Axisymmetric, 15 nodes | in | 0.5 | 0.5 | 6.44e-14 |
| Finite elasticity, nominal load | in | 12 | 12 | 7.11e-15 |
| Linear thermal gradient, confined uplift | in | 0.02 | 0.02 | 3.09e-16 |
| Kelvin creep at one retardation time | in | 0.57901507 | 0.57901507 | 0 |
| Sealed Richards–Biot column | ft | 25.4320988 | 25.4320988 | 4.4e-11 |
| Shear column, first mode | Hz | 3.66139773 | 3.66140146 | 3.73e-06 |
| Undamped oscillator, acceleration step | g | 2 | 2 | 8.55e-10 |
| Vertex study, maximum settlement | in | 1.2 | 1.2 | 1.49e-14 |

The compression checks use a 10 ft thick section, E = 200 ksf and ν = 0.25. Lateral confinement gives a constrained modulus of 240 ksf. A 1 ksf pressure produces 0.5 in of settlement. The finite elastic case prescribes the nominal force associated with a vertical stretch of 0.9. The thermal check has a mean 10 K rise with expansion of 10 microstrain/K. The sealed case includes specific storage of 0.00001 per ft. The shear column uses the quarter-wavelength resonance from Scientific §6.7. The oscillator check uses an undamped step with a known twofold maximum response.

Other automated checks cover radial mass moments, logarithmic radial seepage, degree-four interpolation, rigid rotation, local constitutive derivatives, thermal pressurization, advection, latent heat, energy conservation, added mass, compliant boundaries, reinforcement slack and yield, construction history and archived maps. These tests establish behavior for the exercised cases. Calibration, validation against measured behavior and independent design review remain necessary.

## Reproduction

From the repository root, install the dependencies in `requirements.txt`. See [Stage analysis](STAGE_ANALYSIS.md) for controls, units, input conventions and runnable examples.

```sh
python -m gui.app
python -m pytest -q
python -m examples.verify_engine
python -m examples.verify_hardening
python -m examples.verify_oedometer
python -m examples.verify_oedometer --consolidate
python -m examples.compare_plaxis --refined > refined.csv
python -m examples.compare_plaxis --case 56-4
python -m examples.compare_plaxis > rerun.csv
```

The full comparison takes substantially longer than the analytical suite. Blank factor cells indicate that the equilibrium and flow bounds did not meet the target tolerance at that iteration limit. The next row for that configuration records its retry.
