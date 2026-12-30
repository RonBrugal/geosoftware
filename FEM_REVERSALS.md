# Geo Freeware | RS2, Slide2 and XSLOPE verification

**Six of the original seven above-unity comparisons now give FS below one.** The remaining comparison is RS2 Part IV VP60. Its result is sensitive to how the crest crack is represented. Keep this wall under review. The published inputs cannot establish that the difference is free of modeling error.

On the original 573 numerical checks, **467** are now within 5%, compared with 443 before. In **7** comparisons, Geo predicted FS above one when the reference was below one, down from 21. The original seven were the subset previously *inside* 5%. At baseline, the other 14 crossings were outside tolerance. The mean absolute percentage difference on the same checks fell from 3.43% to 2.85%. 25 checks moved inside tolerance and 1 moved out.

[All primary comparisons](examples/fem_reversals/comparison.csv) · [Original seven](examples/fem_reversals/seven.csv) · [Discrepancies and reversals](examples/fem_reversals/review.csv) · [Problem totals](examples/fem_reversals/problems.csv) · [Secondary checks](examples/fem_reversals/other.csv)

## Numerical agreement

| Reference | Before | Same checks now | Expanded set | Problems with all checks within 5% | Mean absolute difference, expanded |
|---|---:|---:|---:|---:|---:|
| RS2 | 81/118 | 89/118 | 89/118 | 46/71 | 3.65% |
| Slide2 | 257/306 | 261/306 | 268/313 | 73/99 | 2.25% |
| XSLOPE | 105/149 | 117/149 | 117/149 | 117/149 | 3.40% |

The expanded set includes two additional tangent-circle comparisons in Slide2 72 and the five checks in Slide2 106. It contains 474 numerical matches out of 580 pairs. One additional toe-circle check did not converge. [Full statistics](examples/fem_reversals/summary.csv) include both directions across unity. Counts overlap across reference libraries. Each RS2 problem groups subcases, each Slide2 number groups methods, and each XSLOPE model is counted separately.

Agreement means the absolute difference divided by the reference is at most 5%. The safety rule for a prediction above one against a reference below one also requires a difference strictly below 5% and an explanation that excludes calculation or modeling error. None of the remaining above-unity reversals is cleared. Excluding those within tolerance leaves 473 matches by that screen. Of the numerical matches, 144 still carry warnings, including tension at the slice bases and inconclusive trial factors. Numerical agreement alone cannot certify design safety. The [table](examples/fem_reversals/comparison.csv) preserves tension, mechanism and solver concerns.

## The seven original comparisons

| Reference | Model | Published or saved FS | Previous Geo | New Geo | Difference |
|---|---|---:|---:|---:|---:|
| RS2 | RS2-1 | 0.9900 | 1.0039 | 0.9922 | +0.22% |
| RS2 | RS2-31b | 0.9800 | 1.0195 | 0.9727 | -0.75% |
| RS2 | RS2-P4-VP60 | 0.9800 | 1.0117 | 1.0112 | +3.19% |
| Slide2 | S63 | 0.9910 | 1.0010 | 0.9950 | +0.41% |
| XSLOPE | RS2-1 | 0.9859 | 1.0039 | 0.9922 | +0.63% |
| XSLOPE | RS2-16 | 0.9781 | 1.0117 | 0.9824 | +0.44% |
| XSLOPE | RS2-31c | 0.9727 | 1.0039 | 0.9297 | -4.42% |

The two references for RS2-1 share a single Geo calculation. The displacement analyses for 1, 16, 31b and 31c use the archived triangular meshes, zero dilation and separate tensile cutoff control. The study of VP60 uses a reinforced limit analysis. The shear-strength reduction trial starts from an equilibrated elastic load state. A sustained movement test and a residual check distinguish continuing flow from an exhausted iteration limit. The intervals show numerical resolution and are not rigorous bounds on slope safety.

- **Cases 1, 16 and 31c** showed continuing movement at design strength in the [6,000-iteration checks](examples/fem_reversals/unity.csv). Case 16 has different published factors for RS2 and XSLOPE. Compare each separately. Case 31c uses Baker’s literal power curve, while 31d uses the Hoek–Brown fit.
- **Case 31b** remained inconclusive at design strength after 3,000 and 6,000 iterations. At 16,000 it showed continuing movement. At 0.96875 it reached equilibrium after 9,037 iterations, overturning the original failure classification. The reported interval uses only [the longer tests](examples/fem_reversals/extended.csv). The [full trial history](examples/fem_reversals/trials.csv) preserves changed classifications at each factor.
- **Case 16** equilibrated at 0.96875 after 8,654 iterations, reversing an earlier flow classification. The closest equilibrium and continuing flow results were 0.97266 and 0.99219. The intermediate test at 0.98438 remained inconclusive after 16,000 iterations. This interval is slightly wider than the original 0.016 search width. The midpoint 0.98242 falls below RS2’s 1.020 and on the same side of one as XSLOPE’s 0.97813. The original seven include only the XSLOPE pairing.
- **Slide2 63** used the reconstructed daylight point (35.8, 27.9), layer intersections and a seismic coefficient of 0.155. Moving the inner points horizontally gave 1.0012. Bisecting the path segments and freeing the interior points gave 0.9950 at 320 slices. The search and equilibrium converged. Tensile effective base and interslice forces still require review.
- **Part IV VP60** uses the nail locations and development lengths, a local limit on changes of axial force and the inferred elastic foundation for the RS2 comparison. The elastic and yielding foundation runs both gave 1.0112. Making the top seven feet tension-free changed this to 0.9248. The band is a sensitivity test. The source describes the crack and the approximate area of a zero-tension zone. Its exact boundary is unavailable. [Four wall trials](examples/fem_reversals/nails.csv).

## Remaining overestimates across unity

| Reference | Model | Reference FS | Geo FS | Difference |
|---|---|---:|---:|---:|
| RS2 | RS2-24b-m2.0 | 0.9500 | 1.0049 | +5.78% |
| RS2 | RS2-50 | 0.9300 | 1.0811 | +16.24% |
| RS2 | RS2-54 | 0.9200 | 1.0068 | +9.44% |
| RS2 | RS2-P4-VP60 | 0.9800 | 1.0112 | +3.19% |
| Slide2 | S40 | 0.9440 | 1.0231 | +8.38% |
| XSLOPE | RS2-24b-m2.0 | 0.9512 | 1.0049 | +5.65% |
| XSLOPE | RS2-50 | 0.9980 | 1.0811 | +8.32% |

The largest concern is the short reinforced wall, **RS2-50**. The soil limit analysis assumes associated flow. A [Davis equivalent-strength sensitivity](examples/fem_reversals/rigid.csv) changes the side of unity for several walls. The sensitivity cannot resolve the actual displacement, interface slip or strain compatibility. The primary figures retain the associated calculation. The comparison for RS2-54 uses 10 kN/m for the RS2 model and 11.6 kN/m for the saved XSLOPE model. Jointed sections now hold the tensile cutoff fixed as specified.

Slide2 40 remains sensitive to the Janbu correction. With the transcribed vertices, the uncorrected result is 0.9489 and the corrected value is 1.0231. The manual labels 0.944 as corrected. The corrected result stays in the primary table. In the other direction, **10** predictions fall below one while their references exceed one. The previous count in this direction was eight. RS2-16 and Slide2 72 account for the two additional crossings. Both directions appear in the review list. The seven overestimates span five models because 24b and 50 each have two references.

## Additional displacement checks

The original section estimates for cases 6 and 26 used associated flow. The displacement analysis uses the original six-node elements, the piezometric lines, and the specified loads. At 3,000 iterations neither search closed to the specified width. The [repeat trials](examples/fem_reversals/trials.csv) used quarter points of the computed intervals and retested the upper endpoints with a limit of 16,000. Equilibrium at the lower endpoints had already been established. No published factor was used to place a trial.

| Case | Previous Geo | Current Geo | Lower to upper | RS2 | XSLOPE |
|---|---:|---:|---|---:|---:|
| RS2-6 | 0.8151 | 0.7988 | 0.7900 to 0.8076 | 0.6900 | 0.7922 |
| RS2-26 | 2.5884 | 2.2949 | 2.2812 to 2.3086 | 2.2900 | 2.2941 |
| RS2-64l-split | 1.2461 | 1.1172 | 1.0938 to 1.1406 | — | 1.1094 |
| RS2-64l-split-noseis | 1.3711 | 1.2422 | 1.2188 to 1.2656 | 1.2200 | 1.2219 |
| RS2-65 | 1.4180 | 1.2969 | 1.2812 to 1.3125 | 1.2900 | 1.3062 |

The intervals for cases 6 and 26 were still wider than the 0.016 target. Their midpoints are diagnostic estimates. Neither midpoint trial itself reached a decision. Both endpoints of each interval give the same 5% classification and fall on the same side of one as the reported midpoint. The longer runs established equilibrium at 0.79004 after 11,424 iterations for 6 and at 2.28125 after 7,325 iterations for 26.

For ACADS 4, case 6, the two references themselves differ by about 15%. The Geo estimate differs from RS2 by +15.77% and from XSLOPE by +0.84%. For Cannon Dam, case 26, the four-zone reconstruction omits two zones that the source describes as outside the governing mechanism.

Both 64l runs hold the two outer rock regions elastic and reduce the tensile limit in the yielding zone. The first includes the 0.03 g horizontal load. The no-load copy is the one paired with RS2, following the published comparison. In 65, the water line folds back on itself. The model uses the highest vertical intersection to assign pressure on the original 6,802-element mesh. There is no positive water depth at the top boundary nodes. The inferred groundwater convention remains a source of uncertainty.

## Other findings

- **Water and suction.** Cases 28a, 28b and 28c changed from associated limit estimates to displacement calculations with the elastic outer zone and signed T6 seepage pressures. New factors are 1.6094, 1.5469, 1.4141 against 1.64, 1.55 and 1.41. These models use the archive pressure fields. The hydraulic solution requires separate verification. For 28c, 1.39063 equilibrated and 1.43750 showed continuing movement. The midpoint is an estimate. The 1.41406 and 1.50 probes remained inconclusive at their respective limits.
- **Slide2 38** provided a separate test of seepage. Geo solved steady Richards flow with the published power form of the Gardner conductivity curve and applied signed pore pressure to the Figure 38.2 circle. At right boundary heads of 61, 62 and 63 m, Bishop gave 1.6770, 1.5910 and 1.4681 against 1.621, 1.538 and 1.407. The differences fell from 68.8–80.7% with the simplified field to 3.45–4.34%. Moving from 3,566 to 14,264 linear triangles changed FS by less than 0.003 in each case. The [two mesh levels](examples/fem_reversals/cut.csv) retain tensile warnings. These three calculations also agree within 5% with the corresponding XSLOPE values. They stay in the secondary table because the original comparison treated this case as a sensitivity.
- **Drawdown.** The previous run compared the intermediate stage of the three-stage method with Corps two-stage references. The independent [two-stage runs](examples/fem_reversals/special.csv) now give 0.8282 for 97 versus 0.823 and 0.8709 for 98 versus 0.931. Both fall below one. Reconstructed geometry, fixed circles and the consolidation approximation remain important for 95, 98 and 99.
- **Weak layers.** The revised search splits slices at material interfaces, allows fixed-elevation movement and checks the same candidate at two slice counts. The [compression-only searches](examples/fem_reversals/strict.csv) found no confirmed path for 7 or 9 at 320 slices. The reported values remain diagnostic. The Spencer local path for 9 moved from 0.7794 to 0.6564 against 0.760, increasing the absolute difference from 2.56% to 13.63%. Retaining the lower mechanism exposes a loss of agreement. The earlier [unconfirmed search](examples/fem_reversals/path_trial.csv) illustrates a branch change in problem 9. The final search screens such changes before accepting an improved path.
- **Artesian toe.** For Slide2 72, an independent Richards solve used 12,908 native triangles, prescribed heads of 302 and 227 ft, the four conductivity zones and the workbook conductivity law. With no prescribed minimum thickness the critical toe mass is only 0.82 ft thick. Its FS of 0.8745 differs from 1.149 by −23.89%. Minimum thicknesses of 5 and 10 ft gave 1.1411 and 1.2429. Slide2 does not identify this cutoff. The unrestricted result stays in the table. With the tangent fixed at elevation 197 ft the Bishop and Spencer factors are 1.3370 and 1.3404 versus 1.312. [Flow balance and mechanisms](examples/fem_reversals/dam.csv).
- **Conventions.** Slide2 48 uses the manual’s 1.5 m spacing and 7.5 bond value. The XSLOPE sensitivity uses 1.15 m with fully developed nails. The two wet ordinary-method searches in 52 use the water arc and 1.015 m crack. Applying water force along the base versus using vertical effective weight changes the deep factor from 0.8304 to 1.0264. The primary comparison preserves the baseline convention. [Alternate assumptions](examples/fem_reversals/conventions.csv).
- **Mechanisms.** The [two families for 103](examples/fem_reversals/modes.csv) give governing factors 1.2221, 1.2854 and 1.2854 versus 1.215, 1.290 and 1.315. At strength ratio 1.5 Geo finds a shallower governing surface than Slide2. For 106 all five [Bishop searches](examples/fem_reversals/special.csv) are within 5%. At the closest pile spacing the mechanism can bypass the pile. Soil arching alone does not verify pile bending or shear strength.
- **Unresolved toe.** The [printed Slide2 78 toe circle](examples/fem_reversals/toe.csv) still has no simultaneous force and moment solution. The moment-only factor near 1.195 was excluded. The three other 78 circles have numerical results.

## Coverage and reproducibility

The full test suite passed all 602 tests. The test runner issued one deprecation warning from AnyIO. The archive manifest matched all 132 input digests. The comparison audit checked the original row identities, the direction of crossings and both endpoints of each reported displacement interval.

All 111 [Slide2 inventory entries](examples/fem_reversals/slide_coverage.csv) now have at least one numerical result. Of these, 99 provide direct primary FS comparisons. The remaining 12 have component checks, sensitivity runs or other measurements. The [48 secondary Slide2 results](examples/fem_reversals/slide_context.csv) include force and probability comparisons. They retain the original constant-conductivity sensitivity for problem 38. Use the updated fixed-circle results in [other.csv](examples/fem_reversals/other.csv) for its Richards analysis. The [original Slide2 output](examples/fem_reversals/slide.csv) precedes the additional mechanisms and corrections. Among those unscored sensitivities, problem 105 crosses one in both directions depending on method. Its digitized paths cannot reproduce the full anisotropic search. Problem 11 lacks the nodal excess pressures and problem 109 uses an approximate joint band. This inventory does not cover every variant in the commercial libraries.

There are 132 [archive inputs](examples/fem_reversals/inputs.csv) and 23 published XSLOPE strength-reduction models. The saved FS set contains 126 archive comparisons. Three additional archives have only Spencer context and three have seismic coefficients. The Spencer comparisons use a different method. For rs2_51 the section estimate of 1.6904 differs from the Spencer value of 1.3000 by 30.03%. RS2 includes 95 archive pairs, 17 shared slopes and six dilation comparisons. Six of seven overlapping XSLOPE Pruska pairings agree within 5%. They are reported separately. The [secondary checks](examples/fem_reversals/other.csv) also include 13/14 RS2 strip readings, 1/3 RS2 and 0/3 XSLOPE seismic coefficients within 5%. These are not added to the FS counts.

Geo Freeware ran against published tables, reconstructed inputs and saved XSLOPE values. No external analysis engine was run. This comparison is limited to the existing project inventory. It is not a certification or a reproduction of every commercial verification model. The results include screening calculations, material assumptions and searches with unresolved contact warnings.

The baseline is [the previous comparison](FEM_SECTIONS.md) at commit 784d10e. References include the [RS2 tables](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/rs2.md), [SSRM models](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/ssrm.md), [Slide2 workbook descriptions](https://github.com/njones61/xslope/blob/ebe98702b4332a25f8b8dba665806751fe268ae7/docs/verification/rocscience.md) and the [Slide2 verification manual](https://static.rocscience.cloud/assets/verification-and-theory/Slide2/Slide_SlopeStabilityVerification.pdf). The [project links](examples/fem3d_diagnostics/archive_links.txt) may change. Check file digests before repeating the study.

For a complete run, install the project requirements. Supply the 132 external project files and an XSLOPE checkout at the linked revision. The verification download contains both companion script directories beside the repository. The standalone table audit uses only the Python standard library and the supplied data files. Run these commands in the repository. A full run writes to a new location. Running the audit alone regenerates the tables from the stored raw results.

```sh
python -m examples.run_reversals --archives /path/to/xslz --xslope /path/to/xslope --companion .. --out /tmp/fs-repeat --workers 4
python -m examples.audit_reversals
python -m pytest -q
```
