# Geo Freeware 2D solver verification

Geo Freeware was within 5% on 233 of 314 primary comparisons, versus 240 previously. On matched meshes, 14 of 17 slopes produced resolved factors after extended trials. Every resolved pair was within 5%.

| Source | Checks | Prior ≤5% | Now ≤5% | Over 5% | Inconclusive | Mean absolute error | Max absolute error |
|---|---:|---:|---:|---:|---:|---:|---:|
| XSLOPE | 149 | 117 | 112 | 34 | 3 | 3.53% | 13.75% |
| RS2 | 118 | 89 | 86 | 29 | 3 | 3.73% | 17.36% |
| PLAXIS 2D | 47 | 34 | 35 | 12 | 0 | 3.44% | 9.53% |

Of the 314 primary rows, 75 exceeded 5% and 6 did not yield a defensible point estimate. The 32 supplemental comparisons had 23 within 5%. Three Spencer comparisons are shown as context. Repeated meshes, calibration data and paired engine checks are scored separately.

Geo Freeware gave FS above 1.0 against a reference below 1.0 in 6 primary comparisons requiring review, plus the accepted PLAXIS 56-4 comparison. Percentage agreement alone cannot establish safety.

Rows are comparisons to different sources, including overlapping problems, section screens and approximations from figures. Means and maxima use resolved values only. Both current and historical reference values are retained. The archived XSLOPE targets for RS2-28a and VP102 at t=1500 changed. No commercial executable was run.

## Matched calculations

Both Geo Freeware and XSLOPE were run on 17 dry T6 slopes. At a 0.02 full-width criterion, 12 resolved on the first search and 14 after longer trials, versus 11 originally. All intervals overlapped. Mean absolute discrepancy for the 14 resolved pairs was 0.47%, with a maximum of 1.41%. The three remaining intervals are 56-4, 56-5 and 57-6. The registered published comparisons use a different mesh and tolerance.

The extended regression flags 57-5. Both intervals include one. The coarse point estimates are 1.00586 and 0.99707. In a separate mesh study, Geo Freeware returned 1.00781, 0.95313, 0.89844, 0.86719 and 0.86719 at 210, 385, 705, 1,297 and 2,392 elements. Use the fine mesh as a reason to investigate the mechanism. Close agreement on one coarse mesh cannot establish design safety.

All 697 automated tests passed. The comparison regression separately flags the extended 57-5 crossing and the changed results in the primary register.

The two codes matched the 12 analytical compression decisions and agreed to within 6.4e-12 m over 11 elastic and seepage checks. These simple checks do not quantify error in collapse predictions.

## Review list

- Change since the last run — Six prior matches are now unresolved. These cover three signed-pressure models, RS2-28a, 28b and 28c, with one comparison per source. XSLOPE 31c and 62c moved outside tolerance (−5.22% and +7.09%). PLAXIS 58-4 moved inside tolerance (+0.99%).

- Short-term redistribution — RS2-28a at FS 1.60156 appeared to fail at 1,500 iterations, then reached equilibrium at 3,013. Inspect the signed pressure input, time history of the residual and sensitivity to the trial ceiling before accepting these models.

- The native screening budget changed from the previous study. Treat changes in the full register as changes to the overall workflow. The initial paired XSLOPE study kept the 2,000-iteration ceiling and the same mesh and material definitions.

- Above one with a lower reference — RS2-24b-m2.0 (XSLOPE) (1.0049 vs 0.95117), RS2-50 (XSLOPE) (1.0811 vs 0.99805), RS2-24b-m2.0 (RS2) (1.0049 vs 0.95), RS2-50 (RS2) (1.0811 vs 0.93), RS2-54 (RS2) (1.0068 vs 0.92), RS2-P4-VP60 (RS2) (1.0112 vs 0.98). The published PLAXIS 56-4 comparison is accepted at 1.0234 versus 0.99.

- Below one with a higher reference — RS2-16 (RS2) (0.98047 vs 1.02).

- Unresolved safety intervals — RS2-28a [1.6016, 1.8516], RS2-28b [1.5142, 1.5918], RS2-28c [1.3945, 1.5180]. Both sources fall inside each interval. The bounds are too wide for a point estimate. Reaching an iteration ceiling alone cannot establish collapse.

- Slow response — RS2-31b reached equilibrium at 0.96875 after 9,037 iterations. RS2-16 required 8,654 iterations at that factor. Their longer brackets supersede the initial searches. Endpoint decisions can remain sensitive to iteration limits.

- Reinforcement — On the separate five-nail VP60 displacement model, slip at bond mobilization of 0.01 ft gave FS 1.0098 [1, 1.0195] and 0.05 ft gave unresolved [1, 1.0234]. Both trials reached equilibrium at unity. The workbook omits this slip parameter. These are sensitivities. The scored VP60 and jointed facing comparisons retain the original section assumptions. Adding the trial crest band shifts the VP60 section from 1.0112 to 0.9248. The geometry of the inclined crack zone is uncertain, so the crossing remains open.

- Sheet strength — RS2-54 gave 1.0068 versus 0.92 at 10 kN/m. The XSLOPE model at 11.6 kN/m gave 1.0967 versus 1.0371. A straight axial bond law does not validate facing rotation, joint opening or interface separation.

## Groundwater

The 84 separate rows cover 38 RS2 checks and 46 PLAXIS drawdown values. Of the 16 RS2 rows with a nonzero target, 12 were within 5%. The coarse outcrop elevation was 10% low. Three RS2 9b estimates differ from the printed reference by a factor near 60. The time unit remains disputed. Four reference values are zero and 18 are missing. On 16 later-day drawdown elevations the default and calibrated mean absolute errors were 0.787 m and 0.315 m. Calibration used day 4 only.

## Reproduction and evidence

The [run instructions](examples/ssr_review/README.md) explain the six solver changes and their limits. Inspect the [primary and additional comparisons](examples/ssr_review/comparison.csv), [summary](examples/ssr_review/summary.csv), [matched](examples/ssr_review/matched.csv), [extended](examples/ssr_review/extended.csv) and [groundwater](examples/ssr_review/groundwater.csv) tables.

Sources include [XSLOPE verification projects](https://xslope.org/en/latest/verification/rs2/), [Rocscience stress and slope manuals](STAGE_ANALYSIS.md), [PLAXIS 2D material references](ENGINE_COMPARISON.md), [RS2 groundwater verification](https://static.rocscience.cloud/assets/verification-and-theory/RS2/RS2_GroundwaterVerification.pdf) and [Aniskin et al. (2024), Table 3](https://mdpi-res.com/d_attachment/water/water-16-02660/article_deploy/water-16-02660.pdf). The scope is the current project register, excluding superseded historical rows and any external catalogue problems absent from the register.
