# Repeating the 2D safety analysis checks

Run from the project root. The results directory must be new. These are CPU-intensive research checks. Limit linear algebra libraries to one thread per worker. The reference engine is optional in Geo Freeware itself.

## Input sets

* For the direct comparison use [XSLOPE d07394b](https://github.com/njones61/xslope/tree/d07394bf8076b19689fce7cfb34d5f9abfb68a92) with the repository's Python package and `docs/verification/files/rocscience` available. Use Gmsh 4.15.2, including its system libraries. The run used Python 3.12. The baseline in `matched_reference.csv` records the previous independent searches from Geo Freeware 5d9bae7 and XSLOPE with identical gravity-only loading and tension cutoffs. Each new paired search reconstructs the input and solves independently.
* For the documented strength-reduction exercises and VP38 use [the earlier workbook tree](https://github.com/njones61/xslope/tree/ebe98702b4332a25f8b8dba665806751fe268ae7). Keep its paths intact. These references match the historical comparison registers.
* For the archive suite obtain the 132 projects listed in [archive_links.txt](../fem3d_diagnostics/archive_links.txt). Compare the SHA-256 hashes in the generated inputs.csv before comparing results across dates. Some hosted archives change.
* The reference columns in [FEM comparisons](../fem_reversals/comparison.csv), [additional checks](../fem_reversals/other.csv) and [PLAXIS and sensitivity checks](../fem_sections/comparison.csv) supply the inventory and historical numbers. A project-specific saved XSLOPE factor takes precedence for the corresponding XSLOPE archive row. Geo predictions always come from the output of a new computation.

## Fast checks and external regression

```sh
python -m pytest -q tests/test_ssr_solver.py tests/test_ssr_library.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen
export PYTHONPATH="$PWD:$PWD/../xslope"
python -m examples.verify_ssr_library --suite matched xslope --matched ../xslope --out ../paired --workers 2
python -m examples.verify_ssr_followup ../paired ../xslope
python -m examples.audit_ssr ../paired --paired-only --extended --out ../paired-summary --check
```

The check returns a nonzero exit on lost resolution, interval separation, new changes of stability classification or an accuracy regression. A flagged result requires investigation. The raw and extended pairs have separate rows. The initial matched runs allow 2,000 iterations and require a full bracket width at most 0.02. The follow-up retests uncertain searches at 6,000 iterations, starting at the original high endpoint, then splitting the largest untested gap. A longer decision supersedes an earlier decision at the same factor. If the upper endpoint is lost, the search tries higher factors. A point requires both equilibrium and sustained movement. The regression compares against a fixed reference independent of the estimated FS.

## Full 2D inventory

```sh
python -m examples.verify_ssr_library --archives ../archives --workbooks ../xslope-old --matched ../xslope --out ../run --workers 4
python -m examples.verify_ssr_followup ../run ../xslope
python -m examples.verify_ssr_followup ../run ../xslope --mesh
python -m examples.verify_ssr_bond_search ../run ../archives
python -m examples.verify_ssr_local ../run ../archives
python -m examples.verify_ssr_native ../run rs2_28a rs2_28b rs2_28c vp009 vp034 --folder ../archives
python -m examples.verify_ssr_ceiling ../run ../archives
python -m examples.audit_ssr ../run --extended --out ../summary
```

The final audit uses the additional confirmation files when present. For the three signed-pressure models and the two more difficult native sections (VP9 and VP34), the 6,000-iteration rechecks retain demonstrated equilibrium and repeat the mobile endpoint. Only longer trials establish movement in those five final brackets. Local RS2-62 tests use at most three extra probes with follow-up at 16,000 for an unresolved band. For remaining open intervals in this subset, a final check probes the midpoint at 16,000 iterations, or the lower quarter if the midpoint already reached the ceiling. The driver includes separate VP20, VP44c and ACADS probes. The 1,500-iteration native screening settings differ from some previous runs. Compare the current and previous factors as whole workflows. The matched mesh series keeps the original 2,000-iteration ceiling for the first comparison.

To add the separate groundwater study, run the accompanying flow.py, core.py and calibration.py from a `groundwater` subdirectory of the run folder with drawflow.py and the project root on the Python path. Pass `--groundwater` to the audit. The calibration uses the day 4 measurements. Compare days 12 and 18 separately. The reference printed for RS2 9b has a disputed time unit. Retain the printed units in any comparison.

## Reading safety evidence

* Open the stage's advanced settings and use **Reinforcement** to enter line stations, EA, tensile capacity, prestress and optional bond properties. Include intermediate stations for distributed transfer. In the UI, lengths are feet. Use force per foot of wall for EA, prestress and tension capacity. Divide by embedded length for the bond limit and again by slip for the elastic bond stiffness. Both entries can be left blank for a coincident displacement constraint.
* Use refinement passes in safety analysis to mark the highest-shear quarter of parent elements. An FS change of at most 2% with both successive intervals strictly on the same side of unity is a repeatability criterion. It cannot establish that the mechanism is physically correct. When using `adaptive_search` directly, supply a rebuild function for custom restraints and nodal pressure.
* The iteration setting is an upper bound. The solver extends its working budget as the residual evolves. A safeguarded tangent correction starts from the last accepted stress history. It accepts a solution with normalized residual at most 1e-5 and relative overstress at most 1e-7. The elastic redistribution path accepts at 1e-4 force residual, or 1e-3 if the last five displacement corrections each remain below 1e-6 times model height. The yield check applies to both paths. Tension and shear limits are checked independently of the force norm.
* Flow diagnostics report relative movement, changes in displacement rate per iteration, residual, yield error, and plastic participation. Participation is the squared weighted sum of plastic multipliers divided by total weight times the weighted sum of their squares. A small fraction indicates concentration. A sustained movement verdict requires active plasticity. This statistic alone cannot identify a continuous slip surface. A short trial can still mistake transient movement for collapse. Select **Use full iteration ceiling** on the Strength reduction page or set `confirm_flow=True` to keep testing to the ceiling unless equilibrium is achieved.
* All 2D checks here use fixed pressures during reduction. Embedded slip is an axial law on straight lines. Separate block contact, bending of facings, opening, and the full coupled hydraulic response require their own verification. The VP60 nail experiments assume mobilization slip of 0.01 or 0.05 ft. The archive does not specify that parameter. Keep those results separate from the scored section comparisons.
