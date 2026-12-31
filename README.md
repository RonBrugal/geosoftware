# geo freeware

Open a shared site model and switch between 2D and 3D finite element (FEM)
and limit equilibrium (LEM) analyses. See the [site model guide](SITE_MODEL.md)
for the desktop workflow, units and assumptions.

From the repository root, with your Python environment active, run

```sh
python -m pip install -r requirements.txt
python main.py
```

In PyCharm, run [main.py](main.py) for the desktop or add `--cli` for the
terminal calculators. Sample projects are in [examples/sites](examples/sites).

## Following a calculation

[Workspace.calculate](gui/workspace.py) dispatches the selected analysis.
[site_model.py](gui/site_model.py) defines the section and validates its
inputs. [site_project.py](gui/site_project.py) reads and writes projects.

| Analysis | Where to start | Where the calculation happens |
| --- | --- | --- |
| 2D FEM | [stages.run](gui/stages.py) | [StageMaterials](gui/stage_materials.py) assigns soil laws. [Body.increment](section_fem.py) solves the mechanical increment. [stage_results.py](gui/stage_results.py) converts the solution to display fields and member actions. |
| [3D FEM](FEM3D.md) | [Solid](fem3d.py) | [fem3d_mesh.py](fem3d_mesh.py) defines the mesh. [fem3d_kernels.py](fem3d_kernels.py) handles constraints, material returns and factorization. [fem3d_consolidation.py](fem3d_consolidation.py) integrates displacement and pore pressure. |
| [2D LEM](SLOPE.md) | [slope_stability.py](slope_stability.py) | [slope_equilibrium.py](slope_equilibrium.py) solves for equilibrium. [slope_search.py](slope_search.py) generates, screens, refines and audits noncircular surfaces. [slope_water.py](slope_water.py) handles drawdown. |
| [3D LEM](LEM3D.md) | [lem3d.search](lem3d.py) | `_SurfaceSearch` ranks candidate surfaces. `Columns.solve` evaluates the shortlisted sliding masses with the selected equilibrium methods. |

### State and retries

* For 2D FEM, `run` calculates the sequence through the selected stage.
  `solve_stage` handles refinement and retries. Each attempt starts from
  the previous stage's accepted state. A flow-only run skips mechanics.
* For 3D consolidation, `Consolidation` holds the last accepted state.
  `_Step` holds a trial until equilibrium and increment checks pass. A failed
  attempt can split the time interval without advancing material history.
* [result_store.py](gui/result_store.py) matches display records to the model,
  shared inputs and upstream stages. A solver restart needs its own state.
  Plot fields alone do not contain the full material history.

### Adding a result to a report

For a new 2D field, return its values in [stage_results.py](gui/stage_results.py)
and register the label and unit in `result_store.FIELDS`. Include it in
`result_store.ELEMENT` if it has one value per cell. Other fields use one
value per node.

[report_schema.py](gui/report_schema.py) defines section labels, hover help,
defaults and validation. [report_dialog.py](gui/report_dialog.py) handles
selection and preview. [calculation_report.py](gui/calculation_report.py)
builds pages and [report_data.py](gui/report_data.py) writes the review package.

## Testing

Run `python -m pytest -q` for the full suite. For a focused check after a
solver or report change, run

```sh
python -m pytest -q tests/test_engine.py tests/test_fem3d.py tests/test_slope_refinements.py tests/test_lem3d.py tests/test_report.py
```

On a Linux machine without a display, set `QT_QPA_PLATFORM=offscreen`.
Use [SSR-slope](examples/sites/SSR-slope.geo.json) in strength-reduction
mode when checking the example projects.
