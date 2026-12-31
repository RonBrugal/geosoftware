# geo freeware site model

For finite-width analysis, see [3D FEM](FEM3D.md) and [3D limit equilibrium](LEM3D.md).

Run the following commands in the repository root with your Python environment active.

```sh
python -m pip install -r requirements.txt
python main.py
```

In PyCharm, run `main.py` to open the desktop GUI. The example terrace starts with three soil layers, a water table and a 350 psf surface load. Use **Subsurface (SPT) → Add boring** to enter field data. To add a structure, select **Footing**, **Wall**, **Pile** or **Anchor** under **Objects** and check **Include in site**.

Use **New** for a flat template with one soil, one empty boring and no enabled structures. The supplied numerical values are examples throughout the program. Replace them with project data and review every calculation independently.

The terminal menu is available with `python main.py --cli`. The desktop also runs with `python -m gui.app`.

## One model, four analysis modes

**Model** returns to the editable section. The toolbar changes methods without copying the project. The active stage, soils, water, loads, objects and undo history stay in place. Check which objects the selected method actually uses.

| Mode | Setup | Calculation and review |
|---|---|---|
| FEM 2D | Use **Phases** to set the mesh and stage options. **Mesh** shows the initial triangles. | Choose deformation and flow, groundwater flow or strength reduction. **Calculate** runs through the active stage. Inspect field values with the cursor. |
| FEM 3D | **Solid inputs** sets the transverse extent, patch and solver. **Mesh** previews the active section swept along Y. | **Calculate** solves a single stage. Rotate the plot and use **Section** for the peak marker. The sweep has one pressure patch and excludes embedded structures and prior stage history. |
| LEM 2D | **Slip search** opens the method, slice count and search parameters. | **Calculate** searches for the critical surface. Review the factor of safety and warnings in **Report**. Drawn piles and walls do not automatically reinforce the slip surface. |
| LEM 3D | **Column search** sets width, trial surfaces, discretization, seismic forces and method. | **Calculate** shows a 3D slip surface colored by depth. Use **View on model** to see its largest sampled section. Review the [limitations and verification results](LEM3D.md) before interpreting FS. |

In **LEM 3D**, choose **Analysis** for static, rapid drawdown, transient flow or probability studies. **Slip surface** includes noncircular refinement and weak-layer tracking. **Strength** selects Mohr–Coulomb, Hoek–Brown or bedding for the selected band. **Member resistance** is opt-in. Check the capacities, water inputs and column resolution before interpreting the result.

**Results** and **Overlay** access the shared results for this stage. Saved projects keep section overlays and report text. Recalculate to regenerate interactive 3D plots. Supplementary methods under **Checks** use the selected site's data and their own calculation methods. For settlement and pile checks use a FEM mode. Earth retention checks are available in both analysis families. After switching stages, review local edits before applying updated site inputs.

## Print a calculation review

Choose **Report…** on the shared toolbar or press **Ctrl+P** (**Command+P** on macOS). This opens a project-wide print preview from any analysis mode. It keeps the active stage and model view unchanged.

1. Calculate the stages and checks you want to review. The report uses stored results. Opening the report does not start a solver. Stages without results appear as **Model only**. Manual or unlinked calculations are outside the model archive.
2. Use **Contents** to choose stages and sections. The default includes the cover, results index, section drawings, material and SPT inputs, active objects, loads, boundary conditions, stage options, stored solver output, warnings and selected plots. Turn on extended material parameters, every stored 2D map or individual 2D slice forces for a longer appendix.
3. Enter project number, client, location, author, reviewer, revision and design assumptions in **Project details**. Choose **Keep project details** or complete an export or print. Save the site project to retain the entries on disk. The reviewer field is informational and does not certify approval.
4. Pick US Letter or A4 and inspect the preview. Use the page selector to jump to a result. **Save PDF…** exports the preview. **Print…** opens the system print dialog with page range selection.

**Save package…** writes a ZIP. It includes the PDF, an index, and the complete **Model.geo.json** snapshot, including all stages, samples and saved results. Unchecking a stage or section only filters the printed pages and stage selection controls the exported stage folders. Review the entire project for sensitive data before sharing the ZIP. Share only the PDF when you want to limit the included data.

The selected stage folders include available nodal and element fields, histories, member actions, reduction trials and panel output. New linked runs can also record the plotted figure, inputs, 2D slip slices, 3D slip geometry or 3D solid displacements and connectivity. Open **Model.geo.json** to inspect the model. Captured panel inputs document the run and do not repopulate temporary editors. Earlier project files can lack that evidence. Recalculate those panels to include it. The archive retains the latest linked result per calculation and stage. Save a separate package for each alternative before changing its inputs.

## Analyze construction stages
See [the engine comparison](ENGINE_COMPARISON.md) for supported formulations and benchmark differences.

Open `examples/sites/Staged-terrace.geo.json` and select **FEM 2D → Phases**. The supplied settings use a water line for initial ground, five days of transient seepage during drainage works, then two days of construction with an elastoplastic soil model. The separate results file supplied with this release includes the computed maps. Use **Run through** to choose the last stage, then **Run deformation + flow**. Select a row in the lower table and a field, then **View on model**. Use the **Overlay** selector to change fields. See [Stage analysis and verification](STAGE_ANALYSIS.md) for assumptions and analytical comparisons.

Each row under **FEM 2D → Phases** includes **FEM…** for initial stresses, edge restraints, drainage, quadratic triangles and adaptive refinement. Under **Soils** set Mohr–Coulomb dilation and tensile strength. Under **Objects** set contact and anchor pullout properties. Try `MC-strip.geo.json` or `Contact-footing.geo.json` with **Run deformation + flow**. For `SSR-slope.geo.json`, use **FEM strength reduction**, inspect the factor bracket and choose the shear strain map. Read the [numerical limitations](STAGE_ANALYSIS.md#fem-strength-reduction) before interpreting the result.

## Try the original CAD example

Open `examples/sites/North-terrace.geo.json`. It contains fictitious data in US units. Start in **03 Foundation loading**, select **LEM 2D**, press **Calculate**, review the warnings and select **View on model**. Click the orange lens for its vertices. Under **Objects**, select **Pile 2** and check the analysis target before running **FEM 2D → Checks → Piles → Lateral Pile (p-y)**. Save any plot you want to keep before changing stages.

Choose **02 Drainage works** and go to **Draw → Solve flow**. Move the cursor over the section to read total head H and pressure head ψ. The example deliberately illustrates a negative pressure warning. Check saturation before interpreting these head values.

## First run

1. Edit the name at the top. The drawing uses station and elevation in feet. Elevations increase upward. Depths in analysis forms are positive downward. Check individual field labels for pcf, psf, ksf, inches and force units.
2. Under **Geometry**, select ground, water or a material base. Drag a point vertically or double-click a coordinate in the table. **+ Station** inserts a vertical column through every line by linear interpolation. Select **Edit** to resume dragging. Changing a station moves all vertices at that station. Zoom with the wheel, drag with **Pan** or the middle mouse button, and use **Fit** to reset. Turn off 1 ft snapping for finer placement.
3. In **Soils**, click a layer, change its strength, weight, stiffness, name or color, and use **Split band** to insert another material. The lower half starts as a copy. Edit its properties separately. Removing a layer extends its neighbor. Inspect the dotted sand and dashed clay fills. Layer contacts cannot cross. Keep water at or below grade.
4. In **Objects**, choose the footing, pile, wall, anchor, strip or a boring. Set **Include in site** for the structures you want. Drag the labels or enter a station. The anchor attaches to the wall. Hiding objects via **Show objects** only changes the display. Use the separate strips and drawn loads for slope surcharges.
5. In **Checks → Subsurface → Subsurface (SPT)**, enter actual samples and correction factors. Use **Add boring** to create more locations, then move them under **Objects**. Verify the computed profile for each one. The boring's water depth and bulk weights are sampled from the drawing. Soil codes, fines and field counts are independent observations. Empty or invalid borings are excluded from calculations.
6. Choose an item under **Checks**. Review the banner describing the transfer, check the method and other local settings, then press **Run check**. Read the full results and warnings. Use **View on model** to return to the active section. Save the plot from its toolbar. **Export** in the section view saves a PNG of the current section view.
7. Save the site as a `.geo.json` project. **Open** reloads the section, materials, objects, boring stations, sample cells and SPT corrections. Version 3 saves stages, solver settings, computed fields and successful calculator overlays with their result text. Local calculator form settings, imported stress files and plot windows last for this session only. Opening a version 1 project gives each material an example conductivity of 1 ft/day. Review these before solving flow. Use Save as to retain the old file. An example is included in `examples/sites/Terrace.geo.json`.

Changes in the model clear results. Unedited forms refresh when reopened. If a calculator has local edits, **Apply site** replaces the transferred fields, including edited slope JSON or pile layer tables. Other analysis settings remain local. For supplementary checks, **Use manual inputs** keeps the current form as a separate calculation. Review it from scratch, particularly when the site has no suitable data. Boring selectors still refer to current SPT data.

Undo and redo cover section edits. Adding or deleting a boring resets section history. Sample table edits are independent.

## CAD editing and analysis

- **Region** starts a polygon. Select a soil under **Draw**, click vertices, then click the first vertex or press Enter. Backspace removes a draft point and Esc cancels. Drag vertices in both directions or edit their exact coordinates in the table. Select a row and use **+ Vertex** to split an edge. You can use **Soils → + Soil** to create an independent material without splitting a band. A referenced material must be reassigned before removal.
- Polygons can cross band contacts, overlap and be concave. The last drawn region wins in overlaps. Keep each polygon simple and within grade and the drawn floor. Holes are unsupported. At vertical edges the section uses the right-hand column, with a left limit at the far right model edge. A polygon stops at the drawn floor even when the last band continues. Use adequate slice and mesh resolution for thin regions.
- **Objects → Duplicate** creates another footing, pile, strip or wall. Walls carry their own optional anchor. Drag the label or enter the exact station. Check for overlaps. Duplication selects the new analysis target. Selecting a different object for editing leaves the target unchanged until you choose **Use for analysis**. The wall and anchor share their target. Use **Remove** for copies or turn off the original. All enabled strips apply together.
- **+ Stage** creates a copy after the active construction stage. The stage menu renames or deletes a stage. Edit ground, water, soil regions, structures, loads and targets independently in each stage. Model excavation by adjusting the ground and any affected underlying contacts. Changes do not propagate to later copies. Boring IDs, sample depths below grade and corrections are shared. Stations are per stage. Review sample depths after grading changes. Use **FEM 2D → Phases** for linked calculations. Supplementary checks still use one stage at a time.
- **+ BC** starts a graphical boundary condition. Choose the type under **Draw**, then click the two horizontal limits. For water, the first click also sets the elevation. Select a condition by its label or the list. Drag its endpoints on grade or edit the table. All new values are examples to review.

| Draw tool | Solver input |
|---|---|
| Surface load | Slope stability and the deformation solver use linearly varying vertical pressure between left and right stations in psf. Equal values give a uniform surcharge. Overlaps and strips add together. |
| Pond | Slope stability and the deformation solver apply external hydrostatic forces below the pool elevation. Set internal groundwater independently. Pond spans cannot overlap. |
| Fixed head | **Solve flow** prescribes total head in ft along the ground span. Use at least one span. Keep separate head spans apart. |
| Recharge | **Solve flow** adds flux in ft/day per horizontal area, positive inward. Prefer distinct head and recharge spans. |

**Solve flow** uses steady, fully saturated Darcy flow with independent horizontal and vertical conductivities on linear triangular elements, with no flow on unassigned boundaries. Enter hydraulic conductivity in ft/day under **Soils**. Ground, floor and span endpoints are meshed explicitly. Interior soil assignments use the element centroid. Check mesh convergence around small features or large contrasts. The head map colors each element by mean head. White contours are equally spaced between the minimum and maximum. The cursor interpolates nodal head. A negative ψ is a warning to check whether a saturated model applies. This separate calculation hides the drawn water line while displayed and never overwrites it. For unsaturated or transient behavior, use **FEM 2D → Phases** and select a Richards option.

**Overlay** selects one result at a time or **Model only**. Slip surfaces and slices are transformed back to the original station and elevation. Wall pressure and lateral pile displacement profiles are normalized for visibility, with depth in model units. The + arrow shows the positive axis of each diagram. Liquefaction factors appear at evaluated sample depths. Other checks show summary callouts at their analysis locations. Review full results in the calculator, especially local edits and warnings. A manual snapshot has no site overlay. Stage changes display that stage’s saved results. Edits invalidate affected results and downstream history.

## How the section is used

| Analysis | Site inputs and limits |
|---|---|
| Bearing capacity | Footing dimensions, load from gross pressure times area, water and one representative material at the base. Check local slopes and load inclination separately. |
| Footing on sand | Gross pressure and local water and weights at the footing. Select a representative SPT boring for sample stiffness. A zero water depth means water at grade. Check whether the sand correlations apply. |
| Mat | Rectangle dimensions and gross pressure less total excavated weight. Flexible models use SPT stiffness. Rigid models use the base material modulus for a homogeneous surface half-space. For a circle, B is interpreted as diameter. Check load conventions when changing shape or depth. |
| Consolidation | First clay interval under the footing, average overburden weight, local water, net pressure, e₀, Cc and Cv. This calculator uses one bulk clay weight. Verify drainage, stress history and creep parameters. |
| Slope stability | Ground, band contacts, regions, drained properties, water line, ponds, strips and drawn loads. The solver translates the toe to the origin and mirrors a descending section. Check complex terrain and search limits. The last layer extends downward. Water can be changed locally to dry, depth or pressure ratio. For seepage, rapid drawdown, other loads and reinforcement use the advanced dialog and [SLOPE.md](SLOPE.md). Coordinates there use the solver datum. |
| Earth pressure and log spiral | Wall height and uniform surface soil. Log spiral includes the wall surcharge. In the pressure panel the uniform surcharge applies to FHWA mode. Check water effects separately. |
| Retaining wall | Local crest, height, width, front cover, surcharge and representative front, retained and bearing materials. The rear head uses centerline water depth and the front head is capped at the cover. Review drainage, wall shape, interface friction, resistance assumptions and overburden. |
| Tieback | Assigned soil bond code, bond length, diameter and inclination. The drawn bond is schematic. Verify the bonded material and tendon properties. |
| Axial and lateral piles | Circular pile dimensions and interpolated layer thicknesses at the pile. Sand uses φ′ only. Clay uses undrained Su. The lateral defaults are API sand and Matlock soft clay. Check their applicability. The last material continues to the toe. |
| Liquefaction | Corrected SPT data and water and weight profile at the selected boring. Set earthquake demand and check the exclusions and validity limits. |

The model is a 2D cross-section. Up to 100 stages, 100 regions per stage and 256 vertices per polygon are supported. Background bands are continuous. Geometry supports single-valued lines with 2–250 common stations, up to 30 layers and a minimum thickness of 0.05 ft. The water line represents hydrostatic head. Bonded structural members interact with soil in the new deformation solver. Sidebar checks remain separate. A wall does not automatically excavate the ground, and anchors or piles do not automatically provide slope resistance. For a real design, verify the analysis model, idealizations and units against the intended load case.
