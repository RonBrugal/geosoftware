# SPT liquefaction triggering

This level-ground screen uses Youd et al. (2001). It estimates triggering at individual samples. Site amplification, time histories, excess pore pressure generation and post-liquefaction settlement require separate analyses.

## Desktop

1. Open **Subsurface (SPT)**. Set hammer efficiency as a fraction, groundwater depth in feet, atmospheric pressure in psf and correction factors. The same groundwater and stress settings feed N160 and liquefaction. The scalar settings apply across borings.
2. In **SPT samples**, enter measured fines in percent and the rod length correction factor CR where available. A blank falls back to the soil-type fines estimate or default rod factor. Zero fines is a measured value. Asterisks mark estimated fines in the report.
3. In **Unit weights**, enter each layer's top depth in feet and total bulk unit weight in pcf. Start at 0 ft, then use strictly increasing depths. Include boundaries between samples. If the soil gets heavier at groundwater, put a layer boundary there. Use saturated bulk weight below water. The code subtracts hydrostatic pressure at 62.4 pcf. The last layer extends through the deepest sample. An empty table uses the uniform weight. The layer table belongs to the selected boring.
4. Open **Liquefaction**, select the boring, and set magnitude and peak **surface** acceleration in g. Choose **Run** for empirical demand. For site-specific demand, choose **Import stress CSV…** and run again. Use **Use surface PGA** to clear the import. Confirm the source label after changing boring or editing the SPT profile. The desktop clears a profile when its underlying boring is replaced or selection changes.

The terminal uses the same calculations. Keep the main menu session open and use options 1, 2 and 5 for boring entry, corrections and triggering. In the N60 calculator, supply fines and rod factors in sample order. An empty position in a comma-separated list uses the default. Use layer pairs such as `0:115,6:125`. The optional stress file prompt is per boring.

## Peak stress file

Save a UTF-8 CSV with one header and one row per depth, ordered strictly from shallow to deep. Use the first header for feet and psf or the second for metres and kPa. Example values below are illustrative.

```csv
depth_ft,tau_max_psf,sigma_v_eff_psf
5,80,500
15,220,1100
```

```csv
depth_m,tau_max_kpa,sigma_v_eff_kpa
1.5,4,24
4.5,11,52
```

Use positive-down depths, the peak **absolute cyclic shear stress** and the **initial vertical effective stress** from a consistent site-response model. All values must be finite. Peak shear must be nonnegative and initial effective stress positive. Omit any zero-stress surface point. Do not enter a normalized ratio, pore pressure, a raw motion or an already scaled equivalent stress as peak shear. Match the ground datum, water table, earthquake and units to your boring.

The program linearly interpolates both stresses separately at sample depths. No extrapolation is allowed. It applies `CSR = 0.65 × tau_max / sigma_v_eff` once, without a second depth reduction or PGA multiplier. The file supplies demand only. Local overburden still controls SPT normalization and K-sigma. Review the reported file and local initial stresses for consistency. For comparison the program retains `CSR_empirical` from the supplied surface PGA. The importer expects the stated columns, so convert any vendor-specific export first.

## Results and API

A numerical factor of safety (FS) below 1 indicates triggering under this method. Values from 1 to below 1.3 are labeled marginal. Higher values have the program's “safe” label for this screen only. Skipped samples show N/A with a reason. Review the water-table boundary, the clean-sand normalized count limit of 30 and the fines-dominated silt or clayey-sand screening rule separately. A skipped point gives no numerical safety margin.

```python
from soil_properties import store_n_values
from liquefaction import Liquefaction, StressProfile

boring = dict(depths=[5, 10, 15], n_values=[6, 12, 16], soil_types=[2, 2, 2],
              fines_content=[0, 14, None], rod_corrections=[0.8, 0.85, None],
              unit_weight_layers=[(0, 115), (4, 125)])
store_n_values(boring, hammer_efficiency=0.75, gwt_depth=4)
model = Liquefaction({"B": boring}, magnitude=6.9, peak_acceleration_g=0.28,
                     stress_profiles={"B": StressProfile.from_csv("motion.csv")})
result = model.analyze_boring("B")
print(*model.summary(result), sep="\n")
```

Omit `stress_profiles` for empirical demand. Pass a separate profile for each boring that needs imported demand. Direct normalized-count inputs without SPT metadata require an explicit groundwater depth and retain the supplied counts. With saved SPT settings, the program normalizes from N60 using the selected column. Use `store_n_values` after changing blow counts or equipment corrections.

Clients that used 99 as an exclusion code must now test `row["FS"] is None`. A profile with no computed factors has `minimum_fs=None`. Numeric results, including large factors, remain separate from skipped samples.
