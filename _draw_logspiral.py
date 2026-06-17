"""Draw overlapped LogSpiralEarthPressure trial wedges with each trial's Pp.

Standalone script. The figure-drawing logic now lives in gui.plots.draw_logspiral
so the GUI and this script share one routine; this script only sets up inputs,
makes a Figure, calls the shared routine, and saves a PNG.
"""
import matplotlib.pyplot as plt

from main import LogSpiralEarthPressure
from gui.plots import draw_logspiral

H = 10.0
phi = 30.0

lp = LogSpiralEarthPressure(wall_height=H, gamma=120.0, phi=phi,
                            cohesion=200.0, surcharge=250.0,
                            wall_friction_delta=20.0,
                            spiral_segments=200)   # uses defaults: 59 trials, 0.10H -> 3.00H

result = lp.calculate_critical_passive()

fig, ax = plt.subplots(figsize=(14, 9))
draw_logspiral(ax, lp, result)

out = '/Users/diannatorres/PyCharmMiscProject/logspiral_geometry.png'
plt.savefig(out, dpi=140, bbox_inches='tight')
print('Saved:', out)

trials = [t for t in result['trials']
          if 'error' not in t and t['Pp'] > 0]
print(f"\n  All trials swept: {len(trials)}  ({trials[0]['d']:.3f} -> {trials[-1]['d']:.3f})")
print(f"  Pp range across sweep: {min(tr['Pp'] for tr in trials):,.2f}  ...  {max(tr['Pp'] for tr in trials):,.2f}")
print(f"  Critical: d = {result['critical_d']:.4f},  Pp = {result['Pp_critical']:,.2f}")
for w in result.get('warnings', []):
    print('  WARN:', w)
