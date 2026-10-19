"""Fig. 1b schematic end curves with identical geometry (same 90% width = same target precision):
grey = monitoring only, green = posterior (prior combined with monitoring). Schematic, no data.
Original: make_end_curves.py. Outputs: <FIG_DIR>/fig1_parts/fig1b_curve_grey.png, fig1b_curve_green.png and
end_curves_geo.json (the geometry, for placing the images)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import matplotlib                                                # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                  # noqa: E402

VEC = config.FIG_DIR / 'fig1_parts'
VEC.mkdir(parents=True, exist_ok=True)
DPI = 600
W, HC = 1.181, 0.86            # image size (in), as the original curve images
BASE, PEAK = 0.04, 0.78        # baseline height and peak height (in)
SD = 0.101 * W                 # 90% bounds at +/- 0.166 W, as in the original images
K = 1.645 * SD
STY = {'grey': ('#616469', '#d5d8dc'), 'green': ('#2b9558', '#c7e4d3')}
for name, (lc, fc) in STY.items():
    fig = plt.figure(figsize=(W, HC), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-W / 2, W / 2); ax.set_ylim(0, HC); ax.axis('off')
    z = np.linspace(-W / 2 + 0.07, W / 2 - 0.07, 1200)
    p = BASE + PEAK * np.exp(-0.5 * (z / SD) ** 2)
    ax.fill_between(z, BASE, p, where=np.abs(z) <= K, color=fc, lw=0)
    ax.plot([-W / 2 + 0.01, W / 2 - 0.01], [BASE, BASE], color='#444444', lw=0.8, solid_capstyle='round')
    ax.plot(z, p, color=lc, lw=1.0, solid_capstyle='round')
    ax.plot([0, 0], [BASE, BASE + PEAK], color=lc, lw=0.45)
    hb = BASE + PEAK * np.exp(-0.5 * 1.645 ** 2)
    for s in (-K, K): ax.plot([s, s], [BASE, hb], color=lc, lw=0.45, ls=(0, (2.2, 1.6)))
    fig.savefig(VEC / f'fig1b_curve_{name}.png', dpi=DPI, transparent=True)
    plt.close(fig)
geo = dict(W=W, HC=HC, BASE=BASE, PEAK=PEAK, K=K, bound_top=BASE + PEAK * float(np.exp(-0.5 * 1.645 ** 2)))
with open(VEC / 'end_curves_geo.json', 'w') as f:
    json.dump(geo, f, indent=1)
print(geo)
