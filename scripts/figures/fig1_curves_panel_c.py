"""Fig. 1c schematic prior curves (prior blue; schematic, no data). Geometry in inches, measured from the panel layout.
Left: the NSQD prior. Rows 1 and 2 (right): dashed = the NSQD prior in both rows; row 1 solid = the NSQD model at a
new region (1.36x wider, same centre); row 2 solid = the retrained prior (0.8x as wide, shifted right).
Original: make_c_curves.py. Outputs: <FIG_DIR>/fig1_parts/fig1c_left_nsqd_prior.png, fig1c_row1_shift.png,
fig1c_row2_shift.png and c_curves_geo.json (the geometry, for placing the images)."""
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
BLUE, BFILL, AX = '#1f77b4', '#c5dff0', '#404040'
PX = 1 / 142.4                      # layout px -> in (panel c box = 7.212 in)
W, H = 264 * PX, 116 * PX           # row image
BASE = 5 * PX                       # baseline above the image bottom
XC = 132 * PX                       # NSQD prior centre (x from the image left)
H90 = 54 * PX                       # 90% half-width of the NSQD prior
SD0 = H90 / 1.645
PEAK0 = 84 * PX                     # peak of the NSQD prior
NARROW = 0.8                        # retrained prior, sd relative to the NSQD prior (schematic)
WIDE = 1.36                         # sd ratio, state hold-out vs site hold-out
TICK = XC - 0.8 * H90               # full-record SMC (prior over-predicts; geometry only, not drawn)
SHIFT = XC + 0.6 * H90              # centre of the retrained prior (shifted right, schematic)
z = np.linspace(3.5 * PX, W - 3.5 * PX, 1500)


def solid(ax, c, sd):
    p = BASE + PEAK0 * (SD0 / sd) * np.exp(-0.5 * ((z - c) / sd) ** 2)
    k = 1.645 * sd
    ax.fill_between(z, BASE, p, where=np.abs(z - c) <= k, color=BFILL, lw=0, zorder=1)
    ax.plot(z, p, color=BLUE, lw=1.1, zorder=3, solid_capstyle='round')
    ax.plot([c, c], [BASE, BASE + PEAK0 * SD0 / sd], color=BLUE, lw=0.8, zorder=3)
    hb = BASE + PEAK0 * (SD0 / sd) * np.exp(-0.5 * 1.645 ** 2)
    for s in (c - k, c + k): ax.plot([s, s], [BASE, hb], color=BLUE, lw=0.6, ls=(0, (2, 1.5)), zorder=3)


def dashed(ax, c, sd):
    p = BASE + PEAK0 * (SD0 / sd) * np.exp(-0.5 * ((z - c) / sd) ** 2)
    ax.plot(z, p, color=BLUE, lw=0.9, ls=(0, (3.2, 2.2)), zorder=4)


def row(fn, parts):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    for f, c, sd in parts: f(ax, c, sd)
    ax.plot([2 * PX, W - 2 * PX], [BASE, BASE], color=AX, lw=0.9, zorder=2)
    fig.savefig(VEC / fn, dpi=DPI, transparent=True); plt.close(fig)


geo = dict(W=W, H=H, BASE=BASE, XC=XC, TICK=TICK, SHIFT=SHIFT, PITCH=111 * PX, H90=H90)
with open(VEC / 'c_curves_geo.json', 'w') as f:
    json.dump(geo, f, indent=1)
print(json.dumps(geo, indent=1))
# row 1: the NSQD model at a new region (wider) over the dashed NSQD prior
row('fig1c_row1_shift.png', [(solid, XC, WIDE * SD0), (dashed, XC, SD0)])
# row 2: the retrained prior (narrower, shifted right) over the dashed NSQD prior, as in row 1
row('fig1c_row2_shift.png', [(solid, SHIFT, NARROW * SD0), (dashed, XC, SD0)])
# c left: the NSQD prior itself, drawn solid at exactly the size of the dashed curve in row 1
row('fig1c_left_nsqd_prior.png', [(solid, XC, SD0)])
