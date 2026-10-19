"""Fig. 1 data parts (the figure itself was assembled in Visio from these PNGs).
1. v9_scatter_prior3.png: predicted (prior 3, site information including co-pollutants; site held out) against
   observed ln SMC for TSS at NSQD sites with at least 20 events; band = prediction +- 1.645 sqrt(P0), P0 = prior
   error variance of prior 3 for TSS (mean of the leave-one-site-out values, part2_full_record_summary.csv); the
   vertical bar marks the 90% prior interval (labelled P0) at the median prediction (mu-hat_0).
2. v9_prior_curve_bar_prior3.png: the prior density for panel b, drawn so that its 90% bar is as long as the slice
   of the scatter band (scatter placed 1.30 in wide in the figure).
Original: make_fig1_parts_v9.py (P0 was typed in as 0.266508; read here from the summary file).
Inputs: <OUTPUT_ROOT>/geo_smc/part1_geo_smc_oof.csv, <OUTPUT_ROOT>/part2_full_record/part2_full_record_summary.csv.
Outputs: <FIG_DIR>/fig1_parts/. Mathtext uses the Cambria font (Windows)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib                                                # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                  # noqa: E402

VEC = config.FIG_DIR / 'fig1_parts'
VEC.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.linewidth': 0.7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Cambria', 'mathtext.it': 'Cambria:italic', 'mathtext.bf': 'Cambria:bold'})
BLUE, BFILL, DBLUE, AX = '#1f77b4', '#c5dff0', '#0b4f8a', '#404040'
DPI = 600
sm = pd.read_csv(config.P2_DIR / 'part2_full_record_summary.csv')
P0 = float(sm[(sm.pollutant == 'TSS') & (sm.approach == 'Co-monitored prior')].P0.iloc[0])   # TSS, prior 3 (0.2665)
H = 1.645 * np.sqrt(P0)
d = pd.read_csv(config.GEO_DIR / 'part1_geo_smc_oof.csv')
t = d[d.pollutant.eq('TSS') & d.n_events.ge(20)]
x, y = t['Background + co-monitored'].to_numpy(), t.obs.to_numpy()
print('P0', round(P0, 6), 'n', len(x), 'inside band', round(float(np.mean(np.abs(y - x) <= H)), 3))
lo, hi = np.percentile(np.r_[x, y], [1, 99.5]); pad = 0.10 * (hi - lo); lo -= pad; hi += pad
x0 = float(np.median(x))
fig = plt.figure(figsize=(1.08, 1.02), dpi=DPI)
ax = fig.add_axes([0.20, 0.20, 0.76, 0.76])
xx = np.array([lo, hi])
ax.fill_between(xx, xx - H, xx + H, color=BFILL, lw=0, zorder=0)
ax.plot(xx, xx, color=AX, lw=0.6, zorder=2)
ax.scatter(x, y, s=2.2, color=BLUE, alpha=0.55, lw=0, zorder=3)
ax.plot([x0, x0], [lo, x0 - H], color='#6b6b6b', lw=0.5, ls=(0, (1.5, 1.2)), zorder=4)
ax.plot([x0, x0], [x0 - H, x0 + H], color=DBLUE, lw=1.8, solid_capstyle='butt', zorder=5)
ax.plot([x0], [lo], marker='^', ms=3.2, color=DBLUE, clip_on=False, zorder=6)
ax.text(x0, x0 + H + 0.03 * (hi - lo), r'$P_0$', fontsize=8, color=DBLUE, ha='center', va='bottom')
ax.text(x0 + 0.05 * (hi - lo), lo + 0.02 * (hi - lo), r'$\hat{\mu}_0$', fontsize=8, color=DBLUE, ha='left', va='bottom')
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xticks([]); ax.set_yticks([])
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.set_xlabel('Predicted', labelpad=5.5); ax.set_ylabel('Observed', labelpad=2)
fig.savefig(VEC / 'v9_scatter_prior3.png', dpi=DPI, facecolor='white')
plt.close(fig)
slice_in = 0.76 * 1.02 * (2 * H) / (hi - lo) * (1.30 / 1.08)
print('slice_in', round(slice_in, 4))

# prior curve for panel b with a bar as long as the slice (scatter drawn 1.30 in wide)
W, Hh = 1.18, 0.62
fig = plt.figure(figsize=(W, Hh), dpi=DPI)
ax = fig.add_axes([0.02, 0.14, 0.96, 0.84])
z = np.linspace(-3.6, 3.6, 800)
unit = (0.96 * W) / 7.2
sd = (slice_in / 2) / unit / 1.645
p = np.exp(-0.5 * (z / sd) ** 2); k = 1.645 * sd
ax.fill_between(z, 0, p, where=np.abs(z) <= k, color=BFILL, lw=0)
ax.plot(z, p, color=BLUE, lw=1.1); ax.plot([0, 0], [0, 1], color=BLUE, lw=0.8)
for s_ in (-k, k): ax.plot([s_, s_], [0, np.exp(-0.5 * 1.645 ** 2)], color=BLUE, lw=0.6, ls=(0, (2, 1.5)))
ax.axhline(0, color=AX, lw=0.9)
ax.plot([-k, k], [-0.13, -0.13], color=DBLUE, lw=1.8, solid_capstyle='butt', clip_on=False)
ax.set_xlim(-3.6, 3.6); ax.set_ylim(-0.18, 1.05); ax.axis('off')
fig.savefig(VEC / 'v9_prior_curve_bar_prior3.png', dpi=DPI, facecolor='white')
print('saved', VEC)
