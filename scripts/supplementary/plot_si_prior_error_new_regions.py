"""Supplementary Fig. 8 (file name Fig_S15_..., the numbering before the final SI order): the prior SMC in the new
regions for the four priors of Supplementary Fig. 7 (the predictions behind the events needed there).

a, b  Netherlands (target city held out) and Melbourne (target site held out): ratio of the prior SMC to the full-record
      SMC at the target units, per pollutant and prior; points, median over sites; bars, 5th-95th percentiles; log axis;
      dashed line, ratio 1.
c     Error of each prior (RMSE of ln SMC against the observed SMC, noise-corrected) for the nine region-pollutant
      combinations; bars and numbers, medians.

Input: <OUTPUT_ROOT>/part3_generalization/prior_err_abroad.csv (prior errors and stated variances, written by the
transfer analysis, scripts/3_transfer/README.md). Outputs: si_prior_error_new_regions.csv, <FIG_DIR>/<NAME>.png/.pdf,
copied to <SI_DIR>.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import shutil                                                    # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib                                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import paper_palette as C                                        # noqa: E402

GEN = config.P3_DIR
SI = config.SI_DIR
FIG = config.FIG_DIR
NAME = "Fig_S15_prior_error_new_regions"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})

PRI = ["NSQD national mean", "US prior, no local data", "Retrained", "Local mean"]      # as in Supplementary Fig. 7
LAB = {"NSQD national mean": "Prior 1: NSQD national mean, no other local sites",
       "US prior, no local data": "Prior 2: site information, no other local sites",
       "Retrained": "Prior 2 retrained with other local sites",
       "Local mean": "Mean of other local sites"}
COLR = {"NSQD national mean": C.TR_NONE_REF, "US prior, no local data": C.TR_NONE_MODEL, "Retrained": C.ADAPTED,
        "Local mean": C.LOCAL_MEAN}
POLS = {"Netherlands": ["TSS", "TN", "TP", "Cu", "Pb", "Zn"], "Melbourne": ["TSS", "TN", "TP"]}

e = pd.read_csv(GEN / "prior_err_abroad.csv")
e = e[e.prior.isin(PRI)].copy()
e.to_csv(GEN / "si_prior_error_new_regions.csv", index=False)

fig = plt.figure(figsize=(7.2, 3.1))
gs = fig.add_gridspec(1, 3, width_ratios=[6, 3, 3.1], wspace=0.28, left=0.07, right=0.99, top=0.76, bottom=0.17)
W = 0.8 / len(PRI)
for j, (ds, ax) in enumerate(zip(POLS, (fig.add_subplot(gs[0]), fig.add_subplot(gs[1])))):
    ax.axhline(1.0, color="0.55", ls=(0, (3, 2)), lw=0.7, zorder=0)
    for i, pol in enumerate(POLS[ds]):
        g = e[(e.dataset == ds) & (e.pollutant == pol)].set_index("prior")
        for m, p in enumerate(PRI):
            r = g.loc[p]
            x = i + (m - (len(PRI) - 1) / 2) * W
            ax.plot([x, x], [r.q05, r.q95], color=COLR[p], lw=1.0, solid_capstyle="butt", zorder=2)
            ax.plot(x, r.med_ratio, "o", color=COLR[p], mec="0.25", mew=0.4, ms=4.0, zorder=3)
        ax.text(i, -0.10, f"n = {int(g.sites.iloc[0])}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=5.6, color=C.TEXT2)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 20)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xticks(range(len(POLS[ds])))
    ax.set_xticklabels(POLS[ds])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(POLS[ds]) - 0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(ds if ds == "Netherlands" else "Melbourne, Australia", fontsize=7.5)
    if j == 0:
        ax.set_ylabel("Prior SMC / observed SMC")
    ax.tick_params(labelsize=6.2)
    ax.text(-0.16 if j == 0 else -0.24, 1.08, "ab"[j], transform=ax.transAxes, fontsize=9, fontweight="bold")

cx = fig.add_subplot(gs[2])
mk = {"Netherlands": "o", "Melbourne": "^"}
rng = np.random.default_rng(3)
for i, p in enumerate(PRI):
    s = e[e.prior == p]
    for r in s.itertuples():
        cx.plot(i + rng.uniform(-0.16, 0.16), r.rmse_nc, mk[r.dataset], ms=3.6, color=COLR[p], mec="0.25", mew=0.4,
                zorder=3)
    med = float(np.median(s.rmse_nc))
    cx.plot([i - 0.28, i + 0.28], [med, med], color="0.1", lw=1.1, zorder=4)
    cx.text(i, 2.08, f"{med:.2f}", ha="center", va="bottom", fontsize=6.2, color="0.1")
cx.set_xlim(-0.6, len(PRI) - 0.4)
cx.set_ylim(0, 2.2)
cx.set_xticks(range(len(PRI)))
cx.set_xticklabels(["Prior 1", "Prior 2", "Prior 2\nretrained", "Local\nmean"], fontsize=6.0)
cx.tick_params(axis="x", length=0)
cx.axvline(1.5, color="0.8", lw=0.5, zorder=0)
cx.text(0.5, 1.02, "no other\nlocal sites", transform=cx.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.6,
        color=C.TEXT2)
cx.text(2.5, 1.02, "with other\nlocal sites", transform=cx.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.6,
        color=C.TEXT2)
cx.set_ylabel("Prior error (RMSE of ln SMC)")
cx.spines[["top", "right"]].set_visible(False)
cx.tick_params(labelsize=6.2)
cx.text(-0.30, 1.14, "c", transform=cx.transAxes, fontsize=9, fontweight="bold")

h = [plt.Line2D([], [], marker="o", ls="-", lw=1.0, color=COLR[p], mec="0.25", mew=0.4, ms=4.0) for p in PRI]
h += [plt.Line2D([], [], marker=mk[r], ls="", color="0.45", ms=3.6) for r in mk]
fig.legend(h, [LAB[p] for p in PRI] + list(mk), loc="upper center", ncol=3, frameon=False,
           fontsize=5.9, handlelength=1.6, columnspacing=1.6, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
FIG.mkdir(parents=True, exist_ok=True); SI.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"{NAME}.{ext}", dpi=300)
    shutil.copy(FIG / f"{NAME}.{ext}", SI / f"{NAME}.{ext}")
print(e.pivot_table(index=["dataset", "pollutant"], columns="prior", values="med_ratio").round(2).to_string())
print("median RMSE:", e.groupby("prior").rmse_nc.median().round(2).to_dict())
