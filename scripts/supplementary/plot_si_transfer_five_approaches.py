"""Supplementary Fig. 7 (file name Fig_S18_..., the numbering before the final SI order): storm events needed in the
new regions with monitoring only and four priors (Fig. 4 shows three of these five approaches).

a, b  Netherlands and Melbourne (each site held out in turn): events needed with
      monitoring only; without other local sites: the NSQD national mean (prior 1) and prior 2 (site information without
      co-pollutants); with other local sites: prior 2 retrained on the NSQD and the other local sites, and the mean SMC of
      the other local sites. Bars, events needed; error bars, 95% intervals from 500 cluster resamplings (cities or
      sites), as in Fig. 4.
c     Share of the monitored events saved relative to monitoring only for each prior; points, region-pollutant
      combinations; bars and numbers, medians.

Inputs (<OUTPUT_ROOT>/part3_generalization, written by the transfer analysis, scripts/3_transfer/README.md):
transfer_five_approaches_seeds_boots.pkl (events needed and the paired bootstrap resamples) and
fig4_transfer_events.csv; the three approaches shared with Fig. 4 must reproduce fig4_transfer_events.csv exactly
(checked below). Outputs: transfer_five_approaches.csv (Supplementary Table 4), <FIG_DIR>/<NAME>.png/.pdf, copied to
<SI_DIR>.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import pickle                                                    # noqa: E402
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
PKL = GEN / "transfer_five_approaches_seeds_boots.pkl"
NAME = "Fig_S18_transfer_five_approaches"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})

APP = ["Monitoring only", "National mean", "No local data", "Retraining only", "Local mean"]
LAB = {"Monitoring only": "Monitoring only",
       "National mean": "Prior 1: NSQD national mean, no other local sites",
       "No local data": "Prior 2: site information, no other local sites",
       "Retraining only": "Prior 2 retrained with other local sites",
       "Local mean": "Mean of other local sites"}
STY = {"Monitoring only": ("white", "0.2"), "National mean": (C.TR_NONE_REF, "0.25"),
       "No local data": (C.TR_NONE_MODEL, "0.25"), "Retraining only": (C.ADAPTED, "0.25"),
       "Local mean": (C.LOCAL_MEAN, "0.25")}
POLS = {"Netherlands": ["TSS", "TN", "TP", "Cu", "Pb", "Zn"], "Melbourne": ["TSS", "TN", "TP"]}

d = pickle.loads(PKL.read_bytes())
rows = []
for (ds, pol, app), ks in d["ks"].items():
    if app not in APP:
        continue
    bb = np.asarray(d["boots"][(ds, pol, app)], float)
    bb = bb[np.isfinite(bb)]
    rows.append(dict(dataset=ds, pollutant=pol, approach=app, k=float(np.mean(ks)), lo=np.percentile(bb, 2.5),
                     hi=np.percentile(bb, 97.5), sites=d["meta"][(ds, pol)]["sites"], units=d["meta"][(ds, pol)]["units"]))
t = pd.DataFrame(rows)
# check against Fig. 4
f4 = pd.read_csv(GEN / "fig4_transfer_events.csv")
f4a = {"Monitoring only": "Monitoring only", "No local data": "Site information, no local data",
       "Retraining only": "Site information, retrained with other local sites"}
chk = t[t.approach.isin(f4a)].assign(approach=lambda x: x.approach.map(f4a)).merge(
    f4, on=["dataset", "pollutant", "approach"], suffixes=("", "_f4"))
assert len(chk) == 27 and np.allclose(chk[["k", "lo", "hi"]].to_numpy(), chk[["k_f4", "lo_f4", "hi_f4"]].to_numpy())
mon = t[t.approach == "Monitoring only"].set_index(["dataset", "pollutant"]).k
t["share"] = [100 * (mon[(r.dataset, r.pollutant)] - r.k) / mon[(r.dataset, r.pollutant)] for r in t.itertuples()]
t.to_csv(GEN / "transfer_five_approaches.csv", index=False)

fig = plt.figure(figsize=(7.2, 3.1))
gs = fig.add_gridspec(1, 3, width_ratios=[6, 3, 3.1], wspace=0.28, left=0.07, right=0.99, top=0.80, bottom=0.17)
W = 0.84 / len(APP)
for j, (ds, ax) in enumerate(zip(POLS, (fig.add_subplot(gs[0]), fig.add_subplot(gs[1])))):
    for i, pol in enumerate(POLS[ds]):
        g = t[(t.dataset == ds) & (t.pollutant == pol)].set_index("approach")
        for m, a in enumerate(APP):
            z = g.loc[a]
            x = i + (m - (len(APP) - 1) / 2) * W
            ax.bar(x, z.k, W * 0.88, color=STY[a][0], edgecolor=STY[a][1], lw=0.5, zorder=2)
            ax.errorbar(x, z.k, yerr=[[max(z.k - z.lo, 0)], [max(z.hi - z.k, 0)]], fmt="none", ecolor="0.2",
                        elinewidth=0.5, capsize=0, zorder=3)
            if z.k == 0:
                ax.text(x, 0.15, "0", ha="center", va="bottom", fontsize=5.6, color="0.2")
        ax.text(i, -0.10, f"n = {int(g.sites.iloc[0])}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=5.6, color=C.TEXT2)
    ax.set_xticks(range(len(POLS[ds])))
    ax.set_xticklabels(POLS[ds])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(POLS[ds]) - 0.45)
    ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(ds if ds == "Netherlands" else "Melbourne, Australia", fontsize=7.5)
    if j == 0:
        ax.set_ylabel("Number of monitored events needed")
    ax.tick_params(labelsize=6.2)
    ax.text(-0.16 if j == 0 else -0.24, 1.08, "ab"[j], transform=ax.transAxes, fontsize=9, fontweight="bold")

# c: share saved by prior
cx = fig.add_subplot(gs[2])
pri = APP[1:]
mk = {"Netherlands": "o", "Melbourne": "^"}
rng = np.random.default_rng(3)
for i, a in enumerate(pri):
    s = t[t.approach == a]
    for r in s.itertuples():
        cx.plot(i + rng.uniform(-0.16, 0.16), r.share, mk[r.dataset], ms=3.6, color=STY[a][0], mec="0.25", mew=0.4,
                zorder=3)
    med = float(np.median(s.share))
    cx.plot([i - 0.28, i + 0.28], [med, med], color="0.1", lw=1.1, zorder=4)
    cx.text(i, 104, f"{med:.0f}%", ha="center", va="bottom", fontsize=6.2, color="0.1")
cx.axhline(0, color="0.55", ls=(0, (3, 2)), lw=0.7, zorder=1)
cx.set_xlim(-0.6, len(pri) - 0.4)
cx.set_ylim(min(-20.0, float(np.floor(t[t.approach.isin(pri)].share.min())) - 4), 112)   # every case drawn
cx.set_xticks(range(len(pri)))
cx.set_xticklabels(["Prior 1", "Prior 2", "Prior 2\nretrained", "Local\nmean"], fontsize=6.0)
cx.tick_params(axis="x", length=0)
cx.axvline(1.5, color="0.8", lw=0.5, zorder=0)
cx.text(0.5, 1.02, "no other\nlocal sites", transform=cx.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.6,
        color=C.TEXT2)
cx.text(2.5, 1.02, "with other\nlocal sites", transform=cx.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.6,
        color=C.TEXT2)
cx.set_ylabel("Share of monitored events saved (%)")
cx.spines[["top", "right"]].set_visible(False)
cx.tick_params(labelsize=6.2)
cx.text(-0.30, 1.14, "c", transform=cx.transAxes, fontsize=9, fontweight="bold")

h = [plt.Rectangle((0, 0), 1, 1, facecolor=STY[a][0], edgecolor=STY[a][1], lw=0.5) for a in APP]
h += [plt.Line2D([], [], lw=0)] + [plt.Line2D([], [], marker=mk[r], ls="", color="0.45", ms=3.6) for r in mk]
fig.legend(h, [LAB[a] for a in APP] + ["", "Netherlands", "Melbourne"], loc="upper center", ncol=4, frameon=False,
           fontsize=5.9, handlelength=1.4, columnspacing=1.2, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
FIG.mkdir(parents=True, exist_ok=True); SI.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"{NAME}.{ext}", dpi=300)
    shutil.copy(FIG / f"{NAME}.{ext}", SI / f"{NAME}.{ext}")
med = t[t.approach != "Monitoring only"].groupby("approach").share.median().round(1)
print("medians:", med.to_dict())
print("n saved (share>0):", t[t.approach != "Monitoring only"].groupby("approach").share.apply(lambda s: int((s > 0).sum())).to_dict())
