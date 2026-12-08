"""Supplementary Fig. 10 (file name Fig_S17_..., the numbering before the final SI order): what sets the events a
prior saves in the new regions (the NSQD counterpart is plot_si_saving_factors_us.py, Supplementary Fig. 9).
Events needed (fraction of monitoring only)
a, against the prior's error, with the Kalman-filter theory for a prior variance stated equal to the actual error:
   1 - (sigma*/RMSE)^2;
b, the same fraction against the prior variance stated to the filter relative to the realized prior MSE (b), each
   relative to its R, because the filter weighs the prior against each event by P0/R and R without local data comes
   from the NSQD: b = (P0 / R given to the filter) / (MSE / realized R); dashed, monitoring only; black dashed, the
   USA fit of Supplementary Fig. 9b;
c, against the theory with the stated variance (a = MSE/sigma*^2, b as in b; f_needed = smallest f from which
   a(1 + f a b^2)/(1 + f a b)^2 stays <= 1; Supplementary Note 1).

Colour = how prior 2 (site information, trained on NSQD) was used (no local data / retrained with other local sites);
marker = region.
Inputs: <OUTPUT_ROOT>/part3_generalization/fig4_transfer_events.csv (events needed) and prior_err_abroad.csv (prior
errors, stated variances and R), written by the transfer analysis (scripts/3_transfer/README.md);
<OUTPUT_ROOT>/Fig_S16_what_sets_saving_usa_bfit_events.csv (plot_si_saving_factors_us.py).
Outputs: si_what_sets_saving_points.csv, <FIG_DIR>/<NAME>.png/.pdf, copied to <SI_DIR>.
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
from matplotlib.lines import Line2D                              # noqa: E402
from matplotlib.patches import Patch                             # noqa: E402
import paper_palette as C                                        # noqa: E402

OUT = config.OUTPUT_ROOT
GEN = config.P3_DIR
SI = config.SI_DIR
FIG = config.FIG_DIR
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})

SIG2 = (np.arcsinh(0.5) / 1.6449) ** 2                      # sigma*^2: target-implied error variance (ln scale)
NOLOC, RETR = C.TR_NONE_MODEL, C.ADAPTED                    # as in Fig. 4
REG = {"Netherlands": "o", "Melbourne": "^"}


def f_needed(a, b, fmax=3.0, n=30001):
    f = np.linspace(0, fmax, n)
    g = a * (1 + f * a * b ** 2) / (1 + f * a * b) ** 2
    bad = np.where(g > 1 + 1e-12)[0]
    return 0.0 if bad.size == 0 else f[min(bad[-1] + 1, n - 1)]


err = pd.read_csv(GEN / "prior_err_abroad.csv")
ev = pd.read_csv(GEN / "fig4_transfer_events.csv")
kmon = ev[ev.approach == "Monitoring only"].set_index(["dataset", "pollutant"]).k
rows = []
for (ds, pol), g in err.groupby(["dataset", "pollutant"]):
    g = g.set_index("prior")
    for lab, p0lab, rlab, evlab, col in (
            ("US prior, no local data", "P0 used: US no local (state held out)", "R used: US no local (NSQD)",
             "Site information, no local data", NOLOC),
            ("Retrained", "P0 used: retrained (mean over targets)", "R used: retrained (mean over targets)",
             "Site information, retrained with other local sites", RETR)):
        rmse = g.at[lab, "rmse_nc"]
        p0 = g.at[p0lab, "rmse"] ** 2                          # stored as an SD
        r_used, r_real = g.at[rlab, "rmse"], g.at["R (mean within-site var ln EMC)", "rmse"]   # stored as variances
        k = ev[(ev.dataset == ds) & (ev.pollutant == pol) & (ev.approach == evlab)].k.iloc[0]
        a, b = rmse ** 2 / SIG2, (p0 / r_used) / (rmse ** 2 / r_real)    # stated P0/R relative to realized MSE/R
        rows.append(dict(ds=ds, pollutant=pol, approach=lab, col=col, rmse=rmse, a=a, b=b,
                         f_obs=k / kmon[(ds, pol)], f_honest=f_needed(a, 1.0), f_pred=f_needed(a, b)))
ab = pd.DataFrame(rows)
ab.to_csv(GEN / "si_what_sets_saving_points.csv", index=False)
# ---- new regions (the NSQD counterpart is plot_si_saving_factors_us.py): a error, b stated variance, c both
NAME = "Fig_S17_what_sets_saving_new_regions"
ab["shift"] = ab.f_obs - ab.f_honest
LBL = {("Netherlands", "TSS", "US prior, no local data"): "NL TSS", ("Netherlands", "TN", "US prior, no local data"): "NL TN",
       ("Melbourne", "TSS", "US prior, no local data"): "Melb. TSS", ("Melbourne", "TSS", "Retrained"): "Melb. TSS",
       ("Netherlands", "Zn", "US prior, no local data"): "NL Zn", ("Netherlands", "TN", "Retrained"): "NL TN",
       ("Melbourne", "TN", "Retrained"): "Melb. TN"}


def pts(ax, xcol, ycol, offs):
    for _, r in ab.iterrows():
        ax.plot(r[xcol], r[ycol], REG[r.ds], color=r.col, mec="white", mew=0.5, ms=4.6, zorder=4)
    for key, (dx, dy) in offs.items():
        r = ab[(ab.ds == key[0]) & (ab.pollutant == key[1]) & (ab.approach == key[2])].iloc[0]
        x, y = r[xcol], r[ycol]
        tx = x * dx if ax.get_xscale() == "log" else x + dx
        ax.annotate(LBL[key], (x, y), (tx, y + dy), fontsize=5.6, color="0.25", ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="0.55"))


fig, (pa, pb, pc) = plt.subplots(1, 3, figsize=(7.2, 2.75))
for ax in (pa, pc):
    ax.axhline(1.0, color="0.55", ls=(0, (3, 2)), lw=0.7, zorder=0)
    ax.set_ylim(-0.05, 1.5)
xx = np.linspace(0.005, 2.0, 600)
pa.plot(xx, np.clip(1 - SIG2 / xx ** 2, 0, None), color="black", lw=1.0, zorder=2)
pa.axvline(np.sqrt(SIG2), color="0.55", ls=":", lw=0.7, zorder=0)
pa.text(1.98, 1.02, "monitoring only", fontsize=5.6, color="0.4", ha="right", va="bottom")
pa.text(1.98, 0.93, "theory", fontsize=5.8, color="black", ha="right", va="top")
pa.set_xlim(0, 2.0)
pts(pa, "rmse", "f_obs", {("Netherlands", "TSS", "US prior, no local data"): (-0.2, 0.1),
                          ("Netherlands", "TN", "US prior, no local data"): (-0.12, 0.17),
                          ("Melbourne", "TSS", "US prior, no local data"): (0.45, -0.02),
                          ("Melbourne", "TSS", "Retrained"): (0.45, -0.1),
                          ("Netherlands", "Zn", "US prior, no local data"): (0.12, -0.17)})
pa.set_xlabel("Prior error (RMSE of ln SMC)")
pa.set_ylabel("Events needed\n(fraction of monitoring only)")
pa.set_title("Prior error", fontsize=7.5)

# b: events needed (as in a and c) against the stated variance relative to the realized MSE (axes as in
# Supplementary Fig. 9b)
pb.axhline(1.0, color="0.55", ls=(0, (3, 2)), lw=0.7, zorder=0)
pb.axvline(1.0, color="0.55", ls=":", lw=0.7, zorder=0)
pb.text(13, 1.02, "monitoring only", fontsize=5.6, color="0.4", ha="right", va="bottom")
uf = pd.read_csv(OUT / "Fig_S16_what_sets_saving_usa_bfit_events.csv").iloc[0]   # USA fit (Supplementary Fig. 9b)
xb = np.exp(np.linspace(np.log(uf.b_min), np.log(uf.b_max), 300))
Lx = np.log(xb)
yb = uf.c0 + uf.cL * Lx ** 2 * (Lx < 0) + uf.cR * Lx ** 2 * (Lx > 0)
pb.plot(xb, yb, color="0.15", lw=1.0, ls=(0, (4, 2)), zorder=2)
pb.text(xb[0] * 1.25, yb[0], "USA fit", fontsize=5.8, color="0.15", ha="left", va="center")
pb.set_xscale("log")
pb.set_xlim(0.08, 14); pb.set_ylim(-0.05, 1.5)
pb.set_xticks([0.25, 0.5, 1, 2, 4, 8]); pb.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"]); pb.minorticks_off()
pts(pb, "b", "f_obs", {("Netherlands", "TSS", "US prior, no local data"): (1.0, 0.14),
                       ("Netherlands", "TN", "US prior, no local data"): (1.25, 0.12),
                       ("Melbourne", "TSS", "US prior, no local data"): (2.4, 0.10),
                       ("Melbourne", "TSS", "Retrained"): (2.4, -0.12),
                       ("Netherlands", "Zn", "US prior, no local data"): (0.55, -0.14),
                       ("Melbourne", "TN", "Retrained"): (1.8, 0.1)})
pb.text(0.95, 1.49, "← more certain", fontsize=5.6, color="0.35", ha="right", va="top")
pb.text(1.05, 1.49, "less certain →", fontsize=5.6, color="0.35", ha="left", va="top")
pb.set_xlabel("Stated prior variance / realized prior MSE")
pb.set_ylabel("Events needed\n(fraction of monitoring only)")
pb.set_title("Stated prior variance", fontsize=7.5)

pc.plot([-0.05, 1.6], [-0.05, 1.6], color="black", lw=0.9, zorder=1)
pc.text(1.29, 0.92, "1:1", fontsize=5.8, color="black", ha="right", va="top")
pts(pc, "f_pred", "f_obs", {("Netherlands", "TSS", "US prior, no local data"): (-0.08, -0.13),
                            ("Netherlands", "TN", "US prior, no local data"): (-0.25, 0.12),
                            ("Melbourne", "TN", "Retrained"): (0.2, 0.08),
                            ("Melbourne", "TSS", "US prior, no local data"): (-0.3, -0.12),
                            ("Netherlands", "Zn", "US prior, no local data"): (0.08, -0.18),
                            ("Netherlands", "TN", "Retrained"): (0.12, 0.12)})
rr = np.corrcoef(ab.f_obs, ab.f_pred)[0, 1]
pc.text(0.97, 0.04, f"r = {rr:.2f}", transform=pc.transAxes, fontsize=5.8, color="0.25", ha="right", va="bottom")
pc.set_xlim(-0.05, 1.6)                                  # every case drawn (Dutch TSS without local data at 1.51)
pc.set_xlabel("Theory from error and stated variance")
pc.set_title("Error and stated variance", fontsize=7.5)
for ax, l in zip((pa, pb, pc), "abc"):
    ax.text(-0.27 if l != "c" else -0.12, 1.07, l, transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.2)
fig.tight_layout(w_pad=1.0, rect=(0, 0.13, 1, 1))
# legend as in Supplementary Fig. 9: colour = prior (patches), symbol = region; lines labelled in the panels
hb = [Patch(facecolor=NOLOC, edgecolor="none", label="Prior 2, no local data"),
      Patch(facecolor=RETR, edgecolor="none", label="Prior 2, retrained with other local sites")]
hl = [Line2D([], [], marker="o", ls="", color="0.45", ms=4.6, label="Netherlands"),
      Line2D([], [], marker="^", ls="", color="0.45", ms=4.8, label="Melbourne")]
fig.add_artist(fig.legend(handles=hb, loc="lower center", ncol=2, frameon=False, fontsize=6.0, handletextpad=0.4,
                          handlelength=1.0, handleheight=0.8, columnspacing=1.8, bbox_to_anchor=(0.5, 0.045)))
fig.legend(handles=hl, loc="lower center", ncol=2, frameon=False, fontsize=6.0, handletextpad=0.2,
           columnspacing=1.4, bbox_to_anchor=(0.5, -0.005))
FIG.mkdir(parents=True, exist_ok=True); SI.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"{NAME}.{ext}", dpi=300)
    shutil.copy(FIG / f"{NAME}.{ext}", SI / f"{NAME}.{ext}")
print("r =", round(rr, 3))
