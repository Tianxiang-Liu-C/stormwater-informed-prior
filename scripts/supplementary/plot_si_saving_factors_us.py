"""Supplementary Fig. 7 (file name Fig_S16_..., the numbering before the final SI order): what sets the events a prior
saves at NSQD sites (USA). Events needed to reach the target with a prior, as a fraction of those with monitoring only.

a, against the prior's error (noise-corrected RMSE of ln SMC), with the prior variance stated to the Kalman filter
   equal to the actual error (as in Fig. 3); line, theory 1 - (sigma*/RMSE)^2.
b, the same fraction against the stated prior variance relative to the actual squared error (P0 multiplied by
   0.25-4; same sites, event draws and errors); dashed, monitoring only; black dashed, asymmetric fit
   (written to <NAME>_bfit_events.csv and drawn again in Supplementary Fig. 10b, plot_si_what_sets_saving.py; an older
   fit to the events needed minus the theory in a is written to <NAME>_bfit.csv).
c, both together: observed against the theory f_needed(a, b), a = MSE/sigma*^2, b = stated/actual; line, 1:1.

Input: <OUTPUT_ROOT>/part2_full_record/part2_p0_scaling.csv (part2_p0_scaling_nsqd.py).
Outputs: <OUTPUT_ROOT>/<NAME>_points.csv, _bfit.csv, _bfit_events.csv; <FIG_DIR>/<NAME>.png/.pdf, copied to <SI_DIR>.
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
SI = config.SI_DIR
FIG = config.FIG_DIR
NAME = "Fig_S16_what_sets_saving_usa"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})

SIG2 = (np.arcsinh(0.5) / 1.6449) ** 2                      # sigma*^2: target-implied error variance (ln scale)
COL = {"National-mean prior": C.NATIONAL, "Background prior": C.BACKGROUND, "Co-monitored prior": "#C0392B"}
LAB = {"National-mean prior": "Prior 1: NSQD national mean",
       "Background prior": "Prior 2: site information (no co-pollutants)",
       "Co-monitored prior": "Prior 3: full site information"}
MK = {"TSS": "o", "TN": "s", "TP": "^", "Cu": "D", "Pb": "v", "Zn": "P"}
MS = {"TSS": 4.0, "TN": 3.6, "TP": 4.2, "Cu": 3.4, "Pb": 4.2, "Zn": 4.2}


def f_needed(a, b, fmax=3.0, n=30001):
    """Smallest f = k/k_mon from which a(1 + f a b^2)/(1 + f a b)^2 stays <= 1 (Supplementary Note)."""
    f = np.linspace(0, fmax, n)
    g = a * (1 + f * a * b ** 2) / (1 + f * a * b) ** 2
    bad = np.where(g > 1 + 1e-12)[0]
    return 0.0 if bad.size == 0 else f[min(bad[-1] + 1, n - 1)]


d = pd.read_csv(config.P2_DIR / "part2_p0_scaling.csv")
d["obs"] = d.k_pri / d.k_mon
d["theory"] = [f_needed(a, b) for a, b in zip(d.a, d.b)]
d["rmse"] = np.sqrt(d.mse)
d.to_csv(OUT / f"{NAME}_points.csv", index=False)
h = d[d.mult == 1.0]

d["shift"] = d.obs - [f_needed(a, 1.0) for a in d.a]      # events needed minus the theory in a


def bfit(x, c):
    """Fit in b: y = c0 + cL L^2 [L < 0] + cR L^2 [L > 0], L = ln(stated / realized); separate curvature for a prior
    stated as more and as less certain than it is."""
    L = np.log(x)
    return c[0] + c[1] * L ** 2 * (L < 0) + c[2] * L ** 2 * (L > 0)


Lb = np.log(d.b.to_numpy())
CF = np.linalg.lstsq(np.c_[np.ones_like(Lb), Lb ** 2 * (Lb < 0), Lb ** 2 * (Lb > 0)], d["shift"].to_numpy(),
                     rcond=None)[0]
R2 = 1 - np.sum((d["shift"] - bfit(d.b, CF)) ** 2) / np.sum((d["shift"] - d["shift"].mean()) ** 2)
pd.DataFrame([dict(c0=CF[0], cL=CF[1], cR=CF[2], r2=R2, b_min=d.b.min(), b_max=d.b.max())]).to_csv(
    OUT / f"{NAME}_bfit.csv", index=False)                  # older fit: events needed minus the theory in a
fig, (pa, pb, pc) = plt.subplots(1, 3, figsize=(7.2, 2.75))
YL = (-0.05, 1.72)
for ax in (pa, pc):
    ax.axhline(1.0, color="0.55", ls=(0, (3, 2)), lw=0.7, zorder=0)
    ax.set_ylim(*YL)

# a: prior error, stated variance = realized MSE
xx = np.linspace(0.005, 1.15, 600)
pa.plot(xx, np.clip(1 - SIG2 / xx ** 2, 0, None), color="black", lw=1.0, zorder=2)
pa.axvline(np.sqrt(SIG2), color="0.55", ls=":", lw=0.7, zorder=0)
pa.text(np.sqrt(SIG2) + 0.03, 0.03, "← prior alone meets target", fontsize=5.6, color="0.4", ha="left", va="bottom")
pa.text(1.13, 1.02, "monitoring only", fontsize=5.6, color="0.4", ha="right", va="bottom")
pa.text(1.13, 0.84, "theory", fontsize=5.8, color="black", ha="right", va="top")
for _, r in h.iterrows():
    pa.plot(r.rmse, r.obs, MK[r.pollutant], color=COL[r.prior], ms=MS[r.pollutant], mec="white", mew=0.4, zorder=3)
pa.set_xlim(0, 1.15)
pa.set_xlabel("Prior error (RMSE of ln SMC)")
pa.set_ylabel("Events needed\n(fraction of monitoring only)")
pa.set_title("Prior error", fontsize=7.5)

# b: events needed (as in a and c) against the stated prior variance relative to the realized MSE; each prior-pollutant
# combination is joined across the multipliers 0.25-4 (axes as in the new-region figure, plot_si_what_sets_saving.py)
pb.axhline(1.0, color="0.55", ls=(0, (3, 2)), lw=0.7, zorder=0)
pb.axvline(1.0, color="0.55", ls=":", lw=0.7, zorder=0)
for _, r in d.iterrows():
    pb.plot(r.b, r.obs, MK[r.pollutant], color=COL[r.prior], ms=MS[r.pollutant] * 0.8, mec="white", mew=0.3,
            alpha=0.95, zorder=3)
# dashed: the same asymmetric fit as before, now to the events needed themselves, leaving out the priors that meet the
# target alone at every stated variance (TN priors 2 and 3, all zero)
fy = d[d.groupby(["pollutant", "prior"]).obs.transform("max") > 0]
Ly = np.log(fy.b.to_numpy())
CY = np.linalg.lstsq(np.c_[np.ones_like(Ly), Ly ** 2 * (Ly < 0), Ly ** 2 * (Ly > 0)], fy.obs.to_numpy(), rcond=None)[0]
R2Y = 1 - np.sum((fy.obs - bfit(fy.b, CY)) ** 2) / np.sum((fy.obs - fy.obs.mean()) ** 2)
pd.DataFrame([dict(c0=CY[0], cL=CY[1], cR=CY[2], r2=R2Y, n=len(fy), b_min=fy.b.min(), b_max=fy.b.max())]).to_csv(
    OUT / f"{NAME}_bfit_events.csv", index=False)
xb = np.exp(np.linspace(np.log(fy.b.min()), np.log(fy.b.max()), 300))
pb.plot(xb, bfit(xb, CY), color="0.15", lw=1.0, ls=(0, (4, 2)), zorder=4)
pb.text(xb[-1] * 1.3, bfit(xb[-1], CY), "fit", fontsize=5.8, color="0.15", ha="left", va="center")
pb.text(13, 1.02, "monitoring only", fontsize=5.6, color="0.4", ha="right", va="bottom")
pb.set_xscale("log")
pb.set_xlim(0.12, 14); pb.set_ylim(*YL)
pb.set_xticks([0.25, 0.5, 1, 2, 4, 8]); pb.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"]); pb.minorticks_off()
pb.text(0.95, 1.71, "\u2190 more certain", fontsize=5.6, color="0.35", ha="right", va="top")
pb.text(1.05, 1.71, "less certain \u2192", fontsize=5.6, color="0.35", ha="left", va="top")
pb.set_xlabel("Stated prior variance / realized prior MSE")
pb.set_ylabel("Events needed\n(fraction of monitoring only)")
pb.set_title("Stated prior variance", fontsize=7.5)

# c: both together
pc.plot([-0.05, 1.72], [-0.05, 1.72], color="black", lw=0.9, zorder=1)
pc.text(1.70, 1.50, "1:1", fontsize=5.8, color="black", ha="right", va="top")
for _, r in d.iterrows():
    pc.plot(r.theory, r.obs, MK[r.pollutant], color=COL[r.prior], ms=MS[r.pollutant] * 0.8, mec="white", mew=0.3,
            alpha=0.9, zorder=3)
rr = np.corrcoef(d.obs, d.theory)[0, 1]
pc.text(0.97, 0.04, f"r = {rr:.2f}", transform=pc.transAxes, fontsize=5.8, color="0.25", va="bottom", ha="right")
pc.set_xlim(-0.05, 1.72)
pc.set_xlabel("Theory from error and stated variance")
pc.set_title("Error and stated variance", fontsize=7.5)

for ax, l in zip((pa, pb, pc), "abc"):
    ax.text(-0.27 if l != "c" else -0.12, 1.07, l, transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.2)
fig.tight_layout(w_pad=1.0, rect=(0, 0.13, 1, 1))
# legend: colour = prior (patches, so they are not read as a pollutant symbol); symbol = pollutant; lines are labelled
# in the panels
h1 = [Patch(facecolor=c, edgecolor="none", label=LAB[k]) for k, c in COL.items()]
h2 = [Line2D([], [], marker=m, ls="", color="0.45", ms=MS[q] * 0.9, label=q) for q, m in MK.items()]
fig.add_artist(fig.legend(handles=h1, loc="lower center", ncol=3, frameon=False, fontsize=6.0, handletextpad=0.4,
                          handlelength=1.0, handleheight=0.8, columnspacing=1.8, bbox_to_anchor=(0.5, 0.045)))
fig.legend(handles=h2, loc="lower center", ncol=6, frameon=False, fontsize=6.0, handletextpad=0.2,
           columnspacing=1.4, bbox_to_anchor=(0.5, -0.005))
FIG.mkdir(parents=True, exist_ok=True); SI.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"{NAME}.{ext}", dpi=300)
    shutil.copy(FIG / f"{NAME}.{ext}", SI / f"{NAME}.{ext}")
print("r =", round(rr, 3), "| r at stated = actual:", round(np.corrcoef(h.obs, h.theory)[0, 1], 3))
print("obs > 1 (more than monitoring only):", d[d.obs > 1].groupby("mult").size().to_dict())
print("b fit c0, cL, cR, R2:", np.round(CF, 4), round(R2, 3), "| cL/cR =", round(CF[1] / CF[2], 2))
print("b fit to events needed (excl. TN priors 2-3) c0, cL, cR, R2, n:", np.round(CY, 3), round(R2Y, 3), len(fy))
