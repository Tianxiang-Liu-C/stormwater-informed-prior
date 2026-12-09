"""Draft panel: events saved by each prior against its worth k_eq = R / P0 (NSQD sites with at least 20 events).
Colours = priors (as in Fig. 3), symbols = pollutants (as in Supplementary Fig. 7). Solid line 1:1 (saving equal to
the worth); dashed line, the median ratio over the priors that do not meet the target alone. TN priors 2 and 3 meet
the target alone, so their saving is capped by the events monitoring only needs (open symbols).
Output: <FIG_DIR>/saved_vs_worth.png/.pdf."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config                                                    # noqa: E402

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib as mpl                                         # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402

import part2_full_record as T                                    # noqa: E402
import paper_palette as C                                        # noqa: E402

P = ["TSS", "TN", "TP", "Cu", "Pb", "Zn"]
MK = dict(zip(P, ["o", "s", "^", "D", "v", "P"]))
LEVELS = ["National mean", "Background", "Background + co-monitored"]
APP = dict(zip(LEVELS, ["National-mean prior", "Background prior", "Co-monitored prior"]))
COL = dict(zip(LEVELS, [C.NATIONAL, C.BACKGROUND, "#C0392B"]))
LAB = dict(zip(LEVELS, ["Prior 1: NSQD national mean", "Prior 2: site information (no co-pollutants)",
                        "Prior 3: full site information"]))


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    s = pd.read_csv(T.OUT / "part2_full_record_summary.csv")
    mon = s[s.approach.eq("Monitoring only")].set_index("pollutant").k_needed_interp
    w = pd.read_csv(T.OUT / "part2_prior_worth_ci.csv")
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ratios = []
    for _, z in w.iterrows():
        g = s[s.pollutant.eq(z.pollutant) & s.approach.eq(z.approach)].iloc[0]
        need = g.k_needed_interp; saved = mon[z.pollutant] - need
        capped = need == 0
        if not capped:
            ratios.append(saved / z.k_eq)
        ax.scatter(z.k_eq, saved, marker=MK[z.pollutant], s=30, zorder=3,
                   facecolor="white" if capped else COL[z.level], edgecolor=COL[z.level], lw=1.0)
    med = float(np.median(ratios))
    xm = 6.0
    ax.plot([0, xm], [0, xm], color="black", lw=0.8, zorder=1)
    ax.plot([0, xm], [0, med * xm], color="0.45", lw=0.8, ls="--", zorder=1)
    ax.text(3.55, 3.85, "1:1", ha="right", va="bottom", fontsize=7.4)
    ax.text(5.95, 2.9, f"median {med:.2f}", ha="right", va="bottom", fontsize=7.4, color="0.35")
    ax.set_xlim(0, xm); ax.set_ylim(0, xm)
    ax.set_xlabel("Worth of the prior, R/P$_0$ (events)")
    ax.set_ylabel("Events saved")
    h = [Line2D([0], [0], marker="o", lw=0, markerfacecolor=COL[l], markeredgecolor=COL[l], ms=5) for l in LEVELS] + \
        [Line2D([0], [0], marker=MK[p], lw=0, markerfacecolor="0.5", markeredgecolor="0.5", ms=5) for p in P]
    ax.legend(h, ["Prior 1", "Prior 2", "Prior 3"] + P, loc="upper left", fontsize=6.8, frameon=False, ncol=2,
              handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(config.FIG_DIR / f"saved_vs_worth.{ext}", dpi=300)
    print("median ratio", round(med, 3), "n", len(ratios), "saved", config.FIG_DIR / "saved_vs_worth.png")


if __name__ == "__main__":
    main()
