"""Supplementary Fig. 6 (six-panel version): worth of each prior in monitored events, k_eq = R / P0, for every
pollutant, drawn as in the TSS panel of the earlier version.
Each panel: the 90% interval of the estimate/observed ratio expected with monitoring only, exp(+-1.645 sqrt(R / k)),
with R the within-site variance used by the filter (part2_full_record_summary.csv); each prior as a bar for its own
90% interval from its error variance (as at k = 0 in Fig. 3a), drawn at its worth k_eq = R / P0
(part2_prior_worth_ci.csv), where the band is equally wide, with the worth as a number. The bar ends are computed as
exp(+-1.645 sqrt(R / k_eq)), equal to the prior's interval exp(+-1.645 sqrt(P0)) to within 0.1% (k_eq is the mean
over sites of R_i / P0_i), so each bar sits exactly on the band.
Output: <FIG_DIR>/prior_worth_events_six.png/.pdf."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib as mpl                                         # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402

import part2_full_record as T                                    # noqa: E402
import paper_palette as C                                        # noqa: E402

P = ["TSS", "TN", "TP", "Cu", "Pb", "Zn"]
LEVELS = ["National mean", "Background", "Background + co-monitored"]
APP = dict(zip(LEVELS, ["National-mean prior", "Background prior", "Co-monitored prior"]))
COPRIOR = "#C0392B"                                # as in Fig. 3
COL = dict(zip(LEVELS, [C.NATIONAL, C.BACKGROUND, COPRIOR]))
TXT = dict(zip(LEVELS, ["#6E6E6E", C.BACKGROUND, COPRIOR]))
LAB = dict(zip(LEVELS, ["Prior 1: NSQD national mean", "Prior 2: site information (no co-pollutants)",
                        "Prior 3: full site information"]))
MON = C.MONITORING
Z, KMIN, KMAX = 1.6448536, 0.5, 8.0


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    sm = pd.read_csv(T.OUT / "part2_full_record_summary.csv")
    w = pd.read_csv(T.OUT / "part2_prior_worth_ci.csv").set_index(["pollutant", "level"])
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    kf = np.exp(np.linspace(np.log(KMIN), np.log(KMAX), 400))
    for j, (p, ax) in enumerate(zip(P, axes.ravel())):
        R = float(sm.loc[sm.pollutant.eq(p), "R"].iloc[0])
        n = int(sm.loc[sm.pollutant.eq(p), "sites"].iloc[0])
        hi = np.exp(Z * np.sqrt(R / kf))
        ax.axhline(1.0, color="#555555", lw=0.5, zorder=1)
        ax.plot(kf, hi, color=MON, lw=1.1, zorder=2); ax.plot(kf, 1 / hi, color=MON, lw=1.1, zorder=2)
        ks = {lev: float(w.at[(p, lev), "k_eq"]) for lev in LEVELS}
        same23 = abs(ks[LEVELS[1]] - ks[LEVELS[2]]) < 0.05        # Cu: priors 2 and 3 worth the same
        tops = []
        for lev in LEVELS:
            k = ks[lev]; f0 = float(np.exp(Z * np.sqrt(R / k)))
            wide = same23 and lev == LEVELS[1]                    # drawn wider under prior 3, so both colours show
            ax.errorbar(k, (1 / f0 + f0) / 2, yerr=(f0 - 1 / f0) / 2, fmt="none", ecolor=COL[lev],
                        lw=4.2 if wide else 1.6, capsize=3.2 if wide else 2.5, zorder=3.5 if wide else 4)
            tops.append((k, f0, lev))
        ymax = 1.15 * max(f for _, f, _ in tops)
        close23 = ks[LEVELS[2]] - ks[LEVELS[1]] < 0.6          # TN, Cu: prior 2's number raised above prior 3's
        for k, f0, lev in tops:
            up = 0.11 * ymax if (close23 and lev == LEVELS[1]) else 0.0
            ax.text(k + 0.12, f0 + 0.02 * ymax + up, f"{k:.1f}", color=TXT[lev], fontsize=7.2, ha="left", zorder=5)
        ax.set_xlim(0, KMAX); ax.set_xticks(range(0, int(KMAX) + 1, 2))
        ax.set_ylim(0, ymax)
        ax.set_title(f"{p} ({n} sites)", loc="left", fontsize=8.5)
        ax.text(-0.2, 1.06, "abcdef"[j], transform=ax.transAxes, fontsize=9, fontweight="bold")
        if j % 3 == 0:
            ax.set_ylabel("Estimated / observed SMC\n(90% interval)")
        if j >= 3:
            ax.set_xlabel("Number of monitored events, k")
    handles = [Line2D([0], [0], color=MON, lw=1.1)] + [Line2D([0], [0], color=COL[l], lw=1.6) for l in LEVELS]
    labels = ["Monitoring only (expected)"] + [LAB[l] for l in LEVELS]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, frameon=False,
               fontsize=7.4, handlelength=1.6, columnspacing=1.4, handletextpad=0.4)
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.09, right=0.985, wspace=0.32, hspace=0.45)
    for ext in ("png", "pdf"):
        fig.savefig(config.FIG_DIR / f"prior_worth_events_six.{ext}", dpi=300)
    print("saved", config.FIG_DIR / "prior_worth_events_six.png")


if __name__ == "__main__":
    main()
