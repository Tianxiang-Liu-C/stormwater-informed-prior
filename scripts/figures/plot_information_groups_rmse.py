"""Information-group figure, RMSE version read left to right (current Part 1 settings; part1_information_groups_64.csv).
a  RMSE relative to the NSQD national mean (geometric mean over the six pollutants) of every combination of groups,
   vs the number of groups; pie markers show the groups (1 = national mean).
b  Small multiples, one per group: marginal gain when the group is added vs the number of groups already available
   (0 -> 5); points = individual contexts, coloured line = mean per context size;
   panel number = mean over all contexts.
Usage: python plot_information_groups_rmse.py [POLLUTANT] [--nse]   (default: geometric mean over pollutants;
       --nse: same layout with out-of-fold NSE (mean over pollutants) and gain in NSE)
Fig. 2 = --nse: <FIG_DIR>/fig_information_groups_nse_mean.png/.pdf"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib as mpl                                         # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.path import Path as MPath                        # noqa: E402

import part1_geo_smc as G                                        # noqa: E402

NAMES = ["G1", "G2", "G3", "G4", "G5", "G6"]
LAB = {"G1": "Landscape", "G2": "Socioeconomic", "G3": "River field", "G4": "River laboratory",
       "G5": "Cross-class co-pollutants", "G6": "Same-class co-pollutants"}
COL = {"G1": "#1B7F3B", "G2": "#A6D96A", "G3": "#2166AC", "G4": "#92C5DE", "G5": "#B2182B", "G6": "#F4A582"}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
POL = ARGS[0] if ARGS else None
NSE = "--nse" in sys.argv


def wedge(a0, a1, n=30):
    t = np.linspace(a0, a1, n)
    return MPath(np.r_[[[0, 0]], np.c_[np.cos(t), np.sin(t)], [[0, 0]]])


def key(gs):
    return "+".join(sorted(gs, key=NAMES.index)) if gs else "none"


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7})
    r = pd.read_csv(G.OUT / "part1_information_groups_64.csv")
    if POL:
        r = r[r.pollutant == POL]
    base = r[r.subset == "none"].set_index("pollutant").rmse
    r = r.assign(rel=r.rmse / r.pollutant.map(base))
    if NSE:
        t = r.groupby("subset").agg(rel=("nse", "mean"), n=("n_groups", "first")).reset_index()
    else:
        t = r.groupby("subset").agg(rel=("rel", lambda v: float(np.exp(np.log(v).mean()))), n=("n_groups", "first")).reset_index()
    t["groups"] = t.subset.apply(lambda s: [] if s == "none" else s.split("+"))
    rel = dict(zip(t.subset, t.rel))
    fig = plt.figure(figsize=(7.2, 3.9))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.2)
    ax = fig.add_subplot(outer[0])
    sm = outer[1].subgridspec(2, 3, wspace=0.12, hspace=0.5)
    # a: beeswarm laid out in inches so pie markers do not overlap
    MS = 40
    ylim = (-0.04, 0.6) if NSE else (0.63, 1.02)
    XR = (-0.6, 6.6)
    ax.set_xlim(*XR); ax.set_ylim(*ylim)
    for c in (1, 3, 5):
        ax.axvspan(c - 0.5, c + 0.5, color="0.955", lw=0, zorder=0)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.82, bottom=0.14)
    bb = ax.get_position()
    ux = bb.width * fig.get_figwidth() / (XR[1] - XR[0])
    uy = bb.height * fig.get_figheight() / (ylim[1] - ylim[0])
    dia = np.sqrt(MS) / 72 * 1.04
    cand = np.r_[0, np.ravel([[k, -k] for k in np.arange(0.02, 0.39, 0.02)])]
    for nn, g in t.groupby("n"):
        placed = []
        for _, row in g.sort_values("rel").iterrows():
            best, bestd = 0.0, -1
            for off in cand:
                dmin = min([np.hypot((off - px) * ux, (row.rel - py) * uy) for px, py in placed] or [9])
                if dmin >= dia:
                    best = off; break
                if dmin > bestd:
                    best, bestd = off, dmin
            placed.append((best, row.rel))
            x = nn + best
            if not row.groups:
                ax.scatter(x, row.rel, s=MS, facecolor="white", edgecolor="0.4", lw=0.8, zorder=3)
                continue
            k = len(row.groups)
            for i, gname in enumerate(row.groups):
                a0, a1 = np.pi / 2 + 2 * np.pi * i / k, np.pi / 2 + 2 * np.pi * (i + 1) / k
                ax.scatter(x, row.rel, s=MS, marker=wedge(a0, a1), color=COL[gname], lw=0, zorder=3)
            ax.scatter(x, row.rel, s=MS, facecolor="none", edgecolor="0.3", lw=0.45, zorder=4)
    yb = 0 if NSE else 1
    ax.axhline(yb, color="0.6", ls="--", lw=0.7, zorder=0)
    ax.text(6.55, yb, "national\nmean", ha="right", va="bottom", fontsize=7, color="0.45")
    ax.set_xticks(range(7))
    ax.set_xlabel("Number of available information groups")
    ax.set_ylabel("Out-of-fold NSE" if NSE else "RMSE relative to NSQD national mean")
    ax.text(-0.14, 1.02, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")
    # b: small multiples, one per group; marginal gain vs number of groups already available (left to right)
    rng = np.random.default_rng(0)
    gains = {}
    for gname in NAMES:
        recs = []
        for _, row in t.iterrows():
            if gname in row.groups:
                continue
            new = rel[key(row.groups + [gname])]
            recs.append((len(row.groups), new - row.rel if NSE else 100 * (1 - new / row.rel)))
        gains[gname] = pd.DataFrame(recs, columns=["size", "gain"])
    lo = min(g.gain.min() for g in gains.values()); hi = max(g.gain.max() for g in gains.values())
    pad = 0.06 * (hi - lo)
    for j, gname in enumerate(NAMES):
        bx = fig.add_subplot(sm[j // 3, j % 3])
        rr = gains[gname]
        bx.scatter(rr["size"] + rng.uniform(-0.12, 0.12, len(rr)), rr.gain, s=4, color=COL[gname], alpha=0.45, lw=0,
                   zorder=2)
        m = rr.groupby("size").gain.mean()
        bx.plot(m.index, m.values, "-o", color=COL[gname], lw=1.5, ms=3.2, mec="white", mew=0.4, zorder=3)
        bx.axhline(0, color="0.5", ls="--", lw=0.6, zorder=0)
        bx.text(0.97, 0.95, f"mean {rr.gain.mean():.2f}" if NSE else f"mean {rr.gain.mean():.0f}%",
                transform=bx.transAxes, ha="right", va="top", fontsize=7.2, color="0.3")
        bx.set_title(LAB[gname].replace(" co-", "\nco-"), fontsize=7.6, pad=3, linespacing=1.05)
        bx.set_xticks(range(6)); bx.set_xlim(-0.4, 5.4); bx.set_ylim(lo - pad, hi + pad)
        bx.tick_params(labelsize=7.2, pad=1.5)
        if j % 3:
            bx.set_yticklabels([])
        if j // 3 == 0:
            bx.set_xticklabels([])
        if j == 0:
            bx.text(-0.42, 1.12, "b", transform=bx.transAxes, fontsize=10, fontweight="bold")
        if j == 3:
            bx.set_ylabel("Gain in NSE when the group is added" if NSE else "RMSE reduction when added (%)",
                          y=1.12, fontsize=8.2)
        if j == 4:
            bx.set_xlabel("Number of groups already available")
    h1 = [plt.Rectangle((0, 0), 1, 1, color=COL[g], label=LAB[g]) for g in NAMES]
    fig.legend(handles=h1, loc="upper center", ncol=3, frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, 0.99),
               handlelength=1.0, columnspacing=1.2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.82, bottom=0.14)
    tag = ("nse_" if NSE else "rmse_") + (POL or "mean")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"fig_information_groups_{tag}.png", dpi=300, bbox_inches="tight")
    fig.savefig(config.FIG_DIR / f"fig_information_groups_{tag}.pdf", bbox_inches="tight")
    print("saved", tag)


if __name__ == "__main__":
    main()
