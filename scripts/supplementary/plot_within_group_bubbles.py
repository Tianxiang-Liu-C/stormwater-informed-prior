"""Within-group attribution as a bubble matrix in the Fig. 2 group colours (part1_within_group_shapley.csv).
Columns are variables grouped by information group, rows are pollutants. Bubble area is proportional to the
variable's contribution to the group gain in NSE (Shapley over refitted models, averaged over the 32 contexts as in
Fig. 2b); filled = positive, open = negative. Default: the four background groups (full width);
--all adds the two co-pollutant groups (columns blank where a pollutant is not a co-pollutant of that class).
Final Supplementary Fig. 8 = --all. Output: <FIG_DIR>/fig_within_group_bubbles[_all].png/pdf."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib                                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402

import part1_geo_smc as G                                        # noqa: E402

COL = {"G1": "#1B7F3B", "G2": "#A6D96A", "G3": "#2166AC", "G4": "#92C5DE", "G5": "#B2182B", "G6": "#F4A582"}
EDGE = {"G1": "#1B7F3B", "G2": "#5E8F2F", "G3": "#2166AC", "G4": "#4F8DB5", "G5": "#B2182B", "G6": "#D7714A"}
NAME = {"G1": "Landscape", "G2": "Socioeconomic", "G3": "River field", "G4": "River laboratory",
        "G5": "Cross-class co-pollutants", "G6": "Same-class co-pollutants"}
POLS = ["TSS", "TN", "TP", "Cu", "Pb", "Zn"]
ALL = "--all" in sys.argv
GROUPS = list(NAME) if ALL else ["G1", "G2", "G3", "G4"]
REF = 0.05                    # ΔNSE drawn at the reference bubble area
AREA = 120 if ALL else 230    # pt^2 for REF (smaller with co-pollutants, whose gains reach 0.3)


def area(v):
    return AREA * abs(v) / REF


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 7})
    m = pd.read_csv(G.OUT / "part1_within_group_shapley.csv")
    m["item"] = m["item"].replace({"Conductance": "Specific conductance"})   # same name as Supplementary Table 2
    cols, x, spans = [], 0.0, {}
    for g in ["G1", "G2", "G3", "G4"]:
        items = m[m.group.eq(g)].groupby("item", sort=False).phi.mean().sort_values(ascending=False).index
        x0 = x
        for it in items:
            cols.append((g, it, x)); x += 1
        spans[g] = (x0, x - 1); x += 0.7
    if ALL:                                  # both co-pollutant groups share one column per pollutant;
        x0 = x + 0.2                         # the class (colour) depends on the row
        for q in POLS:
            cols.append(("CO", q, x + 0.2)); x += 1.45
        spans["CO"] = (x0, x - 1.45 + 0.2); x += 0.5
    width = 7.2 if not ALL else 10.4
    fig, ax = plt.subplots(figsize=(width, 2.75 if not ALL else 3.1))
    fig.subplots_adjust(left=0.05, right=0.86 if not ALL else 0.89, top=0.80, bottom=0.30 if not ALL else 0.27)
    for yi, p in enumerate(POLS):
        ax.axhline(yi, color="0.93", lw=0.6, zorder=0)
        for g, it, xc in cols:
            if g == "CO":
                r = m[(m.pollutant == p) & m.group.isin(["G5", "G6"]) & (m.item == it)]
                if r.empty:
                    continue
                g = r.group.iloc[0]
            else:
                r = m[(m.pollutant == p) & (m.group == g) & (m.item == it)]
            if r.empty:
                continue
            v = float(r.phi.iloc[0])
            if abs(v) < 1e-4:
                continue
            if v > 0:
                ax.scatter(xc, yi, s=area(v), color=COL[g], edgecolor=EDGE[g], lw=0.5, zorder=3)
            else:
                ax.scatter(xc, yi, s=area(v), facecolor="white", edgecolor=EDGE[g], lw=0.9, zorder=3)
    for g, (a, b) in spans.items():
        if g == "CO":
            ax.plot([a - 0.4, b + 0.4], [-0.95, -0.95], color="0.55", lw=3, solid_capstyle="butt", clip_on=False)
            ax.text((a + b) / 2, -1.25, "Co-pollutant SMCs", ha="center", va="bottom", fontsize=6.8, clip_on=False)
            continue
        ax.plot([a - 0.35, b + 0.35], [-0.95, -0.95], color=COL[g], lw=3, solid_capstyle="butt", clip_on=False)
        ax.text((a + b) / 2, -1.25, NAME[g], ha="center", va="bottom", fontsize=6.8, clip_on=False)
    ax.set_xticks([c[2] for c in cols]); ax.set_xticklabels([c[1] for c in cols], rotation=50, ha="right", fontsize=6.3)
    ax.set_yticks(range(len(POLS))); ax.set_yticklabels(POLS, fontsize=7)
    ax.set_xlim(-0.7, x - 0.7 + 0.0); ax.set_ylim(len(POLS) - 0.45, -0.55)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    vals = (0.01, 0.05, 0.2) if ALL else (0.01, 0.03, 0.05)
    hs = [Line2D([], [], ls="", marker="o", ms=np.sqrt(area(v)), color="0.55", mec="0.35", mew=0.5) for v in vals]
    hs.append(Line2D([], [], ls="", marker="o", ms=np.sqrt(area(0.02)), mfc="white", mec="0.35", mew=0.9))
    labs = [str(v) for v in vals] + ["negative"]
    if ALL:
        hs += [Line2D([], [], ls="", marker="o", ms=6, color=COL["G5"]), Line2D([], [], ls="", marker="o", ms=6, color=COL["G6"])]
        labs += ["cross-class", "same-class"]
    ax.legend(hs, labs, title="Contribution\n(ΔNSE)", title_fontsize=6.5, fontsize=6.4,
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, labelspacing=1.8 if ALL else 1.1, handletextpad=1.4 if ALL else 0.6,
              borderaxespad=0)
    tag = "_all" if ALL else ""
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"fig_within_group_bubbles{tag}.png", dpi=300)
    fig.savefig(config.FIG_DIR / f"fig_within_group_bubbles{tag}.pdf")
    print("saved", tag)


if __name__ == "__main__":
    main()
