"""Figure 3 (2 x 2): top row = the prior, bottom row = assimilation; TSS as the worked example.
a TSS: monitoring-only median and 90% interval of estimate / site SMC vs k; each prior drawn at the k whose
  monitoring-only interval has the same width (its equivalent events); red dashed = target precision reached by
  monitoring only (90% interval narrower than 1.0; McCarthy et al. 2018).
b Equivalent events of each prior, all pollutants.
c TSS: monitoring combined with each prior (precision-weighted updating); dashed =
  target precision reached, in the colour of each method; text = events needed (reduction vs monitoring only).
d Events needed with each prior, all pollutants.
Red ticks in b and d = events monitoring only needs. Priors are offset vertically in b and d in the same order.
--cd: main-text Fig. 3 = c, d relabelled a, b.  --worth: a, b only (prior worth; Supplementary Fig. 6).
Bars at k = 0 (the prior alone), tick 0 labelled '0' over a smaller '(prior)' (--nok0 drops them);
  --int: events needed as the first whole event meeting the target; --labels=two|drop: in d, only monitoring only and
  the fewest events are labelled (two), or no numbers and dashed drop lines to the axis instead (drop).
Paper versions:
  Fig. 3                      --nofill --cd --ticks1 --dots --shade=inside
                              -> <FIG_DIR>/fig3_prior_then_assimilation_nofill_cd_t1_dots_shade_inside.png/.pdf
  Supplementary Fig. 6        --nofill --worth  -> <FIG_DIR>/prior_worth_events_nofill.png/.pdf
Inputs: part1_prior_equivalent_events.py, part1_monitoring_only_curves.csv, part2_full_record.py."""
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

import part1_geo_smc as G                                        # noqa: E402
import part2_full_record as T                                    # noqa: E402
import paper_palette as C                                        # noqa: E402

P = ["TSS", "TN", "TP", "Cu", "Pb", "Zn"]
LEVELS = ["National mean", "Background", "Background + co-monitored"]
APP = dict(zip(LEVELS, ["National-mean prior", "Background prior", "Co-monitored prior"]))
# grey = national mean, blue = background prior, brick red = background and co-pollutant prior (not the pink of the
# transfer figures, where pink means local data); monitoring only dark grey; target interval purple (dotted)
COPRIOR = "#C0392B"
COL = dict(zip(LEVELS, [C.NATIONAL, C.BACKGROUND, COPRIOR]))
TXT = dict(zip(LEVELS, ["#6E6E6E", C.BACKGROUND, COPRIOR]))
LAB = dict(zip(LEVELS, ["Prior 1: NSQD national mean", "Prior 2: site information (no co-pollutants)",
                        "Prior 3: site information"]))  # numbered as in Supplementary Figs 9 and 10
DY = dict(zip(LEVELS, [0.25, 0.0, -0.25]))
EX = "TSS"
XMAX, KPLOT = 13, 16
FILLS = "--nofill" not in sys.argv                  # --nofill: interval lines only, no shading
MLW = 0.6 if FILLS else 1.1                         # monitoring-only edge width
MON, MON_TXT = C.MONITORING, C.MONITORING           # monitoring only: dark grey
TGT = C.TARGET_LINE                                 # target interval (purple)
CD = "--cd" in sys.argv                             # --cd: only the combining panels (old c, d), relabelled a, b
ED2 = "--worth" in sys.argv                         # --worth: only the worth panels (old a, b), relabelled a, b
# k = 0 is the prior; options: events needed as whole events (--int), fewer numbers in b (--labels)
INT = "--int" in sys.argv                           # --int: events needed = first whole event meeting the target
T1 = INT or "--ticks1" in sys.argv                 # one tick per event in b (one-decimal values fall between ticks)
DOTS = "--dots" in sys.argv                         # b = dots only, no guide, no connectors (Fig. 3)
MONDOT = CD and ("--mondot" in sys.argv or DOTS)    # b: monitoring only as a dot on its own row, faint guide line
YMON = 0.33
if MONDOT:
    DY = dict(zip(LEVELS, [0.11, -0.11, -0.33]))
K0 = "--nok0" not in sys.argv                       # prior-alone intervals at k = 0 in the combining panel
LABELS = next((a.split("=")[1] for a in sys.argv if a.startswith("--labels=")), "all")   # all | two | drop
SUF = ("" if FILLS else "_nofill") + ("_cd" if CD else "") + ("_int" if INT else "_t1" if T1 else "") + ("_dots" if DOTS else "_mondot" if MONDOT else "") + "".join("_shade_" + x.split("=")[1] for x in sys.argv if x.startswith("--shade=")) + ("_noguide" if "--noguide" in sys.argv else "") + \
      ("" if LABELS == "all" else f"_{LABELS}")
NAME = "prior_worth_events" if ED2 else "fig3_prior_then_assimilation"
FMT = "{:.0f}" if INT else "{:.1f}"


def rows_axis(ax, y, ks, title, lab, numbers=True, mondot=False):
    if mondot:                                      # monitoring only: dot on the top row + faint guide at its value
        for kk, yv in zip(ks, y):
            if "--noguide" not in sys.argv and not DOTS:
                ax.plot([kk, kk], [yv - 0.45, yv + 0.45], color="0.82", lw=0.8, zorder=0.5)
            ax.scatter(kk, yv + YMON, s=22, color=MON, edgecolor="white", lw=0.5, zorder=4)
            ax.text(kk + 0.25, yv + YMON, FMT.format(kk), ha="left", va="center", fontsize=6.8, color=MON_TXT)
    else:
        ax.scatter(ks, y, marker="|", s=170, color=MON, lw=1.6, zorder=3)
    for kk, yv in zip(ks, y) if numbers and not mondot else ():
        ax.text(kk, yv + 0.37, FMT.format(kk), ha="center", va="bottom", fontsize=6.9, color=MON_TXT)
    for yv in y[:-1]:
        ax.axhline(yv - 0.5, color="0.93", lw=0.6, zorder=0)
    ax.set_xlim(-0.5, XMAX)
    ax.set_xticks(range(0, 13) if T1 else [0, 2, 4, 6, 8, 10, 12])
    ax.set_ylim(-0.6, len(P) - 0.35)
    ax.set_yticks(y); ax.set_yticklabels(P, fontsize=8.2); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Number of monitored events")
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.text(-0.14, 1.04, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")


TLO, THI = (np.sqrt(5) - 1) / 2, (np.sqrt(5) + 1) / 2                      # 90% interval of width 1.0 around 1


def example_axis(ax, title, lab, target=False, ylab="Estimated / observed SMC\n(median and 90% interval)"):
    ax.axhline(1.0, color="#555555", lw=0.5, zorder=2)
    for v in (TLO, THI) if target else ():
        ax.axhline(v, color=TGT, ls=":", lw=1.1, zorder=2.5)
    if target and not CD:
        ax.text(KPLOT, THI + 0.04, "width 1.0 (reference)", ha="right", va="bottom", fontsize=6.9,
                color=C.TEXT2, zorder=6)
    if K0 and target:                                                  # combining panel: k = 0 is the prior
        ax.set_xlim(-0.7, KPLOT); ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
    else:                                                              # curves start at the first event
        ax.set_xlim(0.5, KPLOT); ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_ylim(0, 3.5)
    ax.set_xlabel("Number of monitored events, k")
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.text(-0.17, 1.04, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    r = pd.read_csv(G.OUT / "part1_prior_equivalent_events.csv")
    mo = pd.read_csv(G.OUT / "part1_monitoring_only_curves.csv")
    cv = pd.read_csv(T.OUT / "part2_full_record_curves.csv")
    sm = pd.read_csv(T.OUT / "part2_full_record_summary.csv")
    need = sm.pivot(index="pollutant", columns="approach", values="k_needed" if INT else "k_needed_interp")
    saved = sm.pivot(index="pollutant", columns="approach", values="saved_pct")
    if INT:                                         # saving recomputed on whole events
        saved = need.rsub(need["Monitoring only"], axis=0).div(need["Monitoring only"], axis=0) * 100
    if CD or ED2:
        FH = 3.4 if CD else 3.2     # fonts +1 pt: taller, so b's value labels stay clear of the dots in the next row
        fig = plt.figure(figsize=(7.2, FH))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28)
        ax = bx = cx = dx = None
        if CD:
            cx, dx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        else:
            ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    else:
        fig = plt.figure(figsize=(7.2, 5.7))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], wspace=0.28, hspace=0.42)
        ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        cx, dx = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    kmon_ex = need.at[EX, "Monitoring only"]
    t = r[r.pollutant.eq(EX)].set_index("level")
    # ---- a: the prior expressed as monitored events
    c = mo[mo.pollutant.eq(EX) & mo.k.le(KPLOT)]
    kf = np.exp(np.linspace(0, np.log(KPLOT), 400))                       # band interpolated on ln k, as k_eq is
    f05, f50, f95 = (np.interp(np.log(kf), np.log(c.k), c[q]) for q in ("q05", "q50", "q95"))
    if ax is not None:
        if FILLS:
            ax.fill_between(kf, f05, f95, color=C.BAND_MONITORING, lw=0, zorder=1)
        ax.plot(kf, f50, color=MON, lw=1.0, zorder=2)
        ax.plot(kf, f05, color=MON, lw=MLW, zorder=2); ax.plot(kf, f95, color=MON, lw=MLW, zorder=2)
        for lev in LEVELS:                 # bar = the prior's 90% interval width, placed on the band at its k_eq
            k = t.at[lev, "k_eq_width"]
            b0, b1 = np.interp(np.log(k), np.log(kf), f05), np.interp(np.log(k), np.log(kf), f95)
            ax.errorbar(k, (b0 + b1) / 2, yerr=(b1 - b0) / 2, fmt="none", ecolor=COL[lev], lw=1.6, capsize=2.5,
                        zorder=4)
            ax.text(k + 0.25, b1 + 0.05, f"{k:.1f}", color=TXT[lev], fontsize=7.4, zorder=5)
        lo, hi = np.interp(np.log(kmon_ex), np.log(kf), f05), np.interp(np.log(kmon_ex), np.log(kf), f95)
        ax.plot([kmon_ex, kmon_ex], [lo, hi], color=MON, ls="--", lw=1.1, zorder=3)
        ax.text(kmon_ex + 0.3, hi + 0.06, f"target precision\nreached at k = {kmon_ex:.1f}", fontsize=7.2,
                color=MON_TXT, va="bottom")
        example_axis(ax, f"The prior expressed as monitored events, {EX}", "a")
    # ---- c: monitoring combined with the prior; k = 0 = the prior alone
    def band(a):
        g = cv[cv.pollutant.eq(EX) & cv.approach.eq(a) & cv.k.le(KPLOT)]
        return g.k.to_numpy(float), g.q05.to_numpy(float), g.q95.to_numpy(float)
    if cx is not None:
        k, l, h = band("Monitoring only")
        if FILLS:
            cx.fill_between(k, l, h, color=C.BAND_MONITORING, lw=0, zorder=1)
        cx.plot(k, l, color=MON, lw=MLW, zorder=2); cx.plot(k, h, color=MON, lw=MLW, zorder=2)
        drops = [("Monitoring only", MON, k, l, h)]
        for lev, dxk in zip(LEVELS, (-0.35, 0.0, 0.35)):
            a = APP[lev]
            k, l, h = band(a)
            if lev != "National mean" and FILLS:
                cx.fill_between(k, l, h, color=COL[lev], alpha=0.15, lw=0, zorder=1.5)
            lw = 1.3
            cx.plot(k, l, color=COL[lev], lw=lw, zorder=3); cx.plot(k, h, color=COL[lev], lw=lw, zorder=3)
            if K0:
                e = t.loc[lev]
                cx.errorbar(dxk, e.q50, yerr=[[e.q50 - e.q05], [e.q95 - e.q50]], fmt="o", color=COL[lev], ms=3,
                            mec="white", mew=0.5, lw=1.3, capsize=2, zorder=4)
            drops.append((a, COL[lev], k, l, h))
        for kn in sorted({need.at[EX, d[0]] for d in drops}):      # dashed: target reached; shared k alternates colours
            same = [d for d in drops if need.at[EX, d[0]] == kn]
            for j, (_, col, k, l, h) in enumerate(same):
                ls = "--" if len(same) == 1 else (j * 2.6, (2.6, 2.6 * (len(same) - 1)))
                cx.plot([kn] * 2, [np.interp(kn, k, l), np.interp(kn, k, h)], color=col, ls=ls, lw=1.1, zorder=5)
        lines = [("Events needed", C.TEXT2), (FMT.format(kmon_ex), MON_TXT)] + \
                [(f"{FMT.format(need.at[EX, APP[l]])} (−{saved.at[EX, APP[l]]:.0f}%)", TXT[l]) for l in LEVELS]
        for j, (txt, col) in enumerate(lines):
            cx.text(0.98, 0.97 - 0.075 * j, txt, transform=cx.transAxes, ha="right", va="top", fontsize=7.3,
                    color=col)
        example_axis(cx, f"Monitoring combined with the prior, {EX}", "a" if CD else "c", True,
                     "Estimated / observed SMC\n(90% interval)")
        SHADE = next((x.split("=")[1] for x in sys.argv if x.startswith("--shade=")), "")   # tick | inside
        if K0 and SHADE:                            # shaded column at k = 0: the prior, before any monitoring
            cx.axvspan(-0.62, 0.55, color="0.92", lw=0, zorder=0)
        if K0 and SHADE == "inside":
            cx.text(-0.035, 0.985, "Prior", transform=cx.get_xaxis_transform(), ha="center", va="top", fontsize=7.3,
                    color=C.TEXT2)
        elif K0:                                    # tick 0 = the prior: second, smaller line under the 0
            cx.annotate("(prior)", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(0, -15),
                        textcoords="offset points", ha="center", va="top", fontsize=6.9, color=C.TEXT2)
    # ---- b, d: all pollutants
    y = np.arange(len(P))[::-1]
    kmon = need.loc[P, "Monitoring only"].to_numpy(float)
    if bx is not None:
        rows_axis(bx, y, kmon, "What the prior is worth", "b")
    if dx is not None:
        rows_axis(dx, y, kmon, "Events needed with the prior", "b" if CD else "d", numbers=LABELS != "drop",
                  mondot=MONDOT)
        for p, yv, km in zip(P, y, kmon):            # two / drop: only monitoring only and the fewest events
            kq = {lev: need.at[p, APP[lev]] for lev in LEVELS}
            lev = [l for l in LEVELS if kq[l] == min(kq.values())][-1]      # tie: the lowest row
            ym = yv + DY[lev]
            if LABELS == "two":
                if kq[lev] < 1.0:
                    dx.text(kq[lev] + 0.3, ym, "0", va="center", ha="left", fontsize=6.8,
                            color=TXT[lev], bbox=dict(fc="white", ec="none", pad=0.3), zorder=5)
                else:
                    dx.text(kq[lev] - 0.3, ym, FMT.format(kq[lev]), va="center", ha="right", fontsize=6.8,
                            color=TXT[lev], zorder=5)
            elif LABELS == "drop":
                for xv, y0, col in ((km, yv - 0.3, MON), (kq[lev], ym, COL[lev])):
                    dx.plot([xv, xv], [y0, -0.6], color=col, ls=(0, (2, 2)), lw=0.6, alpha=0.7, zorder=0.5)
    for lev in LEVELS:
        kw = r[r.level.eq(lev)].set_index("pollutant").loc[P].k_eq_width.to_numpy(float)
        kn = need.loc[P, APP[lev]].to_numpy(float)
        for kk, kq, km, yv in zip(kw, kn, kmon, y + DY[lev]):
            if bx is None:
                pass
            elif np.isfinite(kk):
                bx.scatter(kk, yv, s=22, color=COL[lev], edgecolor="white", lw=0.5, zorder=4)
                bx.text(kk + 0.35, yv, f"{kk:.1f}", va="center", ha="left", fontsize=6.8, color=TXT[lev])
            else:                                                              # worth less than one event
                bx.scatter(0.3, yv, s=20, marker="<", color=COL[lev], lw=0, zorder=4)
                bx.text(0.6, yv, "<1", va="center", ha="left", fontsize=6.8, color=TXT[lev])
            if dx is None:
                continue
            if not DOTS:
                dx.plot([kq, km], [yv, yv], color=COL[lev], lw=0.8, alpha=0.55, zorder=1)
            dx.scatter(kq, yv, s=22, color=COL[lev], edgecolor="white", lw=0.5, zorder=4)
            if LABELS != "all":
                continue
            if DOTS:                                # every value written to the right of its own dot
                dx.text(kq + 0.25, yv, "0" if kq < 1.0 else FMT.format(kq), va="center", ha="left", fontsize=6.8,
                        color=TXT[lev], zorder=5)
                continue
            if kq < 1.0:
                dx.text(kq + 0.3, yv, f"{kq:.0f}", va="center", ha="left", fontsize=6.8, color=TXT[lev],
                        bbox=dict(fc="white", ec="none", pad=0.3), zorder=5)
            else:
                dx.text(kq - 0.3, yv, FMT.format(kq), va="center", ha="right", fontsize=6.8, color=TXT[lev], zorder=5)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=C.BAND_MONITORING, ec="black", lw=0.6) if FILLS else
               Line2D([0], [0], color=MON, lw=MLW)] + \
              [Line2D([0], [0], color=COL[l], marker="o", ms=4, lw=1.3) for l in LEVELS] + \
              [Line2D([0], [0], color=MON, marker="|", ms=8, mew=1.5, lw=0),
               Line2D([0], [0], color="0.4", ls="--", lw=1.1)]
    labels = ["Monitoring only"] + [LAB[l] for l in LEVELS] + \
             ["Monitoring only, events to target precision", "Target precision reached"]
    if ED2:                                         # the one dashed line in a is labelled in the panel
        handles, labels = handles[:-1], labels[:-1]
    if CD:      # row 1 = the four approaches in the order of Fig. 2 (no information -> all six groups),
                # row 2 = the symbols; legend fills by column, so interleave the two rows
        handles = handles + [Line2D([0], [0], color=TGT, ls=":", lw=1.1), Line2D([], [], lw=0)]
        labels = labels + ["Target interval (width 1.0)", ""]
        if MONDOT:                                  # monitoring only is a dot in b: no separate tick symbol
            handles[0] = Line2D([0], [0], color=MON, lw=MLW, marker="o", ms=4)
            del handles[4], labels[4]
            handles.append(Line2D([], [], lw=0)); labels.append("")
        order = [0, 4, 1, 5, 2, 6, 3, 7]
        handles, labels = [handles[i] for i in order], [labels[i] for i in order]
        if not MONDOT:
            labels[1] = "Events needed, monitoring only"
    fig.legend(handles, labels,
               loc="upper center", bbox_to_anchor=(0.5, 0.997), ncol=4 if CD else 3, frameon=False, fontsize=7.4,
               handlelength=1.6, columnspacing=1.6, handletextpad=0.4)
    if CD and K0:                                   # room for the '(prior)' line under tick 0; x labels kept level
        for a_ in (cx, dx):
            a_.xaxis.labelpad = 11
    if CD or ED2:
        FH = fig.get_size_inches()[1]   # top and bottom margins kept at their 3.2-in absolute sizes
        fig.subplots_adjust(top=1 - 0.704 / FH, bottom=(0.512 if (CD and K0) else 0.448) / FH, left=0.09,
                            right=0.985)
    else:
        fig.subplots_adjust(top=0.88, bottom=0.08, left=0.09, right=0.985)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{NAME}{SUF}.png", dpi=300)
    fig.savefig(config.FIG_DIR / f"{NAME}{SUF}.pdf")
    print("saved")


if __name__ == "__main__":
    main()
