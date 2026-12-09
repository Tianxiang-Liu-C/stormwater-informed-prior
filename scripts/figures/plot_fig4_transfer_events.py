"""Earlier Fig. 4 design (transfer to new regions; not in the paper, whose Fig. 4 is drawn by
scripts/figures/fig4_new_regions/fig4_v43.py), Nature double column (183 mm).
Version run by step 23: --two --box --plain -> <FIG_DIR>/fig4_transfer_events.png/.pdf
  a, b  Monitored events needed to reach the target precision in the Netherlands (a) and Melbourne (b), each site
        held out in turn: monitoring only, the US prior (site information without co-pollutants)
        with no local data, and the prior retrained with the other local sites.
  c     Share of monitored events saved: the same prior within the United States (Fig. 3; part2_full_record_summary.csv)
        and in the new regions without and with local retraining (box plots).
Numbers: <OUTPUT_ROOT>/part3_generalization/fig4_transfer_events.csv (events needed, 95% intervals from 500
cluster bootstrap resamples of cities or sites), written by the transfer analysis (scripts/3_transfer/README.md).
Other layouts (drafts): default (a priors / b bars; needs fig4_prior_intervals.csv), --abc, --summary, --single."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib                                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator   # noqa: E402

import paper_palette as C                                        # noqa: E402

OUT = config.P3_DIR
A = ["Monitoring only", "Site information, no local data", "Site information, retrained with other local sites"]
STY = {A[0]: ("white", "0.2"), A[1]: (C.TR_NONE_MODEL, "0.25"), A[2]: (C.ADAPTED, "0.25")}
LAB = {A[0]: "Monitoring only", A[1]: "Site information (no co-pollutants), no local data",
       A[2]: "Site information (no co-pollutants), retrained with other local sites"}
PRI = {"No local data": A[1], "Retrained": A[2]}
POLS = {"Netherlands": ("TSS", "TN", "TP", "Cu", "Pb", "Zn"), "Melbourne": ("TSS", "TN", "TP")}
MM = 1 / 25.4
PCOL = {"TSS": "#8C510A", "TN": "#1B7837", "TP": "#7FBF7B", "Cu": "#E69F00", "Pb": "#3F3F3F", "Zn": "#D55E00"}
SINGLE = "--single" in sys.argv
GROUPS = [(ds, p) for ds, ps in POLS.items() for p in ps]
XS = np.arange(len(GROUPS), dtype=float)
XS[6:] += 0.6
W = 0.8 / len(A)


def frame(ax):
    ax.set_xticks(XS)
    ax.tick_params(axis="x", length=0)
    ax.axvline((XS[5] + XS[6]) / 2, color="0.8", lw=0.5)
    ax.set_xlim(-0.55, XS[-1] + 0.55)


def bars(ax, r):
    top = 0
    for (ds, p), x0 in zip(GROUPS, XS):
        g = r[(r.dataset == ds) & (r.pollutant == p)].set_index("approach")
        n = int(g.sites.iloc[0])
        for j, a in enumerate(A):
            z = g.loc[a]
            x = x0 + (j - 1) * W
            ax.bar(x, z.k, W * 0.86, color=STY[a][0], edgecolor=STY[a][1], lw=0.5, zorder=2)
            ax.errorbar(x, z.k, yerr=[[max(z.k - z.lo, 0)], [max(z.hi - z.k, 0)]], fmt="none", ecolor="0.2",
                        elinewidth=0.5, capsize=1.3, capthick=0.5, zorder=3)
            ax.text(x, max(z.hi, z.k) + 0.25, "0" if z.k == 0 else f"{z.k:.1f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90, color=C.TEXT2)
            top = max(top, z.hi)
        ax.text(x0, -0.085, f"n = {n}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.8,
                color="0.4")
    frame(ax)
    ax.set_xticklabels([p for _, p in GROUPS])
    for t, xx in (("Netherlands (target site held out)", XS[:6].mean()),
                  ("Melbourne (target site held out)", XS[6:].mean())):
        ax.text(xx, -0.2, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color=C.TEXT2)
    ax.set_ylim(0, np.ceil(top * 1.18))
    ax.set_ylabel("Number of monitored events needed")


def priors(ax, iv):
    home = iv[iv.dataset == "United States"].set_index("pollutant")
    for (ds, p), x0 in zip(GROUPS, XS):
        h = home.loc[p]
        ax.fill_between([x0 - 0.45, x0 + 0.45], h.q05, h.q95, color="0.9", lw=0, zorder=0)
        g = iv[(iv.dataset == ds) & (iv.pollutant == p)].set_index("prior")
        for lab, a in PRI.items():
            z = g.loc[lab]
            x = x0 + (A.index(a) - 1) * W
            ax.plot([x, x], [z.q05, z.q95], color=STY[a][0], lw=2.2, solid_capstyle="butt", zorder=2)
            ax.plot(x, z.q50, "o", ms=3.2, mfc="white", mec=STY[a][0], mew=0.9, zorder=3)
    for yv in (0.5, 1.5):
        ax.axhline(yv, color=C.TARGET_LINE, ls=":", lw=0.8, zorder=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.set_ylim(0.06, 18)
    frame(ax)
    ax.set_xticklabels([])
    ax.set_ylabel("Prior / observed SMC\n(90% interval across sites)")


def bars_region(ax, r, ds, ymax, bw=0.86, step=4, gw=0.8):
    """One region: three bars per pollutant (layout with a = Netherlands, b = Melbourne, c = summary);
    gw = width of a group of three bars, bw = bar width as a fraction of its slot."""
    ps = POLS[ds]
    w = gw / len(A)
    for x0, p in enumerate(ps):
        g = r[(r.dataset == ds) & (r.pollutant == p)].set_index("approach")
        for j, a in enumerate(A):
            z = g.loc[a]
            x = x0 + (j - 1) * w
            ax.bar(x, z.k, w * bw, color=STY[a][0], edgecolor=STY[a][1], lw=0.5, zorder=2)
            ax.errorbar(x, z.k, yerr=[[max(z.k - z.lo, 0)], [max(z.hi - z.k, 0)]], fmt="none", ecolor="0.2",
                        elinewidth=0.5, capsize=1.3, capthick=0.5, zorder=3)
            ax.text(x, max(z.hi, z.k) + 0.25, "0" if z.k == 0 else f"{z.k:.1f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90, color=C.TEXT2)
        ax.annotate(f"n = {int(g.sites.iloc[0])}", xy=(x0, 0), xycoords=("data", "axes fraction"), xytext=(0, -13),
                    textcoords="offset points", ha="center", va="top", fontsize=6.8, color="0.4")
    ax.set_xticks(range(len(ps)))
    ax.set_xticklabels(ps)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(ps) - 0.45)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_title(f"{ds} (target site held out)", loc="left", fontsize=8)


def summary(ax, r, part=None):
    """Share of monitored events saved: same prior at home (Fig. 3b), abroad without local data, abroad retrained.
    part = 'top' / 'bottom': the two halves of a broken y axis (top shows only the 100% cases)."""
    sm = pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv")
    hs = sm[sm.approach == "Background prior"].drop_duplicates("pollutant")
    home = hs.saved_pct.to_numpy()
    k = r.pivot_table(index=["dataset", "pollutant"], columns="approach", values="k")
    short = {"Netherlands": "NL", "Melbourne": "Melb."}
    names_pt = [list(hs.pollutant)] + [[f"{p} ({short[d]})" for d, p in k.index]] * 2
    cols = [("United States\n(Fig. 3)", home, "0.6", None)]
    for a in A[1:]:
        cols.append((None, (100 * (k[A[0]] - k[a]) / k[A[0]]).to_numpy(), STY[a][0], k.index.get_level_values(0)))
    names = ["United\nStates\n(Fig. 3)", "New region,\nno local\ndata", "New region,\nretrained\nlocally"]
    ax.axhline(0, color="0.55", ls=(0, (3, 2)), lw=0.7, zorder=1)   # 0 = no events saved (monitoring only); grey
    # dashed and unlabelled, as in Fig_S18c, plot_si_transfer_five_approaches.py (the y axis already measures the saving against monitoring only)
    box = "--box" in sys.argv
    if box:                                                 # box = quartiles, whiskers 1.5 IQR; every case drawn
        tint = {"0.6": "0.9", STY[A[1]][0]: "#C9DDEF", STY[A[2]][0]: "#EBCFDF"}
        nopts = "--nopoints" in sys.argv                    # standard box plot: only outliers as open circles
        bp = ax.boxplot([c[1] for c in cols], positions=range(3), widths=0.5, whis=1.5, showfliers=nopts,
                        patch_artist=True, medianprops=dict(color="0.1", lw=1.2), zorder=2,
                        whiskerprops=dict(color="0.35", lw=0.6), capprops=dict(color="0.35", lw=0.6),
                        flierprops=dict(marker="o", ms=3.2, mfc="white", mec="0.3", mew=0.6))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(tint[c[2]]); patch.set_edgecolor("0.35"); patch.set_linewidth(0.6)
    for i, (_, v, col, ds) in enumerate(cols):
        off = np.linspace(-0.16, 0.16, len(v))
        order = np.argsort(v)
        for j, idx in enumerate(order if "--nopoints" not in sys.argv else []):
            mk = "o" if ds is None or "--plain" in sys.argv else ("^" if ds[idx] == "Netherlands" else "s")
            pcol = PCOL[names_pt[i][idx].split(" ")[0]] if "--polcol" in sys.argv else col
            ax.plot(i + off[j], v[idx], mk, ms=4.0 if mk != "s" else 3.5, color=pcol, mec="white", mew=0.4,
                    zorder=3)
            if "--label" in sys.argv and (v[idx] < 0 or v[idx] > 99.9):      # name only the extreme cases
                ax.text(i + off[j] - 0.08, v[idx], names_pt[i][idx], fontsize=6.6, va="center", ha="right",
                        color="0.25" if col == "0.6" else col)
        med = np.median(v)
        if not box:
            ax.plot([i - 0.3, i + 0.3], [med, med], color="0.1", lw=1.2, zorder=4, solid_capstyle="butt")
        if part != "top":
            ax.text(i + 0.33, med, f"{med:.0f}%", fontsize=7.3, va="center", ha="left", color="0.1")
    allv = np.concatenate([np.asarray(c[1], float) for c in cols])
    lo = min(-18.0, float(np.floor(allv.min())) - 4)        # every case drawn: no clipping at either end
    hi = max(50.0, 10 * float(np.ceil((allv[allv < 92].max() + 5) / 10)))   # break above the largest share < 92%
    ax.set_xlim(-0.5, 2.75)
    if part == "top":                                       # broken axis: upper strip with the 100% cases
        ax.set_ylim(92, 106)
        ax.set_yticks([100])
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        return
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=6.9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(lo, hi) if part == "bottom" else ax.set_ylim(lo - 2, 108)
    ax.set_ylabel("Share of monitored events saved (%)")
    if "--polcol" in sys.argv:                              # pollutant colours, legend in the empty upper middle
        ph = [plt.Line2D([0], [0], ls="", marker="o", color=c, ms=4) for c in PCOL.values()]
        ax.legend(ph, list(PCOL), loc="upper center", ncol=3, frameon=False, fontsize=6.8, handletextpad=0.2,
                  columnspacing=0.8, borderaxespad=0.2, bbox_to_anchor=(0.5, 0.97))


def summary_dots(ax, r):
    """Share of monitored events saved, one row per region and pollutant (dots only, as Fig. 3b): grey = the same
    pollutant within the United States (Fig. 3), blue = new region without local data, pink = retrained locally;
    bottom row = medians."""
    sm = pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv")
    home = sm[sm.approach == "Background prior"].drop_duplicates("pollutant").set_index("pollutant").saved_pct
    k = r.pivot_table(index=["dataset", "pollutant"], columns="approach", values="k")
    share = {a: 100 * (k[A[0]] - k[a]) / k[A[0]] for a in A[1:]}
    rows, y = [], 0
    for ds, ps in POLS.items():
        for p in ps:
            rows.append((ds, p, y)); y += 1
        y += 0.6
    ymed = y + 0.2
    ax.axvline(0, color="0.3", lw=0.5, zorder=1)
    for ds, p, yy in rows:
        ax.plot([-25, 105], [yy, yy], color="0.93", lw=0.5, zorder=0)
        ax.plot(home[p], yy, "o", ms=4, color="0.62", mec="white", mew=0.4, zorder=3)
        for a in A[1:]:
            ax.plot(share[a][(ds, p)], yy, "o", ms=4, color=STY[a][0], mec="white", mew=0.4, zorder=4)
    meds = [np.median(home.to_numpy())] + [np.median(share[a].to_numpy()) for a in A[1:]]
    cols = ["0.55", STY[A[1]][0], STY[A[2]][0]]
    ax.plot([-25, 105], [ymed, ymed], color="0.93", lw=0.5, zorder=0)
    for m, c in zip(meds, cols):
        ax.plot(m, ymed, "D", ms=4.2, color=c, mec="0.15", mew=0.5, zorder=4)
    for i, (m, c) in enumerate(zip(meds, cols)):                 # median values in a column on the right
        ax.text(62 + 15 * i, ymed, f"{m:.0f}%", fontsize=7.2, va="center", ha="center", color=c,
                fontweight="bold")
    ax.set_yticks([yy for *_, yy in rows] + [ymed])
    ax.set_yticklabels([p for _, p, _ in rows] + ["Median"], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    for reg in POLS:
        ym = np.mean([yy for d, _, yy in rows if d == reg])
        ax.text(-0.2, ym, reg, transform=ax.get_yaxis_transform(), rotation=90, ha="center", va="center",
                fontsize=7.3, color=C.TEXT2)
    ax.set_ylim(ymed + 0.8, -1.4)
    ax.set_xlim(-25, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of monitored events saved (%)")
    ax.text(1.5, -0.95, "Monitoring only", fontsize=6.6, color="0.4", ha="left", va="center")
    ax.spines["left"].set_visible(False)


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    r = pd.read_csv(OUT / "fig4_transfer_events.csv")
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=STY[a][0], edgecolor=STY[a][1], lw=0.5) for a in A]
    lab = [LAB[a] for a in A]
    if "--two" in sys.argv:                                # two rows: a Netherlands; b Melbourne + c summary
        fig = plt.figure(figsize=(183 * MM, 120 * MM))
        gs = fig.add_gridspec(2, 2, height_ratios=[0.9, 1], width_ratios=[1, 1], hspace=0.42, wspace=0.28)
        ax = fig.add_subplot(gs[0, :])
        bx = fig.add_subplot(gs[1, 0])
        hi = r.groupby("dataset").hi.max()                    # each region on its own scale (values printed)
        bars_region(ax, r, "Netherlands", np.ceil(hi["Netherlands"] * 1.18), bw=0.9, step=4, gw=0.86)
        bars_region(bx, r, "Melbourne", np.ceil(hi["Melbourne"] * 1.22), bw=0.9, step=2, gw=0.86)
        ax.set_ylabel("Number of monitored events needed")
        bx.set_ylabel("Number of monitored events needed")
        dots = "--dots" in sys.argv
        brk = not dots and "--box" in sys.argv and "--nobreak" not in sys.argv
        if brk:                                            # broken y axis: the two 100% cases in a thin strip
            sub = gs[1, 1].subgridspec(2, 1, height_ratios=[1, 5.2], hspace=0.08)
            ct, cx = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            summary(ct, r, part="top")
            summary(cx, r, part="bottom")
            cx.spines["top"].set_visible(False)
            d = dict(color="0.3", lw=0.6, clip_on=False)
            for a_, y0 in ((ct, 0), (cx, 1)):                # diagonal break marks on the y axis
                a_.plot([-0.025, 0.025], [y0 - 0.025 * (5.2 if a_ is ct else 1), y0 + 0.025 * (5.2 if a_ is ct else 1)],
                        transform=a_.transAxes, **d)
            cx.yaxis.set_label_coords(-0.13, 0.6)
            title_ax = ct
        else:
            cx = fig.add_subplot(gs[1, 1])
            (summary_dots if dots else summary)(cx, r)
            title_ax = cx
        title_ax.set_title("Share saved, by pollutant" if dots else "Summary", loc="left", fontsize=8)
        for x_, t, dx in ((ax, "a", -0.075), (bx, "b", -0.171), (title_ax, "c", -0.3 if dots else -0.2)):
            x_.text(dx, 1.06 if x_ is not title_ax or not brk else 1.3, t, transform=x_.transAxes, fontsize=9,
                    fontweight="bold")
        if dots:
            mk = [plt.Line2D([0], [0], ls="", marker="o", color="0.62", ms=3.8),
                  plt.Line2D([0], [0], ls="", marker="D", color="0.5", mec="0.15", ms=3.4),
                  plt.Line2D([0], [0], ls="", marker="", color="none")]
            ml = ["Same pollutant within the United States (c)", "Median (c)", ""]
        else:
            mk = [plt.Line2D([0], [0], ls="", marker="o", color="0.6", ms=3.6),
                  plt.Line2D([0], [0], ls="", marker="^", color="0.45", ms=3.6),
                  plt.Line2D([0], [0], ls="", marker="s", color="0.45", ms=3.2)]
            ml = ["United States (c)", "Netherlands (c)", "Melbourne (c)"]
        plain = "--plain" in sys.argv                        # c without region or pollutant coding (final)
        if not plain:
            h = [x for pair in zip(h, mk) for x in pair]    # row 1: bars; row 2: region markers
            lab = [x for pair in zip(lab, ml) for x in pair]
        fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.4, handletextpad=0.4, columnspacing=1.6)
        fig.subplots_adjust(top=0.908 if plain else 0.885, bottom=0.103, left=0.075, right=0.99)
        out = config.FIG_DIR / ("fig4_transfer_events" if plain else
                     "fig4_transfer_two_rows" + ("_box" if "--box" in sys.argv else "")
                     + ("_label" if "--label" in sys.argv else "") + ("_polcol" if "--polcol" in sys.argv else "")
                     + ("_dots" if "--dots" in sys.argv else ""))
    elif "--abc" in sys.argv:
        fig = plt.figure(figsize=(183 * MM, 72 * MM))
        gs = fig.add_gridspec(1, 3, width_ratios=[6.2, 3.3, 3.4], wspace=0.28)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1], sharey=ax)
        cx = fig.add_subplot(gs[2])
        ymax = np.ceil(r.hi.max() * 1.18)
        bars_region(ax, r, "Netherlands", ymax)
        bars_region(bx, r, "Melbourne", ymax)
        plt.setp(bx.get_yticklabels(), visible=False)
        ax.set_ylabel("Number of monitored events needed")
        summary(cx, r)
        cx.set_title("Summary", loc="left", fontsize=8)
        for x_, t, dx in ((ax, "a", -0.13), (bx, "b", -0.1), (cx, "c", -0.36)):
            x_.text(dx, 1.06, t, transform=x_.transAxes, fontsize=9, fontweight="bold")
        h += [plt.Line2D([0], [0], ls="", marker="^", color="0.45", ms=3.6),
              plt.Line2D([0], [0], ls="", marker="s", color="0.45", ms=3.2)]
        lab += ["Netherlands (c)", "Melbourne (c)"]
        fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.4, handletextpad=0.4, columnspacing=1.0)
        fig.subplots_adjust(top=0.84, bottom=0.2, left=0.065, right=0.995)
        out = config.FIG_DIR / "fig4_transfer_abc"
    elif "--summary" in sys.argv:
        fig = plt.figure(figsize=(183 * MM, 76 * MM))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.7], wspace=0.22)
        ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        summary(ax, r)
        bars(bx, r)
        bx.set_ylabel("Number of monitored events needed")
        for x_, t, dx in ((ax, "a", -0.27), (bx, "b", -0.09)):
            x_.text(dx, 1.03, t, transform=x_.transAxes, fontsize=9, fontweight="bold")
        h += [plt.Line2D([0], [0], ls="", marker="^", color="0.45", ms=3.6),
              plt.Line2D([0], [0], ls="", marker="s", color="0.45", ms=3.2)]
        lab += ["Netherlands (a)", "Melbourne (a)"]
        fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.4, handletextpad=0.4, columnspacing=1.0)
        fig.subplots_adjust(top=0.87, bottom=0.22, left=0.075, right=0.995)
        out = config.FIG_DIR / "fig4_transfer_summary_events"
    elif SINGLE:
        fig, bx = plt.subplots(figsize=(183 * MM, 72 * MM))
        bars(bx, r)
        fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=7.3, bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.5, handletextpad=0.5, columnspacing=1.2)
        fig.subplots_adjust(top=0.87, bottom=0.2, left=0.07, right=0.995)
        out = config.FIG_DIR / "fig4_transfer_events_single"
    else:
        iv = pd.read_csv(OUT / "fig4_prior_intervals.csv")
        fig = plt.figure(figsize=(183 * MM, 128 * MM))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1], hspace=0.12)
        ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        priors(ax, iv)
        bars(bx, r)
        for x_, t in ((ax, "a"), (bx, "b")):
            x_.text(-0.065, 1.03, t, transform=x_.transAxes, fontsize=9, fontweight="bold")
        h += [plt.Rectangle((0, 0), 1, 1, facecolor="0.9", edgecolor="none"),
              plt.Line2D([0], [0], color=C.TARGET_LINE, ls=":", lw=0.8)]
        lab += ["Same prior in the United States (a)", "Target interval, width 1.0 (a)"]
        fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=7.3, bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.5, handletextpad=0.5, columnspacing=1.2)
        fig.subplots_adjust(top=0.9, bottom=0.115, left=0.085, right=0.995)
        out = config.FIG_DIR / "fig4_transfer_prior_events"
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=600)
    fig.savefig(str(out) + ".pdf")
    print("saved", out)


if __name__ == "__main__":
    main()
