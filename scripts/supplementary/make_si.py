"""Supplementary Information: tables and figures in the main-figure palette, their captions and si_manifest.json,
written to config.SI_DIR (default <OUTPUT_ROOT>/SI). Uses existing outputs only (no new analysis); run it last.
--pptx: also write SI_draft.pptx (one item per slide with its caption; needs python-pptx and Pillow).

File names and the caption numbers written by this script follow the numbering used while the SI was drafted; the
final SI was renumbered by order of first citation, and some drafted items were left out. The final SI items and the
scripts behind them are listed in README.md (section "Paper items and scripts", Supplementary Information).
  file (this script)                      final SI item          built by
  Table_S1_data                           Table 1                t_data (site counts of the new regions from
                                                                 fig4_transfer_events.csv)
  Table_S2_variables                      Table 2                t_vars
  Table_S4_equivalent_events              Table 4 (top block;    t_keq
                                          bottom block from
                                          part2_grouped_cv.py)
  Table_S10_within_group_attribution      Table 10               t_within
  Table_S3_coverage                       Table 11               t_coverage
  Table_S5_events_new_regions             not in the final SI    t_fig5 (transfer_five_approaches.csv)
  Table_S8_joint_assimilation             not in the final SI    t_multi
  Table_S7_time_order                     not in the final SI    t_drift
  Fig_S1_site_map                         Fig. 1                 f_map
  Fig_S2_predicted_vs_observed            Fig. 2                 f_scatter
  Fig_S3_groups_by_pollutant              Fig. 3                 f_groups
  Fig_S4_marginal_gain_by_pollutant       Fig. 4                 f_groups
  Fig_S5_assimilation_all_pollutants      Fig. 5                 f_assim
  Fig_S16_what_sets_saving_usa            Fig. 7                 plot_si_saving_factors_us.py
  Fig_S12_within_group_attribution        Fig. 8                 f_within (plot_within_group_bubbles.py --all)
  Fig_S8_gain_and_sd                      Fig. 9                 f_gain
  Fig_S13_prior_worth                     not in the final SI    f_worth (final Fig. 6 is plot_si_prior_worth_six.py)
  Fig_S18_transfer_five_approaches        not in the final SI    plot_si_transfer_five_approaches.py
  Fig_S15_prior_error_new_regions         not in the final SI    plot_si_prior_error_new_regions.py
  Fig_S17_what_sets_saving_new_regions    not in the final SI    plot_si_what_sets_saving.py
  Fig_S14_local_sites_crossover           not in the final SI    f_crossover
  Fig_S6_single_site                      not in the final SI    f_single
  Fig_S7_accuracy_crps                    not in the final SI    f_accuracy
Final Supplementary Tables 3, 5, 6, 8 and 9 come from other scripts, and Table 7 is text
(README.md). The captions of Fig_S15-S18 are read from
captions/ next to this script (Fig_S16: the final caption of Supplementary Fig. 7; the other three are not in the
final SI)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import shutil                                                    # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import matplotlib as mpl                                         # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402
from matplotlib.path import Path as MPath                        # noqa: E402

import paper_palette as C                                        # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part2_full_record as T                                    # noqa: E402
import part1_layers_landuse_pct as LP                            # noqa: E402

OUT = config.SI_DIR
OUT.mkdir(parents=True, exist_ok=True)
CAPTIONS = Path(__file__).resolve().parent / "captions"
P = ["TSS", "TN", "TP", "Cu", "Pb", "Zn"]
UNIT = {"TSS": "mg/L", "TN": "mg/L", "TP": "mg/L", "Cu": "µg/L", "Pb": "µg/L", "Zn": "µg/L"}
NAT, BG, CO, MON, TGT = C.NATIONAL, C.BACKGROUND, "#C0392B", C.MONITORING, C.TARGET_LINE   # as in Figure 3
LEVELS = ["National mean", "Background", "Background + co-monitored"]
APP = dict(zip(LEVELS, ["National-mean prior", "Background prior", "Co-monitored prior"]))
COL = dict(zip(LEVELS, [NAT, BG, CO]))
LAB = dict(zip(LEVELS, ["Prior 1: NSQD national mean", "Prior 2: site information (no co-pollutants)",
                        "Prior 3: full site information"]))
GN = ["G1", "G2", "G3", "G4", "G5", "G6"]
GLAB = {"G1": "Landscape", "G2": "Socioeconomic", "G3": "River field", "G4": "River laboratory",
        "G5": "Cross-class co-pollutants", "G6": "Same-class co-pollutants"}
GCOL = {"G1": "#1B7F3B", "G2": "#A6D96A", "G3": "#2166AC", "G4": "#92C5DE", "G5": "#B2182B", "G6": "#F4A582"}
D3 = config.P3_DIR
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False})
TABLES, FIGS = {}, {}


def table(name, df, caption):
    df.to_csv(OUT / f"{name}.csv", index=False)
    TABLES[name] = (df, caption)


def fig_done(fig, name, caption):
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        try:
            fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", **kw)
        except PermissionError:                         # file open in another program: keep the old copy
            print("skipped (file open):", f"{name}.{ext}")
    plt.close(fig); FIGS[name] = caption


def ci(v, lo, hi, nd=1):
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


# ======================= tables =======================
def t_data():
    sub = pd.read_csv(G.OUT / "part1_information_groups_64.csv").groupby("pollutant").sites.first()
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv")
    long_ = pd.read_csv(T.OUT / "part2_full_record_summary.csv").groupby("pollutant").sites.first()
    k = G.thresholds()
    e = pd.read_csv(D3 / "fig4_transfer_events.csv").drop_duplicates(["dataset", "pollutant"]).set_index(["dataset", "pollutant"])
    rows = []
    for p in P:
        r = dict(Pollutant=p, **{"Minimum events (McCarthy)": k[p], "NSQD sites": int(sub[p]),
                                 "Median events per NSQD site": int(oof[oof.pollutant.eq(p)].n_events.median()),
                                 "NSQD sites with ≥20 events": int(long_[p])})
        for ds in ("Netherlands", "Melbourne"):
            if (ds, p) in e.index:
                z = e.loc[(ds, p)]
                r[ds] = f"{int(z.sites)} ({int(z.units)} cities)" if ds == "Netherlands" else f"{int(z.sites)}"
            else:
                r[ds] = "–"
        rows.append(r)
    table("Table_S1_data", pd.DataFrame(rows),
          "Supplementary Table 1 | Sites and events. NSQD sites meet the minimum number of events per pollutant "
          "(McCarthy et al. 2018) and are used for the prior (Fig. 2); sites with at least 20 events are used for "
          "the monitoring analysis (Fig. 3). New-region columns give sites (and, for the Netherlands, cities) used "
          "in Fig. 4 and Supplementary Figs. 15 and 18.")


def t_vars():
    desc = {"Percentage_Residential": "Residential land use (%)", "Percentage_Institutional": "Institutional land use (%)",
            "Percentage_Commercial": "Commercial land use (%)", "Percentage_Industrial": "Industrial land use (%)",
            "Percentage_Open_Space": "Open space (%)", "Percentage_Freeway": "Freeway (%)", "Percentage_Water": "Water (%)",
            "Percentage_Unkown": "Unclassified land use (%)", "Drainage_Area_Acres": "Drainage area (acres)",
            "hsg_runoff_score_catchment": "Hydrologic soil group runoff score",
            "nlcd_tree_canopy_mean_catchment": "Tree canopy cover (%)", "slope_mean_deg_catchment_gnatsgo": "Mean slope (°)",
            "log1p_aadt_len_density_catchment": "Traffic density, log(1 + AADT × road length per area)",
            "tract_population_density": "Census-tract population density", "tract_poverty_rate": "Census-tract poverty rate",
            "tract_mean_commute_time": "Census-tract mean commute time", "county_population_density": "County population density",
            "county_poverty_rate": "County poverty rate", "county_mean_commute_time": "County mean commute time",
            "ref_river_flow_value": "Flow", "ref_river_conductance_value": "Specific conductance",
            "ref_river_do_value": "Dissolved oxygen", "ref_river_ph_value": "pH", "ref_river_turbidity_value": "Turbidity",
            "ref_river_tss_value": "TSS", "ref_river_TN_value": "TN", "ref_river_TP_value": "TP", "ref_river_Cu_value": "Cu",
            "ref_river_Pb_value": "Pb", "ref_river_Zn_value": "Zn"}
    groups = {"G1": LP.CAT_NEW, "G2": LP.V3.SES, "G3": LP.V3.RF, "G4": LP.V3.RL}
    rows = [dict(Group=f"{g} {GLAB[g]}", Variables="; ".join(desc.get(v, v) for v in vs), n=len(vs)) for g, vs in groups.items()]
    rows += [dict(Group="G5 Cross-class co-pollutants", n=3,
                  Variables="SMCs of co-pollutants of the other class (TSS, TN, TP for a metal; Cu, Pb, Zn otherwise)"),
             dict(Group="G6 Same-class co-pollutants", n=2,
                  Variables="SMCs of the co-pollutants of the same class (other metals for a metal; "
                            "the other two of TSS, TN and TP otherwise)")]
    table("Table_S2_variables", pd.DataFrame(rows),
          "Supplementary Table 2 | Variables in each information group. River variables are from the nearest "
          "reference river station (field measurements in G3, laboratory analyses in G4). A co-pollutant is used only "
          "if it meets its own minimum number of events; co-pollutant SMCs come from the same monitoring period as "
          "the target (see Discussion).")


def t_coverage():
    s = pd.read_csv(T.OUT / "part2_full_record_summary.csv")
    s = s[s.approach.ne("Monitoring only")]
    rows = []
    for a, lab in zip(APP.values(), LAB.values()):
        g = s[s.approach.eq(a)].set_index("pollutant")
        rows.append(dict(Prior=lab, **{p: f"{g.at[p, 'coverage_k3']:.2f} / {g.at[p, 'coverage_k10']:.2f}" for p in P}))
    table("Table_S3_coverage", pd.DataFrame(rows),
          "Supplementary Table 3 | Calibration of the updated estimate. Share of resampled estimates whose nominal "
          "90% interval contains the observed SMC, after 3 / 10 monitored events (NSQD sites with at least 20 "
          "events; nominal 0.90).")


def t_keq():
    d = pd.read_csv(G.OUT / "part1_prior_equivalent_events_ci.csv").set_index(["method", "pollutant"])
    s = pd.read_csv(T.OUT / "part2_full_record_summary.csv").pivot(index="pollutant", columns="approach", values="k_needed_interp")
    eq = pd.read_csv(G.OUT / "part1_prior_equivalent_events.csv").set_index(["level", "pollutant"])
    w = pd.read_csv(T.OUT / "part2_prior_worth_ci.csv").set_index(["level", "pollutant"])
    # 95% site-bootstrap intervals of the other rows (part2_saved_ci.py)
    b = pd.read_csv(T.OUT / "part2_saved_ci.csv").set_index(["pollutant", "approach", "quantity"])
    bi = lambda p, a, q, v, nd=1: ci(v, b.at[(p, a, q), "lo"], b.at[(p, a, q), "hi"], nd)   # noqa: E731
    rows = [dict(Quantity="Monitoring only, events to target",
                 **{p: bi(p, "Monitoring only", "events needed", s.at[p, "Monitoring only"]) for p in P})]
    for lev in LEVELS:
        # worth = R / P0 as used by the filter (Methods, equation (5)), with its site-bootstrap interval
        worth = {p: w.at[(lev, p), "k_eq"] for p in P}
        rows.append(dict(Quantity=f"{LAB[lev]}, worth in events",
                         **{p: ci(worth[p], w.at[(lev, p), "lo"], w.at[(lev, p), "hi"]) for p in P}))
        need = {p: s.at[p, APP[lev]] for p in P}
        saved = {p: s.at[p, "Monitoring only"] - need[p] for p in P}
        a = APP[lev]
        rows.append(dict(Quantity=f"{LAB[lev]}, events saved", **{p: bi(p, a, "events saved", saved[p]) for p in P}))
        # no ratio when the prior alone meets the target: the saving is then capped by the events monitoring only needs
        rows.append(dict(Quantity=f"{LAB[lev]}, events saved / worth",
                         **{p: (bi(p, a, "events saved / worth", saved[p] / worth[p], 2) if need[p] > 0 else "–")
                            for p in P}))
    table("Table_S4_equivalent_events", pd.DataFrame(rows),
          "Supplementary Table 4 | Worth of each prior in monitored events. Worth in events, k_eq = R/P0, the number of "
          "monitored events the Kalman filter counts each prior as (Methods, equation (5); Supplementary Fig. 6); "
          "events saved relative to monitoring only (Fig. 3b) and their ratio to the worth; \u2013, the prior alone "
          "meets the target, so that the saving is capped by the events needed with monitoring only. Brackets, 95% "
          "intervals from resampling sites.")


def t_fig5():
    # values of Fig. 4 and Supplementary Fig. 18 (plot_si_transfer_five_approaches.py; one run, 500 cluster resamplings)
    r = pd.read_csv(D3 / "transfer_five_approaches.csv")
    lab = {"Monitoring only": "Monitoring only", "National mean": "Prior 1: NSQD national mean, no other local sites",
           "No local data": "Prior 2, no other local sites", "Retraining only": "Prior 2 retrained with other local sites",
           "Local mean": "Mean of other local sites"}
    rows = []
    for ds in ("Netherlands", "Melbourne"):
        g = r[r.dataset.eq(ds)]
        for m, ml in lab.items():
            z = g[g.approach.eq(m)].set_index("pollutant")
            rows.append(dict(Region=ds, Prior=ml, **{p: ci(z.at[p, "k"], max(z.at[p, "lo"], 0), z.at[p, "hi"])
                                                    if p in z.index else "–" for p in P}))
    table("Table_S5_events_new_regions", pd.DataFrame(rows),
          "Supplementary Table 5 | Events needed in new regions with 95% intervals. Values of Fig. 4 and Supplementary "
          "Fig. 18: events needed to reach the target precision in the Netherlands and Melbourne (each site held out in "
          "turn) with monitoring only and with each prior, with 95% intervals from 500 resamplings of cities "
          "(Netherlands) or sites (Melbourne). 0, the prior alone meets the target "
          "and the interval stays within it as events are added.")


def t_drift():
    d = pd.read_csv(T.OUT / "part2_kalman_drift_summary.csv").set_index(["design", "method", "pollutant"])
    rows = []
    for des, dl in (("random", "Random order"), ("chronological", "Time order")):
        for m, ml in (("Monitoring only, Q = 0", "Monitoring only, constant SMC"),
                      ("Monitoring only, Q > 0", "Monitoring only, drifting SMC (Kalman)"),
                      ("Prior, Q = 0", "Prior 2, constant SMC"), ("Prior, Q > 0", "Prior 2, drifting SMC (Kalman)")):
            rows.append(dict(Events=dl, Model=ml, **{p: f"{d.at[(des, m, p), 'coverage_k10']:.2f} / "
                                                        f"{d.at[(des, m, p), 'rmse_k20']:.2f}" for p in P}))
    sites = d.reset_index().groupby("pollutant").sites.first()
    table("Table_S7_time_order", pd.DataFrame(rows),
          "Supplementary Table 7 | Monitoring in time order. Monitoring only and prior 2 (site information without "
          "co-pollutants) updated with events in random or "
          "chronological order, assuming a constant SMC (process noise Q = 0) or a drifting SMC (Kalman filter, Q "
          "chosen leaving the site out). Cells, coverage of the nominal 90% interval for the mean of the next 10 events "
          "after 10 events / log-RMSE against the mean of the next 10 events after 20 events. "
          f"Sites with at least 30 dated events (n = {', '.join(f'{p} {sites[p]}' for p in P)}).")


def t_multi():
    rows = []
    for f, prior in (("part2_multipollutant_summary.csv", "Prior 2: site information (no co-pollutants)"),
                     ("part2_multipollutant_summary_national.csv", "Prior 1: NSQD national mean")):
        s = pd.read_csv(T.OUT / f).pivot(index="scenario", columns="pollutant", values="k_needed_interp")
        for sc, sl in (("Monitoring only", "Monitoring only"), ("M1 target only", "Target pollutant measured"),
                       ("M2 co-pollutants only", "Only co-pollutants measured"), ("M3 all pollutants", "All pollutants measured")):
            rows.append(dict(Prior=prior, Scenario=sl, **{p: "not reached" if not np.isfinite(s.at[sc, p]) else f"{s.at[sc, p]:.1f}"
                                                         for p in P}))
    table("Table_S8_joint_assimilation", pd.DataFrame(rows),
          "Supplementary Table 8 | Joint updating with co-pollutants. Events needed to reach the target "
          "precision when the prior is updated with the target pollutant only, with the other pollutants analysed in "
          "the same events only, or with all pollutants (multivariate update using within-event and prior-error "
          "covariances). Not reached, the target precision is not reached within 30 events.")


# ======================= figures =======================
def f_scatter():
    d = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.5)
    top = outer[0].subgridspec(1, 6, wspace=0.42)
    for k, p in enumerate(P):
        ax = fig.add_subplot(top[0, k]); g = d[d.pollutant == p]
        o = g.obs.to_numpy(float)
        lo, hi = np.exp(np.percentile(np.r_[o, g.Background, g["Background + co-monitored"]], [0.5, 99.5])) * [0.6, 1.6]
        xx = np.array([lo, hi])
        ax.fill_between(xx, xx / 2, xx * 2, color="0.94", lw=0, zorder=0); ax.plot(xx, xx, color="0.3", lw=0.6, zorder=1)
        for j, lev in enumerate(("Background + co-monitored", "Background")):
            ax.scatter(np.exp(o), np.exp(g[lev]), s=2.2, color=COL[lev], alpha=0.45, lw=0, zorder=2 + j)
        for i, lev in enumerate(("Background", "Background + co-monitored")):
            e = g[lev].to_numpy(float) - o
            ax.text(0.04, 0.97 - 0.11 * i, f"NSE {1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2):.2f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=COL[lev])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.minorticks_off()
        ax.set_title(f"{p} ({UNIT[p]}), n = {len(g)}", fontsize=6.6); ax.tick_params(labelsize=5.6, pad=1)
        ax.set_xlabel("Observed SMC", fontsize=6.4, labelpad=1)
        if k == 0:
            ax.set_ylabel("Predicted SMC", fontsize=6.8)
            ax.text(-0.55, 1.14, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
    bx = fig.add_subplot(outer[1]); w = 0.24
    bx.axhspan(0.5, 2, color="0.95", lw=0, zorder=0); bx.axhline(1, color="0.3", lw=0.6, zorder=1)
    for i, p in enumerate(P):
        g = d[d.pollutant == p]
        for j, lev in enumerate(LEVELS):
            r = np.exp(g[lev].to_numpy(float) - g.obs.to_numpy(float)); x = i + (j - 1) * w
            q = np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95]); c = COL[lev]
            bx.plot([x, x], [q[0], q[4]], color=c, lw=1.0, zorder=2)
            bx.add_patch(plt.Rectangle((x - w * 0.36, q[1]), w * 0.72, q[3] - q[1], fc="white", ec=c, lw=1.0, zorder=3))
            bx.plot([x - w * 0.36, x + w * 0.36], [q[2], q[2]], color=c, lw=1.4, zorder=4)
            bx.text(x, 7.2, f"{100 * np.mean((r >= 0.5) & (r <= 2)):.0f}%", ha="center", va="center", fontsize=5.8,
                    color="#6E6E6E" if lev == "National mean" else c)
    bx.text(-0.62, 7.2, "within ×2:", ha="right", va="center", fontsize=5.8, color="0.35")
    bx.set_yscale("log"); bx.set_ylim(0.12, 9.5); bx.set_yticks([0.25, 0.5, 1, 2, 4])
    bx.set_yticklabels(["0.25", "0.5", "1", "2", "4"]); bx.minorticks_off()
    bx.set_xticks(range(6)); bx.set_xticklabels(P); bx.tick_params(axis="x", length=0); bx.set_xlim(-0.6, 5.6)
    bx.set_ylabel("Predicted / observed SMC")
    for i in range(5):
        bx.axvline(i + 0.5, color="0.92", lw=0.6, zorder=0)
    bx.text(-0.075, 1.04, "b", transform=bx.transAxes, fontsize=9, fontweight="bold")
    h = [Line2D([], [], marker="o", ls="", color=COL[l], ms=4, label=LAB[l]) for l in LEVELS] + \
        [plt.Rectangle((0, 0), 1, 1, fc="0.94", label="Within a factor of two")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.07)
    fig_done(fig, "Fig_S2_predicted_vs_observed",
             "Supplementary Fig. 2 | Prior SMC against observed SMC. a, Site-held-out predictions with prior 2 (site "
             "information without co-pollutants; blue) and prior 3 (full site information; red); line, 1:1; shading, within a factor of two. "
             "b, Predicted/observed SMC for the three priors; boxes, interquartile range; whiskers, 5th–95th percentiles; "
             "numbers, share of sites within a factor of two.")


def _gains(t, val):
    rel = dict(zip(t.subset, t[val])); out = {}
    for g in GN:
        rec = []
        for _, row in t.iterrows():
            if g in row.groups:
                continue
            key = "+".join(sorted(row.groups + [g], key=GN.index))
            rec.append((len(row.groups), rel[key] - row[val]))
        out[g] = pd.DataFrame(rec, columns=["size", "gain"])
    return out


def _wedge(a0, a1, n=24):
    t = np.linspace(a0, a1, n)
    return MPath(np.r_[[[0, 0]], np.c_[np.cos(t), np.sin(t)], [[0, 0]]])


def f_groups():
    r = pd.read_csv(G.OUT / "part1_information_groups_64.csv")
    r["groups"] = r.subset.apply(lambda s: [] if s == "none" else s.split("+"))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), sharex=True)
    for ax, p, lab in zip(axes.ravel(), P, "abcdef"):
        t = r[r.pollutant.eq(p)]
        for nn, g in t.groupby("n_groups"):
            g = g.sort_values("nse"); placed = []
            for _, row in g.iterrows():
                off = 0.0
                for step in [0, 0.15, -0.15, 0.3, -0.3, 0.45, -0.45]:
                    if all(abs(row.nse - py) > 0.03 or abs(step - px) > 0.12 for px, py in placed):
                        off = step; break
                placed.append((off, row.nse)); x = nn + off
                if not row.groups:
                    ax.scatter(x, row.nse, s=26, facecolor="white", edgecolor="0.4", lw=0.7, zorder=3); continue
                k = len(row.groups)
                for i, gg in enumerate(row.groups):
                    ax.scatter(x, row.nse, s=26, marker=_wedge(np.pi / 2 + 2 * np.pi * i / k, np.pi / 2 + 2 * np.pi * (i + 1) / k),
                               color=GCOL[gg], lw=0, zorder=3)
                ax.scatter(x, row.nse, s=26, facecolor="none", edgecolor="0.3", lw=0.35, zorder=4)
        ax.axhline(0, color="0.6", ls="--", lw=0.6, zorder=0)
        ax.set_title(f"{p}  (n = {int(t.sites.iloc[0])})", fontsize=7.2); ax.set_xticks(range(7))
        ax.text(-0.14, 1.06, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")   # panel letters (2026-11-30)
    for ax in axes[1]:
        ax.set_xlabel("Number of available information groups")
    for ax in axes[:, 0]:
        ax.set_ylabel("Out-of-fold NSE")
    h = [plt.Rectangle((0, 0), 1, 1, color=GCOL[g], label=GLAB[g]) for g in GN]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.0, columnspacing=0.9)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.08, hspace=0.32, wspace=0.22)
    fig_done(fig, "Fig_S3_groups_by_pollutant",
             "Supplementary Fig. 3 | Information groups by pollutant. Site-held-out NSE of the prior SMC for all 64 "
             "combinations of the six information groups (Fig. 2a for each pollutant); marker segments show the groups "
             "used; 0, NSQD national mean.")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for ax, p, lab in zip(axes.ravel(), P, "abcdef"):
        t = r[r.pollutant.eq(p)]
        gains = _gains(t, "nse")
        for g in GN:
            m = gains[g].groupby("size").gain.mean()
            ax.plot(m.index, m.values, "-o", color=GCOL[g], lw=1.3, ms=3, mec="white", mew=0.4)
        ax.axhline(0, color="0.5", ls="--", lw=0.6); ax.set_title(p, fontsize=7.2); ax.set_xticks(range(6))
        ax.text(-0.14, 1.06, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")   # panel letters (2026-11-30)
    for ax in axes[1]:
        ax.set_xlabel("Number of groups already available")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gain in NSE when the group is added")
    h = [Line2D([], [], color=GCOL[g], marker="o", ms=3, lw=1.3, label=GLAB[g]) for g in GN]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.4, columnspacing=0.9)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.09, hspace=0.3, wspace=0.12)
    fig_done(fig, "Fig_S4_marginal_gain_by_pollutant",
             "Supplementary Fig. 4 | Marginal gain of each information group by pollutant. Mean gain in NSE when a "
             "group is added, against the number of groups already available (Fig. 2b for each pollutant).")


def f_assim():
    """Supplementary Fig. 5: Fig. 3a for every pollutant, drawn as Fig. 3a (plot_fig3_prior_then_assimilation.py
    --f90 --stated0): lines, 1/F90(k) to F90(k) (the range containing 90% of the estimates, the same factor above and
    below 1); bars at k = 0, each prior's 90% interval from its error variance, exp(+-1.645 sqrt(P0)) with P0 the
    mean over sites as used by the filter."""
    cv = pd.read_csv(T.OUT / "part2_full_record_curves.csv"); s = pd.read_csv(T.OUT / "part2_full_record_summary.csv")
    tlo, thi = (np.sqrt(5) - 1) / 2, (np.sqrt(5) + 1) / 2
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True, sharey=True)
    for j, (ax, p, lab) in enumerate(zip(axes.ravel(), P, "abcdef")):
        t = s[s.pollutant.eq(p)].set_index("approach")

        def band(a):
            g = cv[cv.pollutant.eq(p) & cv.approach.eq(a) & cv.k.le(16)]
            f = g.factor.to_numpy(float)
            return g.k.to_numpy(float), 1 / f, f
        ax.axvspan(-0.62, 0.55, color="0.92", lw=0, zorder=0)            # k = 0: the prior, before any monitoring
        k, l, h = band("Monitoring only")
        ax.plot(k, l, color=MON, lw=1.1); ax.plot(k, h, color=MON, lw=1.1)
        kn = t.at["Monitoring only", "k_needed_interp"]
        ax.plot([kn] * 2, [np.interp(kn, k, l), np.interp(kn, k, h)], color=MON, ls="--", lw=1.0)
        for lev, dx in zip(LEVELS, (-0.35, 0.0, 0.35)):
            k, l, h = band(APP[lev]); c = COL[lev]
            ax.plot(k, l, color=c, lw=1.2); ax.plot(k, h, color=c, lw=1.2)
            f0 = float(np.exp(1.6448536 * np.sqrt(t.at[APP[lev], "P0"])))
            ax.errorbar(dx, (1 / f0 + f0) / 2, yerr=(f0 - 1 / f0) / 2, fmt="none", ecolor=c, lw=1.1, capsize=1.6)
            kq = t.at[APP[lev], "k_needed_interp"]
            if kq > 0:
                ax.plot([kq] * 2, [np.interp(kq, k, l), np.interp(kq, k, h)], color=c, ls="--", lw=1.0)
        for v in (tlo, thi):
            ax.axhline(v, color=TGT, ls=":", lw=0.9)
        if j % 3 == 2:                                  # what the dotted lines are, on the right-hand panels
            for v, s_ in ((thi, "\u00d71.62"), (tlo, "\u00f71.62")):
                ax.text(1.01, v, s_, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.4,
                        color=TGT, clip_on=False)
        ax.axhline(1, color="0.45", lw=0.4)
        txt = [(f"{t.at['Monitoring only', 'k_needed_interp']:.1f}", MON)] + \
              [("0" if t.at[APP[l], "k_needed_interp"] == 0 else f"{t.at[APP[l], 'k_needed_interp']:.1f}", COL[l]) for l in LEVELS]
        for i, (s_, c) in enumerate(txt):
            ax.text(0.97, 0.96 - 0.085 * i, s_, transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
                    color="#6E6E6E" if c == NAT else c)
        ax.set_title(f"{p}  (n = {int(t.at['Monitoring only', 'sites'])})", fontsize=7.2)
        ax.text(-0.14, 1.06, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")
        ax.set_xlim(-0.7, 16); ax.set_ylim(0, 3.5); ax.set_xticks([0, 4, 8, 12, 16])
    for ax in axes[1]:
        ax.set_xlabel("Number of monitored events, k")
    for ax in axes[:, 0]:
        ax.set_ylabel("Estimated / observed SMC\n(90% interval)")
    h = [Line2D([], [], color=MON, lw=1.1, label="Monitoring only")] + \
        [Line2D([], [], color=COL[l], lw=1.2, label=LAB[l]) for l in LEVELS] + \
        [Line2D([], [], color=TGT, ls=":", lw=0.9, label="Target precision (within a factor of 1.62)")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.09, right=0.965, top=0.88, bottom=0.09, hspace=0.36, wspace=0.12)
    fig_done(fig, "Fig_S5_assimilation_all_pollutants",
             "Supplementary Fig. 5 | Monitoring combined with the prior, all pollutants. a\u2013f, TSS, TN, TP, Cu, Pb and "
             "Zn, as Fig. 3a. Bars at k = 0 (shaded), each prior alone: the 90% range expected from its error variance "
             "(Fig. 1a; Methods). Solid lines (k \u2265 1), the range, extending by the same factor above and below 1, "
             "that contains 90% of the ratios of the estimated to the observed SMC after k monitored events, for "
             "monitoring only and for the posterior SMC from each prior. Dotted lines, target precision (0.62\u20131.62, "
             "the same factor, 1.62, above and below 1); dashed lines, events needed; numbers, events needed (0, the "
             "prior alone meets the target). Bars cut at the top of the vertical axis extend to 4.1 (Cu, prior 1), 5.3 and "
             "3.7 (Pb, priors 1 and 2) and 4.2 (Zn, prior 1).")


SITE_DEMO, KDEMO = "MDPGSIT2", 30                     # Landover, Maryland: about 100 events for every pollutant


def f_single():
    """One long-record NSQD site: estimate and 90% interval after each event in time order, monitoring only vs the
    background prior combined with monitoring (R, P0 leave-one-site-out as in part2_full_record.py)."""
    import check_copollutant_leakage as L
    import compute_equivalent_events as CE
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[CE.SITE, "Start_Date", *L.COLS.values()], dtype={CE.SITE: str})
    raw["date"] = pd.to_datetime(raw.Start_Date, errors="coerce")
    tlo, thi = (np.sqrt(5) - 1) / 2, (np.sqrt(5) + 1) / 2
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7), sharex=True)
    ks = np.arange(1, KDEMO + 1); rows = []
    for ax, p, lab in zip(axes.ravel(), P, "abcdef"):
        x = L.parse(raw[L.COLS[p]]); ok = x.gt(0)
        lc = np.log(x[ok]).groupby(raw.loc[ok, CE.SITE]); s2 = lc.var(ddof=1)
        ev = oof[oof.pollutant.eq(p) & oof.n_events.ge(T.MIN_EVENTS)].reset_index(drop=True); N = len(ev)
        s2e = s2.reindex(ev.site).to_numpy(float); Ri = (s2e.sum() - s2e) / (N - 1)
        inv_n = 1 / ev.n_events.to_numpy(float); noise = Ri * (inv_n.sum() - inv_n) / (N - 1)
        e2 = (ev.Background - ev.obs).to_numpy(float) ** 2
        P0 = np.maximum((e2.sum() - e2) / (N - 1) - noise, 1e-3)
        i = int(np.flatnonzero(ev.site.eq(SITE_DEMO))[0]); R, p0, mu0, ref = Ri[i], P0[i], ev.at[i, "Background"], ev.at[i, "obs"]
        d = raw.loc[ok & raw[CE.SITE].eq(SITE_DEMO)].assign(ln=np.log(x[ok & raw[CE.SITE].eq(SITE_DEMO)])).sort_values("date")
        y = d.ln.to_numpy(float)[:KDEMO]; ybar = np.cumsum(y) / ks
        w = ks * p0 / (R + ks * p0); mu = mu0 + w * (ybar - mu0); Pk = 1 / (1 / p0 + ks / R)
        ax.axhspan(np.exp(ref) * tlo, np.exp(ref) * thi, color=TGT, alpha=0.10, lw=0, zorder=0)
        ax.axhline(np.exp(ref), color=TGT, lw=0.9, zorder=1)
        ax.scatter(ks, np.exp(y), s=5, color="0.75", lw=0, zorder=1)
        ax.fill_between(ks, np.exp(ybar - 1.645 * np.sqrt(R / ks)), np.exp(ybar + 1.645 * np.sqrt(R / ks)),
                        facecolor="none", edgecolor=MON, lw=0.8, ls="--", zorder=2)
        ax.plot(ks, np.exp(ybar), color=MON, lw=1.1, zorder=3)
        ax.fill_between(ks, np.exp(mu - 1.645 * np.sqrt(Pk)), np.exp(mu + 1.645 * np.sqrt(Pk)), color=BG, alpha=0.18,
                        lw=0, zorder=2)
        ax.plot(ks, np.exp(mu), color=BG, lw=1.3, zorder=4)
        ax.errorbar(0, np.exp(mu0), yerr=[[np.exp(mu0) - np.exp(mu0 - 1.645 * np.sqrt(p0))],
                                          [np.exp(mu0 + 1.645 * np.sqrt(p0)) - np.exp(mu0)]],
                    fmt="o", color=BG, ms=3, mec="white", mew=0.4, lw=1.2, capsize=2, zorder=5)
        ax.set_yscale("log"); ax.minorticks_off()
        lo, hi = np.exp(np.r_[ref, mu0 - 1.645 * np.sqrt(p0), mu0 + 1.645 * np.sqrt(p0), np.quantile(y, [0.05, 0.95])])[[1, 2, 3, 4]].min(), \
            np.exp(np.r_[mu0 + 1.645 * np.sqrt(p0), np.quantile(y, 0.95)]).max()
        ax.set_ylim(lo * 0.8, hi * 1.25)
        ax.set_title(f"{p} ({UNIT[p]}), {len(d)} events", fontsize=7)
        ax.text(-0.17, 1.06, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")
        ax.set_xlim(-0.8, KDEMO + 0.5); ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
        rows += [dict(pollutant=p, k=int(k), event_ln=yy, monitoring_mean=b, prior_update=m, prior_sd=np.sqrt(v), ref=ref)
                 for k, yy, b, m, v in zip(ks, y, ybar, mu, Pk)]
    for ax in axes[1]:
        ax.set_xlabel("Events monitored, in time order")
    for ax in axes[:, 0]:
        ax.set_ylabel("SMC estimate")
    h = [Line2D([], [], marker="o", ls="", color="0.75", ms=3, label="Event EMC"),
         Line2D([], [], color=MON, lw=1.1, label="Monitoring only (dashed, 90% interval)"),
         Line2D([], [], color=BG, lw=1.3, label="Prior 2 + monitoring (shading, 90% interval)"),
         Line2D([], [], color=TGT, lw=0.9, label="Observed SMC (band, 0.62–1.62 times it)")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.1, hspace=0.32, wspace=0.28)
    pd.DataFrame(rows).to_csv(OUT / "Fig_S6_single_site_data.csv", index=False)
    fig_done(fig, "Fig_S6_single_site",
             f"Supplementary Fig. 6 | One site, events in time order. SMC estimate after each monitored event at NSQD "
             f"site {SITE_DEMO} (Landover, Maryland), monitoring only (black; dashed, 90% interval) and prior 2 (site "
             "information without co-pollutants) combined with monitoring (blue; shading, 90% interval), with events in "
             "time order and a constant SMC; point at k = 0, the prior alone; grey, event EMCs; green line, observed SMC, "
             "with a reference band of 0.62–1.62 times it (the target precision itself is defined over all sites). "
             "Coverage over sites is given in Supplementary Table 7.")


def f_accuracy():
    c = pd.read_csv(T.OUT / "part2_accuracy_crps_curves.csv")
    sty = [("Monitoring only", MON, "Monitoring only")] + [(APP[l], COL[l], LAB[l]) for l in LEVELS]
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.6), sharex=True)
    for j, p in enumerate(P):
        for r_, (col, ylab) in enumerate((("rmse", "Error, log-RMSE"), ("crps", "CRPS (ln scale)"))):
            ax = axes[r_, j]
            for a, cc, _ in sty:
                g = c[c.pollutant.eq(p) & c.approach.eq(a) & c.k.le(20)].sort_values("k")
                ax.plot(g.k, g[col], color=cc, lw=1.2 if a != "Monitoring only" else 1.1)
                if a != "Monitoring only":
                    ax.plot(0, g[col].iloc[0], "o", color=cc, ms=2.6, mec="white", mew=0.3)
            top = c[c.pollutant.eq(p) & c.approach.eq("National-mean prior") & c.k.eq(0)][col].iloc[0]
            ax.set_ylim(0, top * 1.08); ax.set_xticks([0, 5, 10, 15, 20]); ax.tick_params(labelsize=5.8, pad=1)
            if r_ == 0:
                ax.set_title(f"{p} (n = {int(c[c.pollutant.eq(p)].sites.iloc[0])})", fontsize=6.8)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=6.6)
                ax.text(-0.5, 1.08, "ab"[r_], transform=ax.transAxes, fontsize=9, fontweight="bold")
            if r_ == 1:
                ax.set_xlabel("Events, k", fontsize=6.4, labelpad=1)
    h = [Line2D([], [], color=cc, lw=1.2, label=l) for _, cc, l in sty]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.12, hspace=0.25, wspace=0.42)
    fig_done(fig, "Fig_S7_accuracy_crps",
             "Supplementary Fig. 7 | Accuracy and probabilistic skill of the SMC estimate. a, log-RMSE of the estimate "
             "against the observed SMC; b, continuous ranked probability score (CRPS) of the Gaussian predictive "
             "distribution (ln scale; lower is better), against monitored events, for monitoring only and each prior "
             "combined with monitoring (points at k = 0, the prior alone). NSQD sites with at least 20 events; same "
             "resampled events as Fig. 3.")


def f_gain():
    """Weight of each new event (Kalman gain) and posterior SD of the SMC, fixed R and P0 as in Figure 3."""
    s = pd.read_csv(T.OUT / "part2_full_record_summary.csv")
    k = np.arange(0, 21)
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.6), sharex=True)
    for j, p in enumerate(P):
        g = s[s.pollutant.eq(p)].set_index("approach"); R = g.at["Monitoring only", "R"]
        ka = axes[0, j]; sa = axes[1, j]
        km = np.arange(1, 21)
        ka.plot(km, 1 / km, color=MON, lw=1.1)                                # monitoring only: plain mean
        sa.plot(km, np.sqrt(R / km), color=MON, lw=1.1)
        for lev in LEVELS:
            P0 = g.at[APP[lev], "P0"]
            Pk = 1 / (1 / P0 + k / R)                                         # after k events
            gain = Pk[:-1] / (Pk[:-1] + R)                                    # weight of event k+1
            ka.plot(k[1:], gain, color=COL[lev], lw=1.2)
            sa.plot(k, np.sqrt(Pk), color=COL[lev], lw=1.2)
            sa.plot(0, np.sqrt(P0), "o", color=COL[lev], ms=2.6, mec="white", mew=0.3)
        ka.set_ylim(0, 1.02); sa.set_ylim(0, max(np.sqrt(R), np.sqrt(g.P0.max())) * 1.08)
        ka.set_title(f"{p} (R = {R:.2f})", fontsize=6.8)
        for ax in (ka, sa):
            ax.set_xticks([0, 5, 10, 15, 20]); ax.tick_params(labelsize=5.8, pad=1)
        sa.set_xlabel("Events, k", fontsize=6.4, labelpad=1)
        if j == 0:
            ka.set_ylabel("Weight of the k-th event, $w_k$", fontsize=6.6)
            sa.set_ylabel("SD of the SMC estimate\n(ln scale)", fontsize=6.6)
            ka.text(-0.5, 1.08, "a", transform=ka.transAxes, fontsize=9, fontweight="bold")
            sa.text(-0.5, 1.08, "b", transform=sa.transAxes, fontsize=9, fontweight="bold")
    h = [Line2D([], [], color=MON, lw=1.1, label="Monitoring only (1/k; √(R/k))")] + \
        [Line2D([], [], color=COL[l], lw=1.2, label=LAB[l]) for l in LEVELS]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.12, hspace=0.28, wspace=0.42)
    fig_done(fig, "Fig_S8_gain_and_sd",
             "Supplementary Fig. 8 | How the prior is weighted against monitored events. a, Weight given to the k-th "
             "event, w_k = P_(k−1)/(P_(k−1) + R) (Kalman gain; monitoring only, 1/k). b, Standard deviation of the SMC "
             "estimate, √P_k with P_k = (1/P_0 + k/R)^−1 (monitoring only, √(R/k)); points at k = 0, the prior alone. "
             "R, pooled between-event variance of ln EMC; P_0, prior error variance; both as in Fig. 3 (means over "
             "sites of the leave-one-site-out values).")


NE = config.NATURAL_EARTH                      # Natural Earth boundaries (public domain)
# centres of NSQD jurisdictions (NSQD column Jurisdiction_City) for the NSQD sites without coordinates
CITY_XY = {"Madison": (43.07, -89.40), "City_of_Raleigh": (35.78, -78.64), "Broward_County": (26.19, -80.37),
           "Hampton": (37.03, -76.35), "Worcester": (42.26, -71.80), "Arlington": (38.88, -77.10),
           "City_of_Austin": (30.27, -97.74), "Chantilly": (38.89, -77.43), "Woodbury": (44.92, -92.96),
           "Portland": (45.52, -122.68), "Chesapeake": (36.77, -76.29), "Chesterfield": (37.38, -77.59),
           "Indianapolis": (39.77, -86.16), "City_of_Portland": (45.52, -122.68), "Milwaukee": (43.04, -87.91),
           "Ann_Arbor": (42.28, -83.74), "City_of_Greensboro": (36.07, -79.79), "City_of_Charlotte": (35.23, -80.84),
           "Newport News": (37.07, -76.52), "Seattle": (47.61, -122.33)}
COUNTY_XY = {"VA_Chesterfield_County": (37.38, -77.59)}      # NSQD column State_County, for sites without a city
STATE_XY = {"DE": (39.0, -75.5), "MD": (39.0, -76.7)}


def albers(lat, lon, lat1=29.5, lat2=45.5, lat0=23.0, lon0=-96.0):
    f1, f2, f0, f, lam = (np.radians(v) for v in (lat1, lat2, lat0, np.asarray(lat, float), np.asarray(lon, float)))
    n = (np.sin(f1) + np.sin(f2)) / 2; c = np.cos(f1) ** 2 + 2 * n * np.sin(f1)
    r0 = np.sqrt(c - 2 * n * np.sin(f0)) / n; r = np.sqrt(c - 2 * n * np.sin(f)) / n; th = n * (lam - np.radians(lon0))
    return r * np.sin(th), r0 - r * np.cos(th)


def _rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        for ring in poly:
            yield np.asarray(ring, float)


def f_map():
    import json
    import check_copollutant_leakage as L
    import compute_equivalent_events as CE
    raw = pd.read_csv(L.RAW, usecols=[CE.SITE, "Lat_DD", "Lon_DD", "State", "State_County", "Jurisdiction_City"], low_memory=False,
                      dtype={CE.SITE: str})
    loc = raw.groupby(CE.SITE).first()
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    used = oof.site.unique(); long_ = set(oof[oof.n_events.ge(20)].site)
    s = loc.loc[used].copy(); rng = np.random.default_rng(3)
    miss = s.Lat_DD.isna()
    for i in s.index[miss]:                          # no coordinates: city, county or state centre, jittered
        lat, lon = CITY_XY.get(s.at[i, "Jurisdiction_City"],
                               COUNTY_XY.get(s.at[i, "State_County"], STATE_XY.get(s.at[i, "State"], (np.nan, np.nan))))
        s.at[i, "Lat_DD"], s.at[i, "Lon_DD"] = lat + rng.normal(0, 0.08), lon + rng.normal(0, 0.08)
    s = s.dropna(subset=["Lat_DD"]); s["long"] = s.index.isin(long_)
    states = json.load(open(NE / "ne_50m_admin_1_states_provinces_lakes.geojson", encoding="utf-8"))
    fig = plt.figure(figsize=(7.2, 4.4)); ax = fig.add_axes([0.0, 0.0, 1.0, 0.93])
    for ft in states["features"]:
        pr = ft["properties"]
        if pr.get("adm0_a3") != "USA" or pr["name"] in ("Alaska", "Hawaii"):
            continue
        for ring in _rings(ft["geometry"]):
            x, y = albers(ring[:, 1], ring[:, 0])
            ax.fill(x, y, fc="#F4F4F4", ec="#B5B5B5", lw=0.4, zorder=1)
    for lng, (col, ms, lab) in ((False, ("#9CC8E8", 9, "NSQD sites, <20 events (prior only)")),
                                (True, (BG, 18, "NSQD sites, ≥20 events (prior and monitoring analysis)"))):
        g = s[s.long.eq(lng)]; x, y = albers(g.Lat_DD, g.Lon_DD)
        ax.scatter(x, y, s=ms, color=col, edgecolor="white", lw=0.3, zorder=3 + lng, label=f"{lab} (n = {len(g)})")
    ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="upper left", frameon=False, fontsize=6.4, bbox_to_anchor=(0.27, 0.99), handletextpad=0.3)
    # inset: the two new regions on a world map
    cty = json.load(open(NE / "ne_110m_admin_0_countries.geojson", encoding="utf-8"))
    ix = fig.add_axes([0.0, 0.0, 0.3, 0.27])
    for ft in cty["features"]:
        hl = ft["properties"].get("ADM0_A3") in ("USA", "NLD", "SWE", "AUS")
        for ring in _rings(ft["geometry"]):
            ix.fill(ring[:, 0], ring[:, 1], fc="#E6E6E6" if not hl else "#D3D3D3", ec="white", lw=0.2, zorder=1)
    for (lat, lon, lab, dx, dy, ha_) in ((52.1, 5.3, "Netherlands\n(10–19 sites)", -4, 22, "right"),
                                    (60.0, 15.5, "Sweden\n(4–10 sites)", 11, 9, "left"),
                                    (-37.81, 144.96, "Australia\n(5–8 sites)", -80, -18, "left")):
        ix.scatter(lon, lat, s=26, marker="*", color=C.ADAPTED, edgecolor="white", lw=0.4, zorder=3)
        ix.text(lon + dx, lat + dy, lab, fontsize=5.6, color=C.ADAPTED, ha=ha_, va="center", zorder=4, linespacing=1.0)
    ix.set_xlim(-170, 180); ix.set_ylim(-58, 80); ix.set_aspect("equal"); ix.axis("off")
    fig.text(0.01, 0.97, "NSQD (USA) sites and the new regions", fontsize=8, va="top")
    fig_done(fig, "Fig_S1_site_map",
             f"Supplementary Fig. 1 | Study sites. NSQD sites used for the prior SMC ({len(s)} of {len(used)} mapped); dark blue, "
             f"sites with at least 20 events, also used for the monitoring analysis; {int(miss.sum())} sites without "
             "coordinates are placed at their city centre. Inset, stars: new regions used for transfer (the "
             "Netherlands; Sweden; Melbourne, Australia). Boundaries, Natural Earth.")
    return s


def f_within():
    """Within-group attribution (part1_within_group_shapley.py, plot_within_group_bubbles.py --all)."""
    for ext in ("png", "pdf"):
        shutil.copy(config.FIG_DIR / f"fig_within_group_bubbles_all.{ext}", OUT / f"Fig_S12_within_group_attribution.{ext}")
    FIGS["Fig_S12_within_group_attribution"] = (
        "Supplementary Fig. 12 | Contribution of each variable to the gain of its information group. Bubble area, the "
        "variable's contribution to the group gain in out-of-fold NSE, computed as Shapley values over refitted models "
        "and averaged over the 32 combinations of the other groups, as for the group gains in Fig. 2b; filled, positive; "
        "open, negative. For each pollutant, the contributions of a group sum to its gain. The eight land-use percentages "
        "are treated as one variable (land use). Co-pollutant SMCs: red, cross-class; light orange, same-class. "
        "Contributions measure predictive value for the prior, not causal effects; co-pollutant gains may be overestimated "
        "because co-pollutants share events with the pollutant being predicted (Discussion). Values in Supplementary "
        "Table 10.")


def f_worth():
    # drawn by plot_fig3_prior_then_assimilation.py --nofill --worth (worth = R / P0, part2_prior_worth_ci.py; Methods, equation (5))
    for ext in ("png", "pdf"):
        shutil.copy(config.FIG_DIR / f"prior_worth_events_nofill.{ext}", OUT / f"Fig_S13_prior_worth.{ext}")
    n = int(pd.read_csv(G.OUT / "part1_prior_equivalent_events.csv").query("pollutant == 'TSS'").sites.iloc[0])
    FIGS["Fig_S13_prior_worth"] = (
        f"Supplementary Fig. 13 | Worth of each prior in monitored events. a, TSS at {n} sites with at least 20 events: "
        "90% interval of the estimated/observed SMC expected with monitoring only, from the within-site variance R "
        "(lines), against the number of monitored events, k. Each coloured bar is the 90% interval of a prior alone, "
        "from its error variance P0 (as at k = 0 in Fig. 3a), drawn where monitoring only has the same interval, at "
        "the prior's worth, k_eq = R/P0 (numbers; Methods, equation (5)). b, Worth of each prior for six pollutants; "
        "black ticks and black numbers, events monitoring only needs to reach the target precision. Values, with "
        "95% intervals from resampling sites, in Supplementary Table 4.")


def f_crossover():
    # part3_local_sites_crossover.py: prior error against the number of other local units (Netherlands); prior 1
    # (NSQD national mean) as a line (prior_err_abroad.csv, from the transfer analysis)
    r = pd.read_csv(D3 / "part3_local_sites_crossover.csv")
    e = pd.read_csv(D3 / "prior_err_abroad.csv")
    nat = e[(e.dataset == "Netherlands") & (e.prior == "NSQD national mean")].set_index("pollutant").rmse
    sty = {"US model": (C.TR_NONE_MODEL, "--", "Prior 2, no other local sites"),
           "Local mean": (C.LOCAL_MEAN, "-", "Mean of the other local units' sites")}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.9))
    cross = {}
    for ax, p, lab in zip(axes.ravel(), ("TSS", "TN", "TP", "Cu", "Pb", "Zn"), "abcdef"):
        t = r[(r.dataset == "Netherlands") & (r.pollutant == p)]
        for a, (col, ls, _) in sty.items():
            g = t[t.scheme == a].sort_values("n_local")
            ax.fill_between(g.n_local, g.lo, g.hi, color=col, alpha=0.15, lw=0)
            ax.plot(g.n_local, g.rmse, color=col, ls=ls, lw=1.2, marker="o" if a != "US model" else None, ms=2.2)
        ax.axhline(nat[p], color=C.TR_NONE_REF, lw=1.2, zorder=1)
        lm = t[t.scheme == "Local mean"].set_index("n_local").rmse
        us = t[t.scheme == "US model"].set_index("n_local").rmse
        ok = [n for n in lm.index if n > 0 and all(lm[m] <= us.get(m, np.inf) for m in lm.index if m >= n)]
        cross[p] = min(ok) if ok else np.nan
        if np.isfinite(cross[p]):
            ax.axvline(cross[p], color="0.45", ls=":", lw=0.9)
        u = int(t.units.iloc[0])
        ax.set_title(f"{p} ({u} cities)", fontsize=7)
        ax.set_xlim(-0.3, u - 0.7); ax.set_ylim(0, None)
        ax.set_xticks(range(0, u))
        ax.text(-0.2, 1.08, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Prior RMSE (ln SMC)")
    for ax in axes[1]:
        ax.set_xlabel("Other local units (cities) used")
    h = [Line2D([], [], color=C.TR_NONE_REF, lw=1.2, label="Prior 1: NSQD national mean")] + \
        [Line2D([], [], color=col, ls=ls, lw=1.2, marker="o" if a != "US model" else None, ms=2.5, label=lb)
         for a, (col, ls, lb) in sty.items()] + [Line2D([], [], color="0.45", ls=":", lw=0.9,
                                                       label="Local mean at least as accurate as prior 2 from here")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.11, hspace=0.62, wspace=0.25)
    print("Fig. S14 crossover (units):", cross)
    fig_done(fig, "Fig_S14_local_sites_crossover",
             "Supplementary Fig. 14 | Prior error at a new site against the number of other local units. Root-mean-square "
             "error (ln SMC) at a target city in the Netherlands (units are cities; the target city held out) against the "
             "number of other cities whose monitoring is used: prior 2 (site information without co-pollutants, trained on "
             "the NSQD) without local data, and the mean SMC of the other cities' sites; horizontal line, prior 1 (NSQD "
             "national mean). Up to 200 random sets of cities for each number; shading, 95% intervals from resampling "
             "target cities; dotted line, the number of cities from which the local mean is at least as accurate as prior "
             "2 without local data.")


def f_saving():
    # figures drawn (and copied to the SI folder) by plot_si_prior_error_new_regions.py, plot_si_saving_factors_us.py,
    # plot_si_what_sets_saving.py and plot_si_transfer_five_approaches.py; captions from captions/ (see the docstring)
    for name in ("Fig_S15_prior_error_new_regions", "Fig_S16_what_sets_saving_usa", "Fig_S17_what_sets_saving_new_regions",
                 "Fig_S18_transfer_five_approaches"):
        if not (OUT / f"{name}.png").exists():
            print(f"missing {name}.png in {OUT}: run the plot_si_*.py scripts first")
        FIGS[name] = (CAPTIONS / f"{name}_caption.txt").read_text(encoding="utf-8").strip()


def t_within():
    m = pd.read_csv(G.OUT / "part1_within_group_shapley.csv")
    m["item"] = m["item"].replace({"Conductance": "Specific conductance"})   # same name as Supplementary Table 2
    name = {"G1": "Landscape", "G2": "Socioeconomic", "G3": "River field", "G4": "River laboratory",
            "G5": "Cross-class co-pollutants", "G6": "Same-class co-pollutants"}
    rows = []
    for g, gname in name.items():
        r = m[m.group.eq(g)]
        net = r.groupby("pollutant").group_gain.first()
        rows.append(dict(Group=gname, Variable="Group gain", **{p: f"{net[p]:.3f}" for p in P}))
        for it in r.groupby("item", sort=False).phi.mean().sort_values(ascending=False).index:
            v = r[r.item.eq(it)].set_index("pollutant").phi
            rows.append(dict(Group=gname, Variable=it, **{p: (f"{v[p]:.3f}" if p in v.index else "") for p in P}))
    table("Table_S10_within_group_attribution", pd.DataFrame(rows),
          "Supplementary Table 10 | Contribution of each variable to the gain of its information group, by pollutant "
          "(ΔNSE; Supplementary Fig. 12). Group gain, the net gain of the group (the sum of its contributions); blank, "
          "not a co-pollutant of that class for the pollutant.")


# ======================= slides =======================
def slides():
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from PIL import Image
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    def caption(sl, txt, x, y, w, h):
        tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; head, _, rest = txt.partition(" | ")
        r1 = p.add_run(); r1.text = head + " | "; r1.font.bold = True; r1.font.size = Pt(11); r1.font.name = "Arial"
        import re as _re
        cut = next((m.start() for m in _re.finditer(r"\. ", rest)
                    if not _re.search(r"(Fig|al|e\.g|i\.e)$", rest[:m.start()])), len(rest))
        first, tail = rest[:cut], rest[cut + 2:]
        r2 = p.add_run(); r2.text = first + ". "; r2.font.bold = True; r2.font.size = Pt(11); r2.font.name = "Arial"
        r3 = p.add_run(); r3.text = tail; r3.font.size = Pt(11); r3.font.name = "Arial"
    for name, cap in FIGS.items():
        sl = prs.slides.add_slide(blank)
        im = Image.open(OUT / f"{name}.png"); ar = im.width / im.height
        h = 5.6; w = h * ar
        if w > 12.3:
            w = 12.3; h = w / ar
        sl.shapes.add_picture(str(OUT / f"{name}.png"), Inches((13.333 - w) / 2), Inches(0.3), Inches(w), Inches(h))
        caption(sl, cap, 0.6, 0.4 + h, 12.1, 7.3 - 0.4 - h)
    for name, (df, cap) in TABLES.items():
        sl = prs.slides.add_slide(blank)
        caption(sl, cap, 0.5, 0.25, 12.3, 1.0)
        nr, nc = df.shape[0] + 1, df.shape[1]
        rowh = min(0.34, 5.6 / nr)
        tbl = sl.shapes.add_table(nr, nc, Inches(0.5), Inches(1.35), Inches(12.3), Inches(rowh * nr)).table
        for j, c in enumerate(df.columns):
            cell = tbl.cell(0, j); cell.text = str(c)
        for i, row in enumerate(df.itertuples(index=False), start=1):
            for j, v in enumerate(row):
                tbl.cell(i, j).text = str(v)
        fs = Pt(9 if nc <= 8 else 8)
        for i in range(nr):
            for j in range(nc):
                for p in tbl.cell(i, j).text_frame.paragraphs:
                    for r in p.runs:
                        r.font.size = fs; r.font.name = "Arial"; r.font.bold = (i == 0)
    try:
        prs.save(OUT / "SI_draft.pptx")
    except PermissionError:                             # open in PowerPoint: write a new version instead
        prs.save(OUT / "SI_draft_v2.pptx"); print("SI_draft.pptx is open; saved SI_draft_v2.pptx")


def main():
    t_data(); t_vars(); t_coverage(); t_keq()
    if (D3 / "transfer_five_approaches.csv").exists():      # earlier transfer analysis (needs the Melbourne data)
        t_fig5()
    t_drift(); t_multi(); t_within()
    f_map(); f_scatter(); f_groups(); f_assim(); f_single(); f_accuracy(); f_gain(); f_within(); f_worth(); f_crossover()
    f_saving()
    if "--pptx" in sys.argv:                            # optional slide deck of all items (python-pptx, Pillow)
        slides()
    import json, re
    num = lambda n: int(re.search(r"_S(\d+)_", n).group(1))
    man = dict(figures=[dict(name=n, file=f"{n}.png", caption=c) for n, c in sorted(FIGS.items(), key=lambda t: num(t[0]))],
               tables=[dict(name=n, file=f"{n}.csv", caption=c) for n, (_, c) in sorted(TABLES.items(), key=lambda t: num(t[0]))])
    with open(OUT / "si_manifest.json", "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    print("saved", len(FIGS), "figures and", len(TABLES), "tables to", OUT)


if __name__ == "__main__":
    main()
