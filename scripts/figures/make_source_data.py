"""Source data of Figs 1-3: one Excel file per figure, with the figure noted in the file (Nature Water, 'Source Data').

Each workbook has a sheet 'Info' (what each sheet holds) and one sheet per panel with the plotted values, read from
the same files as the figure scripts:
  Fig. 1  a: TSS at the NSQD sites with >= 20 events, prior 3 (site held out) against the observed SMC, and the 90%
          interval of the prior (fig1_scatter_inset.py); b and c are schematic (no data)
  Fig. 2  a: out-of-fold NSE of the 64 combinations of information groups; b: gain in NSE when a group is added
          (plot_information_groups_rmse.py --nse)
  Fig. 3  a: TSS, 90% interval of the estimated / observed SMC against the number of monitored events, the prior alone
          (k = 0) and the events needed; b: events needed, all pollutants (plot_fig3_prior_then_assimilation.py)
  Fig. 4 is written by scripts/figures/fig4_new_regions/make_source_data_fig4.py; fig4() below belongs to the earlier
          Fig. 4 design (plot_fig4_transfer_events.py) and is not called.
Values are stored at full precision (Excel shows them rounded). Run after steps 1-22 (README).
Output: <OUTPUT_ROOT>/source_data/Source_Data_Fig1.xlsx ... Source_Data_Fig3.xlsx (needs openpyxl).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from matplotlib import cbook                                     # noqa: E402

OUT = config.OUTPUT_ROOT / "source_data"
P = ["TSS", "TN", "TP", "Cu", "Pb", "Zn"]
NAMES = ["G1", "G2", "G3", "G4", "G5", "G6"]
GROUP = {"G1": "Landscape", "G2": "Socioeconomic", "G3": "River field", "G4": "River laboratory",
         "G5": "Cross-class co-pollutants", "G6": "Same-class co-pollutants"}
PRIOR = {"Monitoring only": "Monitoring only", "National-mean prior": "Prior 1: NSQD national mean",
         "Background prior": "Prior 2: site information (no co-pollutants)",
         "Co-monitored prior": "Prior 3: full site information"}
LEVEL = {"National mean": "National-mean prior", "Background": "Background prior",
         "Background + co-monitored": "Co-monitored prior"}
A4 = {"Monitoring only": "Monitoring only",
      "Site information, no local data": "Site information (no co-pollutants), no local data",
      "Site information, retrained with other local sites": "Site information (no co-pollutants), retrained with other local sites"}
REGIONS = {"Netherlands": ("TSS", "TN", "TP", "Cu", "Pb", "Zn"), "Melbourne": ("TSS", "TN", "TP")}


def write(fig, info, sheets, formats):
    """One workbook: 'Info' (lines of text), then one sheet per panel; formats = {column name: Excel number format}."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"Source_Data_Fig{fig}.xlsx"
    lines = [f"Source data for Fig. {fig}", ""] + [f"{s}: {d}" for s, d in info]
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame({"text": lines}).to_excel(w, sheet_name="Info", index=False, header=False)
        w.sheets["Info"].column_dimensions["A"].width = 150
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
            ws = w.sheets[name]
            ws.freeze_panes = "A2"
            for j, col in enumerate(df.columns, start=1):
                letter = ws.cell(row=1, column=j).column_letter
                ws.column_dimensions[letter].width = max(9, min(46, len(str(col)) + 2))
                if col in formats:
                    for (cell,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        cell.number_format = formats[col]
    print("saved", path)


def fig1():
    sm = pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv")
    P0 = float(sm[(sm.pollutant == "TSS") & (sm.approach == "Co-monitored prior")].P0.iloc[0])
    H = 1.645 * np.sqrt(P0)
    d = pd.read_csv(config.GEO_DIR / "part1_geo_smc_oof.csv", dtype={"site": str})
    t = d[d.pollutant.eq("TSS") & d.n_events.ge(20)]
    mu0 = float(np.median(t["Background + co-monitored"]))
    a = pd.DataFrame({"NSQD site": t.site, "Monitored events": t.n_events,
                      "Prior SMC, ln mg/L": t["Background + co-monitored"], "Observed SMC, ln mg/L": t.obs})
    b = pd.DataFrame({"Quantity": ["Prior variance P0 (TSS, prior 3)", "Half-width of the 90% interval, 1.645 sqrt(P0)",
                                   "Bar position: median prior SMC (mu_0), ln mg/L", "Bar lower end, ln mg/L",
                                   "Bar upper end, ln mg/L"],
                      "Value": [P0, H, mu0, mu0 - H, mu0 + H]})
    write(1, [("Fig. 1a sites", "scatter: TSS at the NSQD sites with at least 20 monitored events; prior SMC from prior 3 "
                                "(site information including co-pollutants, the site held out) and observed SMC (from "
                                "all monitored events of the site), both as natural logarithm of mg/L"),
              ("Fig. 1a interval", "band = prior SMC ± the half-width of the 90% interval, 1.645 sqrt(P0); the bar is "
                                   "drawn at the median prior SMC"),
              ("Fig. 1b, c", "schematic curves; no data")],
          {"Fig. 1a sites": a, "Fig. 1a interval": b},
          {"Prior SMC, ln mg/L": "0.000", "Observed SMC, ln mg/L": "0.000", "Value": "0.0000"})


def fig2():
    r = pd.read_csv(config.GEO_DIR / "part1_information_groups_64.csv")
    t = r.groupby("subset", sort=False).agg(n=("n_groups", "first"), nse=("nse", "mean"))
    per = r.pivot(index="subset", columns="pollutant", values="nse").loc[t.index, P]
    groups = {s: [] if s == "none" else s.split("+") for s in t.index}
    label = {s: "None (NSQD national mean)" if not g else " + ".join(GROUP[x] for x in g) for s, g in groups.items()}
    a = pd.DataFrame({"Combination": [label[s] for s in t.index], "Number of groups": t.n.to_numpy()})
    for g in NAMES:
        a[GROUP[g]] = [int(g in groups[s]) for s in t.index]
    a["NSE, mean of six pollutants"] = t.nse.to_numpy()
    for p in P:
        a[f"NSE, {p}"] = per[p].to_numpy()
    nse = dict(zip(t.index, t.nse))
    key = lambda gs: "+".join(sorted(gs, key=NAMES.index)) if gs else "none"
    pts = []
    for g in NAMES:
        for s in t.index:
            if g in groups[s]:
                continue
            new = nse[key(groups[s] + [g])]
            pts.append({"Group added": GROUP[g], "Groups already available": label[s],
                        "Number of groups already available": len(groups[s]), "NSE before": nse[s], "NSE after": new,
                        "Gain in NSE": new - nse[s]})
    b = pd.DataFrame(pts)
    m = b.groupby(["Group added", "Number of groups already available"], sort=False)["Gain in NSE"].mean().reset_index()
    m = m.rename(columns={"Gain in NSE": "Mean gain in NSE (line)"})
    m["Mean gain over all combinations (value in panel)"] = m["Group added"].map(b.groupby("Group added")["Gain in NSE"].mean())
    write(2, [("Fig. 2a", "out-of-fold NSE of the prior SMC for each of the 64 combinations of the six information "
                          "groups (1 = group used), mean of the six pollutants (plotted) and per pollutant"),
              ("Fig. 2b points", "gain in NSE (mean of the six pollutants) when a group is added to a combination, "
                                 "against the number of groups already available"),
              ("Fig. 2b means", "mean gain per number of groups already available (lines) and over all combinations "
                                "(value in each panel)")],
          {"Fig. 2a": a, "Fig. 2b points": b, "Fig. 2b means": m},
          {**{c: "0.000" for c in a.columns if c.startswith("NSE")},
           "NSE before": "0.000", "NSE after": "0.000", "Gain in NSE": "0.000", "Mean gain in NSE (line)": "0.000",
           "Mean gain over all combinations (value in panel)": "0.000"})


def fig3():
    """As drawn by plot_fig3_prior_then_assimilation.py --f90 --stated0 (2026-11-30): lines, 1/F90(k) to F90(k) (the
    range extending by the same factor above and below 1 that contains 90% of the estimates); bars at k = 0, each
    prior's stated 90% interval exp(+-1.645 sqrt(P0)), P0 the mean over sites as given to the filter."""
    cv = pd.read_csv(config.P2_DIR / "part2_full_record_curves.csv")
    sm = pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv")
    rows = []
    for app in PRIOR:
        if app != "Monitoring only":
            f0 = float(np.exp(1.6448536 * np.sqrt(sm[sm.pollutant.eq("TSS") & sm.approach.eq(app)].P0.iloc[0])))
            rows.append({"Approach": PRIOR[app], "Monitored events, k": 0, "Lower end (ratio)": 1 / f0,
                         "Upper end (ratio)": f0})
        c = cv[cv.pollutant.eq("TSS") & cv.approach.eq(app) & cv.k.le(16)]
        rows += [{"Approach": PRIOR[app], "Monitored events, k": int(k), "Lower end (ratio)": 1 / f,
                  "Upper end (ratio)": f} for k, f in zip(c.k, c.factor)]
    a = pd.DataFrame(rows)
    s = sm.assign(Approach=sm.approach.map(PRIOR)).rename(columns={
        "pollutant": "Pollutant", "sites": "Sites", "k_needed_interp": "Events needed",
        "saved_pct": "Share of events saved (%)"})
    s = s.set_index(["Pollutant", "approach"]).loc[[(p, ap) for p in P for ap in PRIOR]].reset_index()
    cols = ["Pollutant", "Approach", "Sites", "Events needed", "Share of events saved (%)"]
    write(3, [("Fig. 3a", "TSS: estimated / observed SMC against the number of monitored events k, with monitoring only "
                          "and with each prior. k >= 1 (lines): the range, extending by the same factor F90 above and "
                          "below 1, that contains 90% of the estimates (1/F90 to F90). k = 0 (bars): each prior alone, "
                          "its stated 90% interval exp(+-1.645 sqrt(P0)) with P0 the mean prior error variance over sites. "
                          "Target precision (dotted lines): 0.618 to 1.618, a ratio range 1.0 wide"),
              ("Fig. 3a events needed", "TSS: events needed to reach the target precision (dashed lines) and the share "
                                        "saved relative to monitoring only (text, top right)"),
              ("Fig. 3b", "events needed with monitoring only and with each prior, all pollutants (0 = the prior alone "
                          "meets the target); sites with at least 20 events")],
          {"Fig. 3a": a, "Fig. 3a events needed": s[s.Pollutant.eq("TSS")][cols[1:]], "Fig. 3b": s[cols]},
          {"Lower end (ratio)": "0.000", "Upper end (ratio)": "0.000", "Events needed": "0.00",
           "Share of events saved (%)": "0.0"})


def fig4():
    r = pd.read_csv(config.P3_DIR / "fig4_transfer_events.csv")
    sheets = {}
    for ds, name in (("Netherlands", "Fig. 4a"), ("Melbourne", "Fig. 4b")):
        g = r[r.dataset.eq(ds)].set_index(["pollutant", "approach"]).loc[[(p, a) for p in REGIONS[ds] for a in A4]]
        sheets[name] = pd.DataFrame({
            "Pollutant": g.index.get_level_values(0), "Approach": [A4[a] for a in g.index.get_level_values(1)],
            "Events needed": g.k.to_numpy(), "95% interval, lower": g.lo.to_numpy(),
            "95% interval, upper": g.hi.to_numpy(), "Sites (n)": g.sites.to_numpy(),
            "Cities (resampled)" if ds == "Netherlands" else "Sites (resampled)": g.units.to_numpy()})
    sm = pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv")
    hs = sm[sm.approach == "Background prior"].drop_duplicates("pollutant")
    k = r.pivot_table(index=["dataset", "pollutant"], columns="approach", values="k")
    a0, a1, a2 = list(A4)
    cases = [("United States (Fig. 3)", hs.pollutant.to_list(), hs.saved_pct.to_numpy())]
    for a, lab in ((a1, "New region, no local data"), (a2, "New region, retrained locally")):
        cases.append((lab, [f"{ds}, {p}" for ds, p in k.index], (100 * (k[a0] - k[a]) / k[a0]).to_numpy()))
    c = pd.DataFrame([{"Group": lab, "Case": n, "Share of events saved (%)": v}
                      for lab, names, vals in cases for n, v in zip(names, vals)])
    box = []
    for lab, _, vals in cases:
        st = cbook.boxplot_stats(vals, whis=1.5)[0]
        box.append({"Group": lab, "n": len(vals), "Median (value shown)": st["med"], "Lower quartile": st["q1"],
                    "Upper quartile": st["q3"], "Lower whisker": st["whislo"], "Upper whisker": st["whishi"]})
    sheets["Fig. 4c"] = c
    sheets["Fig. 4c box"] = pd.DataFrame(box)
    write(4, [("Fig. 4a", "Netherlands (each site held out in turn): events needed to reach the target precision and "
                          "95% interval from resampling cities; 0 = the prior "
                          "alone meets the target; n = number of sites"),
              ("Fig. 4b", "Melbourne, Australia (each site held out in turn): as a, with the interval from resampling "
                          "sites"),
              ("Fig. 4c", "share of the monitored events saved relative to monitoring only by prior 2: within the United "
                          "States (six pollutants, Fig. 3b) and in the new regions without and with retraining on the "
                          "other local sites (nine region-pollutant combinations)"),
              ("Fig. 4c box", "box-plot statistics as drawn: median, quartiles and whiskers at 1.5 times the "
                              "interquartile range")],
          sheets,
          {"Events needed": "0.00", "95% interval, lower": "0.00", "95% interval, upper": "0.00",
           "Share of events saved (%)": "0.0", "Median (value shown)": "0.0", "Lower quartile": "0.0",
           "Upper quartile": "0.0", "Lower whisker": "0.0", "Upper whisker": "0.0"})


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    # Fig. 4 (new regions, 2026-11-30 design) is written by make_source_data_fig4.py next to the figure script (fig4_v43.py);
    # fig4() above belongs to the earlier Fig. 4 (Netherlands, Melbourne, box plots) and is no longer called.
