"""Part 3: how well does each prior do at NSQD sites in a monitored region and in a new state? Same SMC definition
and model as part1_geo_smc.py (geometric-mean SMC, McCarthy thresholds, inverse-variance weighted HGB on background
information). The per-site predictions give the NSQD reference error of each prior (p0_reference_nsqd.py), used for
the prior variance in the new regions.

Predictions for every threshold site (never using the site's own data)
  National mean              mean SMC of the training sites (site-held-out folds)
  State mean                 mean of the other sites in the same state (-> national)
  County mean                mean of the other sites in the same county, NSQD State_County (-> state -> national)
  Background (monitored)     site-held-out background model (Part 1)
  Background (new state)     background model trained on other states only (GroupKFold by state, 5 folds)
  National mean (new state)  mean SMC of the other states
  Regional model (monitored)  the background model with only the 16 variables also available in the new regions
                              (part3_transfer.REGIONAL_VARIABLES), site-held-out folds as Background (monitored)
  Regional model (new state)  the same model, trained on other states only (state folds as Background (new state))
The two regional-model predictions are written to part3_site_predictions.csv only (the NSQD reference errors of
prior 2 in the new regions); they do not enter part3_levels.csv or part3_distance_sites.csv.
Outputs (<OUTPUT_ROOT>/part3_generalization)
  part3_site_predictions.csv  the predictions above, per pollutant and site
  part3_levels.csv            dRMSE% vs national mean (all threshold sites) and equivalent monitored events
                              (full-record benchmark, sites >= 20 events; monitoring-only curve of
                              part1_prior_equivalent_events.py)
  part3_distance_sites.csv    skill vs distance to the nearest site in the training set (haversine; site-held-out:
                              other folds; new state: other states)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from sklearn.model_selection import GroupKFold                   # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_no_monitoring as P1                                 # noqa: E402
import part1_layers as PL                                        # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part1_prior_equivalent_events as E                        # noqa: E402
import part3_transfer as T                                       # noqa: E402
import precision as PR                                           # noqa: E402

OUT = config.P3_DIR
FEAT = G.FEAT
BINS = [0, 5, 20, 100, 10000]
BLAB = ["< 5 km", "5–20 km", "20–100 km", "> 100 km"]
LEVELS = ["National mean", "State mean", "County mean", "Background (monitored)", "Background (new state)",
          "National mean (new state)"]


def hav(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def nearest(lat, lon, tlat, tlon):
    if len(tlat) == 0:
        return np.full(len(lat), np.nan)
    return hav(lat[:, None], lon[:, None], tlat[None, :], tlon[None, :]).min(axis=1)


def weighted_fit(X, y, n, R, tr, seed):
    tau2 = max(y[tr].var() - np.mean(R / n[tr]), 1e-3)
    w = 1 / (tau2 + R / n[tr])
    return C.hgb(seed).fit(X[tr], y[tr], sample_weight=w / w.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    K = G.thresholds()
    rng = np.random.default_rng(2036)
    src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, "State_County", *L.COLS.values()], dtype={C.SITE: str})
    for q, c in L.COLS.items():
        raw[q] = L.parse(raw[c])
    county = PL.county_of_site(raw)
    smc = {q: G.site_smc(raw, q) for q in L.COLS}
    coords = pd.read_csv(config.NSQD_COORDS, dtype={C.SITE: str}) \
        .dropna(subset=["nsqd_lat", "nsqd_lon"]).drop_duplicates(C.SITE).set_index(C.SITE)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    curves = pd.read_csv(G.OUT / "part1_monitoring_only_curves.csv")
    rows, dist_rows, site_rows = [], [], []
    for p in C.POLS:
        d0 = C.load(p, src)
        d = d0.drop(columns=[c for c in ("n", "y") if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
        d = d[d.n >= K[p]].reset_index(drop=True)
        d["county"] = d[C.SITE].map(county)
        y, n = d.y.to_numpy(float), d.n.to_numpy(float)
        R = float(np.nanmean(d.s2))
        X = d[FEAT].to_numpy(float)
        pred = {v: np.full(len(d), np.nan) for v in LEVELS}
        for k in sorted(d.fold.unique()):
            tr, te = d.fold.ne(k).to_numpy(), d.fold.eq(k).to_numpy()
            pred["National mean"][te] = y[tr].mean()
        nat_all = (y.sum() - y) / (len(y) - 1)
        st, _ = PL.loo_group_mean(y, d.State.to_numpy(), nat_all)
        pred["State mean"] = st
        pred["County mean"], _ = PL.loo_group_mean(y, d.county.fillna("NA_" + d[C.SITE]).to_numpy(), st)
        pred["Background (monitored)"] = oof[oof.pollutant.eq(p)].set_index("site").Background.reindex(d[C.SITE]).to_numpy()
        folds_st = np.zeros(len(d), int)
        for j, (_, te) in enumerate(GroupKFold(n_splits=5).split(d, groups=d.State), 1):
            folds_st[te] = j
        for j in np.unique(folds_st):
            tr, te = folds_st != j, folds_st == j
            pred["Background (new state)"][te] = weighted_fit(X, y, n, R, tr, 30000 + int(j)).predict(X[te])
            pred["National mean (new state)"][te] = y[tr].mean()
        # prior 2 of the new regions: the same model with the 16 regional variables only, site and state held out
        Xr = d[T.REGIONAL_VARIABLES].to_numpy(float)
        regional = {v: np.full(len(d), np.nan) for v in ("Regional model (monitored)", "Regional model (new state)")}
        for k in sorted(d.fold.unique()):
            tr, te = d.fold.ne(k).to_numpy(), d.fold.eq(k).to_numpy()
            regional["Regional model (monitored)"][te] = weighted_fit(Xr, y, n, R, tr, 30000 + int(k)).predict(Xr[te])
        for j in np.unique(folds_st):
            tr, te = folds_st != j, folds_st == j
            regional["Regional model (new state)"][te] = weighted_fit(Xr, y, n, R, tr, 30000 + int(j)).predict(Xr[te])
        # 1. dRMSE and equivalent events
        long = n >= E.MIN_EVENTS
        cv = curves[curves.pollutant.eq(p)].sort_values("k")
        for v in LEVELS:
            ref = pred["National mean (new state)"] if "new state" in v else pred["National mean"]
            dp, lo, hi = P1.boot_drmse(pred[v] - y, ref - y, rng)
            lr = pred[v][long] - y[long]
            rows.append(dict(pollutant=p, level=v, sites=len(d), long_sites=int(long.sum()), drmse_pct=dp, lo=lo, hi=hi,
                             nse=1 - np.mean((pred[v] - y) ** 2) / y.var(),
                             k_eq_factor=E.k_eq(np.log(cv.factor.to_numpy()), PR.spread(lr))))
        # 2. distance to the nearest training site
        ok = d[C.SITE].isin(coords.index).to_numpy()
        lat = coords.loc[d[C.SITE][ok], "nsqd_lat"].to_numpy(float)
        lon = coords.loc[d[C.SITE][ok], "nsqd_lon"].to_numpy(float)
        dd = d[ok].reset_index(drop=True)
        for scheme, folds, pv, pn in (("monitored region", dd.fold.to_numpy(), "Background (monitored)", "National mean"),
                                      ("new state", folds_st[ok], "Background (new state)", "National mean (new state)")):
            dist = np.full(len(dd), np.nan)
            for j in np.unique(folds):
                te = folds == j
                dist[te] = nearest(lat[te], lon[te], lat[~te], lon[~te])
            dist_rows.append(pd.DataFrame({"pollutant": p, "scheme": scheme, "site": dd[C.SITE], "dist_km": dist,
                                           "e2": (pred[pv][ok] - y[ok]) ** 2, "e2_nat": (pred[pn][ok] - y[ok]) ** 2}))
        site_rows.append(pd.DataFrame({"pollutant": p, "site": d[C.SITE], "n_events": n, "obs": y, **pred,
                                       **regional}))
        print(p, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "part3_levels.csv", index=False)
    pd.concat(site_rows).to_csv(OUT / "part3_site_predictions.csv", index=False)
    dist = pd.concat(dist_rows)
    dist["bin"] = pd.cut(dist.dist_km, BINS, labels=BLAB, include_lowest=True)
    dist.to_csv(OUT / "part3_distance_sites.csv", index=False)
    P = list(C.POLS)
    fmt = lambda v: "< 1" if np.isnan(v) else f"{v:.1f}"
    r["t"] = r.apply(lambda x: f"{x.drmse_pct:+.0f} [{x.lo:+.0f},{x.hi:+.0f}]", axis=1)
    print("\ndRMSE% vs national mean of the same scheme (95% site bootstrap)")
    print(r.pivot(index="level", columns="pollutant", values="t").loc[LEVELS, P].to_string())
    print("\nequivalent monitored events (full-record benchmark, sites >= 20 events)")
    print(r.pivot(index="level", columns="pollutant", values="k_eq_factor").loc[LEVELS, P].map(fmt).to_string())
    g = dist.groupby(["bin", "scheme"], observed=True).agg(sites=("e2", "size"), e2=("e2", "mean"), e2n=("e2_nat", "mean"))
    g["drmse_pct"] = 100 * (np.sqrt(g.e2 / g.e2n) - 1)
    print("\nskill vs distance to the nearest training site (pooled over pollutants)")
    print(g[["sites", "drmse_pct"]].round(1).to_string())
    gb = dist.groupby("bin", observed=True).agg(sites=("e2", "size"), e2=("e2", "mean"), e2n=("e2_nat", "mean"))
    gb["drmse_pct"] = 100 * (np.sqrt(gb.e2 / gb.e2n) - 1)
    print(gb[["sites", "drmse_pct"]].round(1).to_string())
    print("\nmedian distance:", dist.groupby("scheme").dist_km.median().round(1).to_dict())


if __name__ == "__main__":
    main()
