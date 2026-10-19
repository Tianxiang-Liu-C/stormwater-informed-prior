"""Initial SMC prediction (no events at the target site), Netherlands. RMSE of ln SMC.
A. Region unmonitored: NSQD national mean; model (context); model (context + co-monitored pollutants).
B. Region monitored (other Dutch sites known; leave-one-site-out, target site never used):
   local mean of other sites; model + local offset; model fine-tuned = retrained on NSQD + other Dutch sites
   (Dutch rows weight W_LOCAL x the inverse-variance weight). Both model variants for context and context + co.
Same NSQD data, thresholds, background features and weighted HGB as part1_geo_smc.py; Dutch storm-sewer sites with at
least the minimum number of events.
Usage: part3_initial_smc_nl.py city   (the paper: target city held out; default 'site' = leave-one-site-out).
Outputs: <OUTPUT_ROOT>/part3_generalization/part3_initial_smc_nl_<city|site>.csv and ..._sites.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_no_monitoring as P1                                 # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part3_generalization as P3                                # noqa: E402

W_LOCAL, B, KEY = 20.0, 2000, "Netherlands (SI)"
HOLD = sys.argv[1] if len(sys.argv) > 1 else "site"  # "site" = leave-one-site-out; "city" = leave-one-city-out


def ridge_local(Xtr, ytr, Xte):
    """Local-only ridge: drop all-missing columns, mean-impute, standardise, alpha by leave-one-out (RidgeCV)."""
    from sklearn.linear_model import RidgeCV
    keep = ~np.all(np.isnan(Xtr), axis=0)
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    mu = np.nanmean(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), mu, Xtr); Xte = np.where(np.isnan(Xte), mu, Xte)
    sd = Xtr.std(axis=0); sd[sd == 0] = 1
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((Xtr - mu) / sd, ytr)
    return m.predict((Xte - mu) / sd)


def fit(X, y, w, seed):
    return C.hgb(seed).fit(X, y, sample_weight=w / w.mean())


def main():
    K = G.thresholds()
    rng = np.random.default_rng(11)
    src = pd.read_csv(C.SRC / "site_table.csv", dtype={C.SITE: str}, low_memory=False)
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    for q, c in L.COLS.items():
        raw[q] = L.parse(raw[c])
    smc = {q: G.site_smc(raw, q) for q in L.COLS}
    ext = P1.external_tables((KEY,))
    rows, sites = [], []
    for p in C.POLS:
        if (KEY, p) not in ext:
            continue
        d0 = C.load(p, src)
        d = d0.drop(columns=[c for c in ("n", "y") if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
        for q in L.COLS:
            if q != p:
                d[f"smc_{q}"] = d[C.SITE].map(smc[q].y.where(smc[q].n >= K[q]))
        d = d[d.n >= K[p]].reset_index(drop=True)
        y, n = d.y.to_numpy(float), d.n.to_numpy(float)
        R = float(np.nanmean(d.s2))
        tau2 = max(y.var() - np.mean(R / n), 1e-3)
        w_us = 1 / (tau2 + R / n)
        x = ext[(KEY, p)].copy()
        x = x[x[f"local_{p}_events"].fillna(0) >= K[p]].reset_index(drop=True)
        fb = [c for c in G.FEAT if c in x.columns and x[c].notna().any()]
        for q in L.COLS:
            if q != p and f"local_{q}_log_smc" in x.columns:
                ok = x.get(f"local_{q}_events", pd.Series(0, index=x.index)).fillna(0) >= K[q]
                x[f"smc_{q}"] = x[f"local_{q}_log_smc"].astype(float).where(ok)
        fc = [f"smc_{q}" for q in L.COLS if q != p and f"smc_{q}" in x.columns and x[f"smc_{q}"].notna().any()]
        obs = x.obs.to_numpy(float)
        nl_n = x[f"local_{p}_events"].to_numpy(float)
        w_nl = W_LOCAL / (tau2 + R / nl_n)
        pred = {"NSQD mean": np.full(len(x), y.mean())}
        for lab, cols in (("Context", fb), ("Context + co", fb + fc)):
            Xu, Xn = d[cols].to_numpy(float), x.reindex(columns=cols).astype(float).to_numpy()
            base = fit(Xu, y, w_us, 30001).predict(Xn)
            pred[f"Model: {lab}"] = base
            off, ft, lr, lh = (np.empty(len(x)) for _ in range(4))
            for i in range(len(x)):
                o = (np.arange(len(x)) != i) if HOLD == 'site' else (x.city.to_numpy() != x.city.iloc[i])
                off[i] = base[i] - np.mean(base[o] - obs[o])
                m = fit(np.vstack([Xu, Xn[o]]), np.r_[y, obs[o]], np.r_[w_us, w_nl[o]], 30001)
                ft[i] = m.predict(Xn[i:i + 1])[0]
                lr[i] = ridge_local(Xn[o], obs[o], Xn[i:i + 1])[0]
                try:
                    lh[i] = fit(Xn[o], obs[o], w_nl[o], 30001).predict(Xn[i:i + 1])[0]
                except ValueError:          # too few rows for HGB -> it cannot split anyway
                    lh[i] = np.average(obs[o], weights=w_nl[o])
            pred[f"Model: {lab} + local offset"] = off
            pred[f"Model: {lab} fine-tuned"] = ft
            pred[f"Local only: ridge {lab}"] = lr
            pred[f"Local only: HGB {lab}"] = lh
        pred["Local mean"] = np.array([obs[(np.arange(len(x)) != i) if HOLD == "site" else (x.city.to_numpy() != x.city.iloc[i])].mean() for i in range(len(x))])
        idx = rng.integers(0, len(x), (B, len(x)))
        for mth, pr in pred.items():
            e = pr - obs
            bs = np.sqrt(np.mean(e[idx] ** 2, axis=1))
            rows.append(dict(pollutant=p, method=mth, sites=len(x), cities=x.city.nunique(),
                             rmse=np.sqrt(np.mean(e ** 2)), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                             bias=e.mean(), co_pollutants=",".join(c[4:] for c in fc)))
            sites.append(pd.DataFrame(dict(pollutant=p, method=mth, site=x.site, city=x.city, obs=obs, pred=pr)))
        print(p, len(x), "sites done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(P3.OUT / f"part3_initial_smc_nl_{HOLD}.csv", index=False)
    pd.concat(sites).to_csv(P3.OUT / f"part3_initial_smc_nl_{HOLD}_sites.csv", index=False)
    print(r.pivot(index="method", columns="pollutant", values="rmse").round(2).to_string())


if __name__ == "__main__":
    main()
