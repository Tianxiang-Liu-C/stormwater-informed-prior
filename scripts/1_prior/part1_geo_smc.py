"""Part 1 (formal version): geometric-mean SMC with McCarthy event thresholds.

SMC = geometric mean of a site's EMCs (mean ln EMC; the median of the approximately lognormal EMC distribution and
the quantity estimated by the Kalman update in Part 2); modelled and evaluated on the ln scale.
Threshold k*_p = median over sites (>= 15 events) of the first k at which 90% of the k-event / full-record
geometric-mean SMC ratios (events drawn with replacement) lie within a factor of 1.62 (adapted from McCarthy et al.;
src/precision.py;
part1_mccarthy_threshold.py, column k_geo), rounded up. A site has an SMC for pollutant p only if it has >= k*_p
events; this applies to training and evaluation sites and to co-pollutant inputs.

Layers (saved site-held-out folds)
  National mean                 mean SMC of the training sites
  Background                    HGB on land-use %, drainage area, HSG, canopy, slope, traffic, socioeconomic,
                                river field, river lab
  Background + co-monitored     + SMCs of the other five pollutants over the same monitoring period (each used only
                                if it meets its own threshold). Scenario: the site was monitored for other
                                pollutants but not the target; the target is the SMC of that monitoring period.
HGB training weights: inverse variance of each site's SMC, 1 / (tau2 + R / n) (tau2 = between-site variance net of
sampling noise, R = pooled within-site variance of ln EMC, from the training sites).
Metrics: log-RMSE, dRMSE% vs national mean (95% site bootstrap), NSE, and noise-corrected NSE
1 - (MSE - noise) / (Var - noise), noise = mean R / n of the evaluated sites (skill against the true SMC).
The correction assumes the prediction is independent of the sampling error of the site's SMC, so it is reported
for the background layer only: co-monitored inputs share events with the target, and in that scenario the
estimand is the SMC of the monitoring period itself.
Secondary: same models trained on all sites with >= 3 events, evaluated on the threshold sites (--train-all).
Outputs: <OUTPUT_ROOT>/geo_smc/part1_geo_smc.csv and part1_geo_smc_oof.csv (site-held-out predictions of the three
priors, used by every later step).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_no_monitoring as P1                                 # noqa: E402
import part1_layers_landuse_pct as LP                            # noqa: E402

OUT = config.GEO_DIR
FEAT = LP.FEAT_NEW
LAYERS = ["National mean", "Background", "Background + co-monitored"]


def thresholds():
    s = pd.read_csv(config.MCCARTHY_DIR / "mccarthy_threshold_sites.csv")
    return np.ceil(s.groupby("pollutant").k_geo.median()).astype(int).to_dict()


def site_smc(raw, p):
    lc = np.log(raw.loc[raw[p] > 0, p]).groupby(raw.loc[raw[p] > 0, C.SITE])
    return pd.DataFrame({"n": lc.size(), "y": lc.mean(), "s2": lc.var(ddof=1)})


def main(train_all=False):
    OUT.mkdir(parents=True, exist_ok=True)
    K = thresholds()
    rng = np.random.default_rng(2035)
    src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    for q, c in L.COLS.items():
        raw[q] = L.parse(raw[c])
    smc = {q: site_smc(raw, q) for q in L.COLS}
    rows, preds = [], []
    for p in C.POLS:
        d0 = C.load(p, src)
        d = d0.drop(columns=[c for c in ("n", "y") if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
        for q in L.COLS:
            if q != p:
                s = smc[q]
                d[f"smc_{q}"] = d[C.SITE].map(s.y.where(s.n >= K[q]))
        d = d[d.n >= (3 if train_all else K[p])].reset_index(drop=True)
        y, n = d.y.to_numpy(float), d.n.to_numpy(float)
        ev = n >= K[p]
        R = float(np.nanmean(d.s2[d.n >= K[p]]))
        local = [f"smc_{q}" for q in L.COLS if q != p]
        pred = {v: np.full(len(d), np.nan) for v in LAYERS}
        for k in sorted(d.fold.unique()):
            tr, te = d.fold.ne(k).to_numpy(), d.fold.eq(k).to_numpy()
            tau2 = max(y[tr].var() - np.mean(R / n[tr]), 1e-3)
            w = 1 / (tau2 + R / n[tr])
            pred["National mean"][te] = np.average(y[tr & ev], weights=None)
            for v, cols in (("Background", FEAT), ("Background + co-monitored", FEAT + local)):
                X = d[cols].to_numpy(float)
                pred[v][te] = C.hgb(30000 + int(k)).fit(X[tr], y[tr], sample_weight=w / w.mean()).predict(X[te])
        m = ev
        yv, noise = y[m], float(np.mean(R / n[m]))
        nat = pred["National mean"][m]
        for v in LAYERS:
            e = pred[v][m] - yv
            dp, lo, hi = P1.boot_drmse(e, nat - yv, rng)
            mse = np.mean(e ** 2)
            rows.append(dict(pollutant=p, layer=v, threshold=K[p], sites=int(m.sum()), train_sites=len(d),
                             rmse=np.sqrt(mse), drmse_pct=dp, lo=lo, hi=hi,
                             nse=1 - mse / yv.var(),
                             nse_noise_corrected=(1 - (mse - noise) / (yv.var() - noise)
                                                  if v != "Background + co-monitored" else np.nan),
                             noise_share=noise / yv.var()))
        preds.append(pd.DataFrame({"pollutant": p, "site": d[C.SITE][m].to_numpy(), "n_events": n[m], "obs": yv,
                                   **{v: pred[v][m] for v in LAYERS}}))
        print(p, "done", flush=True)
    tag = "_train_all" if train_all else ""
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"part1_geo_smc{tag}.csv", index=False)
    pd.concat(preds).to_csv(OUT / f"part1_geo_smc_oof{tag}.csv", index=False)
    P = list(C.POLS)
    print(f"\nthresholds {K}")
    r["t"] = r.apply(lambda x: f"{x.drmse_pct:+.0f} [{x.lo:+.0f},{x.hi:+.0f}]", axis=1)
    for lab, col, nd in (("sites (evaluated)", "sites", 0), ("training sites", "train_sites", 0),
                         ("log-RMSE", "rmse", 3), ("dRMSE% vs national mean (95% site bootstrap)", "t", None),
                         ("NSE", "nse", 2), ("noise-corrected NSE", "nse_noise_corrected", 2),
                         ("noise share of between-site variance", "noise_share", 2)):
        t = r.pivot(index="layer", columns="pollutant", values=col).loc[LAYERS, P]
        print(f"\n{lab}"); print((t if nd is None else t.astype(float).round(nd)).to_string())


if __name__ == "__main__":
    main(train_all="--train-all" in sys.argv)
