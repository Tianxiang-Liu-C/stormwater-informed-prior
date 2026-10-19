"""Point accuracy and probabilistic skill of the SMC estimate against monitored events (CRPS in the SI).
Same sites, priors, R and P0 (leave-one-site-out), seed and draws as part2_full_record.py, so the
estimates are those of Figure 3.
For each k = 0..KMAX (k = 0, the prior alone):
  log-RMSE  sqrt(mean over sites and draws of (estimate - reference)^2), reference = full-record SMC (ln)
  CRPS      of the Gaussian predictive distribution N(mu_k, P_k) for the reference (ln scale), mean over sites and
            draws; monitoring only uses N(ybar_k, R/k) with the pooled (leave-one-site-out) R.
Output: <OUTPUT_ROOT>/part2_full_record/part2_accuracy_crps_curves.csv (Supplementary Fig. 15)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from scipy.stats import norm                                     # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part2_full_record as T                                    # noqa: E402


def crps_gauss(mu, sd, y):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def main():
    rng = np.random.default_rng(T.SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    ks = np.arange(1, T.KMAX + 1)
    rows = []
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        s2 = lc.var(ddof=1)
        ev = oof[oof.pollutant.eq(p) & oof.n_events.ge(T.MIN_EVENTS)].reset_index(drop=True)
        N = len(ev)
        s2e = s2.reindex(ev.site).to_numpy(float)
        Ri = (s2e.sum() - s2e) / (N - 1)
        inv_n = 1 / ev.n_events.to_numpy(float)
        noise_i = Ri * (inv_n.sum() - inv_n) / (N - 1)
        P0 = {}
        for a, c in T.PRIORS.items():
            e2 = (ev[c] - ev.obs).to_numpy(float) ** 2
            P0[a] = np.maximum((e2.sum() - e2) / (N - 1) - noise_i, 1e-3)
        ref = ev.obs.to_numpy(float)
        acc = {a: dict(se=np.zeros(T.KMAX), crps=np.zeros(T.KMAX)) for a in T.APPROACHES}
        for i, s in enumerate(ev.site):
            v = lc.get_group(s).to_numpy(float)
            ybar = np.cumsum(v[rng.integers(0, len(v), size=(T.B, T.KMAX))], axis=1) / ks      # same draws as Fig. 3
            acc["Monitoring only"]["se"] += ((ybar - ref[i]) ** 2).mean(0)
            acc["Monitoring only"]["crps"] += crps_gauss(ybar, np.sqrt(Ri[i] / ks), ref[i]).mean(0)
            for a, c in T.PRIORS.items():
                w = ks * P0[a][i] / (Ri[i] + ks * P0[a][i])
                est = ev.at[i, c] + w * (ybar - ev.at[i, c])
                Pk = 1 / (1 / P0[a][i] + ks / Ri[i])
                acc[a]["se"] += ((est - ref[i]) ** 2).mean(0)
                acc[a]["crps"] += crps_gauss(est, np.sqrt(Pk), ref[i]).mean(0)
        for a in T.APPROACHES:
            rmse, crps = np.sqrt(acc[a]["se"] / N), acc[a]["crps"] / N
            if a in T.PRIORS:                                                   # k = 0: the prior alone
                mu0 = ev[T.PRIORS[a]].to_numpy(float)
                rows.append(dict(pollutant=p, approach=a, k=0, sites=N, rmse=np.sqrt(np.mean((mu0 - ref) ** 2)),
                                 crps=np.mean(crps_gauss(mu0, np.sqrt(P0[a]), ref))))
            for k in ks:
                rows.append(dict(pollutant=p, approach=a, k=k, sites=N, rmse=rmse[k - 1], crps=crps[k - 1]))
        print(p, N, "sites done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(T.OUT / "part2_accuracy_crps_curves.csv", index=False)
    for col in ("rmse", "crps"):
        print(f"\n{col} at k = 0, 1, 3, 10")
        print(r[r.k.isin([0, 1, 3, 10])].pivot_table(index=["approach", "k"], columns="pollutant", values=col)
              [list(C.POLS)].round(3).to_string())


if __name__ == "__main__":
    main()
