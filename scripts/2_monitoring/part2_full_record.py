"""Part 2 with the full-record benchmark (same design as Figure 1): how many events does a prior save?

Sites: long-record sites (>= MIN_EVENTS events) among the Part 1 evaluation sites (part1_geo_smc.py); reference =
full-record geometric-mean SMC (mean ln EMC), as in McCarthy et al. (2018). k events are drawn with replacement
(B draws per site, k = 1..KMAX).
Estimates after k events (ln scale)
  Monitoring only            mean of the k ln EMCs
  National-mean prior + k    Kalman update, Q = 0:  mu_k = mu0 + w_k (ybar_k - mu0),  w_k = k P0 / (R + k P0)
  Background prior + k       same, mu0 = site-held-out background prediction (Part 1)
  Co-monitored prior + k     same, mu0 = background + co-monitored pollutants prediction (Part 1; the co-pollutant
                             SMCs come from the same monitoring period as the reference, as in Figure 1)
R = pooled within-site variance of ln EMC; P0 = error variance of the prior against the true SMC,
mean(pred - obs)^2 - mean(R / n). Both are estimated leave-one-site-out over the evaluated long-record sites: the
settings used for site i come from the other evaluated sites only, so no site informs its own prior weight, and the
weight reflects the prior's error on long-record sites. (An earlier version used the shorter-record sites, whose
larger prior errors under-weighted the prior and made the first monitored event widen the interval.)
Criterion (adapted from McCarthy): 90% of the estimates (pooled over sites and draws) within a factor of 1.62 of the
reference (precision.spread < precision.TARGET).
k_needed = first k meeting it (also a log-k interpolated value); 0 if the prior alone already meets it. Coverage: share of draws whose 90% posterior interval
mu_k +- 1.645 sqrt(P_k), P_k = 1 / (1/P0 + k/R), contains the reference.
Outputs (<OUTPUT_ROOT>/part2_full_record): part2_full_record_summary.csv and part2_full_record_curves.csv (Fig. 3;
Supplementary Figs 5 and 9, Tables 4 and 11).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import precision as PR                                           # noqa: E402

KMAX, B, SEED, MIN_EVENTS = 30, 1000, 20261002, 20
OUT = config.P2_DIR
PRIORS = {"National-mean prior": "National mean", "Background prior": "Background",
          "Co-monitored prior": "Background + co-monitored"}
APPROACHES = ["Monitoring only", *PRIORS]


def first_k(width):
    """width = spread per k (precision.spread); first k below the target, with the log-k interpolated value."""
    ks = np.arange(1, len(width) + 1)
    ok = np.flatnonzero(width < PR.TARGET)
    if not len(ok):
        return np.inf, np.inf
    j = ok[0]
    if j == 0:
        return 1, 1.0
    frac = np.exp(np.interp(PR.TARGET, [width[j], width[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])]))
    return int(ks[j]), float(frac)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    rows, curves = [], []
    ks = np.arange(1, KMAX + 1)
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        s2 = lc.var(ddof=1)
        t_all = oof[oof.pollutant.eq(p)]
        ev = t_all[t_all.n_events.ge(MIN_EVENTS)].reset_index(drop=True)
        N = len(ev)
        s2e = s2.reindex(ev.site).to_numpy(float)
        Ri = (s2e.sum() - s2e) / (N - 1)                                   # leave-one-site-out
        inv_n = 1 / ev.n_events.to_numpy(float)
        noise_i = Ri * (inv_n.sum() - inv_n) / (N - 1)
        P0 = {}
        for a, c in PRIORS.items():
            e2 = (ev[c] - ev.obs).to_numpy(float) ** 2
            P0[a] = np.maximum((e2.sum() - e2) / (N - 1) - noise_i, 1e-3)
        R = float(Ri.mean())
        est = {a: np.empty((len(ev), B, KMAX)) for a in APPROACHES}
        ref = ev.obs.to_numpy(float)
        for i, s in enumerate(ev.site):
            v = lc.get_group(s).to_numpy(float)
            ybar = np.cumsum(v[rng.integers(0, len(v), size=(B, KMAX))], axis=1) / ks
            est["Monitoring only"][i] = ybar
            for a, c in PRIORS.items():
                w = ks * P0[a][i] / (Ri[i] + ks * P0[a][i])
                est[a][i] = ev.at[i, c] + w * (ybar - ev.at[i, c])
        for a in APPROACHES:
            lr = (est[a] - ref[:, None, None]).reshape(-1, KMAX)
            q = np.exp(np.quantile(lr, [0.05, 0.5, 0.95], axis=0))
            width = q[2] - q[0]
            sp = PR.spread(lr, axis=0)
            kint, kfrac = first_k(sp)
            w0 = s0 = np.nan
            if a in PRIORS:                      # k = 0: the prior alone
                q0 = np.exp(np.quantile(ev[PRIORS[a]].to_numpy(float) - ref, [0.05, 0.95]))
                w0 = q0[1] - q0[0]
                s0 = PR.spread(ev[PRIORS[a]].to_numpy(float) - ref)
                if s0 < PR.TARGET:
                    kint, kfrac = 0, 0.0
            if a == "Monitoring only":
                cov = np.full(KMAX, np.nan)
            else:
                Pk = 1 / (1 / P0[a][:, None] + ks[None, :] / Ri[:, None])          # sites x k
                ok = np.abs(est[a] - ref[:, None, None]) <= 1.645 * np.sqrt(Pk)[:, None, :]
                cov = ok.reshape(-1, KMAX).mean(axis=0)
            curves.append(pd.DataFrame({"pollutant": p, "approach": a, "k": ks, "q05": q[0], "q50": q[1], "q95": q[2],
                                        "width": width, "factor": np.exp(sp), "coverage90": cov}))
            rows.append(dict(pollutant=p, approach=a, sites=len(ev), R=R,
                             P0=float(np.mean(P0[a])) if a in P0 else np.nan,
                             k0=float(np.mean(Ri / P0[a])) if a in P0 else np.nan,
                             k_needed=kint, k_needed_interp=kfrac, width_k0=w0, width_k3=width[2],
                             factor_k0=float(np.exp(s0)), factor_k1=float(np.exp(sp[0])), factor_k3=float(np.exp(sp[2])),
                             coverage_k3=cov[2], coverage_k10=cov[9],
                             coverage_k0=float(np.mean(np.abs(ev[PRIORS[a]].to_numpy(float) - ref) <= 1.645 * np.sqrt(P0[a])))
                             if a in PRIORS else np.nan))       # the prior alone (Supplementary Table 11, k = 0)
        print(p, "done", flush=True)
    r = pd.DataFrame(rows)
    mon = r[r.approach.eq("Monitoring only")].set_index("pollutant").k_needed_interp
    r["saved_pct"] = 100 * (1 - r.k_needed_interp / r.pollutant.map(mon))
    r.to_csv(OUT / "part2_full_record_summary.csv", index=False)
    pd.concat(curves).to_csv(OUT / "part2_full_record_curves.csv", index=False)
    P = list(C.POLS)
    for col, nd in (("sites", 0), ("k0", 1), ("k_needed", 0), ("k_needed_interp", 1),
                    ("saved_pct", 0), ("coverage_k3", 2), ("coverage_k10", 2)):
        print(f"\n{col}")
        print(r.pivot(index="approach", columns="pollutant", values=col).loc[APPROACHES, P].round(nd).to_string())


if __name__ == "__main__":
    main()
