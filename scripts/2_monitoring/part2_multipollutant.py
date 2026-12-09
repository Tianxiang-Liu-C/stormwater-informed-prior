"""Multi-pollutant assimilation: does monitoring the other pollutants in the same events help the target SMC?

Same sites, reference, draws and criterion as part2_full_record.py (long-record sites >= 20 events, full-record
geometric-mean SMC as reference, k events drawn with replacement, B = 1000, target precision of src/precision.py,
90% within a factor of 1.62).
State = site ln SMC of the target and of every co-pollutant that has a background prediction at the site.
Prior N(mu0, P0): mu0 = site-held-out background predictions (Part 1); P0 = covariance of prior errors across
pollutants, mean(e_q e_r) minus the sampling noise of the observed SMCs (R_qr n_qr / (n_q n_r)); the target's own
variance is the leave-one-site-out value of part2_full_record.py. Event noise R = pooled within-site covariance of
ln EMC between pollutants (events where both were analysed); target variance = leave-one-site-out value as in Part 2.
Bayesian (multivariate Kalman, Q = 0) update with the pollutants observed in each drawn event:
  precision = P0^-1 + sum_j H_j' R_oo^-1 H_j,  mean = precision^-1 (P0^-1 mu0 + sum_j H_j' R_oo^-1 y_oj).
Scenarios for the target T after k drawn events:
  Monitoring only        mean of the k ln EMCs of T
  M1 target only         background prior + T measured (= univariate Part 2 result)
  M2 co-pollutants only  background prior + the other pollutants measured in the same events, T not analysed
  M3 all pollutants      background prior + T and the other pollutants
Output: <OUTPUT_ROOT>/part2_full_record/part2_multipollutant_summary.csv (+ curves; not in the final SI).
--national: same with the NSQD national-mean prior for every pollutant (suffix _national)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part2_full_record as T                                    # noqa: E402
import precision as PR                                           # noqa: E402

PRIOR = "National mean" if "--national" in sys.argv else "Background"   # prior used for every pollutant
TAG = "_national" if PRIOR == "National mean" else ""
SC = ["Monitoring only", "M1 target only", "M2 co-pollutants only", "M3 all pollutants"]


def nearest_pd(M, floor=1e-3):
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V * np.maximum(w, floor)) @ V.T


def pooled_within_cov(lnv, sites):
    """Pooled within-site covariance of ln EMC between pollutants (pairwise complete events)."""
    P = list(lnv.columns)
    dev = lnv - lnv.groupby(sites).transform("mean")
    cnt = lnv.notna().groupby(sites).transform("sum")
    S = np.zeros((len(P), len(P)))
    for a, q in enumerate(P):
        for b, r in enumerate(P):
            both = dev[q].notna() & dev[r].notna() & cnt[q].ge(3) & cnt[r].ge(3)
            nb = both.groupby(sites).sum()
            S[a, b] = (dev.loc[both, q] * dev.loc[both, r]).sum() / max((nb - 1).clip(lower=0).sum(), 1)
    return pd.DataFrame(S, index=P, columns=P)


def main():
    rng = np.random.default_rng(T.SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    POLS = list(C.POLS)
    lnv = pd.DataFrame({q: np.log(L.parse(raw[L.COLS[q]]).where(lambda v: v > 0)) for q in POLS})
    sites_all = raw[C.SITE]
    Rpool = pooled_within_cov(lnv, sites_all)
    Rcorr = Rpool / np.sqrt(np.outer(np.diag(Rpool), np.diag(Rpool)))
    bg = oof.pivot(index="site", columns="pollutant", values=PRIOR)
    nev = oof.pivot(index="site", columns="pollutant", values="n_events")
    obs = oof.pivot(index="site", columns="pollutant", values="obs")
    ks = np.arange(1, T.KMAX + 1)
    rows, curves = [], []
    for p in POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        s2 = lc.var(ddof=1)
        t_all = oof[oof.pollutant.eq(p)]
        ev = t_all[t_all.n_events.ge(T.MIN_EVENTS)].reset_index(drop=True)
        N = len(ev)
        s2e = s2.reindex(ev.site).to_numpy(float)
        Ri = (s2e.sum() - s2e) / (N - 1)
        inv_n = 1 / ev.n_events.to_numpy(float)
        noise_i = Ri * (inv_n.sum() - inv_n) / (N - 1)
        e2 = (ev[PRIOR] - ev.obs).to_numpy(float) ** 2
        P0p = np.maximum((e2.sum() - e2) / (N - 1) - noise_i, 1e-3)          # as in part2_full_record.py
        # prior-error covariance across pollutants over these sites (pairwise, noise-corrected)
        S = ev.site.to_numpy()
        E = bg.reindex(S)[POLS] - obs.reindex(S)[POLS]
        P0g = pd.DataFrame(np.nan, index=POLS, columns=POLS)
        for q in POLS:
            for r in POLS:
                ok = E[q].notna() & E[r].notna()
                if ok.sum() < 10:
                    continue
                ss = S[ok.to_numpy()]
                nqr = np.array([(lnv.loc[sites_all.eq(s), q].notna() & lnv.loc[sites_all.eq(s), r].notna()).sum()
                                for s in ss], float)
                noise = Rpool.at[q, r] * nqr / (nev.reindex(ss)[q].to_numpy() * nev.reindex(ss)[r].to_numpy())
                P0g.at[q, r] = np.mean(E.loc[ok, q] * E.loc[ok, r]) - noise.mean()
        est = {a: np.empty((N, T.B, T.KMAX)) for a in SC}
        pvar = {a: np.full((N, T.KMAX), np.nan) for a in SC}
        ref = ev.obs.to_numpy(float)
        for i, s in enumerate(ev.site):
            v = lc.get_group(s).to_numpy(float)
            idx = rng.integers(0, len(v), size=(T.B, T.KMAX))               # same draws as part2_full_record.py
            est["Monitoring only"][i] = np.cumsum(v[idx], axis=1) / ks
            st = [p] + [q for q in POLS if q != p and pd.notna(bg.at[s, q]) and pd.notna(P0g.at[q, q])
                        and pd.notna(P0g.at[p, q])]
            d = len(st)
            mu0 = bg.loc[s, st].to_numpy(float)
            P0 = P0g.loc[st, st].to_numpy(float).copy()
            sd = np.sqrt(np.diag(P0)); sd[0] = np.sqrt(P0p[i])
            Cr = P0 / np.sqrt(np.outer(np.diag(P0), np.diag(P0)))
            P0 = nearest_pd(Cr * np.outer(sd, sd))
            Rd = np.sqrt(np.diag(Rpool.loc[st, st]).astype(float)); Rd[0] = np.sqrt(Ri[i])
            Rm = Rcorr.loc[st, st].to_numpy(float) * np.outer(Rd, Rd)
            Y = lnv.loc[sites_all.eq(s) & x.gt(0), st].to_numpy(float)      # events in lc order (target measured)
            P0inv = np.linalg.inv(P0)
            for a in SC[1:]:
                A = np.zeros((len(Y), d, d)); b = np.zeros((len(Y), d))
                for j, y in enumerate(Y):
                    o = ~np.isnan(y)
                    if a == "M1 target only":
                        o[1:] = False
                    elif a == "M2 co-pollutants only":
                        o[0] = False
                    if not o.any():
                        continue
                    Ri_oo = np.linalg.inv(Rm[np.ix_(o, o)])
                    A[j][np.ix_(o, o)] = Ri_oo
                    b[j][o] = Ri_oo @ y[o]
                Ac = np.cumsum(A[idx], axis=1) + P0inv
                bc = np.cumsum(b[idx], axis=1) + P0inv @ mu0
                est[a][i] = np.linalg.solve(Ac, bc[..., None])[..., 0, 0]
                pvar[a][i] = np.linalg.inv(Ac)[..., 0, 0].mean(axis=0)
        for a in SC:
            lr = (est[a] - ref[:, None, None]).reshape(-1, T.KMAX)
            q = np.exp(np.quantile(lr, [0.05, 0.5, 0.95], axis=0))
            width = q[2] - q[0]
            sp = PR.spread(lr, axis=0)
            kint, kfrac = T.first_k(sp)
            if a != "Monitoring only":
                if PR.spread(ev[PRIOR].to_numpy(float) - ref) < PR.TARGET:
                    kint, kfrac = 0, 0.0
                cov = (np.abs(est[a] - ref[:, None, None]) <= 1.645 * np.sqrt(pvar[a])[:, None, :]).reshape(-1, T.KMAX).mean(0)
            else:
                cov = np.full(T.KMAX, np.nan)
            rmse = np.sqrt(np.mean(lr ** 2, axis=0))
            curves.append(pd.DataFrame({"pollutant": p, "scenario": a, "k": ks, "q05": q[0], "q50": q[1], "q95": q[2],
                                        "width": width, "factor": np.exp(sp), "rmse": rmse, "coverage90": cov}))
            rows.append(dict(pollutant=p, scenario=a, sites=N, k_needed=kint, k_needed_interp=kfrac,
                             width_k3=width[2], width_k10=width[9], factor_k3=float(np.exp(sp[2])),
                             factor_k10=float(np.exp(sp[9])), rmse_k3=rmse[2], coverage_k3=cov[2]))
        print(p, "done", flush=True)
    r = pd.DataFrame(rows)
    mon = r[r.scenario.eq("Monitoring only")].set_index("pollutant").k_needed_interp
    r["saved_pct"] = 100 * (1 - r.k_needed_interp / r.pollutant.map(mon))
    r.to_csv(T.OUT / f"part2_multipollutant_summary{TAG}.csv", index=False)
    pd.concat(curves).to_csv(T.OUT / f"part2_multipollutant_curves{TAG}.csv", index=False)
    for col, nd in (("k_needed_interp", 1), ("saved_pct", 0), ("width_k3", 2), ("coverage_k3", 2)):
        print(f"\n{col}")
        print(r.pivot(index="scenario", columns="pollutant", values=col).loc[SC, POLS].round(nd).to_string())
    print("\nwithin-event correlation of ln EMC (R):\n", Rcorr.round(2).to_string())


if __name__ == "__main__":
    main()
