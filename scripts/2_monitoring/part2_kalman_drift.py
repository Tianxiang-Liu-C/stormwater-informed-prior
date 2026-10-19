"""Does a time-varying SMC (Kalman filter with process noise Q > 0) help when events arrive in time order?

Sites: Part 2 evaluation sites with >= 30 dated events (k = 1..20 assimilated, the next 10 events are the reference).
Reference after k events = mean ln EMC of events k+1..k+10 (the SMC of the coming period).
Designs: chronological (events sorted by Start_Date) and random (200 shuffles per site, control: no drift by design).
Methods (ln scale; prior = site-held-out background prediction, P0 and R leave-one-site-out as in part2_full_record.py)
  Monitoring only, Q = 0      running mean of the k events
  Monitoring only, Q > 0      Kalman with a vague prior (exponentially weighted mean)
  Prior, Q = 0                Bayesian update used in the paper
  Prior, Q > 0                Kalman, random walk per event: P <- P + q before each new event
q chosen from a grid by leave-one-site-out (minimum squared error vs the reference over the other sites).
Coverage: 90% predictive interval for the reference, var = P_k + 3.85 q + R/10 (random-walk drift over the next
10 events plus their sampling noise).
Outputs (<OUTPUT_ROOT>/part2_full_record): part2_kalman_drift_summary.csv and part2_kalman_drift_q.csv
(Supplementary Table 7)."""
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

KA, REF, NMIN, BR, SEED = 20, 10, 30, 200, 20261003
QGRID = np.array([0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
METHODS = ["Monitoring only, Q = 0", "Monitoring only, Q > 0", "Prior, Q = 0", "Prior, Q > 0"]
OUT = T.OUT


def kalman(seq, mu0, P0, R, q):
    """seq: (B, KA) ln EMCs; returns estimates and variances after each event, (B, KA) and (KA,)."""
    B = seq.shape[0]
    mu, P = np.full(B, mu0, float), float(P0)
    est, var = np.empty((B, KA)), np.empty(KA)
    for k in range(KA):
        if k > 0:
            P += q
        K = P / (P + R)
        mu = mu + K * (seq[:, k] - mu)
        P = (1 - K) * P
        est[:, k], var[k] = mu, P
    return est, var


def main():
    rng = np.random.default_rng(SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, "Start_Date", *L.COLS.values()], dtype={C.SITE: str})
    raw["date"] = pd.to_datetime(raw.Start_Date, errors="coerce")
    rows, qsel = [], []
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        d = raw.loc[x.gt(0) & raw.date.notna(), [C.SITE, "date"]].assign(ln=np.log(x[x.gt(0) & raw.date.notna()]))
        seqs = {s: g.sort_values("date").ln.to_numpy() for s, g in d.groupby(C.SITE)}
        ev = oof[oof.pollutant.eq(p) & oof.n_events.ge(T.MIN_EVENTS)]
        ev = ev[ev.site.map(lambda s: len(seqs.get(s, [])) >= NMIN)].reset_index(drop=True)
        N = len(ev)
        s2 = np.array([np.var(seqs[s], ddof=1) for s in ev.site])
        Ri = (s2.sum() - s2) / (N - 1)
        inv_n = 1 / ev.n_events.to_numpy(float)
        e2 = (ev.Background - ev.obs).to_numpy(float) ** 2
        P0 = np.maximum((e2.sum() - e2) / (N - 1) - Ri * (inv_n.sum() - inv_n) / (N - 1), 1e-3)
        for design in ("chronological", "random"):
            # loss[site, prior?, q] and stored errors for every q
            err = np.empty((N, 2, len(QGRID)), dtype=object)
            var = np.empty((N, 2, len(QGRID), KA))
            loss = np.empty((N, 2, len(QGRID)))
            for i, s in enumerate(ev.site):
                v = seqs[s]
                if design == "chronological":
                    S = v[None, :]
                else:
                    S = np.array([rng.permutation(v) for _ in range(BR)])
                S = S[:, : KA + REF] if design == "chronological" else S
                ref = np.stack([S[:, k + 1: k + 1 + REF].mean(axis=1) for k in range(KA)], axis=1)
                for j, (m0, p0) in enumerate(((0.0, 1e6), (ev.at[i, "Background"], P0[i]))):
                    for a, q in enumerate(QGRID):
                        e, vv = kalman(S[:, :KA], m0, p0, Ri[i], q)
                        err[i, j, a] = e - ref
                        var[i, j, a] = vv
                        loss[i, j, a] = np.mean((e - ref) ** 2)
            for j, lab in enumerate(("Monitoring only", "Prior")):
                tot = loss[:, j, :].sum(axis=0)
                pick = {"Q = 0": np.zeros(N, int),
                        "Q > 0": np.array([np.argmin(tot - loss[i, j, :]) for i in range(N)])}
                for qlab, ai in pick.items():
                    E = np.concatenate([err[i, j, ai[i]] for i in range(N)], axis=0)        # (sequences, KA)
                    w = np.concatenate([np.full(err[i, j, ai[i]].shape[0], 1 / err[i, j, ai[i]].shape[0])
                                        for i in range(N)])                                 # each site counts once
                    rmse = np.sqrt((w[:, None] * E ** 2).sum(0) / w.sum())
                    sd = np.concatenate([np.repeat(np.sqrt(var[i, j, ai[i]] + 3.85 * QGRID[ai[i]] + Ri[i] / REF)[None, :],
                                                   err[i, j, ai[i]].shape[0], axis=0) for i in range(N)])
                    cov = (w[:, None] * (np.abs(E) <= 1.645 * sd)).sum(0) / w.sum()
                    m = f"{lab}, {qlab}"
                    rows.append(dict(pollutant=p, design=design, method=m, sites=N,
                                     **{f"rmse_k{k}": rmse[k - 1] for k in (1, 3, 5, 10, 20)},
                                     coverage_k10=cov[9]))
                    if qlab == "Q > 0":
                        qsel.append(dict(pollutant=p, design=design, method=lab,
                                         q_median=float(np.median(QGRID[ai])), q_all_sites=float(QGRID[np.argmin(tot)])))
        print(p, N, "sites done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "part2_kalman_drift_summary.csv", index=False)
    pd.DataFrame(qsel).to_csv(OUT / "part2_kalman_drift_q.csv", index=False)
    P = list(C.POLS)
    for design in ("chronological", "random"):
        for col in ("rmse_k3", "rmse_k10", "rmse_k20", "coverage_k10"):
            print(f"\n{design}  {col}")
            print(r[r.design.eq(design)].pivot(index="method", columns="pollutant", values=col).loc[METHODS, P]
                  .round(3).to_string())
    print("\nselected q (per event):"); print(pd.DataFrame(qsel).pivot_table(index=["design", "method"],
                                                                              columns="pollutant", values="q_all_sites")[P])


if __name__ == "__main__":
    main()
