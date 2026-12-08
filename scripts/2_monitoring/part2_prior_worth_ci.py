"""Worth of each prior in monitored events as the Kalman filter counts it, k_eq = R / P0 (Methods, equation (5)),
with a site-bootstrap 95% interval.
R_i and P0_i are the leave-one-site-out values that part2_full_record.py gives the filter at site i (R = mean
within-site variance of ln EMC, divisor n - 1; P0 = mean squared prior error against the observed SMC less the
sampling variance of the observed SMC); k_eq = mean over the evaluated sites of R_i / P0_i, the column k0 of
part2_full_record_summary.csv. In each of NBOOT resamples the evaluated sites are drawn with replacement (each drawn
copy counts as a site) and R_i, P0_i and k_eq are recomputed in the same way; no events are resampled.
Output: <OUTPUT_ROOT>/part2_full_record/part2_prior_worth_ci.csv (Supplementary Fig. 6b and Table 3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
from part2_full_record import PRIORS, MIN_EVENTS, OUT            # noqa: E402

NBOOT, CHUNK, SEED = 20000, 2000, 20261128


def k_eq(s2, inv_n, e2):
    """arrays (..., N): leave-one-site-out R_i and P0_i as in part2_full_record.py; returns mean_i R_i / P0_i."""
    N = s2.shape[-1]
    Ri = (s2.sum(-1, keepdims=True) - s2) / (N - 1)
    noise = Ri * (inv_n.sum(-1, keepdims=True) - inv_n) / (N - 1)
    P0 = np.maximum((e2.sum(-1, keepdims=True) - e2) / (N - 1) - noise, 1e-3)
    return (Ri / P0).mean(-1)


def main():
    rng = np.random.default_rng(SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    summ = pd.read_csv(OUT / "part2_full_record_summary.csv").set_index(["pollutant", "approach"])
    rows = []
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        s2 = lc.var(ddof=1)
        ev = oof[oof.pollutant.eq(p) & oof.n_events.ge(MIN_EVENTS)].reset_index(drop=True)
        N = len(ev)
        s2e = s2.reindex(ev.site).to_numpy(float)
        inv_n = 1 / ev.n_events.to_numpy(float)
        e2 = {a: ((ev[c] - ev.obs).to_numpy(float)) ** 2 for a, c in PRIORS.items()}
        point = {a: float(k_eq(s2e, inv_n, e2[a])) for a in PRIORS}
        for a in PRIORS:
            if not np.isclose(point[a], summ.at[(p, a), "k0"], rtol=1e-9):
                raise SystemExit(f"{p} {a}: k_eq {point[a]} differs from k0 of part2_full_record_summary.csv")
        boot = {a: [] for a in PRIORS}
        for _ in range(NBOOT // CHUNK):
            idx = rng.integers(0, N, (CHUNK, N))
            for a in PRIORS:
                boot[a].append(k_eq(s2e[idx], inv_n[idx], e2[a][idx]))
        for a, c in PRIORS.items():
            b = np.concatenate(boot[a])
            rows.append(dict(pollutant=p, approach=a, level=c, sites=N, k_eq=point[a],
                             lo=float(np.quantile(b, 0.025)), hi=float(np.quantile(b, 0.975))))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "part2_prior_worth_ci.csv", index=False)
    r["txt"] = r.apply(lambda z: f"{z.k_eq:.1f} [{z.lo:.1f}, {z.hi:.1f}]", axis=1)
    print(r.pivot(index="level", columns="pollutant", values="txt").loc[list(PRIORS.values()), list(C.POLS)].to_string())


if __name__ == "__main__":
    main()
