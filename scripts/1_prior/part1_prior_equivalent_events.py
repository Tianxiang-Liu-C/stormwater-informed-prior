"""Full-record benchmark: what is each prior level worth in monitored events? (McCarthy et al. 2018 design,
geometric-mean SMC.)

Sites: long-record evaluation sites of part1_geo_smc.py (>= MIN_EVENTS events, so that the full-record SMC is close
to the site's true SMC and can be treated as the reference, as in McCarthy's design). For a prior level (national
mean, background, background + co-monitored; site-held-out predictions), the error is ln(prediction / full-record
SMC).

Closed-form worth over the full-record benchmark, column k_eq_mse (an earlier measure; the worth in the paper, Methods
equation (5), is R/P0 from part2_prior_worth_ci.py):
    k_eq_mse = rbar / mse
  rbar  mean over the evaluation sites of the within-site variance of ln EMC (divisor n: numpy var, ddof=0)
  mse   mean squared error of the prior over the same sites (prior mean - observed ln SMC, the site mean of ln EMC
        over the full record)
The mean of k events drawn with replacement from a site's record has a mean squared error of exactly var_n / k about
the full-record mean, so k_eq_mse is the number of events at which monitoring only is as accurate as the prior. It
needs no random draws and is defined below one event as well.

Comparison, from resampled events: for each site, k events are drawn with
replacement (B draws) and the monitoring-only estimate is the mean ln EMC of the draws; its error is the ln ratio to
the full-record SMC (McCarthy). Errors are pooled over sites (equal weight per site).
  k_eq_factor  events at which the F90 of monitoring only (factor within which 90% of the estimates agree with the
               observed SMC; precision.spread) reaches the F90 of the prior alone; interpolated on log k between whole
               events, NaN ("< 1") when the prior is worth less than one event
  k_eq_rmse    the same with the root mean squared ln ratio of the draws, extrapolated with RMSE(k) ~ 1/sqrt(k) below
               one event (the resampled counterpart of k_eq_mse; differs from it by Monte Carlo noise and the log-k
               interpolation only)
Outputs (<OUTPUT_ROOT>/geo_smc): part1_prior_equivalent_events.csv (an earlier measure of the worth, read by
plot_fig3_prior_then_assimilation.py; the worth in Supplementary Fig. 6 and Table 4 is from part2_prior_worth_ci.py) and part1_monitoring_only_curves.csv (monitoring-only ratio quantiles by k).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import precision as PR                                           # noqa: E402

KMAX, B, SEED, MIN_EVENTS = 30, 1000, 20260930, 20
LEVELS = ["National mean", "Background", "Background + co-monitored"]


def width(lr):
    q = np.quantile(np.exp(lr), [0.05, 0.95])
    return q[1] - q[0]


def k_eq(curve, target):
    """curve[k-1] decreasing in k; first k where curve <= target, log-k interpolation."""
    ks = np.arange(1, len(curve) + 1)
    if target >= curve[0]:
        return np.nan
    i = np.flatnonzero(curve <= target)
    if not len(i):
        return np.inf
    j = i[0]
    lk = np.interp(target, [curve[j], curve[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])
    return float(np.exp(lk))


def k_eq_mse(var_n, lr):
    """Closed-form worth (earlier measure; see the module docstring): mean within-site variance of ln EMC (var_n, divisor n, one value per
    evaluation site) over the mean squared error of the prior at the same sites (lr = prior mean - observed ln SMC)."""
    return float(np.mean(var_n) / np.mean(np.square(lr)))


def main():
    rng = np.random.default_rng(SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    rows, curves = [], []
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        t = oof[oof.pollutant.eq(p) & oof.n_events.ge(MIN_EVENTS)]
        err = np.empty((len(t), B, KMAX))
        var_n = np.empty(len(t))                    # within-site variance of ln EMC (divisor n), for k_eq_mse
        for i, s in enumerate(t.site):
            v = lc.get_group(s).to_numpy(float)
            idx = rng.integers(0, len(v), size=(B, KMAX))
            err[i] = np.cumsum(v[idx], axis=1) / np.arange(1, KMAX + 1) - v.mean()
            var_n[i] = v.var()
        e = err.reshape(-1, KMAX)
        w_mon = np.array([width(e[:, k]) for k in range(KMAX)])
        s_mon = PR.spread(e, axis=0)
        r_mon = np.sqrt((e ** 2).mean(axis=0))
        q = np.exp(np.quantile(e, [0.05, 0.5, 0.95], axis=0))
        curves.append(pd.DataFrame({"pollutant": p, "k": np.arange(1, KMAX + 1), "width": w_mon, "factor": np.exp(s_mon),
                                    "rmse": r_mon,
                                    "q05": q[0], "q50": q[1], "q95": q[2]}))
        for lev in LEVELS:
            lr = (t[lev] - t.obs).to_numpy(float)
            wp, rp, sp = width(lr), np.sqrt(np.mean(lr ** 2)), PR.spread(lr)
            kw, kr = k_eq(s_mon, sp), k_eq(r_mon, rp)
            if np.isnan(kr):
                kr = (r_mon[0] / rp) ** 2
            qp = np.exp(np.quantile(lr, [0.05, 0.5, 0.95]))
            rows.append(dict(pollutant=p, level=lev, sites=len(t), k_star=G.thresholds()[p], width=wp, factor=float(np.exp(sp)), rmse=rp,
                             q05=qp[0], q50=qp[1], q95=qp[2],
                             k_eq_factor=kw, k_eq_rmse=kr,
                             k_eq_mse=k_eq_mse(var_n, lr), rbar=float(var_n.mean()), mse=float(np.mean(lr ** 2))))
    r = pd.DataFrame(rows)
    r.to_csv(G.OUT / "part1_prior_equivalent_events.csv", index=False)
    pd.concat(curves).to_csv(G.OUT / "part1_monitoring_only_curves.csv", index=False)
    P = list(C.POLS)
    fmt = lambda v: "< 1" if np.isnan(v) else f"{v:.1f}"
    print("worth in monitored events, closed form (k_eq_mse = rbar / mse; earlier measure)")
    print(r.pivot(index="level", columns="pollutant", values="k_eq_mse").loc[LEVELS, P].round(2).to_string())
    print("rbar:", {p: round(float(v), 4) for p, v in r.groupby("pollutant").rbar.first().loc[P].items()})
    for col in ("k_eq_factor", "k_eq_rmse"):
        print(f"\nequivalent monitored events ({col.split('_')[-1]} yardstick)")
        print(r.pivot(index="level", columns="pollutant", values=col).loc[LEVELS, P].map(fmt).to_string())
    print("\nminimum events k*:", {p: G.thresholds()[p] for p in P})
    print("\nprior factor / width / rmse")
    print(r.pivot(index="level", columns="pollutant", values="factor").loc[LEVELS, P].round(2).to_string())
    print(r.pivot(index="level", columns="pollutant", values="width").loc[LEVELS, P].round(2).to_string())
    print(r.pivot(index="level", columns="pollutant", values="rmse").loc[LEVELS, P].round(3).to_string())


if __name__ == "__main__":
    main()
