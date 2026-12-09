"""Site-bootstrap 95% intervals for the equivalent events of each prior (full-record benchmark, as
part1_prior_equivalent_events.py).

Closed-form worth over the full-record benchmark (columns k_eq_mse, lo_mse, hi_mse on the rows of the three priors; the
worth reported in the paper, R/P0 as given to the filter, is computed by part2_prior_worth_ci.py):
k_eq_mse = rbar / mse in closed form. In each of NBOOT_MSE replicates the evaluation sites are resampled with
replacement (the same resampled sites for the three priors) and rbar and mse are recomputed from them; no events are
resampled. These replicates use their own random generator (SEED_MSE), so the columns below do not depend on them.

Comparison (columns k_eq, lo, hi, share_below_1): per site, B_DRAW draws of k events (k = 1..KMAX, with replacement)
give the monitoring-only errors; the prior error is ln(prediction / full-record SMC). In each of NBOOT replicates the
sites are resampled with replacement, the F90 (precision.spread) of monitoring only and of each prior is recomputed
from the resampled sites only, and k_eq (k_eq_factor of part1_prior_equivalent_events.py; for monitoring only, the
events to the target precision) is re-derived with the same log-k interpolation.
Output: <OUTPUT_ROOT>/geo_smc/part1_prior_equivalent_events_ci.csv (read by
plot_fig3_prior_then_assimilation.py --worth; Supplementary Fig. 6 and Table 4 use part2_prior_worth_ci.py)."""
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
from part1_prior_equivalent_events import k_eq, k_eq_mse, LEVELS, MIN_EVENTS   # noqa: E402

KMAX, B_DRAW, NBOOT, SEED = 30, 1000, 500, 7
NBOOT_MSE, CHUNK_MSE, SEED_MSE = 200000, 20000, 20261128   # closed-form worth: site resamples (drawn in chunks) and their own generator


def widths(errs):
    """errs: sites x draws x k (ln error) -> spread per k of the pooled estimates (precision.spread)."""
    return PR.spread(errs.reshape(-1, errs.shape[-1]), axis=0)


def main():
    rng = np.random.default_rng(SEED)
    rng_mse = np.random.default_rng(SEED_MSE)       # separate stream: the draws of rng are unchanged
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    rows = []
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        t = oof[oof.pollutant.eq(p) & oof.n_events.ge(MIN_EVENTS)].reset_index(drop=True)
        n = len(t)
        err = np.empty((n, B_DRAW, KMAX))
        var_n = np.empty(n)                         # within-site variance of ln EMC (divisor n), for k_eq_mse
        for i, s in enumerate(t.site):
            v = lc.get_group(s).to_numpy(float)
            err[i] = np.cumsum(v[rng.integers(0, len(v), (B_DRAW, KMAX))], axis=1) / np.arange(1, KMAX + 1) - v.mean()
            var_n[i] = v.var()
        lr = {lev: (t[lev] - t.obs).to_numpy(float) for lev in LEVELS}
        kbs = {lev: [] for lev in LEVELS}           # closed-form worth: the same resampled sites for the three priors
        for _ in range(NBOOT_MSE // CHUNK_MSE):
            bi = rng_mse.integers(0, n, (CHUNK_MSE, n))
            for lev in LEVELS:
                kbs[lev].append(var_n[bi].mean(axis=1) / (lr[lev][bi] ** 2).mean(axis=1))
        mse_ci = {}
        for lev in LEVELS:
            kb = np.concatenate(kbs[lev])
            mse_ci[lev] = dict(k_eq_mse=k_eq_mse(var_n, lr[lev]), lo_mse=np.quantile(kb, 0.025),
                               hi_mse=np.quantile(kb, 0.975))

        def stats(idx):
            wm = widths(err[idx])
            out = {"Monitoring only": k_eq(wm, PR.TARGET)}
            for lev in LEVELS:
                out[lev] = k_eq(wm, PR.spread(lr[lev][idx]))
            return out

        point = stats(np.arange(n))
        boot = pd.DataFrame([stats(rng.integers(0, n, n)) for _ in range(NBOOT)])
        for m in ["Monitoring only", *LEVELS]:
            b = boot[m].replace([np.inf], np.nan)
            below1 = boot[m].isna().mean()          # prior wider than one event (k_eq < 1)
            rows.append(dict(pollutant=p, method=m, sites=n, k_eq=point[m],
                             lo=np.nanquantile(b, 0.025) if b.notna().any() else np.nan,
                             hi=np.nanquantile(b, 0.975) if b.notna().any() else np.nan,
                             share_below_1=below1,
                             **mse_ci.get(m, dict(k_eq_mse=np.nan, lo_mse=np.nan, hi_mse=np.nan))))
        print(p, n, "sites done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(G.OUT / "part1_prior_equivalent_events_ci.csv", index=False)
    r["txt"] = r.apply(lambda z: ("<1" if not np.isfinite(z.k_eq) else f"{z.k_eq:.1f}") +
                       (f" [{z.lo:.1f}, {z.hi:.1f}]" if np.isfinite(z.lo) else "") +
                       (f" ({100 * z.share_below_1:.0f}% <1)" if z.share_below_1 > 0 else ""), axis=1)
    print(r.pivot(index="method", columns="pollutant", values="txt").loc[["Monitoring only", *LEVELS],
                                                                         list(C.POLS)].to_string())
    r["txt"] = r.apply(lambda z: f"{z.k_eq_mse:.1f} [{z.lo_mse:.1f}, {z.hi_mse:.1f}]", axis=1)
    print()
    print("worth in monitored events, closed form (k_eq_mse; Methods, equation (5)), 95% interval from",
          NBOOT_MSE, "site resamples")
    print(r.pivot(index="method", columns="pollutant", values="txt").loc[LEVELS, list(C.POLS)].to_string())


if __name__ == "__main__":
    main()
