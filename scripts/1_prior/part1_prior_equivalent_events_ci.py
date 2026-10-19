"""Site-bootstrap 95% intervals for the equivalent events of each prior (full-record benchmark, as
part1_prior_equivalent_events.py). Per site, B_DRAW draws of k events (k = 1..KMAX, with replacement) give the
monitoring-only errors; the prior error is ln(prediction / full-record SMC). In each of NBOOT replicates the sites are
resampled with replacement, both widths (90% interval of the ratio) are recomputed from the resampled sites only, and
k_eq (and the monitoring-only k to width 1.0) is re-derived with the same log-k interpolation.
Output: <OUTPUT_ROOT>/geo_smc/part1_prior_equivalent_events_ci.csv (Supplementary Table 3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
from part1_prior_equivalent_events import k_eq, LEVELS, MIN_EVENTS   # noqa: E402

KMAX, B_DRAW, NBOOT, SEED = 30, 200, 500, 7


def widths(errs):
    """errs: sites x draws x k (ln error) -> width per k of the pooled ratio."""
    e = np.exp(errs.reshape(-1, errs.shape[-1]))
    q = np.quantile(e, [0.05, 0.95], axis=0)
    return q[1] - q[0]


def main():
    rng = np.random.default_rng(SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    rows = []
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        t = oof[oof.pollutant.eq(p) & oof.n_events.ge(MIN_EVENTS)].reset_index(drop=True)
        n = len(t)
        err = np.empty((n, B_DRAW, KMAX))
        for i, s in enumerate(t.site):
            v = lc.get_group(s).to_numpy(float)
            err[i] = np.cumsum(v[rng.integers(0, len(v), (B_DRAW, KMAX))], axis=1) / np.arange(1, KMAX + 1) - v.mean()
        lr = {lev: (t[lev] - t.obs).to_numpy(float) for lev in LEVELS}

        def stats(idx):
            wm = widths(err[idx])
            out = {"Monitoring only": k_eq(wm, 1.0)}
            for lev in LEVELS:
                q = np.quantile(np.exp(lr[lev][idx]), [0.05, 0.95])
                out[lev] = k_eq(wm, q[1] - q[0])
            return out

        point = stats(np.arange(n))
        boot = pd.DataFrame([stats(rng.integers(0, n, n)) for _ in range(NBOOT)])
        for m in ["Monitoring only", *LEVELS]:
            b = boot[m].replace([np.inf], np.nan)
            below1 = boot[m].isna().mean()          # prior wider than one event (k_eq < 1)
            rows.append(dict(pollutant=p, method=m, sites=n, k_eq=point[m],
                             lo=np.nanquantile(b, 0.025) if b.notna().any() else np.nan,
                             hi=np.nanquantile(b, 0.975) if b.notna().any() else np.nan,
                             share_below_1=below1))
        print(p, n, "sites done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(G.OUT / "part1_prior_equivalent_events_ci.csv", index=False)
    r["txt"] = r.apply(lambda z: ("<1" if not np.isfinite(z.k_eq) else f"{z.k_eq:.1f}") +
                       (f" [{z.lo:.1f}, {z.hi:.1f}]" if np.isfinite(z.lo) else "") +
                       (f" ({100 * z.share_below_1:.0f}% <1)" if z.share_below_1 > 0 else ""), axis=1)
    print(r.pivot(index="method", columns="pollutant", values="txt").loc[["Monitoring only", *LEVELS],
                                                                         list(C.POLS)].to_string())


if __name__ == "__main__":
    main()
