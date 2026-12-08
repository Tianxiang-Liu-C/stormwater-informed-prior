"""Site-bootstrap 95% intervals for every row of Supplementary Table 4: events needed with monitoring only, and for
each prior its worth (k_eq = R/P0), events saved and events saved / worth.

Same design as part2_full_record.py (sites with >= MIN_EVENTS events; B = 1000 draws of k = 1..KMAX events per site,
generated with the same seed and order, so the point estimates equal part2_full_record_summary.csv). In each of NBOOT
resamples the evaluated sites are drawn with replacement (each drawn copy counts as a site, as in
part2_prior_worth_ci.py); R_i and P0_i are recomputed leave-one-site-out over the resampled sites, the Kalman estimates
are recomputed with them, and the events needed (precision.spread pooled over sites and draws, log-k interpolated;
0 when the prior alone meets the target) are found again. Each site keeps its event draws. Intervals: 2.5% and 97.5%
quantiles over resamples; the ratio events saved / worth only over resamples where the prior alone does not meet the
target (their number is reported).
Output: <OUTPUT_ROOT>/part2_full_record/part2_saved_ci.csv (Supplementary Table 4).
Usage: python scripts/2_monitoring/part2_saved_ci.py [--jobs=6]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from joblib import Parallel, delayed                             # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import precision as PR                                           # noqa: E402
from part2_full_record import PRIORS, MIN_EVENTS, OUT, KMAX, B, SEED, first_k   # noqa: E402

NBOOT, BOOT_SEED = 1000, 20261130
JOBS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--jobs=")), 6))
KS = np.arange(1, KMAX + 1)


def inputs():
    """Per pollutant, the site arrays of part2_full_record.py, with the event draws made in the same order."""
    rng = np.random.default_rng(SEED)
    oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    out = {}
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        s2 = lc.var(ddof=1)
        ev = oof[oof.pollutant.eq(p) & oof.n_events.ge(MIN_EVENTS)].reset_index(drop=True)
        ybar = np.empty((len(ev), B, KMAX))
        for i, s in enumerate(ev.site):
            v = lc.get_group(s).to_numpy(float)
            ybar[i] = np.cumsum(v[rng.integers(0, len(v), size=(B, KMAX))], axis=1) / KS
        out[p] = dict(ybar=ybar, ref=ev.obs.to_numpy(float), s2=s2.reindex(ev.site).to_numpy(float),
                      inv_n=1 / ev.n_events.to_numpy(float),
                      mu0={a: ev[c].to_numpy(float) for a, c in PRIORS.items()})
    return out


def one(d, idx):
    """Events needed (monitoring only and each prior) and worth for the sites idx (with repeats)."""
    ybar, ref, s2, inv_n = d["ybar"][idx], d["ref"][idx], d["s2"][idx], d["inv_n"][idx]
    N = len(idx)
    Ri = (s2.sum() - s2) / (N - 1)
    noise = Ri * (inv_n.sum() - inv_n) / (N - 1)
    dev = ybar - ref[:, None, None]
    res = {"Monitoring only": first_k(PR.spread(dev.reshape(-1, KMAX), axis=0))[1]}
    for a in PRIORS:
        mu0 = d["mu0"][a][idx]
        e2 = (mu0 - ref) ** 2
        P0 = np.maximum((e2.sum() - e2) / (N - 1) - noise, 1e-3)
        res[a + " worth"] = float(np.mean(Ri / P0))
        if PR.spread(mu0 - ref) < PR.TARGET:                             # the prior alone meets the target
            res[a] = 0.0
            continue
        w = KS * P0[:, None] / (Ri[:, None] + KS * P0[:, None])          # sites x k
        lr = (mu0 - ref)[:, None, None] + w[:, None, :] * (ybar - mu0[:, None, None])   # estimate - reference
        res[a] = first_k(PR.spread(lr.reshape(-1, KMAX), axis=0))[1]
    return res


def run(p, d):
    N = len(d["ref"])
    point = one(d, np.arange(N))
    rng = np.random.default_rng([BOOT_SEED, list(C.POLS).index(p)])
    boot = pd.DataFrame([one(d, rng.integers(0, N, N)) for _ in range(NBOOT)])
    return p, N, point, boot


def main():
    data = inputs()
    summ = pd.read_csv(OUT / "part2_full_record_summary.csv").set_index(["pollutant", "approach"])
    res = Parallel(n_jobs=JOBS)(delayed(run)(p, d) for p, d in data.items())
    rows = []
    for p, N, point, boot in res:
        for a in ["Monitoring only", *PRIORS]:                           # point estimates must match the main run
            assert np.isclose(point[a], summ.at[(p, a), "k_needed_interp"], rtol=1e-9), (p, a, point[a])
            if a in PRIORS:
                assert np.isclose(point[a + " worth"], summ.at[(p, a), "k0"], rtol=1e-9), (p, a)
        q = lambda s: (float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975)))   # noqa: E731
        lo, hi = q(boot["Monitoring only"])
        rows.append(dict(pollutant=p, approach="Monitoring only", quantity="events needed", sites=N,
                         point=point["Monitoring only"], lo=lo, hi=hi, n=NBOOT, n_inf=int(np.isinf(boot["Monitoring only"]).sum())))
        for a in PRIORS:
            saved = boot["Monitoring only"] - boot[a]
            ok = boot[a] > 0
            ratio = saved[ok] / boot.loc[ok, a + " worth"]
            ps = point["Monitoring only"] - point[a]
            for qty, pt, s in (("worth", point[a + " worth"], boot[a + " worth"]), ("events needed", point[a], boot[a]),
                               ("events saved", ps, saved),
                               ("events saved / worth", ps / point[a + " worth"] if point[a] > 0 else np.nan, ratio)):
                lo, hi = q(s) if len(s) else (np.nan, np.nan)
                rows.append(dict(pollutant=p, approach=a, quantity=qty, sites=N, point=pt, lo=lo, hi=hi, n=len(s),
                                 n_inf=int(np.isinf(s).sum())))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "part2_saved_ci.csv", index=False)
    r["txt"] = r.apply(lambda z: f"{z.point:.2f} [{z.lo:.2f}, {z.hi:.2f}] n={z.n}", axis=1)
    print(r.pivot_table(index=["approach", "quantity"], columns="pollutant", values="txt", aggfunc="first",
                        sort=False)[list(C.POLS)].to_string())


if __name__ == "__main__":
    main()
