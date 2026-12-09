"""95% intervals of the events saved by priors 1-3 over the six pollutants (Results, '15%, 26% and 33%; 95% intervals
12-19%, 21-30% and 27-41% from resampling sites'; Methods, 'Monitoring with priors').

Saved over the six pollutants = 100 * (1 - sum_p k_prior,p / sum_p k_monitoring-only,p). Same design as
part2_saved_ci.py (sites with >= MIN_EVENTS events, the event draws of part2_full_record.py), except that one draw of
the NSQD sites, with replacement, is applied jointly to all pollutants (a site evaluated for several pollutants is drawn
once for all of them), so the pooled share keeps the dependence between pollutants. In each of NBOOT resamples R and P0
are re-estimated leave-one-site-out over the resampled sites and the events needed are found again for monitoring only
and each prior (paired). Intervals: 2.5% and 97.5% quantiles over resamples.
Needs steps 2 and 7. Output: <OUTPUT_ROOT>/part2_full_record/part2_pooled_ci.csv.
Usage: python scripts/2_monitoring/part2_pooled_ci.py [--jobs=8]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from joblib import Parallel, delayed                             # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import precision as PR                                           # noqa: E402
from part2_full_record import PRIORS, OUT, KMAX, first_k         # noqa: E402
from part2_saved_ci import inputs                                # noqa: E402

NBOOT, BOOT_SEED = 1000, 20261207
JOBS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--jobs=")), 8))
KS = np.arange(1, KMAX + 1)
NAMES = dict(zip(PRIORS, ["Prior 1", "Prior 2", "Prior 3"]))
P = list(C.POLS)


def needed(d, idx):
    """Events needed for the sites idx (with repeats): monitoring only and each prior, R and P0 re-estimated."""
    ybar, ref, s2, inv_n = d["ybar"][idx], d["ref"][idx], d["s2"][idx], d["inv_n"][idx]
    N = len(idx)
    Ri = (s2.sum() - s2) / (N - 1)
    noise = Ri * (inv_n.sum() - inv_n) / (N - 1)
    res = {"Monitoring only": first_k(PR.spread((ybar - ref[:, None, None]).reshape(-1, KMAX), axis=0))[1]}
    for a in PRIORS:
        mu0 = d["mu0"][a][idx]
        e2 = (mu0 - ref) ** 2
        P0 = np.maximum((e2.sum() - e2) / (N - 1) - noise, 1e-3)
        if PR.spread(mu0 - ref) < PR.TARGET:
            res[NAMES[a]] = 0.0
            continue
        w = KS * P0[:, None] / (Ri[:, None] + KS * P0[:, None])
        est = (mu0 - ref)[:, None, None] + w[:, None, :] * (ybar - mu0[:, None, None])
        res[NAMES[a]] = first_k(PR.spread(est.reshape(-1, KMAX), axis=0))[1]
    return res


def pooled(k, a):
    return 100 * (1 - sum(k[f"{p}|{a}"] for p in P) / sum(k[f"{p}|Monitoring only"] for p in P))


def replicate(data, sites, b):
    rng = np.random.default_rng([BOOT_SEED, b, 0])
    units = sorted(set().union(*[set(s) for s in sites.values()]))
    cnt = np.bincount(rng.choice(len(units), len(units), replace=True), minlength=len(units))
    out = {"b": b}
    for p, d in data.items():
        pos = {s: i for i, s in enumerate(sites[p])}
        idx = np.concatenate([np.repeat(pos[u], c) for u, c in zip(units, cnt) if c and u in pos] or [np.array([], int)])
        if len(idx) < 5:
            continue
        for a, v in needed(d, idx).items():
            out[f"{p}|{a}"] = v
    return out


def main():
    data = inputs()
    oof = pd.read_csv(config.GEO_DIR / "part1_geo_smc_oof.csv", dtype={"site": str})
    from part2_full_record import MIN_EVENTS
    sites = {p: oof[oof.pollutant.eq(p) & oof.n_events.ge(MIN_EVENTS)].reset_index(drop=True).site.tolist() for p in P}
    for p in P:
        assert len(sites[p]) == len(data[p]["ref"])
    point = {f"{p}|{a}": v for p in P for a, v in needed(data[p], np.arange(len(data[p]["ref"]))).items()}
    reps = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(replicate)(data, sites, b) for b in range(NBOOT))).dropna()
    rows = []
    for a in ["Prior 1", "Prior 2", "Prior 3"]:
        s = reps.apply(lambda row: pooled(row, a), axis=1)
        rows.append(dict(prior=a, saved_pct=pooled(point, a), lo=s.quantile(0.025), hi=s.quantile(0.975), resamples=len(s),
                         mean_saved_events=np.mean([point[f"{p}|Monitoring only"] - point[f"{p}|{a}"] for p in P]),
                         mean_events_monitoring_only=np.mean([point[f"{p}|Monitoring only"] for p in P])))
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "part2_pooled_ci.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
