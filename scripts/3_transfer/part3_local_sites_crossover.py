"""How many local units does the mean of local sites need to match the US model updated with local data?
(Earlier analysis, not in the paper.)

For every target site, n other local units (Dutch cities) are drawn at random (up to NSUB subsets, all subsets when
fewer), never including the target's own unit, and three priors for the target's ln SMC are compared with its
full-record mean ln EMC:
  US model          background-only US model ('Model: Context'), no local data (same for every n)
  US model updated  mu_s + b_hat: the regional bias b of the US model estimated from the n units' sites by precision
                    weighting (b ~ N(0, tau2), site deviation su2, local site error R/n_t); with n = 0 it is the
                    US model
  Local mean        unweighted mean ln SMC of the n units' sites (n >= 1)
su2 = NSQD 'Background (monitored)' P0; tau2 = C * (NSQD 'Background (new state)' P0 - su2), C = 4 for the Netherlands
(both over all NSQD sites with at least the minimum number of events: P0_ref_threshold_sites of p0_reference_nsqd.csv)
(another continent). R = pooled within-site variance of ln EMC of all other units.
Crossover = first n from which the local mean is at least as accurate as the better of the two US-based priors.
Error = RMSE of ln SMC over target sites (subsets averaged within a site); 95% interval from resampling target units.
Background-only inputs throughout (the target's co-pollutant SMCs are not used). Melbourne (3-6 sites) is left out.
Outputs (<OUTPUT_ROOT>/part3_generalization): part3_local_sites_crossover.csv, part3_local_sites_crossover_summary.csv."""
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import part3_events_by_method as E                               # noqa: E402

NSUB, NBOOT, SEED = 200, 2000, 2026
C_FAR = {"Netherlands": 4.0}
FILES = {"Netherlands": "part3_initial_smc_nl_city_sites.csv"}
SCHEMES = ("US model", "US model updated", "Local mean")


def subsets(units, n, rng):
    allc = list(combinations(units, n))
    if len(allc) <= NSUB:
        return allc
    return [tuple(rng.choice(units, n, replace=False)) for _ in range(NSUB)]


def main():
    rng = np.random.default_rng(SEED)
    p0ref = pd.read_csv(E.OUT / "p0_reference_nsqd.csv").set_index(["pollutant", "prior"]).P0_ref_threshold_sites
    evs = E.event_tables(tuple(FILES))
    rows, summ = [], []
    for ds, f in FILES.items():
        P = pd.read_csv(E.OUT / f)
        Ev = evs[ds]
        for p in sorted(P.pollutant.unique()):
            g = P[(P.pollutant == p) & (P.method == "Model: Context")].set_index("site")
            ev = {s: Ev[(Ev.pollutant == p) & (Ev.site == s)].ln.to_numpy() for s in g.index}
            sites = [s for s in g.index if len(ev[s]) >= 3]
            unit = g.city.to_dict() if ds == "Netherlands" else {s: s for s in sites}
            units = sorted({unit[s] for s in sites})
            by_unit = {u: [s for s in sites if unit[s] == u] for u in units}
            ref = {s: ev[s].mean() for s in sites}
            s2 = {s: ev[s].var(ddof=1) for s in sites}
            mu = g.pred.to_dict()
            su2 = p0ref[(p, "Background (monitored)")]
            tau2 = C_FAR[ds] * max(p0ref[(p, "Background (new state)")] - su2, 1e-3)
            sq = {}                                    # (scheme, n) -> {target unit: [mean squared error per site]}
            for u in units:
                other = [v for v in units if v != u]
                R = np.mean([s2[t] for v in other for t in by_unit[v]])
                for n in range(len(other) + 1):
                    acc = {a: {s: [] for s in by_unit[u]} for a in SCHEMES}
                    for sub in subsets(other, n, rng):
                        loc = [t for v in sub for t in by_unit[v]]
                        prec = 1 / tau2 + sum(1 / (su2 + R / len(ev[t])) for t in loc)
                        bhat = sum((ref[t] - mu[t]) / (su2 + R / len(ev[t])) for t in loc) / prec
                        lm = np.mean([ref[t] for t in loc]) if loc else np.nan
                        for s in by_unit[u]:
                            acc["US model"][s].append((mu[s] - ref[s]) ** 2)
                            acc["US model updated"][s].append((mu[s] + bhat - ref[s]) ** 2)
                            acc["Local mean"][s].append((lm - ref[s]) ** 2)
                    for a in SCHEMES:
                        sq.setdefault((a, n), {})[u] = [np.mean(v) for v in acc[a].values()]
            nmax = len(units) - 1
            for (a, n), per in sq.items():
                if a == "Local mean" and n == 0:
                    continue
                us = [u for u in units if u in per and n <= len(units) - 1]
                allsq = np.concatenate([per[u] for u in us])
                boot = []
                for _ in range(NBOOT):
                    pick = rng.choice(len(us), len(us), replace=True)
                    boot.append(np.sqrt(np.mean(np.concatenate([per[us[i]] for i in pick]))))
                rows.append(dict(dataset=ds, pollutant=p, n_local=n, scheme=a, rmse=np.sqrt(np.mean(allsq)),
                                 lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975), units=len(units),
                                 sites=len(sites)))
            # first n from which the local mean is at least as accurate as the better US-based prior (and stays so)
            rm = lambda a, n: np.sqrt(np.mean(np.concatenate(list(sq[(a, n)].values()))))
            d = {n: rm("Local mean", n) - min(rm("US model", n), rm("US model updated", n)) for n in range(1, nmax + 1)}
            better = [n for n in d if all(d[m] <= 0 for m in range(n, nmax + 1))]
            summ.append(dict(dataset=ds, pollutant=p, units=len(units), sites=len(sites), su2=su2, tau2=tau2,
                             crossover_n=min(better) if better else np.nan,
                             rmse_us=np.sqrt(np.mean(np.concatenate(list(sq[("US model", 0)].values())))),
                             rmse_updated_all=np.sqrt(np.mean(np.concatenate(list(sq[("US model updated", nmax)].values())))),
                             rmse_lm_all=np.sqrt(np.mean(np.concatenate(list(sq[("Local mean", nmax)].values()))))))
            print(ds, p, len(units), "units", flush=True)
    r = pd.DataFrame(rows).sort_values(["dataset", "pollutant", "scheme", "n_local"])
    s = pd.DataFrame(summ)
    r.to_csv(E.OUT / "part3_local_sites_crossover.csv", index=False)
    s.to_csv(E.OUT / "part3_local_sites_crossover_summary.csv", index=False)
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
