"""Events needed in the new regions with monitoring only and with each prior, in the earlier transfer analysis (not
in the paper; its outputs feed step 17, whose transfer_five_approaches.csv is read by the new-region analysis, step
28); step 16b of the release (README).

Each target site is held out in turn (part3_transfer_priors.py). Priors, within-site variance R and prior variance P0:
  No local data      prior 2 without local data; R from the NSQD; P0 = NSQD 'Regional model (new state)' (the model
                     with the 16 regional variables, US states held out)
  National mean      prior 1, the NSQD national mean; R from the NSQD; P0 = NSQD 'National mean (new state)'
  Retraining only    prior 2 retrained with the other local sites; R = mean of the other local sites; P0 from the
                     other local sites, shrunk towards NSQD 'Regional model (monitored)' (part3_transfer.strict_prior)
  Local mean         mean of other local sites; R = mean of the other local sites; P0 from the other local sites,
                     shrunk towards NSQD 'State mean'
As in the NSQD (part2_full_record.py), k = 1..30 events are drawn with replacement at every site (1,000 draws per k,
one run with seed part3_events_by_method.SEED) and combined with each prior by the Kalman filter (Q = 0); the events
needed follow from the target precision, 90% of the pooled estimates within a factor of 1.62 of the observed SMC
(part3_events_by_method.needed). 95%
intervals: 500 paired cluster-bootstrap resamples over the same draws (Dutch cities, Melbourne sites; the same
resample for all approaches).
Outputs (<OUTPUT_ROOT>/part3_generalization):
  transfer_five_approaches_seeds_boots.pkl   events needed ('ks': one value per region, pollutant and approach, in a
                                             list), events needed in each resample ('boots') and the numbers of sites
                                             and clusters ('meta'); read by plot_si_transfer_five_approaches.py (step 17)
  fig4_transfer_events.csv                   earlier Fig. 4 design (plot_fig4_transfer_events.py; not in the paper): events needed and the 95% interval of the 500 resamples, for
                                             monitoring only, prior 2 without local data and prior 2 retrained with
                                             other local sites
Printed: the share of events saved (100 (k_mon - k) / k_mon) per combination and its median.
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import part3_events_by_method as E                               # noqa: E402
import part3_transfer as T                                       # noqa: E402

FIG4 = {"Monitoring only": "Monitoring only", "No local data": "Site information, no local data",
        "Retraining only": "Site information, retrained with other local sites"}


def interval(b, finite):
    """95% interval of the bootstrap events needed. The authors' scripts dropped non-finite values for monitoring
    only and prior 2 without local data and used nanquantile for the retrained prior; the values are the same
    whenever all resamples reach the target within 30 events, as they do here."""
    b = np.asarray(b, float)
    if finite:
        b = b[np.isfinite(b)]
        return np.quantile(b, 0.025), np.quantile(b, 0.975)
    return np.nanquantile(b, 0.025), np.nanquantile(b, 0.975)


def main():
    pri = pickle.loads(T.PRIORS_FILE.read_bytes())
    regions = [ds for ds in T.REGIONS if (ds, T.REGIONS[ds][0]) in pri]
    p0ref = pd.read_csv(E.OUT / "p0_reference_nsqd.csv").set_index(["pollutant", "prior"]).P0_ref
    R_nsqd = T.nsqd_R()
    evs = E.event_tables(tuple(regions))
    # priors and their variances do not depend on the event draws
    reg, priors = {}, {}
    for ds in regions:
        for p in T.REGIONS[ds]:
            c = T.Region.load(pri[(ds, p)], evs[ds], p)
            n = len(c.y)
            reg[(ds, p)] = c
            priors[(ds, p)] = {
                "No local data": T.fixed_prior(c, c.us, p0ref[(p, "Regional model (new state)")], R_nsqd[p]),
                "Retraining only": T.strict_prior(c, T.retrained, "Regional model (monitored)", p0ref, p),
                "Local mean": T.strict_prior(c, T.local_mean, "State mean", p0ref, p),
                "National mean": T.fixed_prior(c, np.full(n, c.nat), p0ref[(p, "National mean (new state)")],
                                               R_nsqd[p])}
    ks, boots, meta = {}, {}, {}
    brng = np.random.default_rng(T.BSEED)            # the Netherlands come first in both random streams
    for ds in regions:
        rng = np.random.default_rng(E.SEED)
        for p in T.REGIONS[ds]:
            c = reg[(ds, p)]
            n = len(c.y)
            draws = T.draw_events(c, rng)
            arrs = {"Monitoring only": [draws[i] - c.y[i] for i in range(n)]}
            e0 = {"Monitoring only": None}
            for a, pr in priors[(ds, p)].items():
                arrs[a] = T.update(c, pr, draws)
                e0[a] = pr[0] - c.y
            nc = len(c.clusters)
            site_c = np.array([c.clusters.index(u) for u in c.cluster])
            meta[(ds, p)] = dict(sites=n, units=nc)          # units = bootstrap clusters (Dutch cities, Melbourne sites)
            for a in T.APPROACHES:
                ks[(ds, p, a)] = [T.needed_from(arrs[a], e0[a], np.ones(n, int))]
            for _ in range(T.NB):
                mult = np.bincount(brng.integers(0, nc, nc), minlength=nc)[site_c]
                for a in T.APPROACHES:
                    boots.setdefault((ds, p, a), []).append(T.needed_from(arrs[a], e0[a], mult))
            print(ds, p, "done", flush=True)
    assert all(np.isfinite(v).all() for d in (ks, boots) for v in d.values()), "target not reached within KMAX events"
    out = E.OUT / "transfer_five_approaches_seeds_boots.pkl"
    out.write_bytes(pickle.dumps(dict(ks=ks, boots=boots, meta=meta)))
    print("saved", out)
    combos = [(ds, p) for ds in regions for p in T.REGIONS[ds]]
    rows = []
    for ds, p in combos:
        for a in ("Monitoring only", "No local data"):
            lo, hi = interval(boots[(ds, p, a)], finite=True)
            rows.append(dict(dataset=ds, pollutant=p, approach=FIG4[a], k=np.mean(ks[(ds, p, a)]), lo=lo, hi=hi,
                             **meta[(ds, p)]))
    for ds, p in combos:
        lo, hi = interval(boots[(ds, p, "Retraining only")], finite=False)
        rows.append(dict(dataset=ds, pollutant=p, approach=FIG4["Retraining only"],
                         k=np.mean(ks[(ds, p, "Retraining only")]), lo=lo, hi=hi, **meta[(ds, p)]))
    f = pd.DataFrame(rows)
    f.to_csv(E.OUT / "fig4_transfer_events.csv", index=False)
    print("saved", E.OUT / "fig4_transfer_events.csv")
    k = {key: np.mean(v) for key, v in ks.items()}
    for a in T.APPROACHES[1:]:
        share = np.array([100 * (k[(ds, p, "Monitoring only")] - k[(ds, p, a)]) / k[(ds, p, "Monitoring only")]
                          for ds, p in combos])
        print(f"{a:16s} fewer events than monitoring only in {(share > 0).sum()} of {len(combos)} combinations; "
              f"median share saved {np.median(share):.1f}%")
    pd.set_option("display.width", 200)
    print(f.pivot_table(index="approach", columns=["dataset", "pollutant"], values="k", sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
