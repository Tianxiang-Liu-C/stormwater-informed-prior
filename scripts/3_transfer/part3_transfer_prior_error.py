"""Prior error at the target sites of the new regions, before any event is monitored (earlier
transfer analysis, not in the paper); step 16c of the release (README).

For prior 2 without local data, prior 1 (NSQD national mean), prior 2 retrained with other local sites and the mean
of other local sites (target site held out; part3_transfer_priors.py), with e = prior - observed ln SMC over the
target sites: RMSE, RMSE less the mean sampling variance of the references (rmse_nc), bias, median and geometric-mean
ratio prior / observed SMC (exp of the median and mean of e) and the 5% and 95% quantiles of the ratio. Further rows
(column rmse) give the variances given to the filter for prior 2: P0 as an SD (NSQD 'Regional model (new state)'
without local data; mean over targets of the shrunk P0 of the retrained prior) and R as a variance (the NSQD R without
local data; mean over targets of the R of the retrained prior); and the realized R, the mean within-site variance of
ln EMC over the region's sites.
Output: <OUTPUT_ROOT>/part3_generalization/prior_err_abroad.csv.
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import part3_events_by_method as E                               # noqa: E402
import part3_transfer as T                                       # noqa: E402


def main():
    pri = pickle.loads(T.PRIORS_FILE.read_bytes())
    regions = [ds for ds in T.REGIONS if (ds, T.REGIONS[ds][0]) in pri]
    p0ref = pd.read_csv(E.OUT / "p0_reference_nsqd.csv").set_index(["pollutant", "prior"]).P0_ref
    R_nsqd = T.nsqd_R()
    evs = E.event_tables(tuple(regions))
    rows = []
    for ds in regions:
        for p in T.REGIONS[ds]:
            c = T.Region.load(pri[(ds, p)], evs[ds], p)
            n = len(c.y)
            noise = np.mean(c.s2 / c.nev)
            mu_rt, rs_rt, ps_rt = T.strict_prior(c, T.retrained, "Regional model (monitored)", p0ref, p)
            mus = {"US prior, no local data": c.us, "NSQD national mean": np.full(n, c.nat), "Retrained": mu_rt,
                   "Local mean": np.array([T.local_mean(c, frozenset({c.unit[i]}))[i] for i in range(n)])}
            for a, mu in mus.items():
                e = mu - c.y
                rows.append(dict(dataset=ds, pollutant=p, prior=a, sites=n, units=len(c.clusters),
                                 rmse=np.sqrt(np.mean(e ** 2)), rmse_nc=np.sqrt(max(np.mean(e ** 2) - noise, 1e-6)),
                                 bias=np.mean(e), med_ratio=np.exp(np.median(e)), gm_ratio=np.exp(np.mean(e)),
                                 q05=np.exp(np.quantile(e, 0.05)), q95=np.exp(np.quantile(e, 0.95))))
            rows.append(dict(dataset=ds, pollutant=p, prior="P0 used: US no local (state held out)",
                             rmse=np.sqrt(p0ref[(p, "Regional model (new state)")])))
            rows.append(dict(dataset=ds, pollutant=p, prior="P0 used: retrained (mean over targets)",
                             rmse=np.sqrt(np.mean(np.array(ps_rt)))))
            rows.append(dict(dataset=ds, pollutant=p, prior="R used: US no local (NSQD)", rmse=float(R_nsqd[p])))
            rows.append(dict(dataset=ds, pollutant=p, prior="R used: retrained (mean over targets)",
                             rmse=float(np.mean(rs_rt))))
            rows.append(dict(dataset=ds, pollutant=p, prior="R (mean within-site var ln EMC)", rmse=np.mean(c.s2)))
    r = pd.DataFrame(rows)
    r.to_csv(E.OUT / "prior_err_abroad.csv", index=False)
    print("saved", E.OUT / "prior_err_abroad.csv")
    pd.set_option("display.width", 200)
    print(r[r.sites.notna()].pivot_table(index="prior", columns=["dataset", "pollutant"], values="med_ratio",
                                         sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
