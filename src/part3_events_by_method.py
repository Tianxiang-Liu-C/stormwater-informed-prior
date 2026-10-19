"""Shared settings of the event-assimilation analyses in the new regions, the events-needed rule and the event tables.

Import-only: trimmed from the authors' part3_events_by_method.py to the parts the release scripts use.
  B, KMAX, SEED   draws of k events per site (with replacement), largest k, random seed
  NU              shrinkage of the prior variance towards its NSQD value, P0 = lam P0_local + (1 - lam) P0_ref with
                  lam = m / (m + NU) (m = other local units; part3_transfer.strict_prior)
  OUT             folder with the inputs and outputs of the new-region analyses (config.P3_DIR)
  needed          events needed to reach the target precision from a curve of 90% interval widths
  event_tables    ln EMC of every event at the new-region sites (Netherlands, Melbourne)
Kalman (Q = 0) on ln EMC: R = pooled within-site variance of ln EMC and P0 = prior error variance
(mean (mu0 - ref)^2 - mean R/n), both estimated on the OTHER local units only (Dutch city / Melbourne site).
Reference = mean ln EMC of all events at the site. Criterion: pooled 90% interval of estimate / reference narrower
than 1.0 (see needed()).
"""
import numpy as np
import pandas as pd

import config

B, KMAX, SEED, NU = 1000, 40, 777, 16
OUT = config.P3_DIR


def needed(width, prior_err=None):
    """Events needed = first k (k = 0 is the prior alone) from which the 90% interval stays below 1.0 for every
    larger k; log-k interpolated. Same as part2_full_record.py when the width falls monotonically (all Figure 3
    curves do); here a prior that meets the target alone but is outweighted by the first noisy events (P0 shrunk
    towards the larger NSQD error) is counted from where the interval is back below the target."""
    width = np.asarray(width, float)
    ks = np.arange(1, len(width) + 1)
    over = np.flatnonzero(width >= 1.0)
    if not len(over):
        if prior_err is not None and len(prior_err) > 1:
            q0 = np.exp(np.quantile(np.asarray(prior_err, float), [0.05, 0.95]))
            if q0[1] - q0[0] < 1.0:
                return 0.0
        return 1.0
    j = over[-1] + 1
    if j >= len(width):
        return np.inf
    return float(np.exp(np.interp(1.0, [width[j], width[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])))


def event_tables(datasets=("Netherlands", "Melbourne")):
    """{dataset: DataFrame(site, pollutant, ln)} for the requested datasets only (so that the Netherlands analyses run
    without the Melbourne event data, which are available on request)."""
    out = {}
    if "Netherlands" in datasets:
        import calibrate_nl_local as N
        out["Netherlands"] = N.events().rename(columns={"loc": "site"})[["site", "pollutant", "ln"]]
    if "Melbourne" in datasets:
        m = pd.read_csv(config.MELB_DIR / "melbourne_events.csv")
        out["Melbourne"] = pd.concat([m[(m[f"{p}_n"] >= 3) & (m[f"{p}_emc"] > 0)].assign(
            pollutant=p, ln=lambda t: np.log(t[f"{p}_emc"]))[["site", "pollutant", "ln"]] for p in ("TSS", "TN", "TP")])
    return out
