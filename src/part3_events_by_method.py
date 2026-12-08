"""Shared settings of the event-assimilation analyses in the new regions, the events-needed rule and the event tables.

Import-only: trimmed from the authors' part3_events_by_method.py to the parts the release scripts use.
  B, KMAX, SEED   draws of k events per site (with replacement), largest k, random seed
  NU              shrinkage of the prior variance towards its NSQD value, P0 = lam P0_local + (1 - lam) P0_ref with
                  lam = m / (m + NU) (m = number of other local sites; part3_transfer.strict_prior)
  OUT             folder with the inputs and outputs of the new-region analyses (config.P3_DIR)
  needed          events needed to reach the target precision from a curve of 90% interval widths
  event_tables    ln EMC of every event at the new-region sites (Netherlands, Melbourne)
Kalman (Q = 0) on ln EMC with the within-site variance R and the prior variance P0 set in part3_transfer.py (priors
without other local sites: both from the NSQD; with other local sites: R from the other local sites, P0 from their
errors shrunk towards the NSQD value). Reference = mean ln EMC of all events at the site. Criterion: pooled 90%
interval of estimate / reference narrower than 1.0 (see needed()). The draws are those of the NSQD analysis
(part2_full_record.py): k = 1..30 events, 1,000 draws per k, one run.
"""
import numpy as np
import pandas as pd

import config
import precision as PR

B, KMAX, SEED, NU = 1000, 30, 777, 16
OUT = config.P3_DIR


def needed(width, prior_err=None):
    """Events needed = the number of events from which the 90% interval stays below 1.0 (Methods), k = 0 being the
    prior alone; log-k interpolated. A prior that meets the target alone counts 0 only if the interval also stays
    below 1.0 as events are added; one that is outweighted by the first noisy events is counted from where the interval
    is back below the target. part2_full_record.py (first k below 1.0, 0 when the prior alone meets the target) gives
    the same NSQD results, because there every width curve falls monotonically and no prior that meets the target
    alone is pushed above it by the first events."""
    width = np.asarray(width, float)                     # spread per k (precision.spread)
    ks = np.arange(1, len(width) + 1)
    over = np.flatnonzero(width >= PR.TARGET)
    if not len(over):
        if prior_err is not None and len(prior_err) > 1:
            if PR.spread(prior_err) < PR.TARGET:
                return 0.0
        return 1.0
    j = over[-1] + 1
    if j >= len(width):
        return np.inf
    return float(np.exp(np.interp(PR.TARGET, [width[j], width[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])))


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
