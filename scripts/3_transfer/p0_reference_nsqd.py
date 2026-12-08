"""NSQD reference prior error variances P0_ref (noise-corrected), used to set the prior variance in the new regions.

For each pollutant and each NSQD prior of part3_generalization.py, over the evaluated sites of the NSQD analysis (at
least part2_full_record.MIN_EVENTS = 20 events), the sites over which R is averaged and the NSQD P0 is computed:
  P0_ref = mean of (prediction - observed ln SMC)^2 - mean(R / n_events),  floored at 1e-3
with R = within-site variance of ln EMC averaged over these sites (part2_full_record_summary.csv). The predictions
themselves come from models fitted on all sites with at least the minimum number of events (part3_generalization.py).
P0_ref_threshold_sites: the same over all those sites (the earlier definition), used only by
part3_local_sites_crossover.py (Supplementary Fig. 11).
Priors used in the new regions (src/part3_transfer.py):
  National mean (new state), Regional model (new state)   state held out: P0 of prior 1 and of prior 2 (the model with
                                                          the 16 regional variables) without other local sites
  State mean, Regional model (monitored)                  site held out, so that the other sites of the same state
                                                          act as other local sites: the NSQD values towards which the
                                                          P0 of the mean of other local sites and of retrained prior 2
                                                          are shrunk (strict_prior)
'Background (new state)' and 'Background (monitored)', the model with all variables, are kept for reference.
Inputs: <OUTPUT_ROOT>/part3_generalization/part3_site_predictions.csv, <OUTPUT_ROOT>/part2_full_record/
part2_full_record_summary.csv. Output: <OUTPUT_ROOT>/part3_generalization/p0_reference_nsqd.csv.
(The archived p0_reference_nsqd.csv was written by this code, run inline, before the two regional-model rows were
added.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import part2_full_record as P2                                   # noqa: E402  MIN_EVENTS of the evaluated sites

PRIORS = ["National mean (new state)", "Background (new state)", "State mean", "Background (monitored)",
          "Regional model (new state)", "Regional model (monitored)"]


def main():
    s = pd.read_csv(config.P3_DIR / "part3_site_predictions.csv")
    R = pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv").groupby("pollutant").R.first()
    rows = []
    def p0(g, col, r):
        return max(np.mean((g[col] - g.obs) ** 2) - (r / g.n_events).mean(), 1e-3)

    for p, g in s.groupby("pollutant"):
        ev = g[g.n_events >= P2.MIN_EVENTS]
        for col in PRIORS:
            rows.append(dict(pollutant=p, prior=col, P0_ref=p0(ev, col, R[p]), P0_ref_threshold_sites=p0(g, col, R[p])))
    t = pd.DataFrame(rows)
    t.to_csv(config.P3_DIR / "p0_reference_nsqd.csv", index=False)
    print(t.pivot(index="prior", columns="pollutant", values="P0_ref").round(3))


if __name__ == "__main__":
    main()
