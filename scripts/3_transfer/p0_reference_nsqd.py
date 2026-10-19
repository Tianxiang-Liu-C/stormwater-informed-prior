"""NSQD reference prior error variances P0_ref (noise-corrected), used to set the prior variance in the new regions.

For each pollutant and each NSQD prior of part3_generalization.py:
  P0_ref = mean over threshold sites of (prediction - observed ln SMC)^2 - mean(R / n_events),  floored at 1e-3
with R = pooled within-site variance of ln EMC of the full-record benchmark (part2_full_record_summary.csv).
Priors: 'National mean (new state)' and 'Background (new state)' (state held out: a site far from the training
data), 'State mean' (mean of other local sites) and 'Background (monitored)' (site held out in a monitored region).
In the new regions, a prior's variance is shrunk towards its P0_ref when few local units are available
(src/part3_transfer.py, strict_prior).
Inputs: <OUTPUT_ROOT>/part3_generalization/part3_site_predictions.csv, <OUTPUT_ROOT>/part2_full_record/
part2_full_record_summary.csv. Output: <OUTPUT_ROOT>/part3_generalization/p0_reference_nsqd.csv.
(The archived p0_reference_nsqd.csv was written by this code, run inline.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

PRIORS = ["National mean (new state)", "Background (new state)", "State mean", "Background (monitored)"]


def main():
    s = pd.read_csv(config.P3_DIR / "part3_site_predictions.csv")
    R = pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv").groupby("pollutant").R.first()
    rows = []
    for p, g in s.groupby("pollutant"):
        noise = (R[p] / g.n_events).mean()
        for col in PRIORS:
            rows.append(dict(pollutant=p, prior=col, P0_ref=max(np.mean((g[col] - g.obs) ** 2) - noise, 1e-3)))
    t = pd.DataFrame(rows)
    t.to_csv(config.P3_DIR / "p0_reference_nsqd.csv", index=False)
    print(t.pivot(index="prior", columns="pollutant", values="P0_ref").round(3))


if __name__ == "__main__":
    main()
