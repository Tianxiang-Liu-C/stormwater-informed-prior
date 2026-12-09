# 3_transfer: NSQD reference errors and an earlier transfer analysis

Run in this order, after Parts 1 and 2 (step numbers as in the main README). Outputs go to
`<OUTPUT_ROOT>/part3_generalization/`.

| Step | Script | Output | Used for |
|---|---|---|---|
| 11 | `part3_generalization.py` | `part3_site_predictions.csv`, `part3_levels.csv`, `part3_distance_sites.csv` | NSQD errors of each prior at a new site and in a new state |
| 12 | `p0_reference_nsqd.py` | `p0_reference_nsqd.csv` | NSQD prior variances (`P0_ref`, over the evaluated NSQD sites with at least 20 events) used in the new regions |
| 14 | `part3_initial_smc_nl.py city` | `part3_initial_smc_nl_city.csv`, `part3_initial_smc_nl_city_sites.csv` | Dutch prior SMCs (target city held out), as a check of step 16a |
| 15 | `part3_local_sites_crossover.py` | `part3_local_sites_crossover.csv`, `..._summary.csv` | earlier analysis, not in the paper |
| 16a | `part3_transfer_priors.py` | `part3_transfer_priors.pkl` | priors of the target sites: prior 1 (NSQD national mean) and prior 2 without local data; prior 2 retrained with the other local sites, for every hold-out set of one and two sites; the pickle is also an input of the new-region analysis (step 28): the target sites, observed SMCs, US-model predictions and NSQD national level behind Fig. 4 and Supplementary Tables 5, 6 and 8 |
| 16b | `part3_transfer_events.py` | `transfer_five_approaches_seeds_boots.pkl`, `fig4_transfer_events.csv` | events needed in the earlier transfer analysis (not in the paper); step 17 turns them into `transfer_five_approaches.csv`, read by step 28 |
| 16c | `part3_transfer_prior_error.py` | `prior_err_abroad.csv` | prior error before monitoring and the prior variances used (earlier transfer analysis, not in the paper) |

`part2_p0_scaling_nsqd.py` (step 13, in `scripts/2_monitoring/`) imports the events-needed rule from
`src/part3_events_by_method.py`; run it after step 12.

## Transfer analysis (step 16)

Each site of a region is held out in turn as the target; the other local sites are all other sites of the region
(in the Netherlands including those of the same city). No data of the target site enter its prior, its prior variance
or the within-site variance `R`. Dutch cities and Melbourne sites are the clusters resampled for the 95% intervals.

| Approach (as stored) | Prior | `R` | Prior variance `P0` |
|---|---|---|---|
| `Monitoring only` | none | | |
| `National mean` | prior 1, NSQD national mean | NSQD | NSQD error with US states held out (`National mean (new state)`) |
| `No local data` | prior 2, trained on all NSQD sites with the 16 variables available in the region | NSQD | NSQD error of the same model with US states held out (`Regional model (new state)`) |
| `Retraining only` | prior 2 refitted on the NSQD sites and the other local sites (local weights x 20) | mean of the other local sites | from the other local sites (double hold-out), shrunk towards `Regional model (monitored)` |
| `Local mean` | mean ln SMC of the other local sites | mean of the other local sites | from the other local sites (double hold-out), shrunk towards `State mean` |

The NSQD values (`R` and `P0_ref`) are taken over the evaluated NSQD sites (at least 20 events), as in the NSQD
analysis.

Events needed: as in the NSQD (`part2_full_record.py`), 1,000 draws of k = 1-30 events per site in one run (seed
777), Kalman update (Q = 0), target precision of 90% of the pooled estimates within a factor of 1.62 of the observed SMC
(`src/precision.py`; `src/part3_events_by_method.py`, `needed`); 95% intervals from 500 paired cluster-bootstrap resamples (Dutch cities, Melbourne sites) over the same
draws. Shared code: `src/part3_transfer.py`.

Without the Melbourne files (available on request, `data/README.md`), step 16 runs for the Netherlands only; the
Dutch results are the same as in the full run because the Netherlands come first in every random stream.
