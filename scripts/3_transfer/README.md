# 3_transfer: transfer to new regions

Run in this order, after Parts 1 and 2 (step numbers as in the main README). Outputs go to
`<OUTPUT_ROOT>/part3_generalization/`.

| Step | Script | Output | Used for |
|---|---|---|---|
| 11 | `part3_generalization.py` | `part3_site_predictions.csv`, `part3_levels.csv`, `part3_distance_sites.csv` | NSQD errors of each prior at a new site and in a new state |
| 12 | `p0_reference_nsqd.py` | `p0_reference_nsqd.csv` | NSQD prior variances (`P0_ref`, over the evaluated NSQD sites with at least 20 events) used in the new regions |
| 14 | `part3_initial_smc_nl.py city` | `part3_initial_smc_nl_city.csv`, `part3_initial_smc_nl_city_sites.csv` | Dutch prior SMCs (target city held out), for Supplementary Fig. 11 and as a check of step 16a |
| 15 | `part3_local_sites_crossover.py` | `part3_local_sites_crossover.csv`, `..._summary.csv` | Supplementary Fig. 11 |
| 16a | `part3_transfer_priors.py` | `part3_transfer_priors.pkl` | priors of the target sites: prior 1 (NSQD national mean) and prior 2 without local data; prior 2 retrained with the other local sites, for every hold-out set of one and two sites |
| 16b | `part3_transfer_events.py` | `transfer_five_approaches_seeds_boots.pkl`, `fig4_transfer_events.csv` | events needed with monitoring only and with each prior (Fig. 4; Supplementary Fig. 7, Table 4; site counts of Supplementary Table 1); prints the shares of events saved given in the Results |
| 16c | `part3_transfer_prior_error.py` | `prior_err_abroad.csv` | prior error before monitoring and the prior variances used (Supplementary Figs 8, 10 and 11) |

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
777), Kalman update (Q = 0), pooled 90% interval of the estimate / observed SMC (`src/part3_events_by_method.py`,
`needed`); 95% intervals from 500 paired cluster-bootstrap resamples (Dutch cities, Melbourne sites) over the same
draws. Shared code: `src/part3_transfer.py`.

Without the Melbourne files (available on request, `data/README.md`), step 16 runs for the Netherlands only; the
Dutch results are the same as in the full run because the Netherlands come first in every random stream.
