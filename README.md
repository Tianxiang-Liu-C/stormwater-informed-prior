# stormwater-informed-prior

Code for the manuscript *Prior knowledge reduces the storm events needed to characterize urban stormwater quality*.

A site mean concentration (SMC) of urban stormwater needs many monitored storms because event mean concentrations
(EMCs) vary widely between storms. The analysis treats a prediction of the SMC from site information as a **prior SMC**
with a stated uncertainty and updates it after each monitored storm (Kalman filter on ln EMC, no process noise) into a
**posterior SMC**. It asks how many monitored storms the prior saves, for six pollutants (TSS, TN, TP, Cu, Pb, Zn):

1. **Prior** (`scripts/1_prior`): the prior SMC at held-out sites of the US National Stormwater Quality Database
   (NSQD) from the national mean (prior 1), site information (prior 2) and site information plus co-monitored
   pollutants (prior 3); the value of each information group; the worth of each prior in monitored storms.
2. **Monitoring** (`scripts/2_monitoring`): monitored storms combined with each prior; storms needed to reach the
   target precision of McCarthy et al. (2018) (90% interval of estimated/observed SMC narrower than 1.0).
3. **Transfer** (`scripts/3_transfer`): the NSQD prior in new regions (the Netherlands; Melbourne, Australia).

## Repository layout

```
config.py                 all paths (inputs, outputs, figures, SI); environment variables override the defaults
requirements.txt          pinned Python packages
src/                      shared modules, import-only (trimmed copies of the authors' analysis modules)
scripts/1_prior/          Part 1: event threshold, prior SMC, information groups, worth of the priors
scripts/2_monitoring/     Part 2: assimilation of monitored storms
scripts/3_transfer/       Part 3: NSQD reference errors and the new regions (priors, events needed, prior error;
                          see its README)
scripts/figures/          main figures (Figs 1-4)
scripts/supplementary/    Supplementary figures and tables, and make_si.py (builds the Supplementary Information)
data/                     input tables (NSQD, Netherlands, map boundaries); data/README.md describes every column
```

Run every script from the repository root, e.g. `python scripts/1_prior/part1_mccarthy_threshold.py`. Each script
adds the repository root to `sys.path` and imports `config`, which puts `src/` and the `scripts/` folders on
`sys.path` (scripts import shared code from `src/` and from earlier scripts by module name).

## Configuration

All file locations are in `config.py`. Each can be set with an environment variable of the same name:

| variable | default | content |
|---|---|---|
| `DATA_ROOT` | `./data` | the input tables (data/README.md) |
| `NSQD_EVENTS` | `DATA_ROOT/nsqd/nsqd_events.csv` | NSQD storm events |
| `NSQD_SITE_TABLE` | `DATA_ROOT/nsqd/nsqd_site_table.csv` | NSQD sites: observed SMC and site information |
| `NSQD_FOLDS` | `DATA_ROOT/nsqd/nsqd_folds.csv` | saved site-held-out folds |
| `NSQD_COORDS` | `DATA_ROOT/nsqd/nsqd_site_coordinates.csv` | NSQD site coordinates |
| `NATURAL_EARTH` | `DATA_ROOT/natural_earth` | map boundaries |
| `NL_DIR` | `DATA_ROOT/netherlands` | Dutch (STOWA) samples and site table |
| `MELB_DIR` | `DATA_ROOT/melbourne` | Melbourne tables (on request) |
| `OUTPUT_ROOT` | `./outputs` | analysis outputs (CSV), in `mccarthy/`, `geo_smc/`, `part2_full_record/`, `part3_generalization/` |
| `FIG_DIR` | `OUTPUT_ROOT/figures` | figures (PNG, PDF) |
| `SI_DIR` | `OUTPUT_ROOT/SI` | Supplementary Information build |

Example (PowerShell): `$env:DATA_ROOT = "D:\stormwater_data"; $env:OUTPUT_ROOT = "D:\run1"; python scripts\1_prior\part1_mccarthy_threshold.py`.

## Run order

Each step reads the outputs of earlier steps from `OUTPUT_ROOT`. Runtimes: Windows 11 laptop (Intel i9-12900H,
14 cores, 16 GB), measured on the test run of this release while another computation was running.

| step | script (arguments) | main outputs | runtime |
|---|---|---|---|
| 1 | `scripts/1_prior/part1_mccarthy_threshold.py` | `mccarthy/mccarthy_threshold_sites.csv` (minimum events per pollutant) | 9 s |
| 2 | `scripts/1_prior/part1_geo_smc.py` | `geo_smc/part1_geo_smc.csv`, `part1_geo_smc_oof.csv` (site-held-out priors) | 16 s |
| 3 | `scripts/1_prior/part1_information_groups.py` | `geo_smc/part1_information_groups_64.csv` | 8 min |
| 4 | `scripts/1_prior/part1_within_group_shapley.py --jobs=N` (set `OMP_NUM_THREADS=1`) | `geo_smc/part1_within_group_shapley*.csv` | 58 min (6 workers) |
| 5 | `scripts/1_prior/part1_prior_equivalent_events.py` | `geo_smc/part1_prior_equivalent_events.csv`, `part1_monitoring_only_curves.csv` | 5 s |
| 6 | `scripts/1_prior/part1_prior_equivalent_events_ci.py` | `geo_smc/part1_prior_equivalent_events_ci.csv` | 44 s |
| 7 | `scripts/2_monitoring/part2_full_record.py` | `part2_full_record/part2_full_record_summary.csv`, `_curves.csv` | 5 s |
| 8 | `scripts/2_monitoring/part2_multipollutant.py`, then with `--national` | `part2_full_record/part2_multipollutant_summary[_national].csv`, `_curves` | 2 x 75 s |
| 9 | `scripts/2_monitoring/part2_kalman_drift.py` | `part2_full_record/part2_kalman_drift_summary.csv`, `_q.csv` | 4 s |
| 10 | `scripts/2_monitoring/part2_accuracy_crps.py` | `part2_full_record/part2_accuracy_crps_curves.csv` | 5 s |
| 11 | `scripts/3_transfer/part3_generalization.py` | `part3_generalization/part3_site_predictions.csv`, `part3_levels.csv`, `part3_distance_sites.csv` | 10 s |
| 12 | `scripts/3_transfer/p0_reference_nsqd.py` | `part3_generalization/p0_reference_nsqd.csv` | 1 s |
| 13 | `scripts/2_monitoring/part2_p0_scaling_nsqd.py` | `part2_full_record/part2_p0_scaling.csv` | 13 s |
| 14 | `scripts/3_transfer/part3_initial_smc_nl.py city` | `part3_generalization/part3_initial_smc_nl_city[_sites].csv` | 94 s |
| 15 | `scripts/3_transfer/part3_local_sites_crossover.py` | `part3_generalization/part3_local_sites_crossover[_summary].csv` | 4 s |
| 16 | `scripts/3_transfer/part3_transfer_priors.py`, then `part3_transfer_events.py`, then `part3_transfer_prior_error.py` (transfer analysis, `scripts/3_transfer/README.md`) | `part3_generalization/part3_transfer_priors.pkl`; `transfer_five_approaches_seeds_boots.pkl`, `fig4_transfer_events.csv`; `prior_err_abroad.csv` | 58 s + 3 min + 2 s |
| 17 | `scripts/supplementary/plot_si_transfer_five_approaches.py` | Supplementary Fig. 7; `part3_generalization/transfer_five_approaches.csv` | 3 s |
| 18 | `scripts/supplementary/plot_si_prior_error_new_regions.py` | Supplementary Fig. 8 | 2 s |
| 19 | `scripts/supplementary/plot_si_saving_factors_us.py` | Supplementary Fig. 9; `Fig_S16_what_sets_saving_usa_bfit_events.csv` | 2 s |
| 20 | `scripts/supplementary/plot_si_what_sets_saving.py` | Supplementary Fig. 10 | 3 s |
| 21 | `scripts/figures/plot_information_groups_rmse.py --nse` | Fig. 2 | 4 s |
| 22 | `scripts/figures/plot_fig3_prior_then_assimilation.py --nofill --cd --ticks1 --dots --shade=inside`, then `--nofill --worth` | Fig. 3; Supplementary Fig. 6 | 2 x 3 s |
| 23 | `scripts/figures/plot_fig4_transfer_events.py --two --box --plain` | Fig. 4 | 3 s |
| 24 | `scripts/supplementary/plot_within_group_bubbles.py --all` | Supplementary Fig. 12 | 4 s |
| 25 | `scripts/supplementary/make_si.py` (`--pptx` for a slide deck) | Supplementary Information in `SI_DIR` | 14 s |
| 26 | `scripts/figures/fig1_scatter_inset.py`, `fig1_curves_panel_b.py`, `fig1_curves_panel_c.py` | Fig. 1 parts in `FIG_DIR/fig1_parts` | 4 s |
| 27 | `scripts/figures/make_source_data.py` | Source data of Figs 1-4 (one Excel file per figure, one sheet per panel) in `OUTPUT_ROOT/source_data` | 2 s |

All steps except 16 run with public data. Step 16 needs the Melbourne data (available on request) for the Melbourne
results; without them it runs for the Netherlands only, with the same Dutch results. Steps 17, 18, 20, 23 and 25 draw
both regions and need the full output of step 16; `make_si.py` (step 25) needs the outputs of all earlier steps.

## Paper items and scripts

Main text

| item | drawn by | numbers from |
|---|---|---|
| Fig. 1 (framework; assembled in Visio) | `fig1_scatter_inset.py` (scatter inset, prior curve), `fig1_curves_panel_b.py`, `fig1_curves_panel_c.py` (schematic curves) | `part1_geo_smc.py`, `part2_full_record.py` |
| Fig. 2 (information groups) | `plot_information_groups_rmse.py --nse` | `part1_information_groups.py` |
| Fig. 3 (prior combined with monitoring) | `plot_fig3_prior_then_assimilation.py --nofill --cd --ticks1 --dots --shade=inside` | `part1_prior_equivalent_events.py`, `part2_full_record.py` |
| Fig. 4 (new regions) | `plot_fig4_transfer_events.py --two --box --plain` | `part3_transfer_events.py`, `part2_full_record.py` |
| Source data of Figs 1-4 | `make_source_data.py` (the values plotted in each panel) | the inputs of each figure script |

Supplementary Information (final numbering; `make_si.py` still writes the file names of the drafting order, listed
in its docstring)

| item | drawn by | numbers from |
|---|---|---|
| Supplementary Fig. 1 (site map) | `make_si.py` (`f_map`) | `part1_geo_smc.py`, NSQD event table, Natural Earth |
| Supplementary Fig. 2 (prior vs observed SMC) | `make_si.py` (`f_scatter`) | `part1_geo_smc.py` |
| Supplementary Figs 3, 4 (groups by pollutant, marginal gain) | `make_si.py` (`f_groups`) | `part1_information_groups.py` |
| Supplementary Fig. 5 (monitoring with each prior, all pollutants) | `make_si.py` (`f_assim`) | `part2_full_record.py`, `part1_prior_equivalent_events.py` |
| Supplementary Fig. 6 (worth of each prior) | `plot_fig3_prior_then_assimilation.py --nofill --worth` | `part1_prior_equivalent_events.py`, `part2_full_record.py` |
| Supplementary Fig. 7 (five approaches in the new regions) | `plot_si_transfer_five_approaches.py` | `part3_transfer_events.py` |
| Supplementary Fig. 8 (prior SMC in the new regions) | `plot_si_prior_error_new_regions.py` | `part3_transfer_prior_error.py` |
| Supplementary Fig. 9 (what sets the saving, USA) | `plot_si_saving_factors_us.py` | `part2_p0_scaling_nsqd.py` |
| Supplementary Fig. 10 (what sets the saving, new regions) | `plot_si_what_sets_saving.py` | `part3_transfer_events.py`, `part3_transfer_prior_error.py`, Supplementary Fig. 9 fit |
| Supplementary Fig. 11 (local units needed) | `make_si.py` (`f_crossover`) | `part3_local_sites_crossover.py`, `part3_transfer_prior_error.py` (prior 1 line) |
| Supplementary Fig. 12 (within-group attribution) | `plot_within_group_bubbles.py --all` | `part1_within_group_shapley.py` |
| Supplementary Fig. 13 (Kalman gain and SD) | `make_si.py` (`f_gain`) | `part2_full_record.py` |
| Supplementary Fig. 14 (one site in time order) | `make_si.py` (`f_single`) | `part1_geo_smc.py`, NSQD event table |
| Supplementary Fig. 15 (accuracy and CRPS) | `make_si.py` (`f_accuracy`) | `part2_accuracy_crps.py` |
| Supplementary Table 1 (sites and events) | `make_si.py` (`t_data`) | `part1_mccarthy_threshold.py`, `part1_geo_smc.py`, `part1_information_groups.py`, `part2_full_record.py`, `part3_transfer_events.py` (site counts of the new regions) |
| Supplementary Table 2 (variables) | `make_si.py` (`t_vars`) | `src/part1_layers_landuse_pct.py`, `src/part1_v3_conditional_value.py` |
| Supplementary Table 3 (worth and events needed) | `make_si.py` (`t_keq`) | `part1_prior_equivalent_events[_ci].py`, `part2_full_record.py` |
| Supplementary Table 4 (events needed in new regions) | `make_si.py` (`t_fig5`) | `plot_si_transfer_five_approaches.py` (from `part3_transfer_events.py`) |
| Supplementary Table 5 (within-group attribution) | `make_si.py` (`t_within`) | `part1_within_group_shapley.py` |
| Supplementary Table 6 (joint updating with co-pollutants) | `make_si.py` (`t_multi`) | `part2_multipollutant.py` (with and without `--national`) |
| Supplementary Table 7 (time order) | `make_si.py` (`t_drift`) | `part2_kalman_drift.py` |
| Supplementary Table 8 (coverage) | `make_si.py` (`t_coverage`) | `part2_full_record.py` |

The NSQD reference prior variances (`p0_reference_nsqd.py`, from `part3_generalization.py`) set the prior variance in
the new regions (steps 15 and 16). The shares of events saved in the new regions (Results) are printed by
`part3_transfer_events.py` and the median ratios of prior to observed SMC by `part3_transfer_prior_error.py`.

## Environment

Python 3.13 with the packages in `requirements.txt` (`pip install -r requirements.txt`); tested on Windows 11 with
CPython 3.13.0. Figures use the Arial font (and Cambria for the formulas in Fig. 1).
Gradient boosting (scikit-learn `HistGradientBoostingRegressor`) uses fixed seeds; its OpenMP summation order can
change results at the level of 1e-16 with a different number of threads.

## Reproducibility

Run on the input tables in `data/` with the pinned packages, this release reproduced the authors' archived outputs:
- steps 1-14: every CSV file byte for byte, including the within-group Shapley values of step 4 (all six pollutants);
- step 15: the Netherlands rows byte for byte (the archived files also contain a region that is no longer analysed);
- step 16: `prior_err_abroad.csv` byte for byte; every per-seed and per-resample value in
  `transfer_five_approaches_seeds_boots.pkl` (the archived file also holds two approaches not reported in the paper);
  `fig4_transfer_events.csv` except 8 of its 81 numbers, which differ in the last digit (at most 4.4e-16) because
  the authors' scripts passed them through an intermediate CSV file that pandas does not read back exactly;
- steps 17-27: every PNG file of Figs 1-4 and of the Supplementary Figures and every table of the Supplementary
  Information byte for byte, and the same values in the source data (one value in `si_what_sets_saving_points.csv`
  differs by 1.1e-16, for the same reason as in step 16).

## Data

The input tables (about 5 MB) are in `data/` and described column by column in [data/README.md](data/README.md).
They are derived from public NSQD and STOWA data and public site information; all NSQD and Netherlands analyses run
from them as they are. The Melbourne event data are not public and are not included; they are available from the data
owners on request (data/README.md, section 3).

## Licence and citation

The code is released under the MIT License (`LICENSE`). The tables in `data/` are compiled from the public sources
listed in `data/README.md`; reuse them under the terms of those sources and cite them.
Citation: to be added at publication (Zenodo DOI).
