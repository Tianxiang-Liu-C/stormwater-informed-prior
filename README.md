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
   target precision, adapted from McCarthy et al. (2018): 90% of the estimates between 0.62 and 1.62 times the
   observed SMC, a ratio range 1.0 wide (`src/precision.py`).
3. **Transfer** (`scripts/3_transfer`): NSQD reference errors used by the new regions, and an earlier transfer
   analysis kept for reference.
4. **New regions** (`scripts/4_new_regions`): the NSQD priors in the Netherlands, Sweden and Melbourne, Australia,
   with a country term for differences between countries (from a compilation of national stormwater concentrations,
   Supplementary Data 1), and with other monitored local sites (Fig. 4; Supplementary Tables 5-8).

## Repository layout

```
config.py                 all paths (inputs, outputs, figures, SI); environment variables override the defaults
run_all.py                runs the steps below in order (python run_all.py all), or chosen steps
requirements.txt          pinned Python packages
src/                      shared modules, import-only (trimmed copies of the authors' analysis modules)
scripts/1_prior/          Part 1: event threshold, prior SMC, information groups, worth of the priors
scripts/2_monitoring/     Part 2: assimilation of monitored storms
scripts/3_transfer/       Part 3: NSQD reference errors; earlier transfer analysis (see its README)
scripts/4_new_regions/    new regions: country term, priors, events needed, Supplementary Data 1 (see its README)
scripts/figures/          main figures (Figs 1-4; Fig. 4 in fig4_new_regions/) and their source data
scripts/supplementary/    Supplementary figures and tables, make_si.py, and the prior-3 analyses (prior3/)
data/                     input tables (NSQD, Netherlands, Sweden, literature compilation, map boundaries);
                          data/README.md describes every file
```

Run every script from the repository root, e.g. `python scripts/1_prior/part1_mccarthy_threshold.py`, or run the
steps with `run_all.py`. Each script adds the repository root to `sys.path` and imports `config`, which puts `src/`
and the `scripts/` folders on `sys.path` (scripts import shared code from `src/` and from earlier scripts by module
name). The scripts of `scripts/4_new_regions` run in a run folder (`OUTPUT_ROOT/new_regions`) that
`run_new_regions.py` prepares; they use Windows path separators.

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
| `MELB_DIR` | `DATA_ROOT/melbourne` | Melbourne and Dandenong Creek tables (on request) |
| `OUTPUT_ROOT` | `./outputs` | analysis outputs (CSV), in `mccarthy/`, `geo_smc/`, `part2_full_record/`, `grouped_cv/`, `part3_generalization/`, `new_regions/`, `prior3/` |
| `FIG_DIR` | `OUTPUT_ROOT/figures` | figures (PNG, PDF) |
| `SI_DIR` | `OUTPUT_ROOT/SI` | Supplementary Information build |

Example (PowerShell): `$env:DATA_ROOT = "D:\stormwater_data"; $env:OUTPUT_ROOT = "D:\run1"; python run_all.py all`.

## Run order

Each step reads the outputs of earlier steps from `OUTPUT_ROOT`; `python run_all.py all` runs them in this order.
Runtimes: Windows 11 laptop (Intel i9-12900H, 14 cores, 16 GB).

| step | script (arguments) | main outputs | runtime |
|---|---|---|---|
| 1 | `scripts/1_prior/part1_mccarthy_threshold.py` | `mccarthy/mccarthy_threshold_sites.csv` (minimum events per pollutant) | 9 s |
| 2 | `scripts/1_prior/part1_geo_smc.py` | `geo_smc/part1_geo_smc.csv`, `part1_geo_smc_oof.csv` (site-held-out priors) | 16 s |
| 3 | `scripts/1_prior/part1_information_groups.py` | `geo_smc/part1_information_groups_64.csv` | 8 min |
| 4 | `scripts/1_prior/part1_within_group_shapley.py --jobs=N` (set `OMP_NUM_THREADS=1`) | `geo_smc/part1_within_group_shapley*.csv` | about 4 h |
| 5 | `scripts/1_prior/part1_prior_equivalent_events.py` | `geo_smc/part1_prior_equivalent_events.csv`, `part1_monitoring_only_curves.csv` | 5 s |
| 6 | `scripts/1_prior/part1_prior_equivalent_events_ci.py` | `geo_smc/part1_prior_equivalent_events_ci.csv` | 3 min |
| 7 | `scripts/2_monitoring/part2_full_record.py`, then `part2_prior_worth_ci.py` and `part2_saved_ci.py` | `part2_full_record/part2_full_record_summary.csv`, `_curves.csv`; `part2_prior_worth_ci.csv`; `part2_saved_ci.csv` (site-bootstrap intervals of the other rows of Supplementary Table 4) | 5 s + 1 min + 15 min (6 workers) |
| 7d | `scripts/2_monitoring/part2_grouped_cv.py` (runs step 2 again with whole cities and whole states held out) | `grouped_cv/grouped_cv_events.csv`, `grouped_cv_pooled.csv` (events saved with whole sites, cities or states held out: Supplementary Table 4, bottom block) | 9 min |
| 7e | `scripts/2_monitoring/part2_pooled_ci.py --jobs=N` | `part2_full_record/part2_pooled_ci.csv` (95% intervals of the events saved over the six pollutants, Results) | 15 min (8 workers) |
| 8 | `scripts/2_monitoring/part2_multipollutant.py`, then with `--national` | `part2_full_record/part2_multipollutant_summary[_national].csv`, `_curves` | 2 x 75 s |
| 9 | `scripts/2_monitoring/part2_kalman_drift.py` | `part2_full_record/part2_kalman_drift_summary.csv`, `_q.csv` | 4 s |
| 10 | `scripts/2_monitoring/part2_accuracy_crps.py` | `part2_full_record/part2_accuracy_crps_curves.csv` | 5 s |
| 11 | `scripts/3_transfer/part3_generalization.py` | `part3_generalization/part3_site_predictions.csv`, `part3_levels.csv`, `part3_distance_sites.csv` | 10 s |
| 12 | `scripts/3_transfer/p0_reference_nsqd.py` | `part3_generalization/p0_reference_nsqd.csv` | 1 s |
| 13 | `scripts/2_monitoring/part2_p0_scaling_nsqd.py` | `part2_full_record/part2_p0_scaling.csv` | 13 s |
| 14 | `scripts/3_transfer/part3_initial_smc_nl.py city` | `part3_generalization/part3_initial_smc_nl_city[_sites].csv` | 94 s |
| 15 | `scripts/3_transfer/part3_local_sites_crossover.py` | `part3_generalization/part3_local_sites_crossover[_summary].csv` | 4 s |
| 16 | `scripts/3_transfer/part3_transfer_priors.py`, then `part3_transfer_events.py`, then `part3_transfer_prior_error.py` | `part3_generalization/part3_transfer_priors.pkl`; `fig4_transfer_events.csv`; `prior_err_abroad.csv` | 3 min + 2 min + 2 s |
| 17-20 | `scripts/supplementary/plot_si_transfer_five_approaches.py`, `plot_si_prior_error_new_regions.py`, `plot_si_saving_factors_us.py`, `plot_si_what_sets_saving.py` | `part3_generalization/transfer_five_approaches.csv` (read by step 28); Supplementary Fig. 7 (step 19) | 10 s |
| 21 | `scripts/figures/plot_information_groups_rmse.py --nse` | Fig. 2 | 4 s |
| 22 | `scripts/figures/plot_fig3_prior_then_assimilation.py --f90 --nofill --cd --ticks1 --dots --shade=inside --stated0`, then `--nofill --worth`; `scripts/supplementary/plot_si_prior_worth_six.py` | Fig. 3; Supplementary Fig. 6 | 10 s |
| 23 | `scripts/figures/plot_fig4_transfer_events.py --two --box --plain` | earlier Fig. 4 design (not in the paper) | 3 s |
| 28 | `scripts/4_new_regions/run_new_regions.py` | `new_regions/` (country term, the three regions, Fig. 4 data pack, Supplementary Tables 5, 6 and 8); `supplementary_data/Supplementary_Data_1.xlsx` | about 1.5 h |
| 29 | `scripts/supplementary/prior3/rank_prior3_current.py`, `rank_prior3.py`, `nse_earlier.py`, `p3_savings_earlier.py` (output folder `OUTPUT_ROOT/prior3`) | `prior3/` (Supplementary Tables 3 and 9) | about 3 h |
| 30 | `scripts/figures/fig4_new_regions/fig4_v43.py`, then `make_source_data_fig4.py` | Fig. 4; `source_data/Source_Data_Fig4.xlsx` | 10 s |
| 24 | `scripts/supplementary/plot_within_group_bubbles.py --all` | Supplementary Fig. 8 | 4 s |
| 25 | `scripts/supplementary/make_si.py` (`--pptx` for a slide deck) | Supplementary figures and tables in `SI_DIR` | 14 s |
| 26 | `scripts/figures/fig1_scatter_inset.py`, `fig1_curves_panel_b.py`, `fig1_curves_panel_c.py` | Fig. 1 parts in `FIG_DIR/fig1_parts` | 4 s |
| 27 | `scripts/figures/make_source_data.py` | Source data of Figs 1-3 (one Excel file per figure, one sheet per panel) in `OUTPUT_ROOT/source_data` | 2 s |

Without the Melbourne and Dandenong Creek tables (data/README.md, section 3), step 16 runs for the Netherlands only
and steps 17, 18, 20, 23, 28 and 30 (the earlier transfer figures and the new-region analysis) stop with an error;
`python run_all.py all --keep-going` runs all the other steps with the public data.

## Paper items and scripts

Main text

| item | drawn by | numbers from |
|---|---|---|
| Fig. 1 (framework; assembled in Visio) | `fig1_scatter_inset.py` (scatter, prior curve), `fig1_curves_panel_b.py`, `fig1_curves_panel_c.py` (schematic curves) | `part1_geo_smc.py`, `part2_full_record.py` |
| Fig. 2 (information groups) | `plot_information_groups_rmse.py --nse` | `part1_information_groups.py` |
| Fig. 3 (prior combined with monitoring) | `plot_fig3_prior_then_assimilation.py --f90 --nofill --cd --ticks1 --dots --shade=inside --stated0` | `part2_full_record.py` |
| Results: events saved over the six pollutants and their 95% intervals (15%, 26%, 33%) | text | `part2_full_record.py` (point values), `part2_pooled_ci.py` (intervals) |
| Fig. 4 (new regions) | `fig4_new_regions/fig4_v43.py` | `run_new_regions.py` (Fig. 4 data pack, Supplementary Table 6 values) |
| Source data of Figs 1-4 | `make_source_data.py` (Figs 1-3), `fig4_new_regions/make_source_data_fig4.py` (Fig. 4) | the inputs of each figure script |

Supplementary Information

| item | drawn by | numbers from |
|---|---|---|
| Supplementary Fig. 1 (site map) | `make_si.py` (`f_map`) | `part1_geo_smc.py`, NSQD event table, Natural Earth |
| Supplementary Fig. 2 (prior vs observed SMC) | `make_si.py` (`f_scatter`) | `part1_geo_smc.py` |
| Supplementary Figs 3, 4 (groups by pollutant, marginal gain) | `make_si.py` (`f_groups`) | `part1_information_groups.py` |
| Supplementary Fig. 5 (monitoring with each prior, all pollutants) | `make_si.py` (`f_assim`) | `part2_full_record.py` |
| Supplementary Fig. 6 (worth of each prior) | `plot_si_prior_worth_six.py` | `part2_prior_worth_ci.py` |
| Supplementary Fig. 7 (what sets the events a prior saves, USA) | `plot_si_saving_factors_us.py` | `part2_p0_scaling_nsqd.py` |
| Supplementary Fig. 8 (contribution of each variable) | `plot_within_group_bubbles.py --all` | `part1_within_group_shapley.py` |
| Supplementary Fig. 9 (weight of the prior against monitored events) | `make_si.py` (`f_gain`) | `part2_full_record.py` |
| Supplementary Table 1 (sites and events) | `make_si.py` (`t_data`) for the NSQD site counts; the event counts and the new-region columns were counted from `data/nsqd/nsqd_events.csv` and the region inputs of `run_new_regions.py` (the Netherlands and Melbourne columns written by `t_data` are those of the earlier transfer analysis) | `part1_mccarthy_threshold.py`, `part1_geo_smc.py`, `part2_full_record.py`, `data/new_regions`, `data/netherlands`, `data/melbourne` |
| Supplementary Table 2 (variables in each information group) | `make_si.py` (`t_vars`) | `src/part1_layers_landuse_pct.py`, `src/part1_v3_conditional_value.py` |
| Supplementary Table 3 (ranking of sites within held-out states) | `prior3/rank_prior3_current.py`, `rank_prior3.py`, `nse_earlier.py` | `part1_geo_smc.py` |
| Supplementary Table 4 (worth of each prior; bottom block, events saved with whole sites, cities or states held out) | `make_si.py` (`t_keq`); bottom block from `grouped_cv/grouped_cv_events.csv` | `part2_prior_worth_ci.py`, `part2_saved_ci.py`, `part2_full_record.py`, `part2_grouped_cv.py` |
| Supplementary Tables 5, 6 and 8 (country term; events needed in the new regions; the priors) | `4_new_regions/si_plan/build_tables_v2.py` (drafts C, B and A, with the drafting names of the priors: US mean, US site model, Country literature, Corrected US mean, Retrained US site model, Local mean) | `run_new_regions.py` |
| Supplementary Table 7 (site information in the test regions) | text | sources in `data/README.md` |
| Supplementary Table 9 (prior 3 with co-pollutants from earlier storms) | `prior3/p3_savings_earlier.py` | `part2_full_record.py` |
| Supplementary Table 10 (contribution of each variable) | `make_si.py` (`t_within`) | `part1_within_group_shapley.py` |
| Supplementary Table 11 (calibration of the prior and posterior SMC) | from `part2_full_record_summary.csv` (`coverage_k0`, k = 0) and `part2_full_record_curves.csv` (`coverage90` at k = 1, 3, 10 and 30); `make_si.py` (`t_coverage`) writes the k = 3 and 10 columns only | `part2_full_record.py` |
| Supplementary Note 2 (country term) | text | `run_new_regions.py` (`re_v5_tauUS_point.csv`, `loo_country_v5_B.csv`) |
| Supplementary Data 1 (national stormwater concentrations) | `4_new_regions/build_supp_data1.py` | `data/new_regions/country`, `run_new_regions.py` |

`make_si.py` writes the file names and caption numbers of the drafting order (mapped to the final items in its
docstring); the docstrings of the scripts behind the final items give the final numbers. The NSQD reference prior variances
(`p0_reference_nsqd.py`) set the prior variance in the new regions.

## Environment

Python 3.13 with the packages in `requirements.txt` (`pip install -r requirements.txt`); tested on Windows 11 with
CPython 3.13. Figures use the Arial font (and Cambria for the formulas in Fig. 1).
Gradient boosting (scikit-learn `HistGradientBoostingRegressor`) uses fixed seeds; its OpenMP summation order can
change results at the level of 1e-16 with a different number of threads.

## Reproducibility

The first version of this release reproduced the authors' archived outputs byte for byte from the input tables in
`data/`. This version follows the submitted manuscript (December 2026): the target precision of 90% of the estimates
within a factor of 1.62 of the observed SMC (`src/precision.py`) and the minimum events it implies; the prior variance
as the noise-corrected mean squared error; the worth of a prior as R/P0; the new-region analysis with the country term
and Sweden; and the analyses of prior 3 with co-pollutants from earlier storms.

## Data

The input tables are in `data/` and described file by file in [data/README.md](data/README.md). They are derived from
public NSQD and STOWA data, the open Swedish stormwater database of Beryani et al. (2026; CC BY 4.0), published
stormwater studies (the literature compilation, Supplementary Data 1) and public site information. The Melbourne and
Dandenong Creek event data are not public and are not included; they are available from the data owners on request
(data/README.md, section 3).

## Licence and citation

The code is released under the MIT License (`LICENSE`). The tables in `data/` are compiled from the sources listed in
`data/README.md`; reuse them under the terms of those sources and cite them.
Citation: to be added at publication (Zenodo DOI).
