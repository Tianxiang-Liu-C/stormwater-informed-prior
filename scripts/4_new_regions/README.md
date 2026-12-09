# New regions (Fig. 4; Supplementary Tables 5-8; Supplementary Note 2; Supplementary Data 1)

The NSQD priors tested in three regions outside the USA, each site held out in turn: the Netherlands (STOWA), Sweden
(Beryani et al. 2026) and Melbourne, Australia (McCarthy et al. 2018 and upper Dandenong Creek); 13 region-pollutant
pairs. Run everything with

```
python scripts/4_new_regions/run_new_regions.py
```

after README steps 1, 2, 11, 12, 16 and 17 (it reads `geo_smc/part1_geo_smc_oof.csv`,
`part3_generalization/p0_reference_nsqd.csv`, `part3_transfer_priors.pkl` and `transfer_five_approaches.csv`). The
script copies the code of this folder and the inputs (`data/new_regions`, and the Melbourne tables in `data/melbourne`,
which are not public) into a run folder, `OUTPUT_ROOT/new_regions`, and runs the steps there; logs go to
`OUTPUT_ROOT/new_regions/_log_<step>.txt`. A step name as argument restarts from that step.

| step | script | content | main outputs (run folder) |
|---|---|---|---|
| levels | `country/tau_random_effects.py` | national level of each compiled country | `country/re_v5_levels.csv` |
| tau | `country/make_reml_point.py` | REML fit of the national levels of the other countries (the US level not included): variance between countries and between sources within a country | `country/re_v5_reml_point.csv` |
| tau_us | `country/tau_us.py` | country term, the variance of national levels around the US level, tau2 + (mean - US level)^2; leave-one-country-out check | `country/re_v5_tauUS_point.csv`, `loo_country_v5_B.csv` |
| tau_swe, tau_us_swe | the same, Swedish test | Swedish values from catchments among the test sites left out | `regions/tau_test_sweden*.csv` |
| melb_priors, swe_base | `country/melb_aug_priors.py`, `sweden_prior2.py` | prior 2 (16 variables available abroad) at the Australian and Swedish sites, NSQD model and retrained with local sites | `regions/melb_aug_priors.pkl`, `sweden_p2_priors.pkl` |
| nl_B ... nl_B3 | `country/run_B.py`, `run_B2.py`, `run_B3.py` | events needed with every prior in each region (B: US-mean prior with the country term; B2, B3: US-model prior with the country term) | `regions/nl_tkn_check_B*.csv`, `melb_aug2_B*.csv`, `sweden_p2_B*_eval.csv` |
| lc | `country/run_B.py lc` (`learning_curve.py`) | the prior as other local sites are added (Fig. 4c) | `regions/learning_curve_B.csv` |
| site | `country/run_B.py site` (`per_site_needed.py`) | single TSS sites (Fig. 4b) | `regions/per_site_needed_B.csv` |
| pack | `country/run_B.py pack` (`build_fig4_pack.py`) | Fig. 4 data pack | `fig4_pack_B/` |
| model_family | `country/model_family.py` | US-model prior corrected with local sites | `regions/model_family.csv` |
| tables | `si_plan/build_tables_v2.py` | Supplementary Tables 5, 6 and 8 (HTML drafts C, B and A, and the events needed) | `si_plan/si_tables_draft.html`, `si_tables_draft_events.csv` |
| supp_data1 | `build_supp_data1.py` | Supplementary Data 1 | `OUTPUT_ROOT/supplementary_data/Supplementary_Data_1.xlsx` |

Fig. 4 and its source data are then drawn by `scripts/figures/fig4_new_regions/fig4_v43.py` and
`make_source_data_fig4.py` (README step 30).

The priors (Methods; Supplementary Table 8): without other local sites, the US-mean prior (NSQD national mean, its
error variance with US states held out plus the country term), the US-model prior (prior 2 refitted with the 16
variables available abroad, plus the country term) and the literature prior (the national level of the compilation);
with other local sites, the corrected US-mean prior (equation (8): the US mean combined with the other local sites, the
spread between sites shrunk towards the NSQD value when local sites are few), the retrained US-model prior and the
local-mean prior. Dutch TN is Kjeldahl nitrogen and uses the NSQD Kjeldahl values.

The scripts keep the names of the working analysis (some steps run a script with a few text substitutions, as
documented in `run_B*.py`); they use Windows path separators.
