# Data

The tables the code reads are in this folder (`DATA_ROOT`, default `./data`; locations in `config.py`, each can be
overridden with an environment variable of the same name), except the Melbourne tables (section 3). The tables are the
rows and columns of the authors' working tables that the analyses use, with the cell values unchanged; the sources of
the original data are given below. Missing values are empty cells.

```
nsqd/nsqd_events.csv              one row per storm event (9,079 events at 594 NSQD sites)
nsqd/nsqd_site_table.csv          one row per site and pollutant: observed SMC and site information (2,980 rows)
nsqd/nsqd_folds.csv               saved site-held-out cross-validation folds (2,980 rows)
nsqd/nsqd_site_coordinates.csv    one row per site (594 sites)
netherlands/stowa_samples.csv     runoff samples at the 19 Dutch storm-sewer sites (1,050 samples)
netherlands/nl_site_table.csv     one row per Dutch storm-sewer site (19 sites)
natural_earth/                    map boundaries (Supplementary Fig. 1)
new_regions/country/              literature compilation of national stormwater concentrations (section 5)
new_regions/regions/              Swedish sites and events; national levels used as literature priors (section 5)
melbourne/                        not included (section 3): Melbourne and Dandenong Creek tables
```

Pollutants: TSS, TN, TP (mg/L) and total Cu, Pb, Zn (µg/L). ln SMC is the natural logarithm of the site mean
concentration in these units: the mean of the ln event mean concentrations (EMCs) of the site.

## 1. National Stormwater Quality Database (NSQD), USA

Source: Pitt, R., Maestre, A. & Clary, J. *The National Stormwater Quality Database (NSQD), Version 4.02* (2018),
<https://bmpdatabase.org/national-stormwater-quality-database> (public). Site information: public sources listed
in the Methods.

### nsqd_events.csv (`NSQD_EVENTS`)

One row per storm event, as reported in the NSQD (column names as in the NSQD).

| column | content |
|---|---|
| `LOCATION_Code` | NSQD site code |
| `Start_Date` | event date (YYYY-MM-DD) |
| `State`, `State_County`, `Jurisdiction_City` | state, county and city of the site |
| `Lat_DD`, `Lon_DD` | site latitude and longitude (decimal degrees) |
| `Runoff_mm` | event runoff depth (mm); used only for the volume-weighted comparison in `part1_mccarthy_threshold.py` |
| `TSS (mg/L)`, `TN (mg/L)`, `Phosphorous Total as P (mg/L)`, `Copper Total (ug/L)`, `Lead Total After 1984 (ug/L)`, `Zinc Total (ug/L)` | EMCs; `<x` = below the detection limit x (set to x/2 in the analyses) |
| `Nitrogen Kjeldahl Total (mg/L)`, `Type_Sampler` | Kjeldahl nitrogen EMC and sampler type (`AU` automatic, `MA` manual), from the full NSQD table; used in the new regions (Dutch TN is Kjeldahl nitrogen); empty for the 28 events whose row could not be matched to the full table |

### nsqd_site_table.csv (`NSQD_SITE_TABLE`)

One row per site and pollutant with at least one monitored event.

| column | content |
|---|---|
| `LOCATION_Code`, `pollutant`, `State` | site, pollutant, state |
| `target_log_monitoring_smc` | observed ln SMC (mean ln EMC of all monitored events); the analyses recompute it from `nsqd_events.csv` and keep the sites with at least the minimum number of events |

The 30 site-information variables (Supplementary Table 2), in four groups. The NSQD gives no catchment boundaries, so
the catchment variables (soil group, slope, tree canopy, traffic) are computed within a circle around the site whose
area equals the drainage area. Tree canopy, socioeconomic and river variables are matched to the years in which the
pollutant was monitored at the site.

| group | column | content |
|---|---|---|
| landscape | `Percentage_Residential`, `Percentage_Institutional`, `Percentage_Commercial`, `Percentage_Industrial`, `Percentage_Open_Space`, `Percentage_Freeway`, `Percentage_Water`, `Percentage_Unkown` | land use of the catchment (%), the eight classes reported in the NSQD (spelling as in the NSQD) |
| landscape | `Drainage_Area_Acres` | drainage area (acres; NSQD) |
| landscape | `hsg_runoff_score_catchment` | hydrologic soil group runoff score, catchment mean (1 = group A to 4 = group D; dual groups such as A/D counted as the second; gNATSGO) |
| landscape | `nlcd_tree_canopy_mean_catchment` | tree canopy cover, catchment mean (%; USFS Tree Canopy Cover) |
| landscape | `slope_mean_deg_catchment_gnatsgo` | mean slope of the catchment (degrees; gNATSGO) |
| landscape | `log1p_aadt_len_density_catchment` | traffic density, ln(1 + annual average daily traffic × road length per catchment area) (2018 traffic volumes) |
| socioeconomic | `tract_population_density`, `county_population_density` | population density of the census tract and county (persons per km²) |
| socioeconomic | `tract_poverty_rate`, `county_poverty_rate` | share of persons below the poverty level (0-1) |
| socioeconomic | `tract_mean_commute_time`, `county_mean_commute_time` | mean travel time to work (minutes) |
| river field | `ref_river_flow_value` | ln stream flow (ft³/s) |
| river field | `ref_river_conductance_value` | ln specific conductance (µS/cm) |
| river field | `ref_river_do_value` | dissolved oxygen (mg/L) |
| river field | `ref_river_ph_value` | pH |
| river field | `ref_river_turbidity_value` | ln turbidity (NTU) |
| river laboratory | `ref_river_tss_value`, `ref_river_TN_value`, `ref_river_TP_value` | ln TSS, ln TN (Kjeldahl-based), ln TP (mg/L) |
| river laboratory | `ref_river_Cu_value`, `ref_river_Pb_value`, `ref_river_Zn_value` | ln total Cu, Pb, Zn (µg/L) |

Socioeconomic variables: IPUMS NHGIS (<https://www.nhgis.org>; Schroeder, J. et al. *IPUMS National Historical
Geographic Information System: Version 20.0*, <https://doi.org/10.18128/D050.V20.0>), time-series tables of the
1980-2000 US censuses and the 2006-2015 American Community Survey 5-year estimates for the census tract and county of
the site. These values are a subset of NHGIS data published to meet journal requirements, as the NHGIS terms of use
allow; cite NHGIS when using them.
River variables: Water Quality Portal (<https://www.waterqualitydata.us>; Read, E. K. et al. *Water Resources
Research* 53, 1735-1745 (2017)). For each indicator and each year in which the pollutant was monitored at the site,
the median of the nearest stream station within 50 km that measured the indicator that year; these station-year
medians are averaged over the monitoring years (at least three results in all; otherwise empty).

### nsqd_folds.csv (`NSQD_FOLDS`)

| column | content |
|---|---|
| `pollutant`, `site` | pollutant and NSQD site code |
| `fold` | the saved site-held-out cross-validation fold (1-5) used by every NSQD model |
| `events` | number of monitored events of the site for the pollutant |

### nsqd_site_coordinates.csv (`NSQD_COORDS`)

`LOCATION_Code`, `nsqd_lat`, `nsqd_lon` (decimal degrees): site coordinates, used for the distance to the nearest
training site (`part3_generalization.py`).

## 2. Netherlands (STOWA stormwater quality database)

Source: STOWA, *Kwaliteit afstromend hemelwater Nederland: database kwaliteit afstromend hemelwater* (2020-05),
<https://www.stowa.nl/publicaties/kwaliteit-afstromend-hemelwater-nederland-database-kwaliteit-afstromend-hemelwater>
(public): sheet 'Database numeriek' of `200213 DATABASE regenwater vs6_0_klein.xlsx` in
`STOWA_2020-05_Database_regenwater.zip`.

### stowa_samples.csv (in `NL_DIR`)

The runoff samples ('Type bemonsterd water' = 'Afstromend hemelwater') of the 19 storm-sewer sites, in the order of
the STOWA sheet. The analyses form one event per site and day as the mean of the samples taken that day
(`src/calibrate_nl_local.py`).

| column | STOWA column | content |
|---|---|---|
| `location` | 'Plaats/gemeente' + ' \| ' + 'Locatie' | site |
| `date` | 'Datum/tijd begin monstername' | sampling date (YYYY-MM-DD); empty where STOWA gives no date (these samples are not used) |
| `TSS_mg_L` | 'onopgeloste bestanddelen' | suspended solids (mg/L) |
| `TP_mg_L` | 'fosfaat totaal' | total phosphorus (mg P/L) |
| `TN_Kjeldahl_mg_L` | 'stikstof Kjeldahl' | Kjeldahl nitrogen (mg N/L), used as TN |
| `Cu_ug_L`, `Pb_ug_L`, `Zn_ug_L` | 'koper', 'lood', 'zink' | total Cu, Pb, Zn (µg/L) |

### nl_site_table.csv (in `NL_DIR`)

One row per storm-sewer site.

| column | content |
|---|---|
| `site` | site (= `location` in `stowa_samples.csv`) |
| `city` | municipality: the cluster resampled for the 95% intervals of the transfer analysis |
| `site_type` | `storm_sewer` or `storm_sewer (road-dominated)` |
| site-information variables | names and units as in `nsqd_site_table.csv`; available in the Netherlands: drainage area (STOWA site descriptions), population density and poverty rate (Statistics Netherlands, Kerncijfers wijken en buurten: neighbourhood for `tract_`, municipality for `county_`; poverty rate = share of households at or below 101% of the social minimum) and the river field and laboratory variables (Rijkswaterstaat); the other columns are empty |
| `local_<p>_log_smc`, `local_<p>_events` | observed ln SMC and number of events of pollutant `<p>` at the site (TN = Kjeldahl N) |

## 3. Melbourne, Australia (not included)

The Melbourne event data underlying McCarthy et al. (2018) are not public; they are available from the data owners
on reasonable request. With access, place two tables in `melbourne/` (`MELB_DIR`):

| file | content |
|---|---|
| `melbourne_events.csv` | one row per site and storm event: `site`, and for p = TSS, TN, TP: `<p>_emc` (EMC, mg/L) and `<p>_n` (number of samples in the event; events with fewer than three are not used) |
| `melbourne_site_table.csv` | one row per site: `site`, the site-information variables available in Melbourne (names and units as in `nsqd_site_table.csv`; Australian Bureau of Statistics and Victoria's Water Measurement Information System) and `local_<p>_log_smc`, `local_<p>_events` for TSS, TN, TP |

The new-region analysis (`scripts/4_new_regions`) also uses two tables for the Melbourne sites, including two
catchments of upper Dandenong Creek (2019-2020; Prodanovic et al. 2022), which are not public either:

| file | content |
|---|---|
| `rgoj_site_rows.csv` | one row per upper Dandenong Creek site (RG, OJ; the McCarthy et al. sites are in `melbourne_site_table.csv`): `site`, the site-information variables available there (names and units as in `nsqd_site_table.csv`) and `local_<p>_log_smc`, `local_<p>_events` for TSS, TN and TP (columns as in `melbourne_site_table.csv`) |
| `dandenong_events.csv` | one row per Dandenong Creek event: `site`, `event`, `date`, `method` (EMC of a composite sample, flow-weighted mean of discrete samples, or unweighted mean where no flow record exists), `samples`, `discrete_cover`, and the EMCs of TSS, TP, TN (mg/L) and Cu, Pb, Zn (µg/L) |

Without these files the transfer analysis (`scripts/3_transfer/part3_transfer_*.py`) runs for the Netherlands only,
and steps 17, 18, 20, 23, 28 and 30 of README.md (the earlier transfer figures and the new-region analysis) do not
run; all other steps run without them (`python run_all.py all --keep-going`).

## 4. Natural Earth

`ne_50m_admin_1_states_provinces_lakes.geojson` and `ne_110m_admin_0_countries.geojson` from
<https://www.naturalearthdata.com> (public domain), for the site map (Supplementary Fig. 1).

## 5. New regions (`new_regions/`)

### Literature compilation (`new_regions/country/`)

National stormwater concentrations reported for 31 countries other than the United States, compiled from published
studies, used for the country term of the prior variance (Supplementary Note 2) and the literature priors. Supplementary
Data 1 is built from these files (`scripts/4_new_regions/build_supp_data1.py`).

| file | content |
|---|---|
| `clean_levels_v5.csv` | one row per source and pollutant (274 rows, 232 used): `id` (row of the compilation), `country`, `pollutant`, `value` (mg/L or µg/L), `stat` (`mean`, `median`, `geomean`, `default`, `range_mid`), `source`, `flag_us` (1 = derived from US data, e.g. NURP), `include` (1 = used), `why` (reason when not used) |
| `Country_values_and_sources_v5.xlsx` | the same values with the quotes, units and sampling details as reported in each source (sheet `Values used`), and the values excluded with the reason (sheet `Values excluded`); the national levels, country term and leave-one-country-out check are in Supplementary Data 1 |

### Sweden and literature levels (`new_regions/regions/`)

The Swedish data are from Beryani, A., Lindfors, S., Müller, A., Blecken, G.-T., Lundy, L., Österlund, H. & Viklander,
M. *Database of metal(loid)s and physicochemical parameters in Swedish stormwater and snowmelt runoff* (Version 1)
[Dataset], Luleå University of Technology (2026), <https://doi.org/10.5878/gwhg-t758>, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the event mean concentrations of TSS and total Cu,
Pb and Zn of the stormwater events were taken from the database and arranged by site; the site-information variables
available in Sweden (names and units as in `nsqd_site_table.csv`; sources in Supplementary Table 7) were added.

| file | content |
|---|---|
| `sweden_all_events.csv` | one row per Swedish site, event and pollutant (460 rows, 15 sites): `site`, `cluster` (city), `pollutant`, `value` (EMC, mg/L or µg/L), `small` (0 for every row: a flag for source areas under 1 ha from an earlier site selection; all 15 sites are used) |
| `sweden_site_rows.csv` | one row per Swedish site: `site`, `city` and the site-information variables available in Sweden |
| `clean_levels_v5_test_sweden.csv` | the literature compilation as used when Sweden is the test region: Swedish values from catchments among the test sites are not used (`include` = 0) |
| `levels_sweden.json`, `levels_australia.json` | literature level of Sweden and Australia per pollutant (median-equivalent value, number of sources), used as the literature prior |
