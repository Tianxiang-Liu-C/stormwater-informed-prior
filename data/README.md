# Data

No data are stored in this repository. The scripts read the inputs below; their locations are set in `config.py`
(each can be overridden with an environment variable of the same name). The default locations follow the authors'
working layout under `DATA_ROOT`.

## 1. National Stormwater Quality Database (NSQD), USA

Source: Pitt, R., Maestre, A. & Clary, J. *The National Stormwater Quality Database (NSQD), Version 4.02* (2018),
<https://bmpdatabase.org/national-stormwater-quality-database> (public).

| config name | default path (under `DATA_ROOT`) | content |
|---|---|---|
| `NSQD_EVENTS` | `data/mechanism_variables/new0526_with_all_mechanism_plus_nlcd_green_plus_catchment_hsg_slope_variables.csv` | one row per NSQD storm event with the site's attributes |
| `NSQD_EVENTS_ERA5` | `data/mechanism_variables/new0526_..._slope_variables_with_era5_all_precip.csv` | the same events plus event runoff depth (`Runoff_mm`); read only by `part1_mccarthy_threshold.py` |
| `NSQD_DERIVED` | `hgb_six_pollutants_zero_history_era5_all_outputs/` | `site_table.csv` (one row per site and pollutant: monitored ln SMC and the site information variables) and `<pollutant>/site_predictions.csv` (the saved site-held-out fold of every site, used by all NSQD models; columns `site`, `fold`, `events`) |
| `NSQD_COORDS` | `nearby_river_outputs/nsqd_site_coordinates_and_years.csv` | site coordinates (`LOCATION_Code`, `nsqd_lat`, `nsqd_lon`) |

Columns used from the event table: `LOCATION_Code`, `Start_Date`, `State`, `State_County`, `Jurisdiction_City`,
`Lat_DD`, `Lon_DD` and the concentrations `TSS (mg/L)`, `Phosphorous Total as P (mg/L)`, `TN (mg/L)`,
`Copper Total (ug/L)`, `Lead Total After 1984 (ug/L)`, `Zinc Total (ug/L)` (values reported below detection as
`<x` are set to x/2).

Site information variables in `site_table.csv` (Supplementary Table 2): land-use percentages, drainage area,
hydrologic soil group runoff score, tree canopy, catchment slope and traffic density (landscape); census-tract and
county population density, poverty rate and commute time (socioeconomic); field and laboratory water quality at the
nearest reference river station (river). They were compiled from the public sources listed in the Methods. The
derived NSQD tables (event table with site information, site table, folds, coordinates) will be deposited with the
archived release (Zenodo DOI to be added).

## 2. Netherlands (STOWA stormwater quality database)

Source: STOWA, *Kwaliteit afstromend hemelwater Nederland: database kwaliteit afstromend hemelwater* (2020-05),
<https://www.stowa.nl/publicaties/kwaliteit-afstromend-hemelwater-nederland-database-kwaliteit-afstromend-hemelwater>
(public; `STOWA_2020-05_Database_regenwater.zip`).

| config name | file (in `NL_DIR`) | content |
|---|---|---|
| `NL_DIR` | `stowa_numeric.pkl` | the 'Database numeriek' sheet of the STOWA workbook as a pandas DataFrame; storm events are formed per location and day (`src/calibrate_nl_local.py`) |
| `NL_DIR` | `nl_nsqd_smc_input_table.csv` | one row per Dutch location: site type, city, observed ln SMC and number of events per pollutant (`local_<p>_log_smc`, `local_<p>_events`; TN = Kjeldahl N) and the site information variables available in the Netherlands |

`stowa_numeric.pkl` was made from `200213 DATABASE regenwater vs6_0_klein.xlsx` in the STOWA zip:
`raw = pd.read_excel(xlsx, sheet_name="Database numeriek", header=None)`; row 1 holds the units and row 2 the column
names (stripped of spaces); the data start in row 3; rows without `Plaats/gemeente` are dropped; the location is
`loc = Plaats/gemeente + " | " + Locatie`; the table is saved with `DataFrame.to_pickle`.
The Dutch site information table was compiled from the STOWA site descriptions (area type, location), CBS land use
(Bestand Bodemgebruik) and neighbourhood statistics (Kerncijfers wijken en buurten: population density, share of
households at or below 101% of the social minimum) and Rijkswaterstaat river water quality (Methods); it will be
deposited with the archived release.

## 3. Melbourne, Australia

The Melbourne event data underlying McCarthy et al. (2018) are not public; they are available from the data owners
on reasonable request. With access, place in `MELB_DIR`:

| file | content |
|---|---|
| `melbourne_events.csv` | one row per site and storm event: `site`, `<p>_emc`, `<p>_n` for TSS, TN, TP |
| `melbourne_nsqd_smc_input_table.csv` | one row per site: observed ln SMC and number of events per pollutant (`local_<p>_log_smc`, `local_<p>_events`) and the site information variables available in Melbourne |

Without these files the transfer analysis (`scripts/3_transfer/part3_transfer_*.py`) runs for the Netherlands only;
all NSQD and Netherlands steps run without them.

## 4. Natural Earth

`NATURAL_EARTH` (default `DATA_ROOT/data/natural_earth/`): `ne_50m_admin_1_states_provinces_lakes.geojson` and
`ne_110m_admin_0_countries.geojson` from <https://www.naturalearthdata.com> (public domain), for the site map
(Supplementary Fig. 1).
