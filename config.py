"""All file locations used by the release, in one place.

Every path below can be overridden with an environment variable of the same name (for example
``set DATA_ROOT=D:\\data\\stormwater`` or ``export OUTPUT_ROOT=/tmp/run1``). Without environment variables the
inputs default to the authors' working layout under DATA_ROOT and all outputs go to ./outputs in the repository.

Importing this module also puts src/ and the scripts/ folders on sys.path, so that every script can import the
shared modules (src/) and the other analysis scripts by name. Run all scripts from the repository root:
    python scripts/1_prior/part1_mccarthy_threshold.py
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent


def _path(name, default):
    """Path from the environment variable `name`, else `default`."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


# ------------------------------------------------------------------------------------------------------------ inputs
# Root of the input data (the authors' layout; see data/README.md for what is needed and where to obtain it).
DATA_ROOT = _path("DATA_ROOT", r"C:\Users\liutx\Documents\NSQD")

# NSQD event table (one row per storm event, all pollutants, site attributes). The _with_era5_all_precip variant
# has the same events plus event runoff; it is read only by part1_mccarthy_threshold.py.
NSQD_EVENTS = _path("NSQD_EVENTS", DATA_ROOT / "data" / "mechanism_variables" /
                    "new0526_with_all_mechanism_plus_nlcd_green_plus_catchment_hsg_slope_variables.csv")
NSQD_EVENTS_ERA5 = _path("NSQD_EVENTS_ERA5", DATA_ROOT / "data" / "mechanism_variables" /
                         "new0526_with_all_mechanism_plus_nlcd_green_plus_catchment_hsg_slope_variables"
                         "_with_era5_all_precip.csv")
# NSQD site table and saved site-held-out folds: site_table.csv and <pollutant>/site_predictions.csv.
NSQD_DERIVED = _path("NSQD_DERIVED", DATA_ROOT / "hgb_six_pollutants_zero_history_era5_all_outputs")
# NSQD site coordinates (distance to the nearest training site, part3_generalization.py).
NSQD_COORDS = _path("NSQD_COORDS", DATA_ROOT / "nearby_river_outputs" / "nsqd_site_coordinates_and_years.csv")
# Natural Earth boundaries (Supplementary Fig. 1 map).
NATURAL_EARTH = _path("NATURAL_EARTH", DATA_ROOT / "data" / "natural_earth")
# Melbourne tables (melbourne_nsqd_smc_input_table.csv, melbourne_events.csv; available on request).
MELB_DIR = _path("MELB_DIR", DATA_ROOT / "australia_melbourne_validation")
# Netherlands (STOWA) tables (nl_nsqd_smc_input_table.csv, stowa_numeric.pkl).
NL_DIR = _path("NL_DIR", DATA_ROOT / "australia_melbourne_validation" / "external_datasets" / "stowa_nl")

# ----------------------------------------------------------------------------------------------------------- outputs
# Analysis outputs (CSV); the sub-folders follow the authors' original output layout.
OUTPUT_ROOT = _path("OUTPUT_ROOT", REPO / "outputs")
MCCARTHY_DIR = OUTPUT_ROOT / "mccarthy"               # event threshold per site (step 1)
GEO_DIR = OUTPUT_ROOT / "geo_smc"                     # prior SMC, information groups, worth of the priors (Part 1)
P2_DIR = OUTPUT_ROOT / "part2_full_record"            # monitoring combined with the prior (Part 2)
P3_DIR = OUTPUT_ROOT / "part3_generalization"         # NSQD reference errors and the new regions (Part 3)
# Figures (PNG/PDF) and the Supplementary Information build (figures, tables, captions, manifest).
FIG_DIR = _path("FIG_DIR", OUTPUT_ROOT / "figures")
SI_DIR = _path("SI_DIR", OUTPUT_ROOT / "SI")

# ------------------------------------------------------------------------------------------------- import path setup
SCRIPT_DIRS = ("1_prior", "2_monitoring", "3_transfer", "figures", "supplementary")
for _d in [REPO / "src", *(REPO / "scripts" / s for s in SCRIPT_DIRS)]:
    if str(_d) not in sys.path:
        sys.path.append(str(_d))
