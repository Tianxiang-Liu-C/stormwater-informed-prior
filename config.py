"""All file locations used by the release, in one place.

Every path below can be overridden with an environment variable of the same name (for example
``set DATA_ROOT=D:\\data\\stormwater`` or ``export OUTPUT_ROOT=/tmp/run1``). Without environment variables the
inputs are read from the data package in ./data (data/README.md) and all outputs go to ./outputs in the repository.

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
# Root of the input data: the data package of the release (data/README.md), unpacked into ./data by default.
DATA_ROOT = _path("DATA_ROOT", REPO / "data")

# NSQD: one row per storm event (concentrations, runoff depth, date, location); one row per site and pollutant with
# the observed ln SMC and the 30 site-information variables; the saved site-held-out fold of every site; coordinates.
NSQD_EVENTS = _path("NSQD_EVENTS", DATA_ROOT / "nsqd" / "nsqd_events.csv")
NSQD_SITE_TABLE = _path("NSQD_SITE_TABLE", DATA_ROOT / "nsqd" / "nsqd_site_table.csv")
NSQD_FOLDS = _path("NSQD_FOLDS", DATA_ROOT / "nsqd" / "nsqd_folds.csv")
NSQD_COORDS = _path("NSQD_COORDS", DATA_ROOT / "nsqd" / "nsqd_site_coordinates.csv")
# Natural Earth boundaries (Supplementary Fig. 1 map).
NATURAL_EARTH = _path("NATURAL_EARTH", DATA_ROOT / "natural_earth")
# Netherlands (STOWA): stowa_samples.csv (runoff samples) and nl_site_table.csv (storm-sewer sites).
NL_DIR = _path("NL_DIR", DATA_ROOT / "netherlands")
# Melbourne: melbourne_events.csv and melbourne_site_table.csv (not public; available from the data owners on request).
MELB_DIR = _path("MELB_DIR", DATA_ROOT / "melbourne")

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
