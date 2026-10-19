"""Shared NSQD settings and site-table loader.

Import-only: trimmed from the authors' compute_equivalent_events.py to the parts the release scripts use.
  SITE_TABLE, FOLDS         NSQD site table and saved site-held-out folds (config.NSQD_SITE_TABLE, NSQD_FOLDS)
  POLS, SITE, TARGET        pollutants, column names
  hgb(seed)                 gradient-boosting settings used for every SMC model
  load(p, src)              sites of pollutant p with a monitored SMC, their saved site-held-out fold and event count
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import config

SITE_TABLE = config.NSQD_SITE_TABLE
FOLDS = config.NSQD_FOLDS
POLS = ("TSS", "TN", "TP", "Cu", "Pb", "Zn")
SITE, TARGET = "LOCATION_Code", "target_log_monitoring_smc"


def hgb(seed):
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                         l2_regularization=1.0, random_state=seed)


def load(p, src):
    """Rows of the NSQD site table `src` for pollutant p with a monitored SMC, sorted by site, joined with the saved
    NSQD site-held-out fold and the number of events of each site (nsqd_folds.csv)."""
    d = src[src.pollutant.eq(p)].copy()
    d[TARGET] = pd.to_numeric(d[TARGET], errors="coerce")
    d = d[d[TARGET].notna()].sort_values(SITE).reset_index(drop=True)
    folds = pd.read_csv(FOLDS, dtype={"site": str}).query("pollutant == @p")[["site", "fold", "events"]]
    d = d.merge(folds.drop_duplicates("site").rename(columns={"site": SITE}), on=SITE, validate="one_to_one")
    return d
