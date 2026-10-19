"""Regional means of the other sites (state and county means of part3_generalization.py).

Import-only: trimmed from the authors' part1_layers.py to the parts the release scripts use.
  county_of_site   NSQD county (State_County, most frequent value) of every site
  loo_group_mean   mean of the OTHER sites in the same group, with a fallback where a site is alone in its group
"""
import numpy as np
import pandas as pd

import compute_equivalent_events as C


def county_of_site(raw):
    g = raw.dropna(subset=["State_County"]).groupby(C.SITE).State_County.agg(lambda s: s.mode().iloc[0])
    return g


def loo_group_mean(y, groups, fallback):
    """Mean of the other sites in the same group; fallback where the site is alone in its group."""
    s = pd.Series(y).groupby(groups).transform("sum").to_numpy()
    n = pd.Series(y).groupby(groups).transform("size").to_numpy()
    out = np.where(n > 1, (s - y) / np.maximum(n - 1, 1), np.nan)
    return np.where(np.isnan(out), fallback, out), n > 1
