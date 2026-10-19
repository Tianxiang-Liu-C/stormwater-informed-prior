"""NSQD event table: location, concentration columns and parsing.

Import-only: trimmed from the authors' check_copollutant_leakage.py to the parts the release scripts use.
  RAW     NSQD event table (config.NSQD_EVENTS)
  COLS    concentration column of each pollutant
  parse   concentrations as numbers; values reported as '<x' (below detection) are set to x / 2; non-positive -> NaN
"""
import pandas as pd

import config

RAW = config.NSQD_EVENTS
COLS = {"TSS": "TSS (mg/L)", "TP": "Phosphorous Total as P (mg/L)", "TN": "TN (mg/L)",
        "Zn": "Zinc Total (ug/L)", "Cu": "Copper Total (ug/L)", "Pb": "Lead Total After 1984 (ug/L)"}


def parse(series):
    if pd.api.types.is_numeric_dtype(series):
        v = pd.to_numeric(series, errors="coerce")
        return v.where(v > 0)
    t = series.astype(str).str.strip()
    nd = t.str.match(r"^<\s*[-+]?\d*\.?\d+")
    v = pd.to_numeric(t.str.replace(",", "", regex=False).str.replace("<", "", regex=False), errors="coerce")
    v.loc[nd & v.notna()] /= 2.0
    return v.where(v > 0)
