"""Shared pieces of the prior-SMC analyses.

Import-only: trimmed from the authors' part1_no_monitoring.py to the parts the release scripts use.
  boot_drmse        RMSE change (%) of a prior against a reference prior, with a 95% site-bootstrap interval
  external_tables   site tables of the new regions with the observed ln SMC: Netherlands storm-sewer sites
                    ('Netherlands (SI)', >= 5 events) and Melbourne (>= 10 events)
"""
import numpy as np
import pandas as pd

import compute_equivalent_events as C
import config

MEL = config.MELB_DIR
NL = config.NL_DIR
B = 1000


def boot_drmse(e_model, e_ref, rng):
    n = len(e_model)
    idx = rng.integers(0, n, (B, n))
    rm = lambda e: np.sqrt(np.mean(e ** 2, axis=-1))
    d = 100 * (rm(e_model[idx]) / rm(e_ref[idx]) - 1)
    return 100 * (rm(e_model) / rm(e_ref) - 1), np.quantile(d, .025), np.quantile(d, .975)


def external_tables(regions=("Melbourne", "Netherlands (SI)")):
    """{(region, pollutant): site table with the column obs = observed ln SMC}, for the requested regions only
    (so that the Netherlands analyses run without the Melbourne tables)."""
    ext = {}
    if "Melbourne" in regions:
        m = pd.read_csv(MEL / "melbourne_nsqd_smc_input_table.csv")
        for p in ("TN", "TP", "TSS"):
            x = m[m[f"local_{p}_events"].fillna(0) >= 10]
            ext[("Melbourne", p)] = x.assign(obs=x[f"local_{p}_log_smc"])
    if "Netherlands (SI)" in regions:
        n = pd.read_csv(NL / "nl_nsqd_smc_input_table.csv")
        n = n[n.site_type.str.startswith("storm")]
        for p in C.POLS:
            x = n[n[f"local_{p}_events"].fillna(0) >= 5]
            ext[("Netherlands (SI)", p)] = x.assign(obs=x[f"local_{p}_log_smc"])
    return ext
