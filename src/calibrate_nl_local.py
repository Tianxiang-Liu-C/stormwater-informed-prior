"""Dutch (STOWA) storm events.

Import-only: trimmed from the authors' calibrate_nl_local.py (Netherlands folder) to the event loader used by the
release.
  events()  one row per location and day (mean of the samples taken that day) with a positive concentration:
            loc, date, v, pollutant, ln = ln v. TN = Kjeldahl nitrogen. Source: config.NL_DIR / stowa_samples.csv
            (runoff samples of the Dutch storm-sewer sites from the STOWA 2020-05 stormwater database; samples
            without a valid date are not used, see data/README.md).
"""
import numpy as np
import pandas as pd

import config

SRC_COL = {"TSS": "TSS_mg_L", "TP": "TP_mg_L", "TN": "TN_Kjeldahl_mg_L", "Cu": "Cu_ug_L", "Pb": "Pb_ug_L",
           "Zn": "Zn_ug_L"}


def events():
    d = pd.read_csv(config.NL_DIR / "stowa_samples.csv", float_precision="round_trip")
    d = d.rename(columns={"location": "loc"}).assign(date=lambda t: pd.to_datetime(t.date, format="%Y-%m-%d").dt.date)
    out = []
    for p, c in SRC_COL.items():
        x = d.assign(v=d[c])
        x = x[x.v > 0]
        e = x.groupby(["loc", "date"]).v.mean().reset_index()
        out.append(e.assign(pollutant=p, ln=np.log(e.v)))
    return pd.concat(out, ignore_index=True)
