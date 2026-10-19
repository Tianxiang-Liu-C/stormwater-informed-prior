"""Dutch (STOWA) storm events.

Import-only: trimmed from the authors' calibrate_nl_local.py (Netherlands folder) to the event loader used by the
release.
  events()  one row per location and day (mean of the samples taken that day) of runoff water ('Afstromend
            hemelwater') with a positive concentration: loc, date, v, pollutant, ln = ln v.
            TN = Kjeldahl nitrogen. Source: config.NL_DIR / stowa_numeric.pkl (the 'Database numeriek' sheet of the
            STOWA 2020-05 stormwater database, see data/README.md).
"""
import numpy as np
import pandas as pd

import config

SRC_COL = {"TSS": "onopgeloste bestanddelen", "TP": "fosfaat totaal", "TN": "stikstof Kjeldahl", "Cu": "koper",
           "Pb": "lood", "Zn": "zink"}


def events():
    d = pd.read_pickle(config.NL_DIR / "stowa_numeric.pkl")
    d = d[d["Type bemonsterd water"].eq("Afstromend hemelwater")].copy()
    d["date"] = pd.to_datetime(d["Datum/tijd begin monstername"], errors="coerce").dt.date
    d["loc"] = d["loc"].str.strip()
    out = []
    for p, c in SRC_COL.items():
        x = d.assign(v=pd.to_numeric(d[c], errors="coerce"))
        x = x[x.v > 0]
        e = x.groupby(["loc", "date"]).v.mean().reset_index()
        out.append(e.assign(pollutant=p, ln=np.log(e.v)))
    return pd.concat(out, ignore_index=True)
