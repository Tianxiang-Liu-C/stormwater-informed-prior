"""How many events make an SMC? McCarthy-style event threshold on NSQD (the criterion of McCarthy et al. 2018, as in
our reproduction of their Melbourne analysis).

SMC = total load / total volume = sum(EMC_i V_i) / sum(V_i), original scale.
For k events drawn with replacement from a site's record, the estimate is the volume-weighted mean of the drawn
EMCs; ratio = estimate / full-record SMC; k* = first k at which 90% of the ratios lie within a factor
of 1.62 of 1 (precision.spread < precision.TARGET; src/precision.py).
k_geo: the same criterion for the geometric-mean SMC exp(mean ln EMC) (the SMC definition used in the paper).
Volumes: NSQD event runoff depth (Runoff_mm; drainage area is constant within a site, so depth is proportional to
volume). Only sites where every event has runoff are used for the volume-weighted version.
Also reported on the same sites: equal weights (plain arithmetic mean of EMCs), to show what the weighting changes,
and equal weights on all sites with >= MIN_N events (runoff not needed).
Output: <OUTPUT_ROOT>/mccarthy/mccarthy_threshold_sites.csv (k_geo sets the minimum events per pollutant).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import check_copollutant_leakage as L                            # noqa: E402
import compute_equivalent_events as C                            # noqa: E402
import precision as PR                                           # noqa: E402

RAW = config.NSQD_EVENTS
KMAX, B, MIN_N, SEED = 60, 2000, 15, 20260929
OUT = config.MCCARTHY_DIR


def first_k(emc, vol, rng, geometric=False):
    idx = rng.integers(0, len(emc), size=(B, KMAX))
    if geometric:
        lc = np.log(emc)
        ratio = np.exp(np.cumsum(lc[idx], axis=1) / np.arange(1, KMAX + 1) - lc.mean())
    else:
        truth = (emc * vol).sum() / vol.sum()
        ratio = np.cumsum(emc[idx] * vol[idx], axis=1) / np.cumsum(vol[idx], axis=1) / truth
    s = PR.spread(np.log(ratio), axis=0)                 # 90% of the estimates within a factor exp(s)
    ok = np.flatnonzero(s < PR.TARGET)
    return (ok[0] + 1 if len(ok) else np.nan), s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW, low_memory=False, dtype={C.SITE: str})
    runoff = pd.to_numeric(raw["Runoff_mm"], errors="coerce")
    rng = np.random.default_rng(SEED)
    rows = []
    for p, col in L.COLS.items():
        x = L.parse(raw[col])
        d = pd.DataFrame({"site": raw[C.SITE], "emc": x, "v": runoff}).loc[lambda t: t.emc > 0]
        for site, g in d.groupby("site"):
            if len(g) < MIN_N:
                continue
            emc = g.emc.to_numpy(float)
            full = bool((g.v > 0).all())
            ke, _ = first_k(emc, np.ones(len(emc)), rng)
            kg, _ = first_k(emc, None, rng, geometric=True)
            row = dict(pollutant=p, site=site, n_events=len(g), runoff_complete=full, k_equal=ke, k_geo=kg,
                       cv=emc.std(ddof=1) / emc.mean())
            if full:
                v = g.v.to_numpy(float)
                row["k_volume"], _ = first_k(emc, v, rng)
                row["ln_ratio_vw_to_geomean"] = np.log((emc * v).sum() / v.sum()) - np.log(emc).mean()
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "mccarthy_threshold_sites.csv", index=False)
    P = list(L.COLS)
    vol = r[r.runoff_complete]
    t = pd.DataFrame({
        "sites (runoff complete)": vol.groupby("pollutant").size(),
        "k* volume-weighted, median": vol.groupby("pollutant").k_volume.median(),
        "k* volume-weighted, IQR": vol.groupby("pollutant").k_volume.quantile(.25).astype(str) + "-" +
                                   vol.groupby("pollutant").k_volume.quantile(.75).astype(str),
        "k* equal weights, same sites": vol.groupby("pollutant").k_equal.median(),
        "sites (all, >= 15 events)": r.groupby("pollutant").size(),
        "k* geometric mean, all sites": r.groupby("pollutant").k_geo.median(),
        "k* geometric mean, all, IQR": r.groupby("pollutant").k_geo.quantile(.25).astype(str) + "-" +
                                       r.groupby("pollutant").k_geo.quantile(.75).astype(str),
        "k* equal weights, all sites": r.groupby("pollutant").k_equal.median(),
        "k* equal weights, all, IQR": r.groupby("pollutant").k_equal.quantile(.25).astype(str) + "-" +
                                      r.groupby("pollutant").k_equal.quantile(.75).astype(str),
        "vol-weighted / geometric mean": np.exp(vol.groupby("pollutant").ln_ratio_vw_to_geomean.median()),
    }).T[P]
    print(f"Target precision (90% of estimates within a factor {PR.FACTOR:.2f}), sites with >= {MIN_N} events")
    print(t.to_string())
    ev = pd.read_csv(RAW, low_memory=False, dtype={C.SITE: str})
    print("\nNSQD sites with at least k events (any runoff):")
    cnt = {}
    for p, col in L.COLS.items():
        s = ev[L.parse(ev[col]) > 0].groupby(C.SITE).size()
        cnt[p] = {k: int((s >= k).sum()) for k in (3, 5, 10, 15, 20, 30)}
    print(pd.DataFrame(cnt)[P].to_string())


if __name__ == "__main__":
    main()
