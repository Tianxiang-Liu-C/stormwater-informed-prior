"""Priors of the target sites in the new regions (Methods, 'Priors without other local sites' and 'Priors with
other local sites'); step 16a of the release (README).

Sites: the Dutch storm-sewer sites and the Melbourne sites with at least the NSQD minimum number of events of the
pollutant (part1_mccarthy_threshold.py). Each site is held out in turn as the target; the other local sites are all
other sites of the region. For each region and pollutant:
  prior 1                  NSQD national mean: mean ln SMC of the NSQD sites
  prior 2, no local data   gradient boosting on all NSQD sites with the 16 site-information variables also available
                           in the region (part3_transfer.REGIONAL_VARIABLES), NSQD site weights 1 / (tau2 + R / n)
  prior 2, retrained       the same model refitted on the NSQD sites together with the other local sites, whose
                           weights are multiplied by W = 20; refitted for every hold-out set of one site (the target)
                           and of two (the target and the other local site whose error enters P0)
The mean of other local sites needs no fit (part3_transfer.local_mean). The bootstrap cluster of every site (Dutch
city, Melbourne site) is stored for the 95% intervals (part3_transfer_events.py).
Inputs: NSQD tables, the regional site tables (part1_no_monitoring.external_tables), the event thresholds
(<OUTPUT_ROOT>/mccarthy). Check: prior 2 without local data at the Dutch sites equals 'Model: Context' of
part3_initial_smc_nl_city_sites.csv (step 14).
Output: <OUTPUT_ROOT>/part3_generalization/part3_transfer_priors.pkl.
"""
import itertools
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import check_copollutant_leakage as L                            # noqa: E402
import compute_equivalent_events as C                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part1_no_monitoring as P1                                 # noqa: E402
import part3_transfer as T                                       # noqa: E402

EXT_KEY = {"Netherlands": "Netherlands (SI)", "Melbourne": "Melbourne"}


def main():
    config.P3_DIR.mkdir(parents=True, exist_ok=True)
    regions = T.regions_available()
    K = G.thresholds()
    src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    for q, c in L.COLS.items():
        raw[q] = L.parse(raw[c])
    smc = {q: G.site_smc(raw, q) for q in L.COLS}
    ext = P1.external_tables(tuple(EXT_KEY[r] for r in regions))
    nl_file = pd.read_csv(config.P3_DIR / "part3_initial_smc_nl_city_sites.csv")
    out = {}
    for ds in regions:
        for p in T.REGIONS[ds]:
            t0 = time.time()
            d0 = C.load(p, src)
            d = d0.drop(columns=[c for c in ("n", "y") if c in d0.columns]).merge(smc[p], left_on=C.SITE,
                                                                                   right_index=True)
            d = d[d.n >= K[p]].reset_index(drop=True)
            y, n = d.y.to_numpy(float), d.n.to_numpy(float)
            R = float(np.nanmean(d.s2))
            tau2 = max(y.var() - np.mean(R / n), 1e-3)
            wu = 1 / (tau2 + R / n)
            x = ext[(EXT_KEY[ds], p)].copy()
            x = x[x[f"local_{p}_events"].fillna(0) >= K[p]].reset_index(drop=True)
            unit = x.site.to_numpy().astype(object)
            cluster = (x.city if ds == "Netherlands" else x.site).to_numpy().astype(object)
            assert len(set(unit)) == len(unit)
            fb = [c for c in G.FEAT if c in x.columns and x[c].notna().any()]
            assert fb == T.REGIONAL_VARIABLES, (ds, p, fb)
            obs = x.obs.to_numpy(float)
            wn = 1 / (tau2 + R / x[f"local_{p}_events"].to_numpy(float))
            Xall, Xn = d[fb].to_numpy(float), x[fb].astype(float).to_numpy()
            us = T.hfit(Xall, y, wu).predict(Xn)
            if ds == "Netherlands":
                f0 = nl_file[(nl_file.pollutant == p) & (nl_file.method == "Model: Context")].set_index("site").pred
                assert list(f0.index) == list(x.site) and np.allclose(f0.to_numpy(), us, rtol=0, atol=1e-12)
            units = list(dict.fromkeys(unit))
            fits = {}
            for r in (1, 2):
                for H in itertools.combinations(units, r):
                    tr = ~np.isin(unit, H)
                    m = T.hfit(np.vstack([Xall, Xn[tr]]), np.r_[y, obs[tr]], np.r_[wu, T.W * wn[tr]])
                    fits[frozenset(H)] = m.predict(Xn)
            out[(ds, p)] = dict(site=x.site.to_numpy().astype(object), unit=unit, cluster=cluster, obs=obs, us=us,
                                nat=float(y.mean()), retrained=fits, variables=fb)
            print(f"{ds} {p}: {len(x)} sites, {len(set(cluster))} clusters, {len(fits)} retrained fits, "
                  f"{time.time() - t0:.0f} s", flush=True)
    T.PRIORS_FILE.write_bytes(pickle.dumps(out))
    print("saved", T.PRIORS_FILE)


if __name__ == "__main__":
    main()
