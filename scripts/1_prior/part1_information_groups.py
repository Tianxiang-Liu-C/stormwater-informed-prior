"""Information-group analysis recomputed with the current Part 1 settings (part1_geo_smc.py): geometric-mean SMC,
McCarthy event thresholds, saved site-held-out folds, inverse-variance weighted HGB (same seeds).
Groups: G1 landscape (land-use %, area, HSG, canopy, slope, traffic), G2 socioeconomic, G3 river field,
G4 river lab, G5 co-monitored cross-class SMCs, G6 co-monitored same-class SMCs (same-class = other metals for a
metal, other of TSS/TN/TP otherwise; each co-pollutant used only if it meets its own threshold; same monitoring
period as the target, as in the current co-monitored scenario).
All 64 subsets; the empty subset is the national mean. Output: out-of-fold NSE per pollutant and subset,
<OUTPUT_ROOT>/geo_smc/part1_information_groups_64.csv (Fig. 2; Supplementary Figs 3 and 4)."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part1_layers_landuse_pct as LP                            # noqa: E402

V3 = LP.V3
GROUPS = {"G1": LP.CAT_NEW, "G2": V3.SES, "G3": V3.RF, "G4": V3.RL}
METALS = ("Cu", "Pb", "Zn")


def main():
    K = G.thresholds()
    src = pd.read_csv(C.SRC / "site_table.csv", dtype={C.SITE: str}, low_memory=False)
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    for q, c in L.COLS.items():
        raw[q] = L.parse(raw[c])
    smc = {q: G.site_smc(raw, q) for q in L.COLS}
    rows = []
    for p in C.POLS:
        d0 = C.load(p, src)
        d = d0.drop(columns=[c for c in ("n", "y") if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
        for q in L.COLS:
            if q != p:
                s = smc[q]
                d[f"smc_{q}"] = d[C.SITE].map(s.y.where(s.n >= K[q]))
        d = d[d.n >= K[p]].reset_index(drop=True)
        y, n = d.y.to_numpy(float), d.n.to_numpy(float)
        R = float(np.nanmean(d.s2))
        same_set = METALS if p in METALS else ("TSS", "TN", "TP")
        groups = dict(GROUPS)
        groups["G5"] = [f"smc_{q}" for q in L.COLS if q != p and q not in same_set]
        groups["G6"] = [f"smc_{q}" for q in L.COLS if q != p and q in same_set]
        names = list(groups)
        for r_ in range(len(names) + 1):
            for sub in itertools.combinations(names, r_):
                pred = np.full(len(d), np.nan)
                cols = [c for g in sub for c in groups[g]]
                for k in sorted(d.fold.unique()):
                    tr, te = d.fold.ne(k).to_numpy(), d.fold.eq(k).to_numpy()
                    if not cols:
                        pred[te] = y[tr].mean(); continue
                    tau2 = max(y[tr].var() - np.mean(R / n[tr]), 1e-3)
                    w = 1 / (tau2 + R / n[tr])
                    X = d[cols].to_numpy(float)
                    pred[te] = C.hgb(30000 + int(k)).fit(X[tr], y[tr], sample_weight=w / w.mean()).predict(X[te])
                mse = np.mean((pred - y) ** 2)
                rows.append(dict(pollutant=p, subset="+".join(sub) if sub else "none", n_groups=len(sub),
                                 sites=len(d), rmse=np.sqrt(mse), nse=1 - mse / y.var(),
                                 **{g: g in sub for g in names}))
        print(p, len(d), "sites done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(G.OUT / "part1_information_groups_64.csv", index=False)
    chk = r[r.subset.isin(["G1+G2+G3+G4", "G1+G2+G3+G4+G5+G6"])].pivot(index="subset", columns="pollutant", values="nse")
    print(chk.round(3).to_string())


if __name__ == "__main__":
    main()
