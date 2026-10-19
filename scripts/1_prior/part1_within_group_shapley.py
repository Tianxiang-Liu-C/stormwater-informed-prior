"""Within-group attribution of the information-group gains (Fig. 2b) to individual variables.

For each pollutant, group g and context A (each of the 32 subsets of the other five groups), the gain
w_A(T) = NSE(A + T) - NSE(A) for subsets T of the variables in g is attributed to each variable by exact Shapley
values over refitted models (not importance of a fitted model). Attributions are averaged over the 32 contexts with
equal weight, as the group gain in Fig. 2b, so for each pollutant and group they sum to that gain. Same data, folds,
seeds and inverse-variance weighted HGB as part1_information_groups.py; the eight land-use percentages form one item
(land-use composition). Outputs (<OUTPUT_ROOT>/geo_smc): part1_within_group_shapley.csv (mean over contexts) and
part1_within_group_shapley_contexts.csv (per context). Run with OMP_NUM_THREADS=1; workers set by --jobs
(7232 variable sets x 5 folds per pollutant; Pb, the smallest, took 5.5 min with 8 workers on a 14-core laptop, all
six pollutants roughly 35-65 min).
Supplementary Fig. 12 and Supplementary Table 5."""
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from joblib import Parallel, delayed                             # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import part1_geo_smc as G                                        # noqa: E402
import part1_layers_landuse_pct as LP                            # noqa: E402

V3 = LP.V3
METALS = ("Cu", "Pb", "Zn")
LU = [c for c in LP.CAT_NEW if c.startswith("Percentage_")]
ITEMS = {
    "G1": {"Land use": LU, "Drainage area": ["Drainage_Area_Acres"], "Runoff (HSG)": ["hsg_runoff_score_catchment"],
           "Tree canopy": ["nlcd_tree_canopy_mean_catchment"], "Slope": ["slope_mean_deg_catchment_gnatsgo"],
           "Traffic": ["log1p_aadt_len_density_catchment"]},
    "G2": dict(zip(["Tract pop. density", "Tract poverty", "Tract commute", "County pop. density", "County poverty",
                    "County commute"], [[c] for c in V3.SES])),
    "G3": dict(zip(["Flow", "Conductance", "DO", "pH", "Turbidity"], [[c] for c in V3.RF])),
    "G4": dict(zip(["TSS", "TN", "TP", "Cu", "Pb", "Zn"], [[c] for c in V3.RL])),
}
JOBS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--jobs=")), 18))
assert sum(len(v) for v in ITEMS["G1"].values()) == len(LP.CAT_NEW) and \
    [c for v in ITEMS["G1"].values() for c in v] == list(LP.CAT_NEW)


def prepare():
    """Site tables per pollutant, exactly as in part1_information_groups.py."""
    K = G.thresholds()
    src = pd.read_csv(C.SRC / "site_table.csv", dtype={C.SITE: str}, low_memory=False)
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    for q, c in L.COLS.items():
        raw[q] = L.parse(raw[c])
    smc = {q: G.site_smc(raw, q) for q in L.COLS}
    out = {}
    for p in C.POLS:
        d0 = C.load(p, src)
        d = d0.drop(columns=[c for c in ("n", "y") if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
        for q in L.COLS:
            if q != p:
                s = smc[q]
                d[f"smc_{q}"] = d[C.SITE].map(s.y.where(s.n >= K[q]))
        d = d[d.n >= K[p]].reset_index(drop=True)
        same = METALS if p in METALS else ("TSS", "TN", "TP")
        items = {g: dict(v) for g, v in ITEMS.items()}
        items["G5"] = {q: [f"smc_{q}"] for q in L.COLS if q != p and q not in same}
        items["G6"] = {q: [f"smc_{q}"] for q in L.COLS if q != p and q in same}
        out[p] = (d, items)
    return out


def nse_of(X, y, n, folds, R):
    """Out-of-fold NSE of the weighted HGB on the columns of X (national mean when X has no columns)."""
    pred = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        if X.shape[1] == 0:
            pred[te] = y[tr].mean(); continue
        tau2 = max(y[tr].var() - np.mean(R / n[tr]), 1e-3)
        w = 1 / (tau2 + R / n[tr])
        pred[te] = C.hgb(30000 + int(k)).fit(X[tr], y[tr], sample_weight=w / w.mean()).predict(X[te])
    return 1 - np.mean((pred - y) ** 2) / y.var()


def run(p, d, items):
    names = list(items)
    order = [(g, it) for g in names for it in items[g]]                     # column order as in the 64-subset run
    y, n, folds = d.y.to_numpy(float), d.n.to_numpy(float), d.fold.to_numpy()
    R = float(np.nanmean(d.s2))
    full = {g: frozenset((g, it) for it in items[g]) for g in names}
    need = set()
    for g in names:
        others = [h for h in names if h != g]
        for r in range(len(others) + 1):
            for A in itertools.combinations(others, r):
                base = frozenset().union(*[full[h] for h in A]) if A else frozenset()
                for t in range(len(items[g]) + 1):
                    for T in itertools.combinations(items[g], t):
                        need.add(base | {(g, it) for it in T})
    need = sorted(need, key=lambda s: (len(s), sorted(s)))
    print(p, len(d), "sites,", len(need), "variable sets", flush=True)

    def cols(s):
        return [c for (g, it) in order if (g, it) in s for c in items[g][it]]
    vals = Parallel(n_jobs=JOBS, batch_size=8)(delayed(nse_of)(d[cols(s)].to_numpy(float), y, n, folds, R) for s in need)
    v = dict(zip(need, vals))
    rows, check = [], []
    for g in names:
        I, m = list(items[g]), len(items[g])
        others = [h for h in names if h != g]
        for r in range(len(others) + 1):
            for A in itertools.combinations(others, r):
                base = frozenset().union(*[full[h] for h in A]) if A else frozenset()
                vA = v[base]
                for j in I:
                    rest = [x for x in I if x != j]
                    phi = 0.0
                    for t in range(m):
                        wt = math.factorial(t) * math.factorial(m - t - 1) / math.factorial(m)
                        for T in itertools.combinations(rest, t):
                            S = base | {(g, x) for x in T}
                            phi += wt * (v[S | {(g, j)}] - v[S])
                    rows.append(dict(pollutant=p, group=g, item=j, context="+".join(A) if A else "none", phi=phi))
                check.append(dict(pollutant=p, group=g, context="+".join(A) if A else "none",
                                  gain=v[base | full[g]] - vA))
    full_nse = {"+".join(sub) if sub else "none": v[frozenset().union(*[full[h] for h in sub]) if sub else frozenset()]
                for r in range(len(names) + 1) for sub in itertools.combinations(names, r)}
    return pd.DataFrame(rows), pd.DataFrame(check), full_nse


def main():
    data = prepare()
    ref = pd.read_csv(G.OUT / "part1_information_groups_64.csv")
    per, chk = [], []
    for p, (d, items) in data.items():
        r, c, full_nse = run(p, d, items)
        rp = ref[ref.pollutant.eq(p)].set_index("subset").nse
        diff = max(abs(full_nse[s] - rp[s]) for s in rp.index)
        print(f"{p}: max |NSE - Fig. 2 run| over the 64 subsets = {diff:.2e}", flush=True)
        per.append(r); chk.append(c)
    per, chk = pd.concat(per), pd.concat(chk)
    per.to_csv(G.OUT / "part1_within_group_shapley_contexts.csv", index=False)
    mean = per.groupby(["pollutant", "group", "item"], sort=False).phi.mean().reset_index()
    tot = chk.groupby(["pollutant", "group"], sort=False).gain.mean().rename("group_gain").reset_index()
    mean = mean.merge(tot, on=["pollutant", "group"])
    mean["share"] = mean.phi / mean.group_gain
    mean.to_csv(G.OUT / "part1_within_group_shapley.csv", index=False)
    s = mean.groupby(["pollutant", "group"]).agg(sum_phi=("phi", "sum"), group_gain=("group_gain", "first"))
    print("max |sum of attributions - group gain| =", float((s.sum_phi - s.group_gain).abs().max()))
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
