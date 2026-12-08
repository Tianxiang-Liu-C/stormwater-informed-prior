# Prior 2 for Melbourne with RG and OJ added: the paper's part3_transfer_priors.py, run on the Melbourne site table plus
# the two new rows (build_rgoj_features.py). 'No local data' = gradient boosting on all NSQD sites with the 16 regional
# variables; 'retrained' = refitted with the other local sites (weight x W), for every hold-out of one and two sites.
# With extra=none it must reproduce the paper's Melbourne priors exactly. Scratch.
# Usage (from the country folder): python melb_aug_priors.py RGOJ_ROWS.csv OUT.pkl
import os
import sys, io, itertools, pickle, time
import numpy as np, pandas as pd
REPO = os.environ['SIP_REPO']                      # set by run_new_regions.py
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts', REPO + r'\scripts\1_prior'):
    sys.path.insert(0, p_)
import config, check_copollutant_leakage as L, compute_equivalent_events as C, part1_geo_smc as G, part3_transfer as T
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
EXTRA, OUTF = sys.argv[1], sys.argv[2]
K = G.thresholds()
src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
for q, c in L.COLS.items():
    raw[q] = L.parse(raw[c])
smc = {q: G.site_smc(raw, q) for q in L.COLS}
base = pd.read_csv(os.environ['SIP_MELB'] + r'\melbourne_site_table.csv')
extra = pd.read_csv(EXTRA)
paper = pickle.loads(T.PRIORS_FILE.read_bytes())
out = {}
for label, m in (('Melbourne (paper)', base), ('Melbourne + RG, OJ', pd.concat([base, extra], ignore_index=True))):
    for p in T.REGIONS['Melbourne']:
        t0 = time.time()
        d0 = C.load(p, src)
        d = d0.drop(columns=[c for c in ('n', 'y') if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
        d = d[d.n >= K[p]].reset_index(drop=True)
        y, n = d.y.to_numpy(float), d.n.to_numpy(float)
        R = float(np.nanmean(d.s2)); tau2 = max(y.var() - np.mean(R / n), 1e-3); wu = 1 / (tau2 + R / n)
        x = m[m[f'local_{p}_events'].fillna(0) >= 10].assign(obs=lambda z: z[f'local_{p}_log_smc'])   # external_tables
        x = x[x[f'local_{p}_events'].fillna(0) >= K[p]].reset_index(drop=True)
        unit = x.site.to_numpy().astype(object); cluster = x.site.to_numpy().astype(object)
        fb = [c for c in G.FEAT if c in x.columns and x[c].notna().any()]
        assert fb == T.REGIONAL_VARIABLES, (label, p, fb)
        # missing regional variables (RG/OJ ref_river_Pb: no Pb at any WMIS station within 50 km in 2019-2020) are left
        # missing; gradient boosting routes them as in the NSQD training data, which also has missing values
        obs = x.obs.to_numpy(float); wn = 1 / (tau2 + R / x[f'local_{p}_events'].to_numpy(float))
        Xall, Xn = d[fb].to_numpy(float), x[fb].astype(float).to_numpy()
        us = T.hfit(Xall, y, wu).predict(Xn)
        units = list(dict.fromkeys(unit)); fits = {}
        for r in (1, 2):
            for H in itertools.combinations(units, r):
                tr = ~np.isin(unit, H)
                fits[frozenset(H)] = T.hfit(np.vstack([Xall, Xn[tr]]), np.r_[y, obs[tr]], np.r_[wu, T.W * wn[tr]]).predict(Xn)
        out[(label, p)] = dict(site=x.site.to_numpy().astype(object), unit=unit, cluster=cluster, obs=obs, us=us,
                               nat=float(y.mean()), retrained=fits, variables=fb)
        if label == 'Melbourne (paper)':
            q = paper[('Melbourne', p)]
            same = list(q['site']) == list(x.site) and np.allclose(q['us'], us, rtol=0, atol=1e-12) and \
                all(np.allclose(q['retrained'][k], fits[k], rtol=0, atol=1e-12) for k in q['retrained'])
            print(f'{label} {p}: reproduces the paper priors: {same}', flush=True)
        else:
            print(f'{label} {p}: {len(x)} sites; prior 2 (no local data) / observed:',
                  {s: round(float(np.exp(u - o)), 2) for s, u, o in zip(x.site, us, obs)}, f'{time.time() - t0:.0f} s', flush=True)
open(OUTF, 'wb').write(pickle.dumps(out))
print('saved', OUTF)
