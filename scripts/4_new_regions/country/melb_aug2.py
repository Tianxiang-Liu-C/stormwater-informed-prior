# Melbourne with the upper Dandenong Creek sites added (RG, OJ; sensitivity + BI, + DC). Same priors, draws, bootstrap
# and both criteria as cross_country_factor.py; the McCarthy sites keep their order and come first, so the
# Melbourne-only run reproduces the reported Melbourne numbers. Scratch analysis.
# Usage (from the country folder): python melb_aug2.py PRIORS.pkl OUT.csv   (priors from melb_aug_priors.py: adds prior 2)
import os
import sys, io, os, json, pickle
import numpy as np, pandas as pd
REPO = os.environ['SIP_REPO']                      # set by run_new_regions.py
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts', REPO + r'\scripts\1_prior'):
    sys.path.insert(0, p_)
import config, part3_events_by_method as E, part3_transfer as T, part1_geo_smc as G
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
exec(open('weighted_prior.py', encoding='utf-8').read())
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
PRI2, OUTF = sys.argv[1], sys.argv[2]
pri2 = pickle.load(open(PRI2, 'rb'))
K = G.thresholds(); A = float(np.arcsinh(0.5))
ref = pd.read_csv(E.OUT / 'p0_reference_nsqd.csv').set_index(['pollutant', 'prior']).P0_ref
R_nsqd = T.nsqd_R()
TAU = pd.read_csv('re_v5_reml_point.csv').set_index('pollutant')
LEV = json.load(open(SP + r'\regions\levels_australia.json'))
pri = pickle.loads(T.PRIORS_FILE.read_bytes())
mel = E.event_tables(tuple(T.regions_available()))['Melbourne']
dan = pd.read_csv(SP + r'\regions\dandenong_events.csv')
MSITES = list(pri[('Melbourne', 'TSS')]['site'])

def needed_factor(arrs, e0, mult):
    V = np.vstack([a for a, m in zip(arrs, mult) for _ in range(m)])
    q = np.quantile(np.abs(V), 0.90, axis=0); ks = np.arange(1, len(q) + 1)
    over = np.flatnonzero(q >= A)
    if not len(over):
        if e0 is not None and np.quantile(np.abs(np.repeat(np.asarray(e0, float), mult)), 0.90) < A:
            return 0.0
        return 1.0
    j = over[-1] + 1
    if j >= len(q):
        return np.inf
    return float(np.exp(np.interp(A, [q[j], q[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])))

def region(p, label):
    q = pri2.get((label, p))
    if q is None:
        return None
    evd = {}
    for s in q['site']:
        if s in ('RG', 'OJ', 'BI', 'DC'):
            v = np.log(dan[dan.site == s][p].dropna().to_numpy()); evd[s] = v[np.isfinite(v)]
        else:
            evd[s] = mel[(mel.pollutant == p) & (mel.site == s)].ln.to_numpy()
    return T.Region(q, evd)

def priors(c, p):
    n = len(c.y); P1, W1, R0, t2 = ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], TAU.at[p, 'tau2']
    mu = np.full(n, c.nat); lv = LEV.get(p)
    return {'US level': T.fixed_prior(c, mu, P1, R0), 'US level + country term': T.fixed_prior(c, mu, P1 + t2, R0),
            'Country level': T.fixed_prior(c, np.full(n, np.log(lv[0])), TAU.at[p, 's2_within'] * (1 + 1 / lv[1]), R0),
            'Local mean': T.strict_prior(c, T.local_mean, 'State mean', ref, p),
            'Weighted local mean': weighted_prior(c, mu, max(P1 - W1, 0) + t2, W1, E.NU),
            'No local data': T.fixed_prior(c, c.us, ref[(p, 'Regional model (new state)')], R0),
            'Retraining only': T.strict_prior(c, T.retrained, 'Regional model (monitored)', ref, p)}

rows = []
for label in ('Melbourne (paper)', 'Melbourne + RG, OJ'):
    rng2 = np.random.default_rng(E.SEED); brng = np.random.default_rng(T.BSEED)
    for p in ['TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn']:
        c = region(p, label)
        if c is None:
            continue
        n = len(c.y); draws = T.draw_events(c, rng2); prs = priors(c, p)
        arrs = {'Monitoring only': [draws[i] - c.y[i] for i in range(n)]}; e0 = {'Monitoring only': None}
        for a, pr in prs.items():
            arrs[a] = T.update(c, pr, draws); e0[a] = np.asarray(pr[0]) - c.y
        nc = len(c.clusters); site_c = np.array([c.clusters.index(u) for u in c.cluster]); one = np.ones(n, int)
        bw, bf = {a: [] for a in arrs}, {a: [] for a in arrs}
        for _ in range(T.NB):
            mult = np.bincount(brng.integers(0, nc, nc), minlength=nc)[site_c]
            for a in arrs:
                bw[a].append(T.needed_from(arrs[a], e0[a], mult)); bf[a].append(needed_factor(arrs[a], e0[a], mult))
        for a in arrs:
            cov = float(np.mean(np.abs(e0[a]) < 1.645 * np.sqrt(np.asarray(prs[a][2], float)))) if a in prs else np.nan
            rows.append(dict(set=label, pollutant=p, approach=a, sites=n, site_list=' '.join(c.site), events=int(c.nev.sum()),
                             k_width=T.needed_from(arrs[a], e0[a], one), k_factor=needed_factor(arrs[a], e0[a], one),
                             lo_factor=np.nanquantile(bf[a], 0.025), hi_factor=np.nanquantile(bf[a], 0.975), cover90=cov,
                             prior_over_obs=float(np.exp(np.median(e0[a]))) if e0[a] is not None else np.nan,
                             level=float(np.exp(c.y.mean()))))
        print(label, p, 'sites', n, flush=True)
t = pd.DataFrame(rows)
mon = t[t.approach == 'Monitoring only'].set_index(['set', 'pollutant'])
for col in ('width', 'factor'):
    m = mon['k_' + col].reindex(pd.MultiIndex.from_frame(t[['set', 'pollutant']])).to_numpy()
    t['saved_' + col] = 100 * (m - t['k_' + col]) / m
t.to_csv(OUTF, index=False)
if os.path.exists(SP + r'\regions\cross_country_factor.csv'):   # earlier output, for comparison
    rep = pd.read_csv(SP + r'\regions\cross_country_factor.csv'); rep = rep[rep.region == 'Melbourne']
    chk = t[t.set == 'Melbourne (paper)'].merge(rep, on=['pollutant', 'approach'], suffixes=('', '_rep'))
    print('Melbourne-only reproduces cross_country_factor.csv:', len(chk), 'rows; max |dk| width',
          float(np.nanmax(np.abs(chk.k_width - chk.k_width_rep))), 'factor', float(np.nanmax(np.abs(chk.k_factor - chk.k_factor_rep))))
