# Sweden (all 15 sites) with prior 2: the paper's part3_transfer_priors.py applied to the Swedish site table (16 regional
# variables from sweden_vars: SCB socioeconomic block, MVM/SMHI river block, catchment area from the database), then the
# same evaluation as melb_aug2.py (all priors, both criteria, cluster bootstrap over cities). Scratch.
# Usage (from the country folder): python sweden_prior2.py SITE_ROWS.csv OUT_PREFIX
import os
import sys, io, itertools, pickle, json, time
import numpy as np, pandas as pd
REPO = os.environ['SIP_REPO']                      # set by run_new_regions.py
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts', REPO + r'\scripts\1_prior'):
    sys.path.insert(0, p_)
import config, check_copollutant_leakage as L, compute_equivalent_events as C, part1_geo_smc as G
import part3_events_by_method as E, part3_transfer as T
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
exec(open('weighted_prior.py', encoding='utf-8').read())
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
ROWS, PREF = sys.argv[1], sys.argv[2]
K = G.thresholds(); A = float(np.arcsinh(0.5)); POL = ['TSS', 'Cu', 'Pb', 'Zn']
ref = pd.read_csv(E.OUT / 'p0_reference_nsqd.csv').set_index(['pollutant', 'prior']).P0_ref
R_nsqd = T.nsqd_R()
TAU = pd.read_csv(SP + r'\regions\tau_test_sweden.csv').set_index('pollutant')
LEV = json.load(open(SP + r'\regions\levels_sweden.json'))
pri_paper = pickle.loads(T.PRIORS_FILE.read_bytes())
rows = pd.read_csv(ROWS)                       # one row per site: site, city, 16 regional variables
ev = pd.read_csv(SP + r'\regions\sweden_all_events.csv'); ev['code'] = ev.site.str.split().str[0]
ev = ev[ev.value > 0].copy(); ev['ln'] = np.log(ev.value)

# ---- priors (part3_transfer_priors.py logic)
src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
for q, c in L.COLS.items():
    raw[q] = L.parse(raw[c])
smc = {q: G.site_smc(raw, q) for q in L.COLS}
pri = {}
for p in POL:
    d0 = C.load(p, src)
    d = d0.drop(columns=[c for c in ('n', 'y') if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
    d = d[d.n >= K[p]].reset_index(drop=True)
    y, n = d.y.to_numpy(float), d.n.to_numpy(float)
    R = float(np.nanmean(d.s2)); tau2 = max(y.var() - np.mean(R / n), 1e-3); wu = 1 / (tau2 + R / n)
    e = ev[ev.pollutant == p]; cnt = e.groupby('code').size(); obs_ = e.groupby('code').ln.mean()
    x = rows[rows.site.isin(cnt[cnt >= K[p]].index)].sort_values('site').reset_index(drop=True)   # order as region_transfer.py
    if len(x) < 3:
        print(p, 'fewer than 3 sites'); continue
    x['obs'] = x.site.map(obs_); x['events'] = x.site.map(cnt)
    fb = T.REGIONAL_VARIABLES
    Xall, Xn = d[fb].to_numpy(float), x[fb].astype(float).to_numpy()
    obs = x.obs.to_numpy(float); wn = 1 / (tau2 + R / x.events.to_numpy(float))
    us = T.hfit(Xall, y, wu).predict(Xn)
    unit = x.site.to_numpy().astype(object); fits = {}
    for r in (1, 2):
        for H in itertools.combinations(list(unit), r):
            tr = ~np.isin(unit, H)
            fits[frozenset(H)] = T.hfit(np.vstack([Xall, Xn[tr]]), np.r_[y, obs[tr]], np.r_[wu, T.W * wn[tr]]).predict(Xn)
    pri[p] = dict(site=unit, unit=unit, cluster=x.city.to_numpy().astype(object), obs=obs, us=us, nat=float(y.mean()),
                  retrained=fits, variables=fb)
    print(p, len(x), 'sites; prior 2 (no local data) / observed:', {s: round(float(np.exp(u - o)), 2) for s, u, o in zip(unit, us, obs)}, flush=True)
open(PREF + '_priors.pkl', 'wb').write(pickle.dumps(pri))

# ---- evaluation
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
out = []
rng2 = np.random.default_rng(E.SEED); brng = np.random.default_rng(T.BSEED)
for p, q in pri.items():
    evd = {s: ev[(ev.pollutant == p) & (ev.code == s)].ln.to_numpy() for s in q['site']}
    q = dict(q, nat=pri_paper[('Netherlands', p)]['nat'])          # the NSQD level used for every region
    c = T.Region(q, evd); n = len(c.y)
    P1, W1, R0, t2 = ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], TAU.at[p, 'tau2']
    mu = np.full(n, c.nat); lv = LEV.get(p)
    prs = {'US level': T.fixed_prior(c, mu, P1, R0), 'US level + country term': T.fixed_prior(c, mu, P1 + t2, R0),
           'Country level': (T.fixed_prior(c, np.full(n, np.log(lv[0])), TAU.at[p, 's2_within'] * (1 + 1 / lv[1]), R0) if lv
                             else T.fixed_prior(c, mu, P1 + t2, R0)),
           'Local mean': T.strict_prior(c, T.local_mean, 'State mean', ref, p),
           'Weighted local mean': weighted_prior(c, mu, max(P1 - W1, 0) + t2, W1, E.NU),
           'No local data': T.fixed_prior(c, c.us, ref[(p, 'Regional model (new state)')], R0),
           'Retraining only': T.strict_prior(c, T.retrained, 'Regional model (monitored)', ref, p)}
    draws = T.draw_events(c, rng2)
    arrs = {'Monitoring only': [draws[i] - c.y[i] for i in range(n)]}; e0 = {'Monitoring only': None}
    for a, pr in prs.items():
        arrs[a] = T.update(c, pr, draws); e0[a] = np.asarray(pr[0]) - c.y
    nc = len(c.clusters); site_c = np.array([c.clusters.index(u) for u in c.cluster]); one = np.ones(n, int)
    bf = {a: [] for a in arrs}
    for _ in range(T.NB):
        mult = np.bincount(brng.integers(0, nc, nc), minlength=nc)[site_c]
        for a in arrs:
            bf[a].append(needed_factor(arrs[a], e0[a], mult))
    for a in arrs:
        cov = float(np.mean(np.abs(e0[a]) < 1.645 * np.sqrt(np.asarray(prs[a][2], float)))) if a in prs else np.nan
        out.append(dict(pollutant=p, approach=a, sites=n, clusters=nc, k_width=T.needed_from(arrs[a], e0[a], one),
                        k_factor=needed_factor(arrs[a], e0[a], one), lo_factor=np.nanquantile(bf[a], 0.025),
                        hi_factor=np.nanquantile(bf[a], 0.975), cover90=cov,
                        prior_over_obs=float(np.exp(np.median(e0[a]))) if e0[a] is not None else np.nan))
    print(p, 'evaluated', flush=True)
t = pd.DataFrame(out)
mon = t[t.approach == 'Monitoring only'].set_index('pollutant')
for col in ('width', 'factor'):
    t['saved_' + col] = 100 * (t.pollutant.map(mon['k_' + col]) - t['k_' + col]) / t.pollutant.map(mon['k_' + col])
t.to_csv(PREF + '_eval.csv', index=False)
P = list(dict.fromkeys(t.pollutant))
for a in ['Monitoring only', 'US level', 'US level + country term', 'Country level', 'Local mean', 'Weighted local mean',
          'No local data', 'Retraining only']:
    z = t[t.approach == a].set_index('pollutant')
    extra = '' if a == 'Monitoring only' else f"  | saved {z.saved_factor.median():.0f}% cover {z.cover90.mean():.2f}"
    print(f'{a:26s} ' + ' | '.join(f"{p} {z.at[p, 'k_factor']:.1f}" for p in P) + f'  | total {z.k_factor.sum():.1f}' + extra)
