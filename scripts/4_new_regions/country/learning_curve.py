# Learning curve in the three test regions: monitored events needed when the prior of a target site uses m of the other
# local units (m = 0 ... all), the target unit always held out. Same Regions, event draws (seed E.SEED, one stream per
# region in the reported pollutant order) and bias-aware criterion as the reported runs, so that
#   m = 0, variant 'term'    reproduces 'US level + country term'   (NSQD R, P_new + tau2)
#   m = 0, variant 'noterm'  reproduces 'US level'
#   m = all, variant 'term'  reproduces 'Weighted local mean'
# Variants: 'term'   = US level with the country term, corrected with the m other local units (weighted_prior on a subset)
#           'noterm' = the same without the country term in the uncertainty of the regional level
#           'local'  = the m other local units only (no US level; undefined at m = 0)
# For 0 < m < all, the m units are drawn at random for every target site (REPS replicates); k = mean over replicates.
# Usage (from the country folder): python learning_curve.py OUT.csv
import os
import sys, io, os, json, pickle, time
OUTF = sys.argv[1]
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
sys.argv = ['item2_country_level_v5.py', os.getcwd(), 're_v5_reml_point.csv', 'nosamp']
src = open('item2_country_level_v5.py', encoding='utf-8').read()
exec(src[:src.index("APP = ['Monitoring only'")])     # pri, regions, R_nsqd, evs, ref, tau2, P_TKN, W_TKN, R_TKN, NAT_TKN
import numpy as np, pandas as pd
A = float(np.arcsinh(0.5)); REPS = 40; RG = SP + r'\regions'
t0 = time.time()


def needed_factor(arrs, e0):
    V = np.vstack(arrs); q = np.quantile(np.abs(V), 0.90, axis=0); ks = np.arange(1, len(q) + 1)
    over = np.flatnonzero(q >= A)
    if not len(over):
        return 0.0 if (e0 is not None and np.quantile(np.abs(np.asarray(e0, float)), 0.90) < A) else 1.0
    j = over[-1] + 1
    if j >= len(q):
        return np.inf
    return float(np.exp(np.interp(A, [q[j], q[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])))


def subset_prior(c, O, mu0, Vreg, Pstate, R0, variant):
    """Prior of a target site from the other local sites O (indices; may be empty). As weighted_prior.py on a subset."""
    if len(O) == 0:
        return mu0, R0, Pstate + Vreg
    R = float(np.mean(c.s2[O])); m = len(set(c.unit[O]))
    P_loc = max(float(np.var(c.y[O], ddof=1) - np.mean(R / c.nev[O])), 1e-3) if len(O) > 1 else Pstate
    lam = m / (m + E.NU); Pw = lam * P_loc + (1 - lam) * Pstate
    v = Pw + R / c.nev[O]
    if variant == 'local':
        prec = np.sum(1 / v); mreg = np.sum(c.y[O] / v) / prec
    else:
        prec = 1 / Vreg + np.sum(1 / v); mreg = (mu0 / Vreg + np.sum(c.y[O] / v)) / prec
    return mreg, R, Pw + 1 / prec


rows = []


def curve(region, p, c, mu0, P1, W1, R0, t2, draws, rng):
    n = len(c.y); units = list(c.units); U = len(units)
    kmon = needed_factor([draws[i] - c.y[i] for i in range(n)], None)
    others = [[u for u in units if u != c.unit[s]] for s in range(n)]
    for variant, Vreg in (('term', max(P1 - W1, 0) + t2), ('noterm', max(P1 - W1, 1e-3)), ('local', None)):
        for m in range(0, U):
            if variant == 'local' and m == 0:
                continue
            nrep = 1 if m in (0, U - 1) else REPS
            ks, rms, med, cov, sd = [], [], [], [], []
            for _ in range(nrep):
                mu, Rs, Ps = np.zeros(n), [], []
                for s in range(n):
                    S = others[s] if m >= len(others[s]) else (list(rng.choice(others[s], size=m, replace=False)) if m else [])
                    O = np.flatnonzero(np.isin(c.unit, S)) if len(S) else np.array([], int)
                    mu[s], R, P = subset_prior(c, O, mu0, Vreg, W1, R0, variant)
                    Rs.append(R); Ps.append(P)
                e0 = mu - c.y
                ks.append(needed_factor(T.update(c, (mu, Rs, Ps), draws), e0))
                rms.append(np.sqrt(np.mean(e0 ** 2))); med.append(np.median(e0))
                cov.append(np.mean(np.abs(e0) < 1.645 * np.sqrt(np.asarray(Ps)))); sd.append(np.sqrt(np.mean(Ps)))
            ks = np.asarray(ks, float); fin = np.isfinite(ks)
            rows.append(dict(region=region, pollutant=p, variant=variant, m=m, units=U, sites=n, reps=nrep,
                             k=float(ks[fin].mean()) if fin.any() else np.nan, k_q10=float(np.quantile(ks[fin], 0.1)) if fin.any() else np.nan,
                             k_q90=float(np.quantile(ks[fin], 0.9)) if fin.any() else np.nan, not_reached=int((~fin).sum()),
                             k_mon=kmon, level_ratio=float(np.exp(np.mean(med))), rms_fold=float(np.exp(np.mean(rms))),
                             cover90=float(np.mean(cov)), prior_sd=float(np.mean(sd))))
    print(region, p, 'units', U, 'sites', n, f'{time.time() - t0:.0f} s', flush=True)


# ---------------- Netherlands (paper Regions; Dutch TN on the NSQD TKN basis)
rng = np.random.default_rng(20261126)
rng2 = np.random.default_rng(E.SEED)
for p in T.REGIONS['Netherlands']:
    c = T.Region.load(pri[('Netherlands', p)], evs['Netherlands'], p); draws = T.draw_events(c, rng2)
    tkn = p == 'TN'
    curve('Netherlands', p, c, NAT_TKN if tkn else c.nat, P_TKN if tkn else ref[(p, 'National mean (new state)')],
          W_TKN if tkn else ref[(p, 'State mean')], R_TKN if tkn else R_nsqd[p], tau2[p], draws, rng)

# ---------------- Australia (Melbourne + RG, OJ), as melb_aug2.py
pri2 = pickle.load(open(RG + r'\melb_aug_priors.pkl', 'rb'))
mel = evs['Melbourne']; dan = pd.read_csv(RG + r'\dandenong_events.csv')
rng2 = np.random.default_rng(E.SEED)
for p in ['TSS', 'TN', 'TP']:
    q = pri2[('Melbourne + RG, OJ', p)]; evd = {}
    for s in q['site']:
        if s in ('RG', 'OJ', 'BI', 'DC'):
            v = np.log(dan[dan.site == s][p].dropna().to_numpy()); evd[s] = v[np.isfinite(v)]
        else:
            evd[s] = mel[(mel.pollutant == p) & (mel.site == s)].ln.to_numpy()
    c = T.Region(q, evd); draws = T.draw_events(c, rng2)
    curve('Australia', p, c, c.nat, ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], tau2[p], draws, rng)

# ---------------- Sweden (15 sites), as sweden_prior2.py
pris = pickle.load(open(RG + r'\sweden_p2_priors.pkl', 'rb'))
TAUS = pd.read_csv(RG + r'\tau_test_sweden.csv').set_index('pollutant').tau2
ev = pd.read_csv(RG + r'\sweden_all_events.csv'); ev['code'] = ev.site.str.split().str[0]
ev = ev[ev.value > 0].copy(); ev['ln'] = np.log(ev.value)
rng2 = np.random.default_rng(E.SEED)
for p, q in pris.items():
    evd = {s: ev[(ev.pollutant == p) & (ev.code == s)].ln.to_numpy() for s in q['site']}
    c = T.Region(dict(q, nat=pri[('Netherlands', p)]['nat']), evd); draws = T.draw_events(c, rng2)
    curve('Sweden', p, c, c.nat, ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], TAUS[p], draws, rng)

t = pd.DataFrame(rows); t['saved'] = 100 * (t.k_mon - t.k) / t.k_mon
t.to_csv(OUTF, index=False)

# ---------------- checks against the reported numbers
nl = pd.read_csv(RG + r'\nl_tkn_check.csv'); nl = nl[nl.region == 'Netherlands']
nl = nl[~((nl.pollutant == 'TN') & (nl.approach == 'US level'))].replace({'US level (TKN)': 'US level'})
me = pd.read_csv(RG + r'\melb_aug2.csv'); me = me[me.set == 'Melbourne + RG, OJ'].assign(region='Australia')
sw = pd.read_csv(RG + r'\sweden_p2_eval.csv').assign(region='Sweden')
rep = pd.concat([x[['region', 'pollutant', 'approach', 'k_factor']] for x in (nl, me, sw)]).set_index(['region', 'pollutant', 'approach']).k_factor
worst = 0.0
for (rg, p), g in t.groupby(['region', 'pollutant']):
    U = int(g.units.iloc[0])
    for variant, m, a in (('term', 0, 'US level + country term'), ('noterm', 0, 'US level'), ('term', U - 1, 'Weighted local mean')):
        kk = float(g[(g.variant == variant) & (g.m == m)].k.iloc[0]); worst = max(worst, abs(kk - rep[(rg, p, a)]))
    worst = max(worst, abs(float(g.k_mon.iloc[0]) - rep[(rg, p, 'Monitoring only')]))
print('max |difference| from the reported events needed (m = 0, m = all, monitoring only):', worst)
print(t[t.variant == 'term'].pivot_table(index=['region', 'pollutant'], columns='m', values='saved').round(0).to_string())
