# Events needed site by site in the three test regions (the paper's criterion applied to one site at a time: first k
# from which 90% of that site's resampled estimates stay within a factor 1.62 of its observed SMC), with monitoring
# only, the US prior alone, the US prior with the country term, and the prior corrected with the other local sites.
# Same Regions, event draws and priors as the reported runs (learning_curve.py); Dutch TN on the NSQD TKN basis.
# Usage (from the country folder): python per_site_needed.py OUT.csv
import os
import sys, io, os, pickle, time
OUTF = sys.argv[1]
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
sys.argv = ['item2_country_level_v5.py', os.getcwd(), 're_v5_reml_point.csv', 'nosamp']
src = open('item2_country_level_v5.py', encoding='utf-8').read()
exec(src[:src.index("APP = ['Monitoring only'")])     # pri, regions, R_nsqd, evs, ref, tau2, P_TKN, W_TKN, R_TKN, NAT_TKN
exec(open('weighted_prior.py', encoding='utf-8').read())
import numpy as np, pandas as pd
A = float(np.arcsinh(0.5)); RG = SP + r'\regions'


def needed_one(arr, e0):
    """One site: arr = (draws, k) errors of the estimate after k = 1..KMAX events; e0 = error of the prior alone."""
    q = np.quantile(np.abs(arr), 0.90, axis=0); ks = np.arange(1, len(q) + 1)
    over = np.flatnonzero(q >= A)
    if not len(over):
        return 0.0 if (e0 is not None and abs(e0) < A) else 1.0
    j = over[-1] + 1
    if j >= len(q):
        return np.inf
    return float(np.exp(np.interp(A, [q[j], q[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])))


rows = []


def run(region, p, c, mu0, P1, W1, R0, t2, draws):
    n = len(c.y)
    prs = {'us_prior_no_country_term': T.fixed_prior(c, np.full(n, mu0), P1, R0),
           'us_prior_country_term': T.fixed_prior(c, np.full(n, mu0), P1 + t2, R0),
           'corrected_with_local_sites': weighted_prior(c, np.full(n, mu0), max(P1 - W1, 0) + t2, W1, E.NU)}
    upd = {a: T.update(c, pr, draws) for a, pr in prs.items()}
    for s in range(n):
        row = dict(region=region, pollutant=p, site=c.site[s], unit=c.unit[s], cluster=c.cluster[s], n_events=int(c.nev[s]),
                   s2_within=float(c.s2[s]), obs_over_us=float(np.exp(c.y[s] - mu0)),
                   k_monitoring_only=needed_one(draws[s] - c.y[s], None))
        for a, pr in prs.items():
            row['k_' + a] = needed_one(upd[a][s], float(np.asarray(pr[0])[s] - c.y[s]))
            row['prior_over_obs_' + a] = float(np.exp(np.asarray(pr[0])[s] - c.y[s]))
            row['inside90_' + a] = bool(abs(np.asarray(pr[0])[s] - c.y[s]) < 1.645 * np.sqrt(np.asarray(pr[2], float)[s]))
        rows.append(row)
    print(region, p, n, flush=True)


rng2 = np.random.default_rng(E.SEED)
for p in T.REGIONS['Netherlands']:
    c = T.Region.load(pri[('Netherlands', p)], evs['Netherlands'], p); draws = T.draw_events(c, rng2); tkn = p == 'TN'
    run('Netherlands', p, c, NAT_TKN if tkn else c.nat, P_TKN if tkn else ref[(p, 'National mean (new state)')],
        W_TKN if tkn else ref[(p, 'State mean')], R_TKN if tkn else R_nsqd[p], tau2[p], draws)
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
    run('Australia', p, c, c.nat, ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], tau2[p], draws)
pris = pickle.load(open(RG + r'\sweden_p2_priors.pkl', 'rb'))
TAUS = pd.read_csv(RG + r'\tau_test_sweden.csv').set_index('pollutant').tau2
ev = pd.read_csv(RG + r'\sweden_all_events.csv'); ev['code'] = ev.site.str.split().str[0]
ev = ev[ev.value > 0].copy(); ev['ln'] = np.log(ev.value)
rng2 = np.random.default_rng(E.SEED)
for p, q in pris.items():
    evd = {s: ev[(ev.pollutant == p) & (ev.code == s)].ln.to_numpy() for s in q['site']}
    c = T.Region(dict(q, nat=pri[('Netherlands', p)]['nat']), evd); draws = T.draw_events(c, rng2)
    run('Sweden', p, c, c.nat, ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], TAUS[p], draws)

t = pd.DataFrame(rows); t.to_csv(OUTF, index=False)
fin = np.isfinite(t.k_monitoring_only)
print('site-pollutant rows', len(t), '; monitoring only not reached within the event limit:', int((~fin).sum()))
z = t[t.pollutant == 'TSS'].sort_values('obs_over_us')
print(z[['region', 'site', 'n_events', 'obs_over_us', 'k_monitoring_only', 'k_us_prior_no_country_term', 'k_us_prior_country_term',
         'k_corrected_with_local_sites']].round(2).to_string(index=False))
