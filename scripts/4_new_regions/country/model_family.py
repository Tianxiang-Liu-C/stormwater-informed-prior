# Level family against model family (prior 2) in the 13 region-pollutant pairs, same two steps for both:
#   no local data      : centre + country term                      (L1 US level, M1 prior 2)
#   with local sites   : the same local correction of the centre    (L2 US level, M2 prior 2)
# plus the reported prior-2 variants for reference: M0 prior 2 without the country term, M3 prior 2 retrained.
# Local correction (weighted_prior.py written for a site-specific centre): site ln SMC = centre_s + regional offset +
# site deviation; offset ~ N(0, Vreg), Vreg = (P_new - P_within) + tau2; site deviation Pw = lam P_loc + (1 - lam)
# P_within; the offset is estimated from the other local sites' residuals (y_o - centre_o).
# Dutch TN is Kjeldahl N: the level family uses the NSQD TKN level; prior 2 (trained on TN) is shifted by the NSQD
# difference ln(TKN level) - ln(TN level) ('known difference corrected directly'); M0 is also given without the shift.
# Same Regions, event draws (seed E.SEED) and bias-aware criterion as the reported runs; no bootstrap intervals here.
# Usage (from the country folder): python model_family.py
import os
import sys, io, os, pickle
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
sys.argv = ['item2_country_level_v5.py', os.getcwd(), 're_v5_reml_point.csv', 'nosamp']
src = open('item2_country_level_v5.py', encoding='utf-8').read()
exec(src[:src.index("APP = ['Monitoring only'")])     # pri, regions, R_nsqd, evs, ref, P_TKN, W_TKN, R_TKN, NAT_TKN
exec(open('weighted_prior.py', encoding='utf-8').read())
import numpy as np, pandas as pd
A = float(np.arcsinh(0.5)); RG = SP + r'\regions'
T2 = pd.read_csv('re_v5_tauUS_point.csv').set_index('pollutant').tau2
T2S = pd.read_csv(RG + r'\tau_test_sweden_tauUS.csv').set_index('pollutant').tau2


def needed_factor(arrs, e0):
    V = np.vstack(arrs); q = np.quantile(np.abs(V), 0.90, axis=0); ks = np.arange(1, len(q) + 1)
    over = np.flatnonzero(q >= A)
    if not len(over):
        return 0.0 if (e0 is not None and np.quantile(np.abs(np.asarray(e0, float)), 0.90) < A) else 1.0
    j = over[-1] + 1
    if j >= len(q):
        return np.inf
    return float(np.exp(np.interp(A, [q[j], q[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])))


def corrected(c, mu, Vreg, Pwithin, NU):
    """weighted_prior for a site-specific centre mu (identical to weighted_prior when mu is constant)."""
    n = len(c.y); m_, Rs, Ps = [], [], []
    for s in range(n):
        o = np.flatnonzero(c.unit != c.unit[s])
        R = float(np.mean(c.s2[o])); m = len(set(c.unit[o])); res = c.y[o] - mu[o]
        P_loc = max(float(np.var(res, ddof=1) - np.mean(R / c.nev[o])), 1e-3) if len(o) > 1 else Pwithin
        lam = m / (m + NU); Pw = lam * P_loc + (1 - lam) * Pwithin
        v = Pw + R / c.nev[o]; prec = 1 / Vreg + np.sum(1 / v)
        m_.append(mu[s] + np.sum(res / v) / prec); Rs.append(R); Ps.append(Pw + 1 / prec)
    return np.array(m_), Rs, Ps


rows = []


def run(region, p, c, lvl, P1, W1, R0, t2, draws, shift=0.0):
    n = len(c.y); mu = np.full(n, lvl); us = np.asarray(c.us, float) + shift
    Pm, Wm = float(ref[(p, 'Regional model (new state)')]), float(ref[(p, 'Regional model (monitored)')])
    prs = {'L1 US level + term': T.fixed_prior(c, mu, P1 + t2, R0),
           'L2 US level corrected': corrected(c, mu, max(P1 - W1, 0) + t2, W1, E.NU),
           'M0 prior 2 as reported': T.fixed_prior(c, np.asarray(c.us, float), Pm, R_nsqd[p]),
           'M0s prior 2 (known shift)': T.fixed_prior(c, us, Pm, R0),
           'M1 prior 2 + term': T.fixed_prior(c, us, Pm + t2, R0),
           'M2 prior 2 corrected': corrected(c, us, max(Pm - Wm, 0) + t2, Wm, E.NU),
           'M3 prior 2 retrained': T.strict_prior(c, T.retrained, 'Regional model (monitored)', ref, p)}
    chk = weighted_prior(c, mu, max(P1 - W1, 0) + t2, W1, E.NU)
    assert np.allclose(chk[0], prs['L2 US level corrected'][0]) and np.allclose(chk[2], prs['L2 US level corrected'][2])
    kmon = needed_factor([draws[i] - c.y[i] for i in range(n)], None)
    for name, pr in prs.items():
        e0 = np.asarray(pr[0], float) - c.y
        rows.append(dict(region=region, pollutant=p, sites=n, method=name, k_mon=kmon, k=needed_factor(T.update(c, pr, draws), e0),
                         cover=float(np.mean(np.abs(e0) < 1.645 * np.sqrt(np.asarray(pr[2], float)))),
                         centre_over_obs=float(np.exp(np.median(e0))), rmse=float(np.sqrt(np.mean(e0 ** 2)))))


rng2 = np.random.default_rng(E.SEED)
for p in T.REGIONS['Netherlands']:
    c = T.Region.load(pri[('Netherlands', p)], evs['Netherlands'], p); draws = T.draw_events(c, rng2); tkn = p == 'TN'
    run('Netherlands', p, c, NAT_TKN if tkn else c.nat, P_TKN if tkn else ref[(p, 'National mean (new state)')],
        W_TKN if tkn else ref[(p, 'State mean')], R_TKN if tkn else R_nsqd[p], T2[p], draws, shift=(NAT_TKN - c.nat) if tkn else 0.0)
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
    run('Australia', p, c, c.nat, ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], T2[p], draws)
pris = pickle.load(open(RG + r'\sweden_p2_priors.pkl', 'rb'))
ev = pd.read_csv(RG + r'\sweden_all_events.csv'); ev['code'] = ev.site.str.split().str[0]
ev = ev[ev.value > 0].copy(); ev['ln'] = np.log(ev.value)
rng2 = np.random.default_rng(E.SEED)
for p, q in pris.items():
    evd = {s: ev[(ev.pollutant == p) & (ev.code == s)].ln.to_numpy() for s in q['site']}
    c = T.Region(dict(q, nat=pri[('Netherlands', p)]['nat']), evd); draws = T.draw_events(c, rng2)
    run('Sweden', p, c, c.nat, ref[(p, 'National mean (new state)')], ref[(p, 'State mean')], R_nsqd[p], T2S[p], draws)

t = pd.DataFrame(rows); t['saved'] = t.k_mon - t.k; t['saved_pct'] = 100 * t.saved / t.k_mon
t.to_csv(RG + r'\model_family.csv', index=False)
pd.set_option('display.width', 250)
# reproduction of the reported runs
rep = pd.read_csv(SP + r'\fig4_pack_B\pairs.csv').set_index(['region', 'pollutant', 'prior']).events_needed
for name, key in (('L1 US level + term', 'us_prior_country_term'), ('L2 US level corrected', 'corrected_with_local_sites'),
                  ('M0 prior 2 as reported', 'site_model_no_local_data'), ('M3 prior 2 retrained', 'site_model_retrained')):
    z = t[t.method == name]
    d = max(abs(float(r_.k) - float(rep[(r_.region, r_.pollutant, key)])) for r_ in z.itertuples())
    print(f'reproduces {key:28s} max |d events| = {d:.2e}')
kmon = t[t.method == 'L1 US level + term'].k_mon
s = t.groupby('method', sort=False).agg(mean_needed=('k', 'mean'), mean_saved=('saved', 'mean'), median_pct=('saved_pct', 'median'),
                                        fewer=('saved', lambda v: int((v > 1e-9).sum())), worst_pct=('saved_pct', 'min'))
s['share_of_total_pct'] = 100 * s.mean_saved / float(kmon.mean())
cov = t.assign(w=t.sites * t.cover).groupby('method', sort=False).apply(lambda g: g.w.sum() / g.sites.sum())
s['coverage'] = cov
print('monitoring only: mean events', round(float(kmon.mean()), 2))
print(s.round(2).to_string())
print(t.pivot_table(index=['region', 'pollutant'], columns='method', values='k', sort=False).round(1).to_string())
print(t.pivot_table(index=['region', 'pollutant'], columns='method', values='centre_over_obs', sort=False).round(2).to_string())
print(t.pivot_table(index=['region', 'pollutant'], columns='method', values='rmse', sort=False).round(2).to_string())
