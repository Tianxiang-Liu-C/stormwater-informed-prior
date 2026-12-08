# Data pack for the Fig. 4 design round: tidy CSVs built from the reported results (no new analysis here).
# Usage (from the country folder): python build_fig4_pack.py OUTDIR
import os
import sys, io, os, pickle
import numpy as np, pandas as pd
REPO = os.environ['SIP_REPO']                      # set by run_new_regions.py
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts', REPO + r'\scripts\1_prior'):
    sys.path.insert(0, p_)
import config, part3_events_by_method as E, part3_transfer as T
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
RG = SP + r'\regions'; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
POL = ['TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn']

# ---------- pairs.csv: events needed, every prior, 13 region-pollutant pairs
nl = pd.read_csv(RG + r'\nl_tkn_check.csv'); nl = nl[nl.region == 'Netherlands'].copy()
nl = nl[~((nl.pollutant == 'TN') & (nl.approach == 'US level'))]; nl.loc[nl.approach == 'US level (TKN)', 'approach'] = 'US level'
me = pd.read_csv(RG + r'\melb_aug2.csv'); me = me[me.set == 'Melbourne + RG, OJ'].assign(region='Australia')
sw = pd.read_csv(RG + r'\sweden_p2_eval.csv').assign(region='Sweden')
cols = ['region', 'pollutant', 'approach', 'sites', 'k_factor', 'lo_factor', 'hi_factor', 'cover90', 'prior_over_obs']
r = pd.concat([x[cols] for x in (nl, me, sw)], ignore_index=True)
NAME = {'Monitoring only': ('monitoring_only', 'Monitoring only'),
        'US level': ('us_prior_no_country_term', 'US prior without the country term'),
        'US level + country term': ('us_prior_country_term', 'US prior with the country term (no local data)'),
        'Country level': ('country_literature_level', "Prior centred on the country's own literature level"),
        'Local mean': ('local_mean', 'Mean of the other local sites'),
        'Weighted local mean': ('corrected_with_local_sites', 'Level corrected with other local sites'),
        'No local data': ('site_model_no_local_data', 'US site-information model, no local data'),
        'Retraining only': ('site_model_retrained', 'US site-information model retrained with local sites')}
r = r[r.approach.isin(NAME)].copy()
r['prior'] = r.approach.map(lambda a: NAME[a][0]); r['prior_label'] = r.approach.map(lambda a: NAME[a][1])
mon = r[r.prior == 'monitoring_only'].set_index(['region', 'pollutant']).k_factor
r['events_monitoring_only'] = [mon[(a, b)] for a, b in zip(r.region, r.pollutant)]
r['saved_pct'] = 100 * (r.events_monitoring_only - r.k_factor) / r.events_monitoring_only
r['level_obs_over_us'] = 1 / r.prior_over_obs.where(r.prior == 'us_prior_no_country_term')
r = r.rename(columns={'k_factor': 'events_needed', 'lo_factor': 'ci95_lo', 'hi_factor': 'ci95_hi', 'cover90': 'prior90_coverage_of_sites',
                      'prior_over_obs': 'prior_centre_over_observed_median'})
lv = r[r.prior == 'us_prior_no_country_term'].set_index(['region', 'pollutant']).level_obs_over_us
r['level_obs_over_us'] = [lv[(a, b)] for a, b in zip(r.region, r.pollutant)]
r.drop(columns='approach').to_csv(OUT + r'\pairs.csv', index=False)

# ---------- countries.csv and bands.csv: the 31-country compilation and the US prior intervals
loo = pd.read_csv(SP + r'\country\loo_country_v5.csv')
p0 = pd.read_csv(E.OUT / 'p0_reference_nsqd.csv').set_index(['pollutant', 'prior']).P0_ref
tau = pd.read_csv(SP + r'\country\re_v5_reml_point.csv').set_index('pollutant')
c = loo.assign(level_over_us=np.exp(loo.dev))[['pollutant', 'country', 'values', 'level_over_us', 'out_none', 'out_loo', 'tau2_loo']]
c = c.rename(columns={'values': 'n_literature_values', 'out_none': 'outside_us_prior_90', 'out_loo': 'outside_with_country_term_loo'})
c.to_csv(OUT + r'\countries.csv', index=False)
R_nsqd = T.nsqd_R()
v = []
for p in POL:
    Pn, Ps, t2, R = float(p0[(p, 'National mean (new state)')]), float(p0[(p, 'State mean')]), float(tau.at[p, 'tau2']), float(R_nsqd[p])
    v.append(dict(pollutant=p, R_between_storms_within_site=R, P_between_sites_within_state=Ps, P_new_state=Pn,
                  between_states=max(Pn - Ps, 0), tau2_between_countries=t2, within_country_between_sources=float(tau.at[p, 's2_within']),
                  n_countries=int(tau.at[p, 'countries']), n_values=int(tau.at[p, 'sources']),
                  us_prior_90_fold=float(np.exp(1.645 * np.sqrt(Pn))), with_country_term_90_fold=float(np.exp(1.645 * np.sqrt(Pn + t2))),
                  prior_worth_events_same_state=R / Ps, prior_worth_events_new_state=R / Pn, prior_worth_events_new_country=R / (Pn + t2)))
pd.DataFrame(v).to_csv(OUT + r'\variance.csv', index=False)

# ---------- sites.csv: observed SMC of every test site relative to the US level
pri = pickle.loads(T.PRIORS_FILE.read_bytes())
melb = pickle.load(open(RG + r'\melb_aug_priors.pkl', 'rb')); swe = pickle.load(open(RG + r'\sweden_p2_priors.pkl', 'rb'))
rows = []
def add(region, p, q, nat):
    for s, u, cl, o in zip(q['site'], q['unit'], q['cluster'], q['obs']):
        rows.append(dict(region=region, pollutant=p, site=s, unit=u, cluster=cl, smc_obs=float(np.exp(o)), us_level=float(np.exp(nat)),
                         obs_over_us=float(np.exp(o - nat))))
for p in POL:
    q = pri[('Netherlands', p)]
    nat = q['nat']
    if p == 'TN':                                  # Dutch TN is Kjeldahl N: compared with the NSQD TKN level
        ratio = float(nl[(nl.pollutant == 'TN') & (nl.approach == 'US level')].prior_over_obs.iloc[0])
        nat = np.log(ratio) + np.median(q['obs'])
    add('Netherlands', p, q, nat)
for p in ['TSS', 'TN', 'TP']:
    q = melb[('Melbourne + RG, OJ', p)]; add('Australia', p, q, q['nat'])
for p, q in swe.items():
    add('Sweden', p, q, pri[('Netherlands', p)]['nat'])
pd.DataFrame(rows).to_csv(OUT + r'\sites.csv', index=False)

# ---------- summary printed for the brief
k = r.pivot_table(index=['region', 'pollutant'], columns='prior', values='events_needed')
print('pairs:', len(k), ' priors:', list(k.columns))
for a in k.columns:
    if a != 'monitoring_only':
        s = 100 * (k['monitoring_only'] - k[a]) / k['monitoring_only']
        cv = r[r.prior == a]; cover = (cv.sites * cv.prior90_coverage_of_sites).sum() / cv.sites.sum()
        print(f'{a:28s} median saved {s.median():5.1f}%  pairs with fewer events {int((s > 0).sum()):2d}/13  site coverage of prior 90% interval {cover:.2f}')
print(pd.DataFrame(v).round(3).to_string(index=False))
print('sites:', len(rows), ' countries rows:', len(c))
