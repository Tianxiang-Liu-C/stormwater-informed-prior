# Cross-country transfer under the bias-aware criterion (90% of estimates within a factor F = e^a of the observed SMC,
# a = asinh(0.5); identical to the paper's width < 1.0 criterion for unbiased estimates), with the paper's criterion
# alongside. All regions, all priors, the same event draws (seed E.SEED, one stream per region) and the same paired
# cluster bootstrap (seed T.BSEED, 500 resamples) as the reported runs.
#   Netherlands, Melbourne: priors of item2_weighted.py (US level, US level + country term, Country level, Local mean,
#                           US level + local correction, Weighted local mean) plus the paper's prior 2 without local data
#                           ('No local data') and retrained with the other local sites ('Retraining only')
#   Berlin, Berlin (OgRe only), Sweden: priors of region_transfer.py (no site-information variables there)
# Variant nl_tkn_check.py: Netherlands and Melbourne only, plus 'US level (TKN)' for Dutch TN (NSQD TKN level, P0 and R,
# the same basis as the country-term and weighted priors there). Same draws and bootstrap stream as cross_country_factor.py.
# Usage (from the country folder): python nl_tkn_check.py OUT.csv
import os
import sys, io, os
OUTF = sys.argv[1]
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
sys.argv = ['item2_weighted.py', os.getcwd(), 're_v5_reml_point.csv', 'nosamp']
exec(open('item2_weighted.py', encoding='utf-8').read())
import numpy as np, pandas as pd
A = float(np.arcsinh(0.5))
p0ref = ref

def needed_factor(arrs, e0, mult):
    V = np.vstack([a for a, m in zip(arrs, mult) for _ in range(m)])
    q = np.quantile(np.abs(V), 0.90, axis=0)
    ks = np.arange(1, len(q) + 1)
    over = np.flatnonzero(q >= A)
    if not len(over):
        if e0 is not None and np.quantile(np.abs(np.repeat(np.asarray(e0, float), mult)), 0.90) < A:
            return 0.0
        return 1.0
    j = over[-1] + 1
    if j >= len(q):
        return np.inf
    return float(np.exp(np.interp(A, [q[j], q[j - 1]], [np.log(ks[j]), np.log(ks[j - 1])])))

def evaluate(region_items, rows, brng):
    """region_items: list of (region, [(pollutant, Region, {approach: prior})]) in the reported stream order."""
    for ds, items in region_items:
        rng2 = np.random.default_rng(E.SEED)
        for p, c, prs in items:
            n = len(c.y); draws = T.draw_events(c, rng2)
            arrs = {'Monitoring only': [draws[i] - c.y[i] for i in range(n)]}; e0 = {'Monitoring only': None}
            cover = {}
            for a, pr in prs.items():
                arrs[a] = T.update(c, pr, draws); e0[a] = np.asarray(pr[0]) - c.y
                cover[a] = float(np.mean(np.abs(e0[a]) < 1.645 * np.sqrt(np.asarray(pr[2], float))))
            nc = len(c.clusters); site_c = np.array([c.clusters.index(u) for u in c.cluster]); one = np.ones(n, int)
            kw = {a: T.needed_from(arrs[a], e0[a], one) for a in arrs}; kf = {a: needed_factor(arrs[a], e0[a], one) for a in arrs}
            bw, bf = {a: [] for a in arrs}, {a: [] for a in arrs}
            for _ in range(T.NB):
                mult = np.bincount(brng.integers(0, nc, nc), minlength=nc)[site_c]
                for a in arrs:
                    bw[a].append(T.needed_from(arrs[a], e0[a], mult)); bf[a].append(needed_factor(arrs[a], e0[a], mult))
            for a in arrs:
                rows.append(dict(region=ds, pollutant=p, approach=a, sites=n, clusters=nc,
                                 k_width=kw[a], k_factor=kf[a],
                                 lo_factor=np.nanquantile(bf[a], 0.025), hi_factor=np.nanquantile(bf[a], 0.975),
                                 lo_width=np.nanquantile(bw[a], 0.025), hi_width=np.nanquantile(bw[a], 0.975),
                                 cover90=cover.get(a, np.nan),
                                 prior_over_obs=float(np.exp(np.median(e0[a]))) if e0[a] is not None else np.nan))
            print(ds, p, 'done', flush=True)

rows = []
# ---- Netherlands and Melbourne (one bootstrap stream over both, as in the reported runs)
items = []
for ds in regions:
    lst = []
    for p in T.REGIONS[ds]:
        c = reg[(ds, p)]; prs = dict(priors[(ds, p)])
        prs['No local data'] = T.fixed_prior(c, c.us, p0ref[(p, 'Regional model (new state)')], R_nsqd[p])
        prs['Retraining only'] = T.strict_prior(c, T.retrained, 'Regional model (monitored)', p0ref, p)
        if ds == 'Netherlands' and p == 'TN':
            prs['US level (TKN)'] = T.fixed_prior(c, np.full(len(c.y), NAT_TKN), P_TKN, R_TKN)
        lst.append((p, c, prs))
    items.append((ds, lst))
evaluate(items, rows, np.random.default_rng(T.BSEED))

t = pd.DataFrame(rows)
for col in ('width', 'factor'):
    mon = t[t.approach == 'Monitoring only'].set_index(['region', 'pollutant'])['k_' + col]
    t['saved_' + col] = 100 * (mon.reindex(pd.MultiIndex.from_frame(t[['region', 'pollutant']])).to_numpy() - t['k_' + col]) / \
        mon.reindex(pd.MultiIndex.from_frame(t[['region', 'pollutant']])).to_numpy()
t.to_csv(OUTF, index=False)
if os.path.exists(OUTD + r'\item1_final_events_nosamp_item2_v5.csv'):   # earlier output, for comparison only
    rep = pd.read_csv(OUTD + r'\item1_final_events_nosamp_item2_v5.csv')
    chk = t.merge(rep, left_on=['region', 'pollutant', 'approach'], right_on=['dataset', 'pollutant', 'approach'])
    print('reported (width) reproduced:', len(chk), 'rows, max |dk| =', float(np.nanmax(np.abs(chk.k_width - chk.k))))
five = pd.read_csv(os.environ['SIP_OUTPUT'] + r'\part3_generalization\transfer_five_approaches.csv')
chk2 = t.merge(five, left_on=['region', 'pollutant', 'approach'], right_on=['dataset', 'pollutant', 'approach'])
print('paper five-approach (width) reproduced:', len(chk2), 'rows, max |dk| =', float(np.nanmax(np.abs(chk2.k_width - chk2.k))))
