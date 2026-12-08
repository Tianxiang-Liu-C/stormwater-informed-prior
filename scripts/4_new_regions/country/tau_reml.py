# Pollutant-specific REML for ln v_ij = mu + a_i + e_ij (a_i ~ N(0, tau2) between countries, e_ij ~ N(0, s2) between
# sources within a country). Same cleaned input and conversions as tau_random_effects.py. 90% interval of tau by
# resampling countries. Usage: tau_reml.py clean.csv out_prefix [nous]
import os
import sys, io
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.argv += [] ; ARGS = sys.argv[1:]
exec(open('tau_random_effects.py', encoding='utf-8').read().split("# pooled within-country")[0].replace('sys.argv[1]', 'ARGS[0]').replace("len(sys.argv) > 3 and sys.argv[3] == 'nous'", "len(ARGS) > 2 and ARGS[2] == 'nous'"))

def reml(g):
    grp = [v.to_numpy() for _, v in g.groupby('country').ln]
    m = np.array([len(v) for v in grp], float); yb = np.array([v.mean() for v in grp])
    def nll(th):
        t2, s2 = np.exp(th)
        w = m / (s2 + m * t2); mu = np.sum(w * yb) / np.sum(w)
        q = 0.0
        for v, mi in zip(grp, m):
            r = v - mu; q += (np.sum(r ** 2) - t2 / (s2 + mi * t2) * np.sum(r) ** 2) / s2
        return np.sum((m - 1) * np.log(s2) + np.log(s2 + m * t2)) + q + np.log(np.sum(w))
    best = min((minimize(nll, x0, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000)) for x0 in
                ([np.log(.3), np.log(.3)], [np.log(.01), np.log(.5)], [np.log(1.), np.log(.1)])), key=lambda r: r.fun)
    t2, s2 = np.exp(best.x)
    return (t2 if t2 > 1e-4 else 0.0), s2, len(grp), int(m.sum()), int((m >= 2).sum())

rng = np.random.default_rng(12); rows = []
for p in P:
    g = d[d.pollutant == p]
    t2, s2, nc, ns, nmulti = reml(g)
    cs = g.country.unique(); bs = []
    for _ in range(1000):
        pick = rng.choice(cs, len(cs))
        gb = pd.concat([g[g.country == c].assign(country=f'{c}#{i}') for i, c in enumerate(pick)])
        bs.append(reml(gb)[0])
    lo, hi = np.percentile(np.sqrt(bs), [5, 95])
    cm = g.groupby('country').ln.mean()
    rows.append(dict(pollutant=p, countries=nc, sources=ns, countries_multi=nmulti, tau2=t2, tau=np.sqrt(t2), tau_lo90=lo,
                     tau_hi90=hi, s2_within=s2, sd_country_means=cm.std(ddof=1)))
t = pd.DataFrame(rows); print(t.round(3).to_string(index=False)); t.to_csv(ARGS[1] + '_reml_tau.csv', index=False)
