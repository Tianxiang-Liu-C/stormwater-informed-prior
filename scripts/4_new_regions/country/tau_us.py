# Between-country variance around the US level (option B, formula version):
#   tau2_US = tau2_REML + (mu_REML - ln US)^2
# tau2_REML, the between-source variance s2 and the mean mu come from the REML fit of tau_reml.py over the other countries;
# the US level is not one of the fitted countries (2026-11-30: its distance from itself is 0 by construction, which would
# pull the term down), it is only the centre. Also the leave-one-country-out check of this variance on the scale of
# national levels (2026-12-08, reported): a country's level is outside when |ln(level / US)| > 1.645 sqrt(tau2_US + s2/m),
# s2 the between-source variance within a country and m its number of values (out_level_loo; without the term out_level_none);
# out_none / out_all / out_loo are the earlier check against the site-scale prior interval sqrt(P + tau2_US).
# Usage (from the country folder): python tau_us.py CLEAN.csv REF_POINT.csv OUT_POINT.csv [OUT_LOO.csv REF_LOO.csv]
import os
import sys, io
import numpy as np, pandas as pd
CLEAN, REFP, OUTP = sys.argv[1], sys.argv[2], sys.argv[3]
LOO = sys.argv[4:6] if len(sys.argv) > 4 else None
ARGS = [CLEAN, 'unused']
src = open('tau_reml.py', encoding='utf-8').read()
exec(src.split('rng = np.random.default_rng(12)')[0].replace('ARGS = sys.argv[1:]', ''))   # d (ln values), reml(), P
p0 = pd.read_csv(os.environ['SIP_OUTPUT'] + r'\part3_generalization\p0_reference_nsqd.csv').set_index(['pollutant', 'prior']).P0_ref
US = 'USA (NSQD)'


def fit(g):
    """Reported REML fit plus its mean: tau2, s2, mu, counts."""
    t2, s2, nc, ns, nmulti = reml(g)
    cm = g.groupby('country').ln.agg(['mean', 'size']); w = cm['size'] / (s2 + cm['size'] * t2)
    return t2, s2, float(np.sum(w * cm['mean']) / np.sum(w)), nc, ns, nmulti


ref = pd.read_csv(REFP).set_index('pollutant'); rows, loo = [], []
for p in P:
    g = d[d.pollutant == p]; us = float(g[g.country == US].ln.iloc[0]); Pn = float(p0[(p, 'National mean (new state)')])
    g = g[g.country != US]                     # fit over the other countries only
    t2, s2, mu, nc, ns, nmulti = fit(g); off = mu - us; t2us = t2 + off ** 2
    rows.append(dict(pollutant=p, countries=nc, sources=ns, countries_multi=nmulti, tau2=t2us, tau=np.sqrt(t2us), s2_within=s2,
                     tau2_reml=t2, offset_ln=off, mean_over_us=float(np.exp(off))))
    if LOO:
        for c in sorted(set(g.country) - {US}):
            gc = g[g.country == c]; m = len(gc); t2c, s2c, muc = fit(g[g.country != c])[:3]; tc = t2c + (muc - us) ** 2
            dev = float(gc.ln.mean() - us)
            loo.append(dict(pollutant=p, country=c, values=m, dev=dev, tau2_loo=tc, tau2_all=t2us,
                            out_none=abs(dev) > 1.645 * np.sqrt(Pn), out_all=abs(dev) > 1.645 * np.sqrt(Pn + t2us),
                            out_loo=abs(dev) > 1.645 * np.sqrt(Pn + tc), out_level_loo=abs(dev) > 1.645 * np.sqrt(tc + s2c / m),
                            out_level_none=abs(dev) > 1.645 * np.sqrt(s2c / m), s2_within_loo=s2c,
                            tau2_reml_loo=t2c, offset_loo=muc - us))
t = pd.DataFrame(rows); t.to_csv(OUTP, index=False)
pd.set_option('display.width', 250)
print(t.round(4).to_string(index=False))
print('REML part against', REFP, ': max |d tau2| =', float(np.max(np.abs(t.tau2_reml.to_numpy() - ref.tau2.reindex(t.pollutant).to_numpy()))),
      ' max |d s2| =', float(np.max(np.abs(t.s2_within.to_numpy() - ref.s2_within.reindex(t.pollutant).to_numpy()))))
if LOO:
    z = pd.DataFrame(loo); z.to_csv(LOO[0], index=False)
    if len(LOO) > 1:                                     # comparison with an earlier file, when given
        old = pd.read_csv(LOO[1])
        k = z.merge(old, on=['pollutant', 'country'], suffixes=('', '_old'))
        print('leave-one-out against', LOO[1], ':', len(k), 'rows; max |d dev| =', float(np.max(np.abs(k.dev - k.dev_old))),
              ' max |d REML tau2| =', float(np.max(np.abs(k.tau2_reml_loo - k.tau2_loo_old))), ' out_none equal:', bool((k.out_none == k.out_none_old).all()))
    s = z.groupby('pollutant')[['out_none', 'out_all', 'out_loo', 'out_level_none', 'out_level_loo']].sum().loc[P]; s['n'] = z.groupby('pollutant').size(); s.loc['all'] = s.sum()
    print(s.to_string())
    print('share outside (%):', (z[['out_none', 'out_all', 'out_loo', 'out_level_none', 'out_level_loo']].mean() * 100).round(1).to_dict(),
          '| above the US level among out_loo:', int((z[z.out_loo].dev > 0).sum()), 'of', int(z.out_loo.sum()))
