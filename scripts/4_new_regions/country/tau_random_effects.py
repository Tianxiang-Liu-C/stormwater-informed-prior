# Between-country variance tau2 of typical urban stormwater levels, from ALL usable sources (several per country),
# separating the spread between countries from the spread between sources within a country.
# Input: a clean CSV with columns country, pollutant (TSS TN TP Cu Pb Zn), value (mg/L for TSS/TN/TP, ug/L for metals),
#        stat (median | geomean | mean | default | range_mid), include (1/0).
# Arithmetic means are converted to medians with the NSQD event-level median/mean ratio (as in between_country.py).
# USA = NSQD national level (exp of the mean ln site SMC), one value.
# Model per pollutant: ln v_ij = mu + a_i + e_ij, a_i ~ N(0, tau2) between countries, e_ij ~ N(0, s2w) between
# sources within a country. s2w is pooled over all pollutants (few countries have several sources for one pollutant).
# Estimates: (1) moments: tau2 = var(country means) - mean(s2w / m_i), floored at 0; (2) REML (statsmodels MixedLM,
# pollutant-specific s2w) where it converges. 90% interval of tau by resampling countries (2,000 resamples).
# Metals: also a pooled metal tau2 (Cu, Pb, Zn with a pollutant-specific mean).
# Usage: python tau_random_effects.py clean.csv out_prefix
import os
import sys, io
import numpy as np, pandas as pd
REPO = os.environ['SIP_REPO']                      # set by run_new_regions.py
sys.path.insert(0, REPO); sys.path.insert(0, REPO + r'\src')
import config, check_copollutant_leakage as L
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
P = ['TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn']
raw = pd.read_csv(config.NSQD_EVENTS, low_memory=False)
conv = {}
for p, col in L.COLS.items():          # within-site ratio geometric mean / arithmetic mean of EMCs, median over sites (>= 5 events)
    x = pd.DataFrame(dict(s=raw.LOCATION_Code, v=L.parse(raw[col])))
    x = x[x.v > 0]; gsz = x.groupby('s').v
    r = (gsz.apply(lambda v: np.exp(np.log(v).mean())) / gsz.mean())[gsz.size() >= 5]
    conv[p] = float(r.median())
print('mean -> median factors (within-site, NSQD):', {k: round(v, 2) for k, v in conv.items()})
NOUS = len(sys.argv) > 3 and sys.argv[3] == 'nous'
oof = pd.read_csv(os.environ['SIP_OUTPUT'] + r'\geo_smc\part1_geo_smc_oof.csv')
us = {p: float(np.exp(g.obs.mean())) for p, g in oof.groupby('pollutant')}

d = pd.read_csv(sys.argv[1]); d = d[(d.include == 1) & d.pollutant.isin(P)].copy()
if NOUS:
    d = d[d.flag_us == 0]
d['v'] = np.where(d.stat.eq('mean'), d.value * d.pollutant.map(conv), d.value)
d['ln'] = np.log(d.v.astype(float))
d = pd.concat([d, pd.DataFrame([dict(country='USA (NSQD)', pollutant=p, ln=np.log(us[p]), stat='geomean') for p in P])])

# pooled within-country between-source variance (countries with >= 2 sources for a pollutant)
ss =d.groupby(['country', 'pollutant']).ln.agg(lambda s: ((s - s.mean()) ** 2).sum())
df_ = d.groupby(['country', 'pollutant']).size() - 1
s2w = float(ss[df_ > 0].sum() / df_[df_ > 0].sum()) if (df_ > 0).any() else 0.0
print(f'pooled between-source variance within a country s2w = {s2w:.3f} (SD {np.sqrt(s2w):.2f}); '
      f'{int((df_ > 0).sum())} country-pollutant cells with >= 2 sources')


def mom(g):
    cm = g.groupby('country').ln.agg(['mean', 'size'])
    if len(cm) < 3:
        return np.nan, len(cm)
    return max(cm['mean'].var(ddof=1) - np.mean(s2w / cm['size']), 0.0), len(cm)


rng = np.random.default_rng(11)
rows = []
for p in P + ['metals pooled']:
    g = d[d.pollutant.isin(['Cu', 'Pb', 'Zn'])].copy() if p == 'metals pooled' else d[d.pollutant == p].copy()
    if p == 'metals pooled':      # remove pollutant-specific means
        g['ln'] = g.ln - g.groupby('pollutant').ln.transform('mean')
        cm = g.groupby(['country', 'pollutant']).ln.agg(['mean', 'size']).reset_index()
        t2 = max(cm['mean'].var(ddof=3) - np.mean(s2w / cm['size']), 0.0); nc = cm.country.nunique()
    else:
        t2, nc = mom(g)
    cs = g.country.unique(); bs = []
    for _ in range(2000):
        pick = rng.choice(cs, len(cs))
        gb = pd.concat([g[g.country == c].assign(country=f'{c}#{i}') for i, c in enumerate(pick)])
        if p == 'metals pooled':
            cmb = gb.groupby(['country', 'pollutant']).ln.agg(['mean', 'size']).reset_index()
            bs.append(max(cmb['mean'].var(ddof=3) - np.mean(s2w / cmb['size']), 0.0) if len(cmb) > 3 else np.nan)
        else:
            bs.append(mom(gb)[0])
    lo, hi = np.nanpercentile(np.sqrt(bs), [5, 95])
    reml = np.nan
    if p != 'metals pooled' and nc >= 4:
        try:
            import statsmodels.formula.api as smf
            m = smf.mixedlm('ln ~ 1', g, groups=g['country']).fit(reml=True)
            reml = float(m.cov_re.iloc[0, 0])
        except Exception:
            pass
    rows.append(dict(pollutant=p, countries=nc, sources=len(g), tau2=t2, tau=np.sqrt(t2), tau_lo90=lo, tau_hi90=hi, tau2_reml=reml))
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
t.to_csv(sys.argv[2] + '_tau.csv', index=False)
lv = d.groupby(['pollutant', 'country']).ln.mean().apply(np.exp).unstack(0)[P]
lv.to_csv(sys.argv[2] + '_levels.csv'); print(lv.round(3).to_string())
