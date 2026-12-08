# Netherlands and Melbourne with the uncertainty-weighted local mean added to the reported approaches
# (item2_country_level_v5.py, run as: <country dir> re_v5_reml_point.csv nosamp). The reported approaches must reproduce.
# Usage (from the country folder): python item2_weighted.py <country dir> re_v5_reml_point.csv nosamp
import os
import sys
src = open('item2_country_level_v5.py', encoding='utf-8').read()
cut = src.index("APP = ['Monitoring only'")
head, tail = src[:cut], src[cut:]
exec(head)
exec(open('weighted_prior.py', encoding='utf-8').read())
tail = tail.replace("'Local mean', 'US level + local correction']", "'Local mean', 'US level + local correction', 'Weighted local mean']", 1)
old = "'US level + local correction': offset_prior(c, mu, W1 + vd, max(P1 - W1, 0) + tau2[p])}"
assert old in tail
tail = tail.replace(old, "'US level + local correction': offset_prior(c, mu, W1 + vd, max(P1 - W1, 0) + tau2[p]),\n"
                         "            'Weighted local mean': weighted_prior(c, mu, max(P1 - W1, 0) + vd + tau2[p], W1, E.NU)}")
tail = tail.replace("tag = ('_nosamp' if NOSAMP else '') + '_item2_v5'", "tag = ('_nosamp' if NOSAMP else '') + '_weighted'")
exec(tail)
if os.path.exists(OUTD + r'\item1_final_events_nosamp_item2_v5.csv'):   # earlier output, for comparison
    rep = pd.read_csv(OUTD + r'\item1_final_events_nosamp_item2_v5.csv')
    chk = t.merge(rep, on=['dataset', 'pollutant', 'approach'], suffixes=('', '_rep'))
    print('\nreported approaches reproduced:', len(chk), 'rows, max |dk| =', float(np.nanmax(np.abs(chk.k - chk.k_rep))))
for a in APP[1:]:
    z = t[t.approach == a]
    print(f'{a:30s} median saved NL+Melb {z.share.median():.0f}%  (NL {z[z.dataset == "Netherlands"].share.median():.0f}%, '
          f'Melbourne {z[z.dataset == "Melbourne"].share.median():.0f}%)  mean coverage {cv[cv.approach == a].cover90.mean():.2f}')
