# REML point estimates of the between-country variance (tau2) and the between-source variance within a country (s2),
# per pollutant, in the layout of re_v5_reml_point.csv (pollutant, countries, sources, countries_multi, tau2, tau,
# s2_within). Same model and code as tau_reml.py (its reml()); the US level is read from the prior-model output of the
# working copy (part1_geo_smc_oof.csv), so it follows the site selection in force. The US level is not one of the fitted
# countries (2026-11-30): the country term measures how far other countries lie from it, and its own distance is 0.
# Usage (from the country folder): python make_reml_point.py CLEAN.csv OUT.csv
import os
import sys, io
import numpy as np, pandas as pd
CLEAN, OUTP = sys.argv[1], sys.argv[2]
ARGS = [CLEAN, 'unused']
src = open('tau_reml.py', encoding='utf-8').read()
exec(src.split('rng = np.random.default_rng(12)')[0].replace('ARGS = sys.argv[1:]', ''))   # d (ln values), reml(), P, us
rows = []
for p in P:
    t2, s2, nc, ns, nmulti = reml(d[(d.pollutant == p) & (d.country != 'USA (NSQD)')])
    rows.append(dict(pollutant=p, countries=nc, sources=ns, countries_multi=nmulti, tau2=t2, tau=np.sqrt(t2), s2_within=s2))
t = pd.DataFrame(rows); t.to_csv(OUTP, index=False)
print(t.round(4).to_string(index=False)); print('US levels:', {p: round(us[p], 4) for p in P})
