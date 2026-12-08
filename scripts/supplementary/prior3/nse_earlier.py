# Whole-state NSE of prior 2 and prior 3 (earlier co-pollutants) against the later-half SMC, from the per-site output of
# rank_prior3.py (same computation as the inline step that wrote nse_state_out_earlier.csv). Usage: nse_earlier.py DIR
import os, sys, numpy as np, pandas as pd
D = sys.argv[1]
d = pd.read_csv(rf'{D}\rank_prior3_sites_h3_c3_s10.csv', low_memory=False)
rows = []
for p, g in d.groupby('pollutant'):
    y = g.y_half.to_numpy(float); r = dict(pollutant=p, sites=len(g))
    for a in ['Prior 2 (site information)', 'Prior 3, earlier co-pollutants']:
        v = g[a].to_numpy(float); ok = np.isfinite(v)
        r[a] = 1 - np.mean((v[ok] - y[ok]) ** 2) / y[ok].var()
    rows.append(r)
pd.DataFrame(rows).set_index('pollutant').loc[['TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn']].to_csv(rf'{D}\nse_state_out_earlier.csv')
print('ok')
