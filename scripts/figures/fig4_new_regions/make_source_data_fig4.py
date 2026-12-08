# Source data for Fig. 4 (new regions; the figure drawn by fig4_v43.py in this folder), 2026-11-30.
# Everything comes from the same inputs and the same computations as the figure (fig4_parts.py: fig4_pack_B/ and
# si_plan/si_tables_draft_events.csv); written with the workbook layout of make_source_data.py (Info sheet + one sheet
# per panel) to <repo>/outputs/source_data/Source_Data_Fig4.xlsx.
# Usage: python make_source_data_fig4.py
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_parts as P                                                         # noqa: E402
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'figures')); sys.path.insert(0, REPO)
import make_source_data as SD                                                  # noqa: E402

# ---- a: events needed per region-pollutant pair, and the mean row
rows = []
for rg, pols in P.REG:
    for p in pols:
        k = {kind: float(P.KT.at[(rg, p), P.COL[kind]]) for kind in ('mon', 'us', 'cor')}
        rows.append({'Region': rg, 'Pollutant': 'TN (Kjeldahl N)' if (rg, p) == ('Netherlands', 'TN') else p,
                     'Sites': int(P.SITES[(rg, p)]), 'Monitoring only': k['mon'], 'US-mean prior': k['us'],
                     'Corrected US-mean prior': k['cor']})
a = pd.DataFrame(rows)
am = pd.DataFrame({'Approach': [P.NAME[k] for k in P.COL], 'Mean events needed (13 pairs)': [P.MEANK[k] for k in P.COL],
                   'Events saved, share of monitoring-only events (%)': [P.SHARE[k] for k in P.COL]})

# ---- b: single TSS sites, and the theoretical curves (as panel_sites of fig4_v43.py)
var = P.var; R_, Pn_, t2_ = (var.at['TSS', c] for c in ('R_between_storms_within_site', 'P_new_state', 'tau2_between_countries'))
ps = P.per_site[P.per_site.pollutant == 'TSS']
RT_ = float(ps.s2_within.median())
b = pd.DataFrame({'Region': ps.region, 'Site': ps.site, 'Site level relative to US mean': ps.obs_over_us,
                  'Events needed, monitoring only': ps.k_monitoring_only,
                  'Events saved, US-mean prior (filled)': ps.k_monitoring_only - ps.k_us_prior_country_term,
                  'Events saved, without the country term (open)': ps.k_monitoring_only - ps.k_us_prior_no_country_term})
xr = np.exp(np.linspace(np.log(0.1), np.log(10.0), 241)); kmon = P._needed(0.0, None, R_, 0.0, RT_)
bc = pd.DataFrame({'Site level relative to US mean': xr,
                   'Events saved, US-mean prior (solid curve)': [kmon - P._needed(float(np.log(x)), Pn_ + t2_, R_, 0.0, RT_) for x in xr],
                   'Events saved, without the country term (dashed curve)': [kmon - P._needed(float(np.log(x)), Pn_, R_, 0.0, RT_) for x in xr]})
bp = pd.DataFrame({'Quantity': ['Within-site variance (median of the TSS sites)', 'R (NSQD)', 'P0, US-mean prior alone',
                                'Country term tau2_US', 'P0 with the country term'],
                   'Value': [RT_, R_, Pn_, t2_, Pn_ + t2_]})

# ---- c: share of events saved over the 13 pairs as local sites are added (as panel_local of fig4_v43.py)
M = [0, 1, 2, 3, 4, 5]
g = P.lc[P.lc.variant == 'term']
kmon_p = g.groupby(['region', 'pollutant']).k_mon.first()
share = lambda col: 100 * float((kmon_p - col).sum() / kmon_p.sum())          # noqa: E731
kk = g.pivot_table(index=['region', 'pollutant'], columns='m', values='k')
kk = kk.reindex(columns=range(int(kk.columns.max()) + 1)).ffill(axis=1)
gl = P.lc[P.lc.variant == 'local']
kl = gl.pivot_table(index=['region', 'pollutant'], columns='m', values='k'); kl[0] = kmon_p
kl = kl.reindex(columns=range(int(kl.columns.max()) + 1)).ffill(axis=1)
c = pd.DataFrame({'Other local sites used': [str(m) for m in M] + ['All'],
                  'Corrected US-mean prior (solid), events saved (%)': [share(kk[m]) for m in M] + [share(kk.iloc[:, -1])],
                  'Same prior without the US mean (dashed), events saved (%)': [share(kl[m]) for m in M] + [share(kl.iloc[:, -1])]})
assert abs(c.iloc[0, 1] - P.SHARE['us']) < 0.05 and abs(c.iloc[-1, 1] - P.SHARE['cor']) < 0.05

SD.write(4, [('Fig. 4a', 'events needed to reach the target precision in each region-pollutant pair (each site held out in turn; '
                         '0 = the prior alone meets the target); TN in the Netherlands is Kjeldahl nitrogen'),
             ('Fig. 4a mean', 'mean over the 13 pairs and events saved as a share of the monitoring-only events (Mean row; '
                              'squares are the US-model and retrained US-model priors)'),
             ('Fig. 4b sites', 'TSS: events saved at each site by the US-mean prior with and without the country term, against '
                               'the site level relative to the US mean (below 0, more events than monitoring only)'),
             ('Fig. 4b curves', 'theoretical events saved (Supplementary Note 1, section 2) with the values in Fig. 4b values'),
             ('Fig. 4c', 'share of events saved over the 13 pairs as other local sites are added; one to five sites, mean of 40 '
                         'random draws per target site; All, all other local sites')],
         {'Fig. 4a': a, 'Fig. 4a mean': am, 'Fig. 4b sites': b, 'Fig. 4b curves': bc, 'Fig. 4b values': bp, 'Fig. 4c': c},
         {'Monitoring only': '0.00', 'US-mean prior': '0.00', 'Corrected US-mean prior': '0.00',
          'Mean events needed (13 pairs)': '0.00', 'Events saved, share of monitoring-only events (%)': '0.0',
          'Site level relative to US mean': '0.000', 'Events needed, monitoring only': '0.00',
          'Events saved, US-mean prior (filled)': '0.00', 'Events saved, without the country term (open)': '0.00',
          'Events saved, US-mean prior (solid curve)': '0.00', 'Events saved, without the country term (dashed curve)': '0.00',
          'Value': '0.000', 'Corrected US-mean prior (solid), events saved (%)': '0.0',
          'Same prior without the US mean (dashed), events saved (%)': '0.0'})
print(am.round(2).to_string(index=False)); print(c.round(1).to_string(index=False))
