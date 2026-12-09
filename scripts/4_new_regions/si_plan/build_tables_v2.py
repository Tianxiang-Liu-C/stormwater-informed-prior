# Drafts of the three supplementary tables for the new regions, in one HTML page (si_tables_draft.html):
#   A  how each prior is built (words only)        B  events needed, 3 x 2 design        C  the country term
# Names: US mean / US site model / Country literature (without local data; the US priors include the country term);
#        Corrected US mean / Retrained US site model / Local mean (with local sites).
# Final SI: A = Supplementary Table 8, B = Table 6, C = Table 5; final names US-mean, US-model, Literature, Corrected
#        US-mean, Retrained US-model and Local-mean prior (README.md).
# Data: option-B reruns (Netherlands nl_tkn_check_B3.csv, Melbourne melb_aug2_B2.csv, Sweden sweden_p2_B2_eval.csv).
import os
import os, html
import numpy as np, pandas as pd
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
RG, HERE = SP + r'\regions', os.path.dirname(os.path.abspath(__file__))
nl = pd.read_csv(RG + r'\nl_tkn_check_B3.csv'); nl = nl[nl.region == 'Netherlands'].copy()
nl = nl[~((nl.pollutant == 'TN') & (nl.approach == 'US level'))]; nl.loc[nl.approach == 'US level (TKN)', 'approach'] = 'US level'
me = pd.read_csv(RG + r'\melb_aug2_B2.csv'); me = me[me.set == 'Melbourne + RG, OJ'].assign(region='Australia')
sw = pd.read_csv(RG + r'\sweden_p2_B2_eval.csv').assign(region='Sweden')
# outside the Netherlands the site model without the country term is the reported 'No local data'
me = pd.concat([me, me[me.approach == 'No local data'].assign(approach='Prior 2 alone')])
sw = pd.concat([sw, sw[sw.approach == 'No local data'].assign(approach='Prior 2 alone')])
cols = ['region', 'pollutant', 'approach', 'sites', 'k_factor', 'lo_factor', 'hi_factor', 'cover90', 'prior_over_obs']
g = pd.concat([x[cols] for x in (nl, me, sw)], ignore_index=True).set_index(['region', 'pollutant', 'approach'])
PAIRS = [('Netherlands', p) for p in ('TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn')] + [('Sweden', p) for p in ('TSS', 'Cu', 'Pb', 'Zn')] + \
        [('Australia', p) for p in ('TSS', 'TN', 'TP')]
IDX = pd.MultiIndex.from_tuples(PAIRS)
NAME = {'Monitoring only': 'Monitoring only', 'US level + country term': 'US mean', 'Prior 2 + country term': 'US site model',
        'Country level': 'Country literature', 'Weighted local mean': 'Corrected US mean', 'Retraining only': 'Retrained US site model',
        'Local mean': 'Local mean', 'US level': 'US mean, no country term', 'Prior 2 alone': 'US site model, no country term'}
get = lambda col: pd.DataFrame({lab: [g.at[(rg, p, a), col] for rg, p in PAIRS] for a, lab in NAME.items()}, index=IDX)
K, LO, HI, CV, RT = get('k_factor'), get('lo_factor'), get('hi_factor'), get('cover90'), get('prior_over_obs')
NS = pd.Series([int(g.at[(rg, p, 'Monitoring only'), 'sites']) for rg, p in PAIRS], index=IDX)
mon = K['Monitoring only']
NOLIT = {('Netherlands', 'Pb'), ('Sweden', 'Cu'), ('Sweden', 'Zn')}
for pr in NOLIT:
    assert abs(K.at[pr, 'Country literature'] - K.at[pr, 'US mean']) < 1e-9


def summary(lab):
    k = K[lab]; sv = mon - k
    return dict(needed=k.mean(), saved=sv.mean(), share=100 * sv.sum() / mon.sum(), fewer=int((sv > 1e-9).sum()),
                median=float((100 * sv / mon).median()), cover=float((NS * CV[lab]).sum() / NS.sum()))


S = {lab: summary(lab) for lab in NAME.values() if lab != 'Monitoring only'}
pd.set_option('display.width', 250); print(pd.DataFrame(S).round(2).to_string())
K.round(3).to_csv(os.path.join(HERE, 'si_tables_draft_events.csv'))
REGLAB = {'Netherlands': 'Netherlands', 'Sweden': 'Sweden', 'Australia': 'Australia (Melbourne)'}
pname = lambda pr: 'TN (Kjeldahl N)' if pr == ('Netherlands', 'TN') else pr[1]


def cell(pr, lab, dash=False):
    if dash:
        return '–'
    s = f'{K.at[pr, lab]:.1f} ({LO.at[pr, lab]:.1f}–{HI.at[pr, lab]:.1f})'
    return f'<b>{s}</b>' if (lab != 'Monitoring only' and K.at[pr, lab] > mon[pr] + 1e-9) else s


CSS = ('body{font-family:Arial,sans-serif;font-size:12px;color:#111;margin:18px}table{border-collapse:collapse;margin-bottom:34px}'
       'th,td{padding:3px 9px;text-align:center;white-space:nowrap}th{font-weight:bold;vertical-align:bottom}td.l,th.l{text-align:left}'
       'td.w{white-space:normal;text-align:left;vertical-align:top;max-width:330px;padding:5px 9px}'
       'tr.top th{border-top:1.5px solid #111}tr.h2 th{border-bottom:1px solid #111}tr.reg td{font-weight:bold;text-align:left;padding-top:8px}'
       'tr.sum td{border-top:1px solid #111}tr.last td{border-bottom:1.5px solid #111}th.grp{border-bottom:1px solid #111}p{max-width:1080px;line-height:1.45}')
H = ['<html><head><meta charset="utf-8"><title>Supplementary tables, new regions (draft)</title><style>' + CSS + '</style></head><body>']

# ------------------------------------------------------------------ A: definitions in words
DEF = [('Without local data', None),
       ('US mean', 'Prior 1 variant', 'NSQD national mean.',
        'Error variance of the national mean at NSQD sites in states left out of its calculation, plus the country term.', 'NSQD value.'),
       ('US site model', 'Prior 2 variant',
        'Prediction for the target site by the model of site information without co-pollutants, fitted to all NSQD sites with the 16 variables available in the new regions.',
        'Error variance of this model at NSQD sites in states left out of training, plus the same country term.', 'NSQD value.'),
       ('Country literature', 'Target country',
        'Level of the target country in the literature compilation (mean over its sources; sources that overlap the test data removed).',
        'Variance between sources within a country, estimated from all compiled countries, times (1 + 1/<i>n</i>) for a country with <i>n</i> sources.', 'NSQD value.'),
       ('With local sites', None),
       ('Corrected US mean', 'Prior 1 variant',
        'Average of the US mean and the observed SMCs of the other local sites, each weighted by the inverse of its variance. It equals the US mean when there are no local sites and approaches the local mean as sites are added.',
        'Variance between the local sites, shrunk towards the NSQD within-state value when local sites are few, plus the remaining uncertainty of the regional level.',
        'Mean within-site variance of the other local sites.'),
       ('Retrained US site model', 'Prior 2 variant',
        'Prediction for the target site by the site model refitted to the NSQD sites together with the other local sites, each local site weighted 20 times.',
        'Cross-validated error variance at the other local sites (each predicted with itself and the target left out), shrunk towards the NSQD value of the model when local sites are few.',
        'Mean within-site variance of the other local sites.'),
       ('Local mean', 'Target country', 'Mean ln SMC of the other local sites.',
        'Cross-validated error variance of this mean at the other local sites, shrunk towards the NSQD within-state value when local sites are few.',
        'Mean within-site variance of the other local sites.')]
H.append('<p><b>Supplementary Table A | Priors used in the new regions.</b> Each prior is a centre and a variance; the Kalman filter also needs the '
         'variance between storm events at a site, <i>R</i>. The target site is always left out. Prior 1 and prior 2 are the NSQD national mean and the model of site '
         'information without co-pollutants of Figs. 2 and 3; the variants below differ from them in the variance (and, with local sites, in the centre). '
         'Country term, the variance of national levels around the US mean (Supplementary Note 2). Error variances are net of the sampling variance of the observed '
         'SMCs. Shrinkage: weight <i>m</i>/(<i>m</i> + 16) on the local value for <i>m</i> other local sites. Dutch TN is Kjeldahl nitrogen: the US mean, its variance and '
         '<i>R</i> are those of NSQD Kjeldahl nitrogen, and the prediction of the site model is shifted by the NSQD difference between Kjeldahl and total nitrogen. '
         'Equations (6)–(9) are in Methods.</p>')
H.append('<table><tr class="top h2"><th class="l">Prior</th><th class="l">Variant of</th><th class="l">Prior centre</th><th class="l">Prior variance</th><th class="l"><i>R</i></th></tr>')
for i, d in enumerate(DEF):
    if d[1] is None:
        H.append(f'<tr class="reg"><td colspan="5">{d[0]}</td></tr>')
    else:
        last = ' class="last"' if i == len(DEF) - 1 else ''
        H.append(f'<tr{last}><td class="l" style="vertical-align:top;padding-top:5px">&nbsp;&nbsp;{d[0]}</td><td class="l" style="vertical-align:top;padding-top:5px">{d[1]}</td>'
                 f'<td class="w">{d[2]}</td><td class="w">{d[3]}</td><td class="w" style="max-width:190px">{d[4]}</td></tr>')
H.append('</table>')

# ------------------------------------------------------------------ B: events needed, 3 x 2
MB = ['Monitoring only', 'US mean', 'US site model', 'Country literature', 'Corrected US mean', 'Retrained US site model', 'Local mean']
de = K['Retrained US site model'] - K['Corrected US mean']; sh = lambda c: 100 * (mon - K[c]) / mon
ds = sh('Retrained US site model') - sh('Corrected US mean'); dm = K['US site model'] - K['US mean']
mf = pd.read_csv(RG + r'\model_family.csv'); m2 = mf[mf.method == 'M2 prior 2 corrected'].set_index(['region', 'pollutant'])
l2 = mf[mf.method == 'L2 US level corrected'].set_index(['region', 'pollutant'])
m2_saved, m2_share, m2_fewer = float(m2.saved.mean()), 100 * float(m2.saved.sum() / m2.k_mon.sum()), int((m2.saved > 1e-9).sum())
m2_worse = int((m2.rmse.reindex(l2.index) > l2.rmse + 0.005).sum())
print('retrained vs corrected: fewer', int((de < -0.05).sum()), 'more', int((de > 0.05).sum()), 'median paired share diff', round(float(ds.median()), 1))
print('site model vs mean (no local data): fewer', int((dm < -0.05).sum()), 'more', int((dm > 0.05).sum()), 'same', int((dm.abs() <= 0.05).sum()))
print('site model + same correction: saved', round(m2_saved, 2), 'share', round(m2_share, 1), 'fewer', m2_fewer, 'centre error larger in', m2_worse, 'of 13')
H.append('<p><b>Supplementary Table B | Events needed in the new regions.</b> Monitored events needed to reach the target precision in the Netherlands, Sweden '
         'and Australia (Melbourne), each site held out in turn, with 95% intervals from 500 resamplings of cities (Netherlands, Sweden) or sites (Melbourne). '
         'Priors as in Supplementary Table A; without local data, the two US priors include the country term (Supplementary Table C gives them without it). '
         'Bold, more events than monitoring only; 0, the prior alone meets the target; –, no literature level for this pollutant (in the summary rows these two pairs '
         'take the US mean). With local sites, all other local sites are used (3–18); the corrected US mean then approaches the local mean by construction, and the US '
         f'mean matters when there are no or few local sites (Fig. 4c). The medians of the share saved differ between columns more than the events do: pair by pair, the '
         f'retrained US site model needed fewer events than the corrected US mean in {int((de < -0.05).sum())} pairs and more in {int((de > 0.05).sum())} '
         f'(median paired difference in the share saved, {float(ds.median()):.1f} percentage points). Without local data, the US site model needed fewer events than the '
         f'US mean in {int((dm < -0.05).sum())} pair and more in {int((dm > 0.05).sum())}. Correcting the US site model with the local sites in the same way as the US mean, '
         f'instead of retraining it, saved {m2_saved:.1f} events on average ({m2_share:.0f}%; fewer events in {m2_fewer} of 13 pairs); after this correction its centre '
         f'was further from the observed SMCs than the corrected US mean in {m2_worse} of 13 pairs.</p>')
H.append('<table><tr class="top"><th class="l" rowspan="2">Region, pollutant</th><th rowspan="2">Sites</th><th rowspan="2">Monitoring<br>only</th>'
         '<th class="grp" colspan="3">Without local data</th><th class="grp" colspan="3">With local sites</th></tr><tr class="h2">'
         '<th>US mean</th><th>US site model</th><th>Country<br>literature</th><th>Corrected<br>US mean</th><th>Retrained<br>US site model</th><th>Local mean</th></tr>')
last = None
for pr in PAIRS:
    if pr[0] != last:
        H.append(f'<tr class="reg"><td colspan="9">{REGLAB[pr[0]]}</td></tr>'); last = pr[0]
    H.append(f'<tr><td class="l">&nbsp;&nbsp;{pname(pr)}</td><td>{NS[pr]}</td>' +
             ''.join(f'<td>{cell(pr, lab, lab == "Country literature" and pr in NOLIT)}</td>' for lab in MB) + '</tr>')
ROWS = [('Mean events needed', 'needed', '{:.1f}'), ('Mean events saved', 'saved', '{:.1f}'), ('Share of monitoring-only events saved (%)', 'share', '{:.0f}'),
        ('Pairs with fewer events (of 13)', 'fewer', '{:.0f}'), ('Median share saved over pairs (%)', 'median', '{:.0f}'),
        ('Sites inside the 90% interval of the prior', 'cover', '{:.2f}')]
for i, (lab_, key, fmt) in enumerate(ROWS):
    cls = ('sum' if i == 0 else '') + (' last' if i == len(ROWS) - 1 else '')
    tds = [f'<td>{mon.mean():.1f}</td>' if key == 'needed' else '<td>–</td>'] + [f'<td>{fmt.format(S[lab][key])}</td>' for lab in MB[1:]]
    H.append(f'<tr class="{cls.strip()}"><td class="l" colspan="2">{html.escape(lab_)}</td>' + ''.join(tds) + '</tr>')
H.append('</table>')

# ------------------------------------------------------------------ C: the country term
MC = [('US mean, no country term', 'US mean'), ('US site model, no country term', 'US site model')]
H.append('<p><b>Supplementary Table C | The two US priors without and with the country term.</b> No local data. Events needed with 95% intervals as in '
         'Supplementary Table B; bold, more events than monitoring only. Inside 90% interval, share of the test sites whose observed SMC lies inside the 90% interval '
         'of the prior (0.90 expected). US mean / site SMC, the US mean relative to the observed SMC of the median site.</p>')
H.append('<table><tr class="top"><th class="l" rowspan="3">Region, pollutant</th><th rowspan="3">Sites</th><th rowspan="3">US mean /<br>site SMC</th>'
         '<th rowspan="3">Monitoring<br>only</th><th class="grp" colspan="4">US mean</th><th class="grp" colspan="4">US site model</th></tr>'
         '<tr><th class="grp" colspan="2">Events needed</th><th class="grp" colspan="2">Inside 90% interval</th><th class="grp" colspan="2">Events needed</th>'
         '<th class="grp" colspan="2">Inside 90% interval</th></tr><tr class="h2">' + '<th>Without</th><th>With</th>' * 4 + '</tr>')
last = None
for pr in PAIRS:
    if pr[0] != last:
        H.append(f'<tr class="reg"><td colspan="12">{REGLAB[pr[0]]}</td></tr>'); last = pr[0]
    tds = ''
    for a, b in MC:
        tds += f'<td>{cell(pr, a)}</td><td>{cell(pr, b)}</td><td>{CV.at[pr, a]:.2f}</td><td>{CV.at[pr, b]:.2f}</td>'
    H.append(f'<tr><td class="l">&nbsp;&nbsp;{pname(pr)}</td><td>{NS[pr]}</td><td>{RT.at[pr, "US mean, no country term"]:.2f}</td><td>{mon[pr]:.1f}</td>{tds}</tr>')
for i, (lab_, f_) in enumerate([('Mean events needed', lambda s: f'{s["needed"]:.1f}'), ('Mean events saved (share of monitoring only)', lambda s: f'{s["saved"]:.1f} ({s["share"]:.0f}%)'),
                                ('Pairs with fewer events (of 13)', lambda s: f'{s["fewer"]}'), ('All sites', None)]):
    cls = ('sum' if i == 0 else '') + (' last' if i == 3 else '')
    tds = f'<td>{mon.mean():.1f}</td>' if i == 0 else '<td>–</td>'
    for a, b in MC:
        tds += (f'<td>{f_(S[a])}</td><td>{f_(S[b])}</td><td>–</td><td>–</td>' if f_ else f'<td>–</td><td>–</td><td>{S[a]["cover"]:.2f}</td><td>{S[b]["cover"]:.2f}</td>')
    H.append(f'<tr class="{cls.strip()}"><td class="l" colspan="3">{html.escape(lab_)}</td>{tds}</tr>')
H.append('</table></body></html>')
open(os.path.join(HERE, 'si_tables_draft.html'), 'w', encoding='utf-8').write('\n'.join(H))
print('written si_tables_draft.html')
