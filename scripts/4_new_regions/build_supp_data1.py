# Supplementary Data 1: national stormwater concentrations compiled for the country term (Supplementary Note 2).
# Built from the inputs and outputs of the reported analysis (working copy criterion_switch_20261127), nothing recomputed
# except the national levels (geometric mean of the median-equivalent values of a country), which are checked against the
# leave-one-country-out table of the analysis.
#   Values used / Values excluded : Country_values_and_sources_v5.xlsx (sources, quotes), checked against clean_levels_v5.csv
#   Country term                  : re_v5_tauUS_point.csv (tau2_US = tau2_REML + (mu_REML - ln US)^2)
#   Leave one country out         : loo_country_v5_B.csv (= fig4_pack_B/countries.csv); since 2026-12-08 the national-scale
#                                   columns out_level_none / out_level_loo (interval sqrt(term + s2/n), Supplementary Note 2)
#   US level                      : repo outputs/geo_smc/part1_geo_smc_oof.csv, exp(mean ln observed SMC)
import os, sys, io
import numpy as np, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUT = sys.argv[1]
C = os.path.join(os.environ['SIP_NEW_REGIONS'], 'country')     # run folder of run_new_regions.py
P = ['TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn']
UNIT = {'TSS': 'mg/L', 'TN': 'mg/L', 'TP': 'mg/L', 'Cu': 'ug/L', 'Pb': 'ug/L', 'Zn': 'ug/L'}
LMIC = ['China', 'India', 'Iran', 'Malaysia', 'Mexico', 'Nigeria', 'South Africa']
TEST = ['Netherlands', 'Sweden', 'Australia']
grp = lambda c: 'Low- and middle-income' if c in LMIC else ('Test country' if c in TEST else 'Other high-income')

wb = pd.ExcelFile(C + r'\Country_values_and_sources_v5.xlsx')
used = wb.parse('Values used'); excl = wb.parse('Values excluded')
clean = pd.read_csv(C + r'\clean_levels_v5.csv')
assert len(used) == int((clean.include == 1).sum()) == 232, len(used)
assert len(excl) == int((clean.include == 0).sum()) == 42, len(excl)
used = used.drop(columns=[c for c in used.columns if c.startswith('Unnamed')])

oof = pd.read_csv(os.path.join(os.environ['SIP_OUTPUT'], 'geo_smc', 'part1_geo_smc_oof.csv'))
us = {p: float(np.exp(g.obs.mean())) for p, g in oof.groupby('pollutant')}

loo = pd.read_csv(C + r'\loo_country_v5_B.csv')
pack = pd.read_csv(os.path.join(os.environ['SIP_NEW_REGIONS'], 'fig4_pack_B', 'countries.csv'))
mm = loo.merge(pack, on=['pollutant', 'country'])
assert len(mm) == 133 and (mm.out_loo == mm.outside_with_country_term_loo).all() and (mm.out_none == mm.outside_us_prior_90).all()

# national levels from the values used, checked against the analysis
med = used.rename(columns={'Median-equivalent (used for tau)': 'v'})
lv = med.groupby(['Country', 'Pollutant']).v.agg(level=lambda s: float(np.exp(np.log(s).mean())), n='size').reset_index()
chk = lv.merge(loo, left_on=['Country', 'Pollutant'], right_on=['country', 'pollutant'])
dev = np.log(chk.level / chk.pollutant.map(us))
assert len(chk) == 133 and np.allclose(dev, chk.dev, atol=1e-6), float(np.abs(dev - chk.dev).max())
assert (chk.n == chk['values']).all()

nat = lv.pivot(index='Country', columns='Pollutant', values='level').reindex(columns=P)
nn = lv.pivot(index='Country', columns='Pollutant', values='n').reindex(columns=P)
natT = pd.DataFrame({'Country': ['United States (NSQD)'] + list(nat.index)})
for p in P:
    natT[f'{p} ({UNIT[p]})'] = [us[p]] + list(nat[p].round(4))
    natT[f'{p} values'] = [np.nan] + list(nn[p])
natT['Income group'] = ['High-income (reference)'] + [grp(c) for c in nat.index]

tu = pd.read_csv(C + r'\re_v5_tauUS_point.csv').set_index('pollutant').loc[P]
term = pd.DataFrame({
    'Pollutant': P,
    'Countries besides the US': [int(tu.at[p, 'countries']) for p in P],      # the US level is not in the fit (2026-11-30)
    'Values besides the US': [int(tu.at[p, 'sources']) for p in P],
    'Countries with 2+ values': [int(tu.at[p, 'countries_multi']) for p in P],
    'US level': [us[p] for p in P],
    'Unit': [UNIT[p] for p in P],
    'Mean of the countries / US level': tu.mean_over_us.round(3).values,
    'tau2 between countries around their mean (REML)': tu.tau2_reml.round(3).values,
    '(ln mean - ln US level)^2': (tu.offset_ln ** 2).round(3).values,
    'Country term tau2_US = tau2 + (ln mean - ln US level)^2': tu.tau2.round(3).values,
    'Variance between sources within a country': tu.s2_within.round(3).values,
    'Outside the 90% interval, without the term': [int(loo[loo.pollutant == p].out_level_none.sum()) for p in P],
    'Outside the 90% interval, with the term (leave one country out)': [int(loo[loo.pollutant == p].out_level_loo.sum()) for p in P],
    'Levels tested': [int((loo.pollutant == p).sum()) for p in P],
})
tot = {'Pollutant': 'All', 'Outside the 90% interval, without the term': int(loo.out_level_none.sum()),
       'Outside the 90% interval, with the term (leave one country out)': int(loo.out_level_loo.sum()), 'Levels tested': len(loo)}
term = pd.concat([term, pd.DataFrame([tot])], ignore_index=True)
for c_ in ['Countries besides the US', 'Values besides the US', 'Countries with 2+ values']:
    term[c_] = term[c_].astype('Int64')
natT[[c for c in natT.columns if c.endswith(' values')]] = natT[[c for c in natT.columns if c.endswith(' values')]].astype('Int64')

L = loo.copy()
L['US level'] = L.pollutant.map(us); L['Country level'] = L['US level'] * np.exp(L.dev)
looT = pd.DataFrame({
    'Pollutant': L.pollutant, 'Country': L.country, 'Income group': L.country.map(grp), 'Values': L['values'],
    'Country level': L['Country level'].round(4), 'US level': L['US level'].round(4), 'Unit': L.pollutant.map(UNIT),
    'Country level / US level': np.exp(L.dev).round(3), 'ln(country level / US level)': L.dev.round(3),
    'Country term without this country': L.tau2_loo.round(3),
    'Sampling variance of the country level': (L.s2_within_loo / L['values']).round(3),
    'Outside the 90% interval, without the term': L.out_level_none, 'Outside the 90% interval, with the term': L.out_level_loo})

G = []
for g in ['Low- and middle-income', 'Other high-income', 'Test country']:
    s = looT[looT['Income group'] == g]
    G.append({'Group': g, 'Countries': s.Country.nunique(), 'Levels': len(s),
              'Median departure from the US level (fold, either direction)': round(float(np.exp(np.median(np.abs(s['ln(country level / US level)'])))), 2),
              'Outside the 90% interval, without the term (%)': round(100 * s['Outside the 90% interval, without the term'].mean(), 1),
              'Outside the 90% interval, with the term (%)': round(100 * s['Outside the 90% interval, with the term'].mean(), 1),
              'Countries in the group': ', '.join(sorted(s.Country.unique()))})
G.append({'Group': 'All', 'Countries': looT.Country.nunique(), 'Levels': len(looT),
          'Median departure from the US level (fold, either direction)': round(float(np.exp(np.median(np.abs(looT['ln(country level / US level)'])))), 2),
          'Outside the 90% interval, without the term (%)': round(100 * looT['Outside the 90% interval, without the term'].mean(), 1),
          'Outside the 90% interval, with the term (%)': round(100 * looT['Outside the 90% interval, with the term'].mean(), 1),
          'Countries in the group': ''})
groups = pd.DataFrame(G)

readme = pd.DataFrame([
 ('Contents', 'National stormwater concentrations reported for 31 countries other than the United States, used to estimate the '
  'country term of the prior variance (Supplementary Note 2), with their sources; the values excluded and why; the national '
  'levels; the country term by pollutant; the leave-one-country-out check; and the check by country group.'),
 ('Units', 'TSS, TN and TP in mg/L; Cu, Pb and Zn (total) in ug/L.'),
 ('Rules fixed before computing', 'Residential (preferred) or mixed urban separate-sewer runoff; storm-event based; total metals; '
  'TN only (TKN alone not used; TN = TKN + NOx where both reported); no road-, roof- or industrial-only values; no percentiles '
  'other than the median; no first-flush-only grab samples; no routine (non-event) monitoring; no values the source attributes '
  'to sewage or leachate inputs; no multi-country pools; Pb only from after leaded petrol. Values are recorded per site, or per '
  'regional summary, as reported in a source; where one row covers several sites reported separately, their values are combined '
  'as a geometric mean.'),
 ('Overlap with the test data', 'Sources derived from the STOWA database (Netherlands) or the McCarthy et al. Melbourne catchments '
  'are excluded (sheet Values excluded). For the Swedish test, the Cu and Zn values of Galfi et al. (2017; Ostersund), which share '
  'test sites, are also left out of the country term and the literature prior.'),
 ('Conversion to a median', 'Arithmetic means are multiplied by the NSQD within-site ratio of geometric to arithmetic mean EMC '
  '(TSS 0.69, TN 0.89, TP 0.82, Cu 0.82, Pb 0.73, Zn 0.80). Values given in log10 are converted with 10^x; ranges are replaced by '
  'their geometric midpoint.'),
 ('National level', 'Geometric mean of the median-equivalent values of a country. US level: NSQD national mean, exp(mean ln '
  'observed SMC) over the sites used for the prior, the prior mean of the US-mean prior.'),
 ('Country term', 'Per pollutant, the ln values of the other countries (the US level not included) were fitted by restricted maximum likelihood with a variance between countries (tau2) '
  'and a variance between sources within a country. Because the prior is centred on the US level, not on the mean of the '
  'countries, the country term is tau2_US = tau2 + (ln mean - ln US level)^2 (Supplementary Note 2).'),
 ('Leave one country out', 'For each country, the country term and the variance between sources within a country are re-estimated '
  'without it; the country counts as outside when |ln(country level / US level)| > 1.645 sqrt(term + s2/n), with s2/n the '
  'sampling variance of the country level (s2, the variance between sources within a country; n, its number of values; '
  'without the term: term = 0).'),
 ('Income groups', 'World Bank classification. Test countries: the Netherlands, Sweden and Australia.'),
 ('Flags', 'Iran Pb (276 ug/L, Tehran residential station, 5 events) is kept under the fixed rules but is implausibly high; values '
  'built partly on US data (Australian MUSIC defaults) are flagged in the sheet Values used. The Dutch NWRW calculation values for '
  'quiet residential streets (Geldof et al. 1997) are used as residential values, an exception to the rule on road-only values '
  '(flagged in the sheet Values used).'),
], columns=['Item', 'Description'])

sheets = [('README', readme), ('Values used', used), ('Values excluded', excl), ('National levels', natT),
          ('Country term', term), ('Leave one country out', looT), ('Country groups', groups)]
with pd.ExcelWriter(OUT, engine='xlsxwriter') as xw:
    book = xw.book
    hdr = book.add_format({'bold': True, 'text_wrap': True, 'valign': 'top', 'bg_color': '#EDEDED', 'border': 1})
    wrap = book.add_format({'text_wrap': True, 'valign': 'top'})
    for name, df in sheets:
        df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        for j, col in enumerate(df.columns):
            ws.write(0, j, col, hdr)
            longest = max([len(str(col))] + [len(str(v)) for v in df[col].head(300)])
            ws.set_column(j, j, min(max(10, longest * 0.9), 60 if name != 'README' else 120), wrap if longest > 40 else None)
        ws.freeze_panes(1, 0)
print({k: round(v, 3) for k, v in us.items()})
print(term.to_string(index=False)); print(groups.drop(columns='Countries in the group').to_string(index=False))
