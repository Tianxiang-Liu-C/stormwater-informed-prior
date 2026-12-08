# Ashish email 3, item 1 - level-based priors only (no site-information model). Scratch analysis.
# Approaches for each target site in a new region (each site held out in turn):
#   Monitoring only
#   US level                     NSQD national mean (prior 1 of the paper), P0 = NSQD 'National mean (new state)', R NSQD
#   US level + country term      (a) known differences corrected: the quantity measured (Dutch TN is TKN -> the NSQD
#                                TKN national level, P0 and R of TKN) and the sampling method (NSQD records the sampler:
#                                manual (MA) or automatic (AU); correction = within-state mean ln SMC of sites of the
#                                region's sampler type minus that of the other sites; Netherlands = manual/grab,
#                                Melbourne = automatic flow-paced), its sampling variance added to P0;
#                                (b) between-country variance tau2 (REML, 24 countries) added to P0
#   Local mean                   mean of the other local sites (as in the paper)
#   US level + local correction  US level + country term, re-centred by the country offset estimated from the other
#                                local sites: offset ~ N(0, (P0_new_state - P_w) + tau2), site deviation P_w (NSQD
#                                'State mean'), R = mean of the other local sites
# Same event draws and bootstrap resamples as part3_transfer_events.py (existing approaches must reproduce).
# Usage: python item1_final.py <scratch country dir> <tau csv>
import os
import sys, io, pickle
import numpy as np, pandas as pd
REPO = os.environ['SIP_REPO']                      # set by run_new_regions.py
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts', REPO + r'\scripts\1_prior'):
    sys.path.insert(0, p_)
import config, check_copollutant_leakage as L, compute_equivalent_events as C
import part3_events_by_method as E, part3_transfer as T, part1_geo_smc as G
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUTD, TAUFILE = sys.argv[1], sys.argv[2]
NOSAMP = len(sys.argv) > 3 and sys.argv[3] == 'nosamp'
tau2 = pd.read_csv(TAUFILE).set_index('pollutant').tau2
K = G.thresholds(); MIN_EVAL = 20

# ---------- NSQD event table with TKN and sampler type (raw NSQD columns aligned row by row)
ev = pd.read_csv(config.NSQD_EVENTS, low_memory=False, dtype={C.SITE: str, 'Type_Sampler': str})
for q, c in L.COLS.items():
    ev[q] = L.parse(ev[c])
ev['TKN'] = L.parse(ev['Nitrogen Kjeldahl Total (mg/L)']).to_numpy(float)
ev['typ'] = ev['Type_Sampler'].astype(str).values
site_state = ev.groupby(C.SITE).State.first()


def site_table(q, kmin):
    x = ev[ev[q] > 0]
    g = np.log(x[q]).groupby(x[C.SITE])
    s = pd.DataFrame(dict(n=g.size(), y=g.mean(), s2=g.var(ddof=1)))
    s = s[s.n >= kmin].copy(); s['state'] = site_state.reindex(s.index).values
    return s[s.state.notna()]


def p0_nat_and_state(s):
    """NSQD P0 of the national mean with the state held out and of the state mean with the site held out, over the
    evaluated sites (>= MIN_EVAL events), noise-corrected; R = mean within-site variance there (p0_reference_nsqd)."""
    nat, stm = [], []
    for i, r in s.iterrows():
        oth = s[s.state != r.state]; nat.append(oth.y.mean())
        same = s[(s.state == r.state) & (s.index != i)]
        stm.append(same.y.mean() if len(same) else oth.y.mean())
    s = s.assign(nat=nat, stm=stm); e = s[s.n >= MIN_EVAL]; R = float(e.s2.mean())
    f = lambda col: max(np.mean((e[col] - e.y) ** 2) - np.mean(R / e.n), 1e-3)
    return f('nat'), f('stm'), R, float(s.y.mean())


# check against the paper's P0 for TN, then the TKN values
sTN = site_table('TN', K['TN']); chk = p0_nat_and_state(sTN)
ref = pd.read_csv(E.OUT / 'p0_reference_nsqd.csv').set_index(['pollutant', 'prior']).P0_ref
print(f"check TN: P0 national (new state) {chk[0]:.3f} vs paper {ref[('TN', 'National mean (new state)')]:.3f}; "
      f"state mean {chk[1]:.3f} vs {ref[('TN', 'State mean')]:.3f}")
sTKN = site_table('TKN', K['TN'])
P_TKN, W_TKN, R_TKN, NAT_TKN = p0_nat_and_state(sTKN)
print(f"NSQD TKN: {len(sTKN)} sites, national level {np.exp(NAT_TKN):.2f} mg/L (TN {np.exp(sTN.y.mean()):.2f}); "
      f"P0 national (new state) {P_TKN:.3f}, state mean {W_TKN:.3f}, R {R_TKN:.3f}")

# ---------- sampling-method correction: within-state difference, sites of one sampler type minus the other sites
rng = np.random.default_rng(5)


def sampler_diff(q, kmin, typ):
    x = ev[(ev[q] > 0)]
    g = x.groupby(C.SITE)
    s = pd.DataFrame(dict(n=g.size(), y=np.log(x[q]).groupby(x[C.SITE]).mean(),
                          typ=g.typ.agg(lambda v: (lambda vc: vc.index[0] if len(vc) else 'nan')(pd.Series([t for t in v if t in ('AU', 'MA')]).value_counts())),
                          state=g.State.first()))
    s = s[s.n >= kmin]
    rows = []
    for st, h in s.groupby('state'):
        a, b = h[h.typ == typ], h[h.typ != typ]
        if len(a) and len(b):
            rows.append((st, a.y.mean() - b.y.mean(), min(len(a), len(b))))
    d = pd.DataFrame(rows, columns=['state', 'd', 'w'])
    est = np.average(d.d, weights=d.w)
    bs = [np.average(dd.d, weights=dd.w) for dd in (d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))) for _ in range(2000))]
    return float(est), float(np.var(bs)), len(d)


corr = {}
for ds, typ in (('Netherlands', 'MA'), ('Melbourne', 'AU')):
    for p in T.REGIONS[ds]:
        q = 'TKN' if (ds == 'Netherlands' and p == 'TN') else p
        corr[(ds, p)] = sampler_diff(q, K['TN'] if q == 'TKN' else K[p], typ)
print('\nsampling correction (ln; region sampler type minus other NSQD sites, within state; variance; states):')
for k, v in corr.items():
    print(f'  {k[0]:11s} {k[1]:3s} {v[0]:+.2f} (SE {np.sqrt(v[1]):.2f}, {v[2]} states)')

# ---------- transfer
pri = pickle.loads(T.PRIORS_FILE.read_bytes())
regions = [ds for ds in T.REGIONS if (ds, T.REGIONS[ds][0]) in pri]
R_nsqd = T.nsqd_R()
evs = E.event_tables(tuple(regions))


def offset_prior(c, mu, Pw, t2d):
    n = len(c.y); m_, Rs, Ps = [], [], []
    for s in range(n):
        o = np.flatnonzero(c.unit != c.unit[s])
        R = float(np.mean(c.s2[o])); v = Pw + R / c.nev[o]
        prec = 1 / t2d + np.sum(1 / v); d = np.sum((c.y[o] - mu[o]) / v) / prec
        m_.append(mu[s] + d); Rs.append(R); Ps.append(Pw + 1 / prec)
    return np.array(m_), Rs, Ps



# ---------- item 2 (email 4): prior centred on the test country's own national level from the compilation
LV = pd.read_csv(OUTD + '/re_v5_levels.csv', index_col=0)
TAU = pd.read_csv(OUTD + '/re_v5_reml_point.csv').set_index('pollutant')
CL = pd.read_csv(OUTD + '/clean_levels_v5.csv'); CL = CL[CL.include == 1]
CMAP = {'Netherlands': 'Netherlands', 'Melbourne': 'Australia'}
def country_prior(ds, p):
    c = CMAP[ds]
    if ds == 'Netherlands' and p == 'TN':          # Dutch TN is Kjeldahl N: the Dutch TKN value of the compilation (Lelystad, median)
        return np.log(1.4), 1, 'Lelystad TKN 1.4 mg/L'
    v = LV.at[c, p] if (c in LV.index and p in LV.columns) else np.nan
    if not np.isfinite(v):
        return None
    m = int(((CL.country == c) & (CL.pollutant == p)).sum())
    return float(np.log(v)), m, f'{c} level {v:.3g} from {m} values'

APP = ['Monitoring only', 'US level', 'US level + country term', 'Country level', 'Local mean', 'US level + local correction']
reg, priors, cover = {}, {}, []
for ds in regions:
    for p in T.REGIONS[ds]:
        c = T.Region.load(pri[(ds, p)], evs[ds], p); n = len(c.y); reg[(ds, p)] = c
        cp_ = country_prior(ds, p); print('  country prior', ds, p, cp_[2] if cp_ else 'none -> NSQD + country term')
        tkn = ds == 'Netherlands' and p == 'TN'
        P1 = P_TKN if tkn else ref[(p, 'National mean (new state)')]
        W1 = W_TKN if tkn else ref[(p, 'State mean')]
        R0 = R_TKN if tkn else R_nsqd[p]
        level = NAT_TKN if tkn else c.nat
        d, vd, _ = corr[(ds, p)]
        if NOSAMP:
            d, vd = 0.0, 0.0
        mu = np.full(n, level + d)
        priors[(ds, p)] = {
            'US level': T.fixed_prior(c, np.full(n, c.nat), ref[(p, 'National mean (new state)')], R_nsqd[p]),
            'US level + country term': T.fixed_prior(c, mu, P1 + vd + tau2[p], R0),
            'Country level': (lambda cp: T.fixed_prior(c, np.full(n, cp[0]), TAU.at['TN' if p == 'TN' else p, 's2_within'] * (1 + 1 / cp[1]), R0)
                              if cp is not None else T.fixed_prior(c, mu, P1 + vd + tau2[p], R0))(country_prior(ds, p)),
            'Local mean': T.strict_prior(c, T.local_mean, 'State mean', ref, p),
            'US level + local correction': offset_prior(c, mu, W1 + vd, max(P1 - W1, 0) + tau2[p])}
        for a, (m_, Rs, Ps) in priors[(ds, p)].items():
            m_ = np.asarray(m_, float); Ps = np.asarray(Ps, float)
            cover.append(dict(dataset=ds, pollutant=p, approach=a, prior_over_obs=float(np.exp(np.median(m_ - c.y))),
                              cover90=float(np.mean(np.abs(c.y - m_) < 1.645 * np.sqrt(Ps)))))
ks, boots, meta = {}, {}, {}
brng = np.random.default_rng(T.BSEED)
for ds in regions:
    rng2 = np.random.default_rng(E.SEED)
    for p in T.REGIONS[ds]:
        c = reg[(ds, p)]; n = len(c.y)
        draws = T.draw_events(c, rng2)
        arrs = {'Monitoring only': [draws[i] - c.y[i] for i in range(n)]}; e0 = {'Monitoring only': None}
        for a, pr_ in priors[(ds, p)].items():
            arrs[a] = T.update(c, pr_, draws); e0[a] = np.asarray(pr_[0]) - c.y
        nc = len(c.clusters); site_c = np.array([c.clusters.index(u) for u in c.cluster])
        meta[(ds, p)] = dict(sites=n, units=nc)
        for a in APP:
            ks[(ds, p, a)] = T.needed_from(arrs[a], e0[a], np.ones(n, int))
        for _ in range(T.NB):
            mult = np.bincount(brng.integers(0, nc, nc), minlength=nc)[site_c]
            for a in APP:
                boots.setdefault((ds, p, a), []).append(T.needed_from(arrs[a], e0[a], mult))
rows = []
for (ds, p, a), k in ks.items():
    b = np.asarray(boots[(ds, p, a)], float); km = ks[(ds, p, 'Monitoring only')]
    rows.append(dict(dataset=ds, pollutant=p, approach=a, k=k, lo=max(np.nanquantile(b, 0.025), 0), hi=np.nanquantile(b, 0.975),
                     share=100 * (km - k) / km, **meta[(ds, p)]))
t = pd.DataFrame(rows)
old = pd.read_csv(os.environ['SIP_OUTPUT'] + r'\part3_generalization\transfer_five_approaches.csv').replace(
    {'approach': {'National mean': 'US level'}})
chk = t.merge(old, on=['dataset', 'pollutant', 'approach'], suffixes=('', '_old'))
print('\nreproduced (US level, local mean, monitoring only):', len(chk), 'rows, max |dk| =', float(np.max(np.abs(chk.k - chk.k_old))))
cv = pd.DataFrame(cover)
tag = ('_nosamp' if NOSAMP else '') + '_item2_v5'
t.to_csv(OUTD + rf'\item1_final_events{tag}.csv', index=False); cv.to_csv(OUTD + rf'\item1_final_cover{tag}.csv', index=False)
pd.set_option('display.width', 250)
cols = [('Netherlands', q) for q in ('TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn')] + [('Melbourne', q) for q in ('TSS', 'TN', 'TP')]
for lab, frame, col, f in (('events needed (95% interval)', t, None, None), ('prior 90% coverage', cv, 'cover90', '{:.2f}'),
                           ('prior / observed SMC at the median site', cv, 'prior_over_obs', '{:.2f}')):
    print('\n' + lab + ':')
    for a in APP:
        z = frame[frame.approach == a].set_index(['dataset', 'pollutant'])
        if not len(z):
            continue
        if col is None:
            cells = [f"{z.at[cc, 'k']:.1f} ({z.at[cc, 'lo']:.1f}-{z.at[cc, 'hi']:.1f})" for cc in cols]
            extra = '' if a == 'Monitoring only' else f"  | median saved {z.share.median():.0f}%, saves in {(z.share > 0).sum()}/9"
        else:
            cells = [f.format(z.at[cc, col]) for cc in cols]; extra = ''
        print(f'{a:30s} ' + ' | '.join(cells) + extra)
