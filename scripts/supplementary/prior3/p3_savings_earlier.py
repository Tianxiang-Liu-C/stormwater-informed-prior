# Ashish item 5: events saved by prior 3 when its co-pollutant SMCs come from earlier storms only. Scratch analysis on the
# working copy (criterion_switch_20261127/repo); the paper's code and outputs are only read.
# Design (as rank_prior3.py, but site-held-out folds and the monitoring analysis of part2_full_record.py):
#   For each site and target pollutant p, cut = median date of the site's p events. The target is the SMC of the p events
#   after the cut (later half); monitoring draws k events with replacement from the later half; reference = later-half SMC.
#   Priors (HGB as in Part 1, saved site-held-out folds, weights 1 / (tau2 + R / n), trained on the later-half SMC of the
#   other sites):
#     National mean               mean later-half SMC of the training sites
#     Prior 2                     site information (part1_geo_smc.FEAT)
#     Prior 3, earlier storms     site information + co-pollutant SMCs from events on or before the cut (>= MIN_CO events)
#     Prior 3, full record        site information + full-record co-pollutant SMCs (>= K[q]; share storms with the target)
#   Sites: >= K[p] dated p events and >= MIN_HALF after the cut (training); evaluated: >= MIN_EVENTS dated p events.
#   R and P0 leave-one-site-out over the evaluated sites; criterion and k_needed as in part2_full_record.py.
# Usage: python p3_savings_earlier.py OUTDIR
import os, sys, io
import numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts\1_prior', REPO + r'\scripts\2_monitoring'):
    sys.path.insert(0, p_)
import config  # noqa
import compute_equivalent_events as C, check_copollutant_leakage as L, part1_geo_smc as G, precision as PR
from part2_full_record import first_k
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUT = sys.argv[1]
MIN_HALF, MIN_CO, MIN_EVENTS, KMAX, B, SEED = 3, 3, 20, 30, 1000, 20261129
K = G.thresholds(); FEAT = G.FEAT; POLS = list(C.POLS)
APP = ['Monitoring only', 'National mean', 'Prior 2', 'Prior 3, earlier storms', 'Prior 3, full record']

raw_all = pd.read_csv(L.RAW, low_memory=False, dtype={C.SITE: str})
for q, c in L.COLS.items():
    raw_all[q] = L.parse(raw_all[c])
full = {q: G.site_smc(raw_all, q) for q in L.COLS}                 # full-record SMCs, all events (as in Part 1)
raw = raw_all.assign(date=pd.to_datetime(raw_all.Start_Date, errors='coerce'))
raw = raw[raw.date.notna()]
src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
byS = raw.groupby(C.SITE)
rng = np.random.default_rng(SEED)
rows, nse_rows = [], []
ks = np.arange(1, KMAX + 1)
for p in POLS:
    d = C.load(p, src).drop_duplicates(C.SITE)[[C.SITE, 'fold'] + FEAT]
    recs = []
    for s in d[C.SITE]:
        if s not in byS.groups:
            continue
        g = byS.get_group(s); gp = g[g[p] > 0]
        if len(gp) < K[p]:
            continue
        cut = gp.date.sort_values().iloc[(len(gp) - 1) // 2]
        vl = np.log(gp.loc[gp.date > cut, p].to_numpy(float))
        if len(vl) < MIN_HALF:
            continue
        early = g[g.date <= cut]
        r = dict(site=s, n_all=len(gp), n_late=len(vl), y_late=vl.mean(), s2_late=vl.var(ddof=1), vals=vl)
        for q in POLS:
            if q == p:
                continue
            e = early[q]; e = e[e > 0]
            r[f'early_{q}'] = float(np.log(e).mean()) if len(e) >= MIN_CO else np.nan
            f = full[q]
            r[f'full_{q}'] = float(f.y[s]) if (s in f.index and f.n[s] >= K[q]) else np.nan
        recs.append(r)
    dd = pd.DataFrame(recs).merge(d, left_on='site', right_on=C.SITE).reset_index(drop=True)
    y, n = dd.y_late.to_numpy(float), dd.n_late.to_numpy(float)
    Rtr = float(np.nanmean(dd.s2_late))
    co_e = [f'early_{q}' for q in POLS if q != p]; co_f = [f'full_{q}' for q in POLS if q != p]
    pred = {a: np.full(len(dd), np.nan) for a in APP[1:]}
    for k in sorted(dd.fold.unique()):
        tr, te = dd.fold.ne(k).to_numpy(), dd.fold.eq(k).to_numpy()
        tau2 = max(y[tr].var() - np.mean(Rtr / n[tr]), 1e-3); w = 1 / (tau2 + Rtr / n[tr])
        pred['National mean'][te] = y[tr].mean()
        for a, cols in (('Prior 2', FEAT), ('Prior 3, earlier storms', FEAT + co_e), ('Prior 3, full record', FEAT + co_f)):
            X = dd[cols].to_numpy(float)
            pred[a][te] = C.hgb(30000 + int(k)).fit(X[tr], y[tr], sample_weight=w / w.mean()).predict(X[te])
    ev = dd.index[dd.n_all >= MIN_EVENTS].to_numpy()
    N = len(ev); ref = y[ev]
    s2e = dd.s2_late.to_numpy(float)[ev]
    Ri = (s2e.sum() - s2e) / (N - 1)
    inv_n = 1 / n[ev]; noise_i = Ri * (inv_n.sum() - inv_n) / (N - 1)
    P0 = {}
    for a in APP[1:]:
        e2 = (pred[a][ev] - ref) ** 2
        P0[a] = np.maximum((e2.sum() - e2) / (N - 1) - noise_i, 1e-3)
        nse_rows.append(dict(pollutant=p, approach=a, sites=N, nse=1 - np.mean(e2) / ref.var()))
    est = {a: np.empty((N, B, KMAX)) for a in APP}
    for i, j in enumerate(ev):
        v = dd.at[j, 'vals']
        ybar = np.cumsum(v[rng.integers(0, len(v), size=(B, KMAX))], axis=1) / ks
        est['Monitoring only'][i] = ybar
        for a in APP[1:]:
            mu0 = pred[a][j]; wk = ks * P0[a][i] / (Ri[i] + ks * P0[a][i])
            est[a][i] = mu0 + wk * (ybar - mu0)
    for a in APP:
        lr = (est[a] - ref[:, None, None]).reshape(-1, KMAX)
        kint, kfrac = first_k(PR.spread(lr, axis=0))
        if a != 'Monitoring only' and PR.spread(pred[a][ev] - ref) < PR.TARGET:
            kint, kfrac = 0, 0.0
        rows.append(dict(pollutant=p, approach=a, sites=N, train_sites=len(dd), median_late_events=float(np.median(n[ev])),
                         R=float(Ri.mean()), P0=float(np.mean(P0[a])) if a in P0 else np.nan,
                         worth=float(np.mean(Ri / P0[a])) if a in P0 else np.nan, k_needed=kint, k_needed_interp=kfrac,
                         co_avail=float(np.mean(dd.loc[ev, co_e].notna().any(axis=1))) if 'earlier' in a else np.nan))
    print(p, 'evaluated', N, 'training', len(dd), flush=True)

r = pd.DataFrame(rows)
mon = r[r.approach.eq('Monitoring only')].set_index('pollutant').k_needed_interp
r['saved_pct'] = 100 * (1 - r.k_needed_interp / r.pollutant.map(mon))
r.to_csv(OUT + r'\p3_savings_earlier.csv', index=False)
nse = pd.DataFrame(nse_rows); nse.to_csv(OUT + r'\p3_savings_earlier_nse.csv', index=False)
pd.set_option('display.width', 250)
for col, nd in (('sites', 0), ('median_late_events', 0), ('k_needed_interp', 1), ('saved_pct', 0), ('worth', 2)):
    print(f'\n{col}'); print(r.pivot(index='approach', columns='pollutant', values=col).loc[APP, POLS].round(nd).to_string())
print('\nNSE against the later-half SMC'); print(nse.pivot(index='approach', columns='pollutant', values='nse').loc[APP[1:], POLS].round(2).to_string())
paper = pd.read_csv(str(config.OUTPUT_ROOT) + r'\part2_full_record\part2_full_record_summary.csv')
print('\npaper (full record, all events) saved %'); print(paper.pivot(index='approach', columns='pollutant', values='saved_pct')[POLS].round(0).to_string())
