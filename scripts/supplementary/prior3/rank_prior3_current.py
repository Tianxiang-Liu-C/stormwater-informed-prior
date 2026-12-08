# Ashish email 3, item 2, with prior 3 exactly as in the paper (part1_geo_smc.py): site information + SMCs of the other
# five pollutants over the site's record (each only if it meets its own threshold K[q]); sites with >= K[p] events;
# HGB weights 1 / (tau2 + R / n). Here each whole state is held out (trained on all other states), and the Spearman
# rho between prediction and observed SMC is computed within each held-out state with >= MIN_STATE sites.
# Also: the same within-state rho from the paper's saved site-held-out predictions (part1_geo_smc_oof.csv).
# Usage: python rank_prior3_current.py <outdir> [MIN_STATE]
import os, sys, io
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts\1_prior'):
    sys.path.insert(0, p_)
import config  # noqa
import check_copollutant_leakage as L, compute_equivalent_events as C, part1_geo_smc as G
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUT = sys.argv[1]; MIN_STATE = int(sys.argv[2]) if len(sys.argv) > 2 else 10
K = G.thresholds(); FEAT = G.FEAT; POLS = list(L.COLS)
src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
state = src.drop_duplicates(C.SITE).set_index(C.SITE).State
raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
for q, c in L.COLS.items():
    raw[q] = L.parse(raw[c])
smc = {q: G.site_smc(raw, q) for q in L.COLS}
oof = pd.read_csv(str(config.OUTPUT_ROOT) + r'\geo_smc\part1_geo_smc_oof.csv', dtype={'site': str})


def pooled(pred, obs, grp, states):
    rx = np.concatenate([rankdata(pred[grp == s]) - (np.sum(grp == s) + 1) / 2 for s in states])
    ry = np.concatenate([rankdata(obs[grp == s]) - (np.sum(grp == s) + 1) / 2 for s in states])
    return float(np.sum(rx * ry) / np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))


rows, per_state = [], []
for p in POLS:
    d0 = C.load(p, src)
    d = d0.drop(columns=[c for c in ('n', 'y') if c in d0.columns]).merge(smc[p], left_on=C.SITE, right_index=True)
    co = [f'smc_{q}' for q in POLS if q != p]
    for q in POLS:
        if q != p:
            d[f'smc_{q}'] = d[C.SITE].map(smc[q].y.where(smc[q].n >= K[q]))
    d = d[d.n >= K[p]].reset_index(drop=True)
    d['state'] = d[C.SITE].map(state)
    d = d[d.state.notna()].reset_index(drop=True)
    y, n = d.y.to_numpy(float), d.n.to_numpy(float)
    R = float(np.nanmean(d.s2)); grp = d.state.to_numpy()
    pred = {a: np.full(len(d), np.nan) for a in ('Prior 2', 'Prior 3', 'Co-pollutants only')}
    for i, s in enumerate(np.unique(grp)):
        tr, te = grp != s, grp == s
        tau2 = max(y[tr].var() - np.mean(R / n[tr]), 1e-3); w = 1 / (tau2 + R / n[tr])
        for a, cols in (('Prior 2', FEAT), ('Prior 3', FEAT + co), ('Co-pollutants only', co)):
            X = d[cols].to_numpy(float)
            pred[a][te] = C.hgb(50000 + i).fit(X[tr], y[tr], sample_weight=w / w.mean()).predict(X[te])
    # site-held-out predictions of the paper, same sites
    o = oof[oof.pollutant == p].set_index('site')
    for a, col in (('Prior 2, site held out (paper)', 'Background'), ('Prior 3, site held out (paper)', 'Background + co-monitored')):
        pred[a] = d[C.SITE].map(o[col]).to_numpy(float)
    big = [s for s, c in d.state.value_counts().items() if c >= MIN_STATE]
    for a, v in pred.items():
        z = []
        for s in big:
            m = (grp == s) & np.isfinite(v)
            r = spearmanr(v[m], y[m]).statistic
            z.append(r); per_state.append(dict(pollutant=p, state=s, sites=int(m.sum()), approach=a, rho=r))
        z = np.array(z, float)
        ok = np.isfinite(v)
        rows.append(dict(pollutant=p, approach=a, states=len(big), sites=int(np.isin(grp, big).sum()),
                         median_rho=np.nanmedian(z), share_pos=np.mean(z > 0),
                         pooled_rho=pooled(np.where(ok, v, np.nanmean(v)), y, grp, big),
                         nse_state_out=1 - np.nanmean((v - y) ** 2) / y.var() if 'paper' not in a else np.nan))
    ps = pd.DataFrame([r for r in per_state if r['pollutant'] == p and r['approach'] in ('Prior 2', 'Prior 3')])
    w_ = ps.pivot(index='state', columns='approach', values='rho'); diff = (w_['Prior 3'] - w_['Prior 2']).to_numpy()
    rng = np.random.default_rng(7); bs = [np.median(rng.choice(diff, len(diff))) for _ in range(5000)]
    rows.append(dict(pollutant=p, approach='Prior 3 - prior 2 (state held out)', states=len(big),
                     median_rho=np.median(diff), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     share_pos=np.mean(diff > 0)))
    print(p, 'sites', len(d), '| states with >=', MIN_STATE, 'sites:', len(big), flush=True)
t = pd.DataFrame(rows)
t.to_csv(rf'{OUT}\rank_prior3_current_summary_s{MIN_STATE}.csv', index=False)
pd.DataFrame(per_state).to_csv(rf'{OUT}\rank_prior3_current_states_s{MIN_STATE}.csv', index=False)
pd.set_option('display.width', 250)
for col in ('median_rho', 'pooled_rho', 'share_pos', 'nse_state_out'):
    print(f'\n{col}:'); print(t.pivot_table(index='approach', columns='pollutant', values=col, sort=False)[POLS].round(2).to_string())
print('\nprior 3 - prior 2 (state held out), per-state difference in rho:')
print(t[t.approach.str.startswith('Prior 3 -')].set_index('pollutant')[['states', 'median_rho', 'lo', 'hi', 'share_pos']].round(2).to_string())
