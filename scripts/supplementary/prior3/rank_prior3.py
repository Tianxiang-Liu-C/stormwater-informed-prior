# Ashish email 3, item 2: does prior 3 rank sites within held-out states when the co-pollutant SMCs come from earlier
# storms only?  Scratch analysis.
# Design. For each site and target pollutant p, the cut date is the median date of the site's p events. Co-pollutant
# SMCs use only events dated on or before the cut (first half); the observed target SMC uses only p events dated
# after the cut (second half). No storm is shared between the inputs and the target. (Ashish's first option, events
# before the target's first monitored event, leaves 0-8 sites per pollutant, so it cannot be used.)
# Sites: >= K[p] events of p in total (the paper's threshold) and >= MIN_HALF events of p after the cut.
# Co-pollutant q is used only if the site has >= MIN_CO events of q on or before the cut (else missing; HGB handles it).
# Models (HGB as in the paper, weights 1 / (tau2 + R / n), trained on all other states, whole state held out):
#   prior 2          site information (part1_geo_smc.FEAT)
#   prior 3, earlier site information + first-half co-pollutant SMCs
#   co-pollutants    first-half co-pollutant SMCs only
#   prior 3, paper   site information + full-record co-pollutant SMCs, target = full-record SMC (shared storms; for
#                    reference, on the same sites)
# Ranking: Spearman rho between prediction and observed second-half SMC within each held-out state with >= MIN_STATE
# evaluated sites; summary = median rho over states, share of states with rho > 0, and the state-pooled rho
# (ranks centred within state). Paired difference prior 3 - prior 2 per state, 95% interval by resampling states.
# Usage: python rank_prior3.py <outdir> [MIN_HALF] [MIN_CO] [MIN_STATE]
import os, sys, io
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p_ in (REPO, REPO + r'\src', REPO + r'\scripts\1_prior'):
    sys.path.insert(0, p_)
import config  # noqa
import check_copollutant_leakage as L, compute_equivalent_events as C, part1_geo_smc as G
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUT = sys.argv[1]
MIN_HALF = int(sys.argv[2]) if len(sys.argv) > 2 else 3
MIN_CO = int(sys.argv[3]) if len(sys.argv) > 3 else 3
MIN_STATE = int(sys.argv[4]) if len(sys.argv) > 4 else 10
K = G.thresholds(); FEAT = G.FEAT; POLS = list(L.COLS)

raw = pd.read_csv(L.RAW, low_memory=False, dtype={C.SITE: str})
raw['date'] = pd.to_datetime(raw.Start_Date, errors='coerce')
for q, c in L.COLS.items():
    raw[q] = L.parse(raw[c])
raw = raw[raw.date.notna()]
src = pd.read_csv(C.SITE_TABLE, dtype={C.SITE: str}, low_memory=False)
state = src.drop_duplicates(C.SITE).set_index(C.SITE).State


def smc(x):
    v = np.log(x[x > 0])
    return len(v), (v.mean() if len(v) else np.nan), (v.var(ddof=1) if len(v) > 1 else np.nan)


def fit_predict(X, y, w, groups):
    pred = np.full(len(y), np.nan)
    for i, g in enumerate(np.unique(groups)):
        tr, te = groups != g, groups == g
        ww = w[tr]
        pred[te] = C.hgb(40000 + i).fit(X[tr], y[tr], sample_weight=ww / ww.mean()).predict(X[te])
    return pred


def weights(y, n, s2):
    R = float(np.nanmean(s2)); tau2 = max(np.var(y) - np.mean(R / n), 1e-3)
    return 1 / (tau2 + R / n)


rows, per_state, sites_out = [], [], []
for p in POLS:
    d0 = C.load(p, src)
    feats = d0.drop_duplicates(C.SITE).set_index(C.SITE)[FEAT]
    recs = []
    for s, g in raw.groupby(C.SITE):
        gp = g[g[p] > 0]
        if len(gp) < K[p] or s not in feats.index:
            continue
        cut = gp.date.sort_values().iloc[(len(gp) - 1) // 2]          # median date of the p events
        late, early = g[g.date > cut], g[g.date <= cut]
        nh, yh, s2h = smc(late[p])
        if nh < MIN_HALF:
            continue
        nf, yf, s2f = smc(g[p])
        r = dict(site=s, state=state.get(s), n_half=nh, y_half=yh, s2_half=s2h, n_full=nf, y_full=yf, s2_full=s2f)
        for q in POLS:
            if q == p:
                continue
            ne, ye, _ = smc(early[q]); r[f'early_{q}'] = ye if ne >= MIN_CO else np.nan
            na, ya, _ = smc(g[q]); r[f'full_{q}'] = ya if na >= K[q] else np.nan
        recs.append(r)
    d = pd.DataFrame(recs).dropna(subset=['state']).merge(feats, left_on='site', right_index=True)
    grp = d.state.to_numpy()
    co_e = [f'early_{q}' for q in POLS if q != p]; co_f = [f'full_{q}' for q in POLS if q != p]
    w_h = weights(d.y_half.to_numpy(), d.n_half.to_numpy(float), d.s2_half.to_numpy())
    w_f = weights(d.y_full.to_numpy(), d.n_full.to_numpy(float), d.s2_full.to_numpy())
    yh = d.y_half.to_numpy()
    pr = {'Prior 2 (site information)': fit_predict(d[FEAT].to_numpy(float), yh, w_h, grp),
          'Prior 3, earlier co-pollutants': fit_predict(d[FEAT + co_e].to_numpy(float), yh, w_h, grp),
          'Co-pollutants only, earlier': fit_predict(d[co_e].to_numpy(float), yh, w_h, grp),
          'Prior 3, paper (shared storms)': fit_predict(d[FEAT + co_f].to_numpy(float), d.y_full.to_numpy(), w_f, grp)}
    obs = {a: (d.y_full.to_numpy() if 'paper' in a else yh) for a in pr}
    sites_out.append(d.assign(pollutant=p, **{a: v for a, v in pr.items()}))
    big = [s for s, c in d.state.value_counts().items() if c >= MIN_STATE]
    for s in big:
        m = grp == s
        for a in pr:
            per_state.append(dict(pollutant=p, state=s, sites=int(m.sum()), approach=a,
                                  rho=spearmanr(pr[a][m], obs[a][m]).statistic))
    ps = pd.DataFrame([r for r in per_state if r['pollutant'] == p])
    mb = np.isin(grp, big)
    for a in pr:
        z = ps[ps.approach == a]
        # state-pooled Spearman: ranks centred within each state
        rx = np.concatenate([rankdata(pr[a][(grp == s)]) - (np.sum(grp == s) + 1) / 2 for s in big])
        ry = np.concatenate([rankdata(obs[a][(grp == s)]) - (np.sum(grp == s) + 1) / 2 for s in big])
        pooled = float(np.sum(rx * ry) / np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
        rows.append(dict(pollutant=p, approach=a, sites=int(mb.sum()), states=len(big), median_rho=z.rho.median(),
                         share_pos=(z.rho > 0).mean(), pooled_rho=pooled,
                         co_avail=float(np.mean(d[co_e].notna().any(axis=1))) if 'earlier' in a else np.nan))
    # paired difference prior 3 earlier - prior 2, resampling states
    a3 = ps[ps.approach == 'Prior 3, earlier co-pollutants'].set_index('state').rho
    a2 = ps[ps.approach == 'Prior 2 (site information)'].set_index('state').rho
    diff = (a3 - a2).dropna().to_numpy()
    rng = np.random.default_rng(7)
    bs = [np.median(rng.choice(diff, len(diff))) for _ in range(5000)] if len(diff) > 1 else [np.nan]
    rows.append(dict(pollutant=p, approach='Difference prior 3 earlier - prior 2 (median over states)', sites=int(mb.sum()),
                     states=len(big), median_rho=float(np.median(diff)) if len(diff) else np.nan,
                     share_pos=float(np.mean(diff > 0)) if len(diff) else np.nan,
                     pooled_rho=np.nan, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    print(p, 'sites', len(d), 'states >=', MIN_STATE, 'sites:', len(big), flush=True)

t = pd.DataFrame(rows)
tag = f'h{MIN_HALF}_c{MIN_CO}_s{MIN_STATE}'
t.to_csv(rf'{OUT}\rank_prior3_summary_{tag}.csv', index=False)
pd.DataFrame(per_state).to_csv(rf'{OUT}\rank_prior3_states_{tag}.csv', index=False)
pd.concat(sites_out).to_csv(rf'{OUT}\rank_prior3_sites_{tag}.csv', index=False)
pd.set_option('display.width', 250)
for col in ('median_rho', 'pooled_rho', 'share_pos'):
    print(f'\n{col}:')
    print(t.pivot_table(index='approach', columns='pollutant', values=col, sort=False)[POLS].round(2).to_string())
dd = t[t.approach.str.startswith('Difference')].set_index('pollutant')[['states', 'median_rho', 'lo', 'hi', 'share_pos']]
print('\nprior 3 (earlier) - prior 2, per-state rho difference:'); print(dd.round(2).to_string())
print('\nshare of sites with at least one earlier co-pollutant SMC:',
      t[t.approach == 'Prior 3, earlier co-pollutants'].set_index('pollutant').co_avail.round(2).to_dict())
