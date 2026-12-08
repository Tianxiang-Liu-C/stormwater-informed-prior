"""Events needed at NSQD sites when the prior variance stated to the Kalman filter is scaled (illustration for the
supplementary figure on what sets the saving). Same sites, event draws (part2_full_record.SEED, B, KMAX), prior errors,
leave-one-site-out R_i and P0_i as Fig. 3; only P0_i is multiplied by m in {0.25, 0.5, 0.75, 1, 1.5, 2, 4}.
Output: <OUTPUT_ROOT>/part2_full_record/part2_p0_scaling.csv with, per pollutant, prior and m: k_mon, k_pri, the
noise-corrected prior MSE (mean e0^2 minus the mean sampling variance of the references), b = mean(m P0_i)/MSE and
a = MSE/sigma*^2 (Supplementary Fig. 9)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root (config.py)
import config                                                    # noqa: E402,F401  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

import part2_full_record as P2                                   # noqa: E402
import part3_events_by_method as E                               # noqa: E402
import precision as PR                                           # noqa: E402

C, L, G = P2.C, P2.L, P2.G
SIG2 = (np.arcsinh(0.5) / 1.6449) ** 2
MULT = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)


def width(err):
    """spread per k of the pooled estimates (precision.spread)"""
    return PR.spread(err.reshape(-1, err.shape[2]), axis=0)


def k_with_prior(dev, e0, P0, R, ks):
    w = ks[None, :] * P0[:, None] / (R[:, None] + ks[None, :] * P0[:, None])
    err = (1 - w)[:, None, :] * e0[:, None, None] + w[:, None, :] * dev
    return E.needed(width(err), e0)


rng = np.random.default_rng(P2.SEED)
oof = pd.read_csv(G.OUT / "part1_geo_smc_oof.csv", dtype={"site": str})
raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
ks = np.arange(1, P2.KMAX + 1)
rows = []
for p in C.POLS:
    x = L.parse(raw[L.COLS[p]])
    lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
    s2 = lc.var(ddof=1)
    t_all = oof[oof.pollutant.eq(p)]
    ev = t_all[t_all.n_events.ge(P2.MIN_EVENTS)].reset_index(drop=True)
    N = len(ev)
    s2e = s2.reindex(ev.site).to_numpy(float)
    Ri = (s2e.sum() - s2e) / (N - 1)
    inv_n = 1 / ev.n_events.to_numpy(float)
    noise_i = Ri * (inv_n.sum() - inv_n) / (N - 1)
    ref = ev.obs.to_numpy(float)
    dev = np.empty((N, P2.B, P2.KMAX))
    for i, s in enumerate(ev.site):
        v = lc.get_group(s).to_numpy(float)
        dev[i] = np.cumsum(v[rng.integers(0, len(v), size=(P2.B, P2.KMAX))], axis=1) / ks - ref[i]
    k_mon = E.needed(width(dev))
    nrec = ev.n_events.to_numpy(float)
    for a_name, c in P2.PRIORS.items():
        e0 = (ev[c] - ev.obs).to_numpy(float)
        e2 = e0 ** 2
        P0 = np.maximum((e2.sum() - e2) / (N - 1) - noise_i, 1e-3)
        mse = float(np.mean(e2) - np.mean(s2e / nrec))
        for m in MULT:
            rows.append(dict(pollutant=p, prior=a_name, mult=m, k_mon=k_mon,
                             k_pri=k_with_prior(dev, e0, m * P0, Ri, ks), mse=mse,
                             a=mse / SIG2, b=float(np.mean(m * P0)) / mse))
    print(p, "done", flush=True)
out = pd.DataFrame(rows)
out.to_csv(P2.OUT / "part2_p0_scaling.csv", index=False)
print(out.pivot_table(index=["pollutant", "prior"], columns="mult", values="k_pri", sort=False).round(2).to_string())
