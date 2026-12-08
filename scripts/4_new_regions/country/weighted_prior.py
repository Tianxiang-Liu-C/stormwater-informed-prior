# Uncertainty-weighted local mean ('Weighted local mean'), shared by item2_weighted.py and region_transfer.py.
# Two levels: site ln SMC = regional level + site deviation (variance Pw); regional level ~ N(US level mu0, Vreg).
#   Pw    = lam P_loc + (1 - lam) P_state, lam = m / (m + NU) (as the paper's local-mean prior variance), P_loc = variance
#           of the other local sites' ln SMC less their mean sampling variance R / n, P_state = NSQD 'State mean' P0
#   Vreg  = (P_new_state - P_state) + tau2 (US state-level spread around the national level plus between-country variance)
#   regional level from the other local sites: precision 1/Vreg + sum 1/(Pw + R/n_o), mean = precision-weighted mean of
#           mu0 and the other sites' ln SMC
#   prior of the target site: mean = regional level, variance = Pw + 1/precision; R = mean within-site variance of the
#           other local sites (as the local-mean prior)
import os
import numpy as np


def weighted_prior(c, mu0, Vreg, Pstate, NU):
    n = len(c.y); m_, Rs, Ps = [], [], []
    for s in range(n):
        o = np.flatnonzero(c.unit != c.unit[s])
        R = float(np.mean(c.s2[o]))
        m = len(set(c.unit[o]))
        P_loc = max(float(np.var(c.y[o], ddof=1) - np.mean(R / c.nev[o])), 1e-3) if len(o) > 1 else Pstate
        lam = m / (m + NU)
        Pw = lam * P_loc + (1 - lam) * Pstate
        v = Pw + R / c.nev[o]
        prec = 1 / Vreg + np.sum(1 / v)
        mreg = (mu0[s] / Vreg + np.sum(c.y[o] / v)) / prec
        m_.append(mreg); Rs.append(R); Ps.append(Pw + 1 / prec)
    return np.array(m_), Rs, Ps
