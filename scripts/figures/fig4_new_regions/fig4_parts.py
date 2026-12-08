# -*- coding: utf-8 -*-
"""Panels of Fig. 4 (new regions) as functions, so that different layouts can be drawn from the same data and marks.
Shape = prior family (circle, US mean; square, US model); colour = situation (blue, no local data; pink, local data).
Reads the CSV files of the pack and the table of events needed; nothing is recomputed here."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator, MultipleLocator
from scipy.stats import norm

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'src'))
import config  # noqa: E402
SP = os.path.join(str(config.OUTPUT_ROOT), 'new_regions')  # run folder of scripts/4_new_regions/run_new_regions.py
PACK = os.path.join(SP, 'fig4_pack_B')
OUT = os.path.dirname(os.path.abspath(__file__))
import paper_palette as C  # noqa: E402

countries = pd.read_csv(os.path.join(PACK, 'countries.csv'))
var = pd.read_csv(os.path.join(PACK, 'variance.csv')).set_index('pollutant')
pairs = pd.read_csv(os.path.join(PACK, 'pairs.csv'))
lc = pd.read_csv(os.path.join(PACK, 'learning_curve.csv'))
per_site = pd.read_csv(os.path.join(PACK, 'per_site.csv'))
KT = pd.read_csv(os.path.join(SP, 'si_plan', 'si_tables_draft_events.csv'), index_col=[0, 1])
POL = ['TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn']
REG = [('Netherlands', ['TSS', 'TN', 'TP', 'Cu', 'Pb', 'Zn']), ('Sweden', ['TSS', 'Cu', 'Pb', 'Zn']), ('Australia', ['TSS', 'TN', 'TP'])]
COL = {'mon': 'Monitoring only', 'us': 'US mean', 'usm': 'US site model', 'cor': 'Corrected US mean', 'ret': 'Retrained US site model'}
NAME = {'mon': 'Monitoring only', 'us': 'US-mean prior', 'usm': 'US-model prior', 'cor': 'Corrected US-mean prior', 'ret': 'Retrained US-model prior'}
SITES = pairs.groupby(['region', 'pollutant']).sites.first()
USP = 'us_prior_country_term'
MEANK = {k_: float(KT[COL[k_]].mean()) for k_ in COL}
SHARE = {k_: 100 * float((KT[COL['mon']] - KT[COL[k_]]).sum() / KT[COL['mon']].sum()) for k_ in COL}

MM = 1 / 25.4
FS, FS_S, FS_LET = 7.0, 6.5, 8.0
INK, INK2 = C.TEXT, C.TEXT2
BAND_IN, BAND_OUT, BAND_EDGE = '#B9D7EE', '#E4EFF8', '#8FB8DA'
DOT_IN, DOT_OUT = '0.45', '0.15'
MEDGE, LINE, GREY, BLUE = '0.25', '0.35', '0.55', '#3F86BF'
XLO, XHI = 0.045, 25.0
plt.rcParams.update({'font.family': 'Arial', 'font.size': FS, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5,
                     'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'xtick.minor.size': 1.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS})
STYLE = {'mon': dict(marker='o', s=15, color=C.MONITORING, edgecolor='white', lw=0.5),
         'us': dict(marker='o', s=19, color=C.TR_NONE_REF, edgecolor=MEDGE, lw=0.5),
         'usm': dict(marker='s', s=15, color=C.TR_NONE_MODEL, edgecolor='white', lw=0.5),
         'cor': dict(marker='o', s=19, color=C.LOCAL_MEAN, edgecolor=MEDGE, lw=0.5),
         'ret': dict(marker='s', s=15, color=C.ADAPTED, edgecolor='white', lw=0.5)}


def mk(axis, x, y, kind, **kw):
    st = dict(STYLE[kind]); st.update(kw)
    return axis.scatter(x, y, **st)


class Fig:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W * MM, H * MM))
        self.ov = self.fig.add_axes([0, 0, 1, 1]); self.ov.set_xlim(0, W); self.ov.set_ylim(0, H); self.ov.axis('off'); self.ov.patch.set_alpha(0)

    def axes(self, left, bottom, width, height):
        return self.fig.add_axes([left / self.W, bottom / self.H, width / self.W, height / self.H])

    def letter(self, s_, x, y):
        self.ov.text(x, y, s_, fontsize=FS_LET, fontweight='bold', va='center', ha='left', color='black')

    def text(self, x, y, s_, **kw):
        kw.setdefault('fontsize', FS_S); kw.setdefault('color', INK); kw.setdefault('va', 'center'); kw.setdefault('ha', 'left')
        self.ov.text(x, y, s_, **kw)

    def save(self, name):
        for ext in ('png', 'pdf'):
            self.fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300)
        plt.close(self.fig)


def _swarm(x_mm, d):
    off = np.zeros(len(x_mm)); placed = []
    for i in np.argsort(x_mm):
        k = 0
        while True:
            cand = [0.0] if k == 0 else [k * d, -k * d]
            ok = [c for c in cand if all(np.hypot(x_mm[i] - px, c - po) >= d * 0.999 for px, po in placed)]
            if ok:
                off[i] = ok[0]; placed.append((x_mm[i], ok[0])); break
            k += 1
    return off


LOGTICKS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]


def panel_countries(F, l, b, w, h, show_x=True, dot_s=7.5, xlabel='National level relative to US mean'):
    ax = F.axes(l, b, w, h)
    row_mm, dec_mm, hb = h / len(POL), w / (np.log10(XHI) - np.log10(XLO)), 0.40
    dot_mm = 2 * np.sqrt(dot_s / np.pi) / 72 * 25.4
    ax.axvline(1, color='0.3', lw=0.6, zorder=3)
    for j, p in enumerate(POL):
        y = len(POL) - 1 - j
        f0, f1 = var.loc[p, 'us_prior_90_fold'], var.loc[p, 'with_country_term_90_fold']
        ax.add_patch(Rectangle((1 / f1, y - hb), f1 - 1 / f1, 2 * hb, facecolor=BAND_OUT, edgecolor=BAND_EDGE, lw=0.5, zorder=1))
        ax.add_patch(Rectangle((1 / f0, y - hb), f0 - 1 / f0, 2 * hb, facecolor=BAND_IN, edgecolor='none', zorder=2))
        g = countries[countries.pollutant == p].reset_index(drop=True)
        off = _swarm(np.log10(g.level_over_us.to_numpy()) * dec_mm, dot_mm * 1.03) / row_mm
        out = g.outside_with_country_term_loo.to_numpy()
        ax.scatter(g.level_over_us[~out], y + off[~out], s=dot_s, color=DOT_IN, edgecolor='white', lw=0.3, zorder=4)
        ax.scatter(g.level_over_us[out], y + off[out], s=dot_s - 1.5, color='white', edgecolor=DOT_OUT, lw=0.7, zorder=5)
    ax.set_xscale('log'); ax.set_xlim(XLO, XHI)
    ax.xaxis.set_major_locator(FixedLocator(LOGTICKS)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(t_) for t_ in LOGTICKS] if show_x else [])
    nc = countries.groupby('pollutant').size()
    ax.set_yticks(range(len(POL))); ax.set_yticklabels([f'{p_} ({nc[p_]})' for p_ in POL[::-1]]); ax.tick_params(axis='y', length=0, pad=4)
    ax.set_ylim(-0.57, len(POL) - 0.43); ax.spines['left'].set_visible(False)
    if show_x:
        ax.set_xlabel(xlabel, labelpad=2.5)
    return ax


def key_countries(F, x0, x1, y0, y1, dot_s=7.5):
    ov = F.ov
    ov.add_patch(Rectangle((x0, y0 - 1.05), 4.2, 2.1, facecolor=BAND_OUT, edgecolor=BAND_EDGE, lw=0.5))
    ov.add_patch(Rectangle((x0, y1 - 1.05), 4.2, 2.1, facecolor=BAND_IN, edgecolor='none'))
    ov.scatter(x1 + 1.2, y0, s=dot_s, color=DOT_IN, edgecolor='white', lw=0.3)
    ov.scatter(x1 + 1.2, y1, s=dot_s - 1.5, color='white', edgecolor=DOT_OUT, lw=0.7)
    for (x_, yy), s_ in zip(((x0 + 5.6, y0), (x0 + 5.6, y1), (x1 + 3.4, y0), (x1 + 3.4, y1)),
                            ('US-mean prior, 90% interval', 'Without the country term', 'National level, one country', 'Outside the interval')):
        F.text(x_, yy, s_)


_A = float(np.arcsinh(0.5)); _KGRID = np.concatenate([[0.0], np.arange(0.02, 80.0001, 0.02)])


def _needed(delta, P0, R0, S, Rt):
    k = _KGRID[1:]
    K = np.ones_like(k) if P0 is None else k * P0 / (R0 + k * P0)
    m = (1 - K) * delta; sd = np.sqrt((1 - K) ** 2 * S + K ** 2 * Rt / k)
    ok = (norm.cdf((_A - m) / sd) - norm.cdf((-_A - m) / sd)) >= 0.90
    kk = k
    if P0 is not None:
        ok0 = (abs(delta) < _A) if S == 0 else (norm.cdf((_A - delta) / np.sqrt(S)) - norm.cdf((-_A - delta) / np.sqrt(S))) >= 0.90
        ok = np.concatenate([[ok0], ok]); kk = _KGRID
    bad = np.flatnonzero(~ok)
    return float(kk[0]) if not len(bad) else float(kk[min(bad[-1] + 1, len(kk) - 1)])


def panel_tss(F, l, b, w, h, xlabel='Site or national level relative to US mean', key_x=0.305, key_y=(0.12, 0.055), reg_y=0.945, reg_dy=0.06,
              labels=('US-mean prior', 'US-mean prior, no country term'), mon_below=False):
    PB = 'TSS'
    R_, S_, Pn_, t2_ = (var.at[PB, c_] for c_ in ('R_between_storms_within_site', 'P_between_sites_within_state', 'P_new_state', 'tau2_between_countries'))
    ps_ = per_site[per_site.pollutant == PB]
    RT_ = float(ps_.s2_within.median())
    xr = np.exp(np.linspace(np.log(XLO * 1.02), np.log(XHI / 1.02), 201)); kmon_ = _needed(0.0, None, R_, 0.0, RT_)
    sv0 = np.array([kmon_ - _needed(float(np.log(x_)), Pn_, R_, 0.0, RT_) for x_ in xr])
    sv1 = np.array([kmon_ - _needed(float(np.log(x_)), Pn_ + t2_, R_, 0.0, RT_) for x_ in xr])
    hb = F.axes(l, b, w, h)
    hb.axhline(0, color='0.3', lw=0.6, zorder=2)
    hb.plot(xr, sv0, color=BLUE, lw=1.0, ls=(0, (3.2, 1.8)), zorder=3)
    hb.plot(xr, sv1, color=BLUE, lw=1.3, zorder=4)
    RMK = {'Netherlands': 'o', 'Sweden': '^', 'Australia': 's'}
    for r_ in ps_.itertuples():
        y0_ = r_.k_monitoring_only - r_.k_us_prior_no_country_term; y1_ = r_.k_monitoring_only - r_.k_us_prior_country_term
        hb.scatter(r_.obs_over_us, y0_, s=15, marker=RMK[r_.region], color='white', edgecolor=BLUE, lw=0.8, zorder=6)
        hb.scatter(r_.obs_over_us, y1_, s=15, marker=RMK[r_.region], color=C.TR_NONE_REF, edgecolor=MEDGE, lw=0.5, zorder=7)
    for k_, (yy_, ls_, lw_, lab_) in enumerate(((key_y[0], '-', 1.3, labels[0]), (key_y[1], (0, (3.2, 1.8)), 1.0, labels[1]))):
        hb.plot([key_x, key_x + 0.07], [yy_, yy_], color=BLUE, lw=lw_, ls=ls_, transform=hb.transAxes, zorder=5)
        hb.scatter(key_x + 0.035, yy_, s=15, marker='o', color=C.TR_NONE_REF if k_ == 0 else 'white', edgecolor=MEDGE if k_ == 0 else BLUE,
                   lw=0.5 if k_ == 0 else 0.8, transform=hb.transAxes, zorder=6)
        hb.text(key_x + 0.09, yy_, lab_, transform=hb.transAxes, fontsize=FS_S, color=INK, va='center', ha='left')
    for k_, rg_ in enumerate(('Netherlands', 'Sweden', 'Australia')):
        hb.scatter(0.035, reg_y - reg_dy * k_, s=15, marker=RMK[rg_], color='0.75', edgecolor='0.3', lw=0.5, transform=hb.transAxes, zorder=6)
        hb.text(0.06, reg_y - reg_dy * k_, rg_, transform=hb.transAxes, fontsize=FS_S, color=INK, va='center', ha='left')
    hb.text(XHI / 1.06, -0.3 if mon_below else 0.25, 'Monitoring only', fontsize=FS_S, color=INK2, va='top' if mon_below else 'bottom', ha='right')
    hb.set_xscale('log'); hb.set_xlim(XLO, XHI); hb.set_ylim(-9.5, 7.5)
    hb.xaxis.set_major_locator(FixedLocator(LOGTICKS)); hb.xaxis.set_minor_locator(NullLocator())
    hb.set_xticklabels([str(t_) for t_ in LOGTICKS])
    hb.yaxis.set_major_locator(MultipleLocator(4))
    hb.set_xlabel(xlabel, labelpad=2.5); hb.set_ylabel('Events saved at a site, TSS', labelpad=3)
    return hb


SUB = {0: 0.19, 1: 0.0, 2: -0.19}


def panel_events(F, l, b, w, h, regions=REG, xmax=18.0, ticks=(0, 4, 8, 12, 16), minor=(2, 6, 10, 14), heads=True, mean_rows=True, why=True,
                 sites=True, sites_head=True, xlabel='Monitored events needed', pitch=None):
    """Events needed per region and pollutant for the US-mean priors; two mean rows (both prior families) if mean_rows."""
    bx = F.axes(l, b, w, h)
    y, tk, labs, hd = 0.0, [], [], []
    for rg, ps in regions:
        hd.append((rg, y + 0.95))
        for p in ps:
            k = {kind: float(KT.at[(rg, p), COL[kind]]) for kind in ('mon', 'us', 'cor')}
            for i_, kind in enumerate(('mon', 'us', 'cor')):
                mk(bx, k[kind], y + SUB[i_], kind, zorder=4 if kind == 'mon' else 5 - i_)
            if why and k['us'] > k['mon']:
                g = pairs[(pairs.region == rg) & (pairs.pollutant == p)].set_index('prior')
                r_ = g.loc[USP, 'prior_centre_over_observed_median']
                bx.text(max(k.values()) + 0.55, y, f'US mean {r_:.2g}-fold higher' if r_ > 1 else f'US mean {1 / r_:.2g}-fold lower',
                        fontsize=FS_S - 0.3, color=INK2, va='center', ha='left')
            if sites:
                bx.text(xmax - 0.15 * xmax / 18, y, f'{int(SITES[(rg, p)])}', ha='right', va='center', fontsize=FS_S, color=INK2)
            tk.append(y); labs.append('TN\u2020' if (rg, p) == ('Netherlands', 'TN') else p)
            bx.axhline(y - 0.5, color=C.GRID, lw=0.5, zorder=0)
            y -= 1
        y -= 1.05
    nb = 0
    if mean_rows:
        bx.axhline(y + 1.55, color='0.4', lw=0.6, zorder=1)
        Y1, Y2 = y + 0.55, y - 0.55
        for yy_, kinds_, lab_ in ((Y1, ('mon', 'us', 'cor'), 'US-mean priors'), (Y2, ('mon', 'usm', 'ret'), 'US-model priors')):
            for i_, kind in enumerate(kinds_):
                mk(bx, MEANK[kind], yy_ + SUB[i_], kind, zorder=4 if kind == 'mon' else 5 - i_)
            bx.text(7.3, yy_, lab_, fontsize=FS_S, color=INK2, va='center', ha='left')
            tk.append(yy_); labs.append('Mean'); nb += 1
        bx.axhline(Y1 - 0.55, color=C.GRID, lw=0.5, zorder=0)
        y = Y2 - 2.1
    else:
        y = min(tk) - 0.62 - 1.35
    top = hd[0][1] + 0.45 if heads else 0.62
    if heads:
        for rg, yh in hd:
            bx.text(-0.55 * xmax / 18, yh - 0.3, rg, ha='left', va='bottom', fontsize=FS, fontweight='bold', color=INK)
    if sites and sites_head:
        bx.text(xmax - 0.15 * xmax / 18, (hd[0][1] - 0.3) if heads else 0.62, 'Sites', ha='right', va='bottom', fontsize=FS_S, color=INK2, clip_on=False)
    bx.set_yticks(tk); bx.set_yticklabels(labs); bx.tick_params(axis='y', length=0, pad=4)
    for t_ in bx.get_yticklabels()[len(tk) - nb:]:
        t_.set_fontweight('bold')
    bx.set_ylim(y + 1.35, top); bx.set_xlim(-0.75 * xmax / 18, xmax)
    bx.xaxis.set_major_locator(FixedLocator(list(ticks))); bx.xaxis.set_minor_locator(FixedLocator(list(minor)))
    bx.spines['left'].set_visible(False); bx.spines['bottom'].set_bounds(0, ticks[-1])
    bx.set_xlabel(xlabel, labelpad=2.5)
    return bx


def panel_saved_pct(F, l, b, w, h):
    """Share of the monitoring-only events saved per region and pollutant: US-mean prior and corrected US-mean prior, joined by
    a line; two summary rows over all pairs for both prior families."""
    bx = F.axes(l, b, w, h); XL = (-34.0, 114.0)
    pct = lambda rg, p, kind: 100 * (KT.at[(rg, p), COL['mon']] - KT.at[(rg, p), COL[kind]]) / KT.at[(rg, p), COL['mon']]
    bx.axvline(0, color='0.3', lw=0.6, zorder=1)
    y, tk, labs, hd = 0.0, [], [], []
    for rg, ps in REG:
        hd.append((rg, y + 0.95))
        for p in ps:
            a_, c_ = pct(rg, p, 'us'), pct(rg, p, 'cor')
            bx.plot([a_, c_], [y, y], color='0.6', lw=0.9, zorder=2, solid_capstyle='butt')
            mk(bx, a_, y, 'us', zorder=4); mk(bx, c_, y, 'cor', zorder=5)
            bx.text(XL[1] - 1.0, y, f'{int(SITES[(rg, p)])}', ha='right', va='center', fontsize=FS_S, color=INK2)
            tk.append(y); labs.append('TN\u2020' if (rg, p) == ('Netherlands', 'TN') else p)
            bx.axhline(y - 0.5, color=C.GRID, lw=0.5, zorder=0)
            y -= 1
        y -= 1.05
    bx.axhline(y + 1.55, color='0.4', lw=0.6, zorder=1)
    Y1, Y2 = y + 0.55, y - 0.55
    for yy_, (k1, k2), lab_ in ((Y1, ('us', 'cor'), 'US-mean priors'), (Y2, ('usm', 'ret'), 'US-model priors')):
        bx.plot([SHARE[k1], SHARE[k2]], [yy_, yy_], color='0.6', lw=0.9, zorder=2)
        mk(bx, SHARE[k1], yy_, k1, zorder=4); mk(bx, SHARE[k2], yy_, k2, zorder=5)
        bx.text(SHARE[k2] + 6.0, yy_, lab_, fontsize=FS_S, color=INK2, va='center', ha='left')
        tk.append(yy_); labs.append('All')
    bx.axhline(Y1 - 0.55, color=C.GRID, lw=0.5, zorder=0)
    y = Y2 - 2.1
    for rg, yh in hd:
        bx.text(XL[0] + 1.0, yh - 0.3, rg, ha='left', va='bottom', fontsize=FS, fontweight='bold', color=INK)
    bx.text(XL[1] - 1.0, hd[0][1] - 0.3, 'Sites', ha='right', va='bottom', fontsize=FS_S, color=INK2)
    bx.text(1.5, hd[0][1] - 0.3, 'Monitoring only', ha='left', va='bottom', fontsize=FS_S, color=INK2)
    bx.set_yticks(tk); bx.set_yticklabels(labs); bx.tick_params(axis='y', length=0, pad=4)
    for t_ in bx.get_yticklabels()[-2:]:
        t_.set_fontweight('bold')
    bx.set_ylim(y + 1.35, hd[0][1] + 0.45); bx.set_xlim(*XL)
    bx.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100])); bx.xaxis.set_minor_locator(NullLocator())
    bx.spines['left'].set_visible(False); bx.spines['bottom'].set_bounds(XL[0], 100)
    bx.set_xlabel('Monitored events saved (%)', labelpad=2.5)
    return bx


def key_events(F, xs, ys, with_mon=True):
    if with_mon:
        mk(F.ov, xs[0] + 1.2, ys[0], 'mon'); F.text(xs[0] + 3.4, ys[0], NAME['mon'])
    for col_, (k1, k2) in enumerate((('us', 'usm'), ('cor', 'ret')), start=1):
        for row_, kind in enumerate((k1, k2)):
            mk(F.ov, xs[col_] + 1.2, ys[row_], kind); F.text(xs[col_] + 3.4, ys[row_], NAME[kind])


def panel_curve(F, l, b, w, h):
    cx = F.axes(l, b, w, h)
    M, X_ALL = [0, 1, 2, 3, 4, 5], 6.3
    g = lc[lc.variant == 'term']
    kmon = g.groupby(['region', 'pollutant']).k_mon.first()
    kk = g.pivot_table(index=['region', 'pollutant'], columns='m', values='k')
    kk = kk.reindex(columns=range(int(kk.columns.max()) + 1)).ffill(axis=1)
    share = lambda col: 100 * float((kmon - col).sum() / kmon.sum())
    t_m, t_all = np.array([share(kk[m_]) for m_ in M]), share(kk.iloc[:, -1])
    assert abs(t_m[0] - SHARE['us']) < 0.05 and abs(t_all - SHARE['cor']) < 0.05
    cx.plot(M, t_m, color=LINE, lw=1.0, zorder=3)
    cx.plot([M[-1], X_ALL], [t_m[-1], t_all], color=LINE, lw=1.0, ls=(0, (0.8, 1.6)), zorder=3)
    mk(cx, M[1:] + [X_ALL], list(t_m[1:]) + [t_all], 'cor', zorder=5, clip_on=False)
    mk(cx, 0, t_m[0], 'us', zorder=6, clip_on=False)
    mk(cx, 0, SHARE['usm'], 'usm', zorder=6, clip_on=False); mk(cx, X_ALL, SHARE['ret'], 'ret', zorder=6, clip_on=False)
    for x_, kind, dx, dy, va, ha in ((0, 'us', 0.2, 1.3, 'bottom', 'left'), (0, 'usm', 0.22, 0.0, 'center', 'left'),
                                     (X_ALL, 'cor', 0.0, -2.2, 'top', 'center'), (X_ALL, 'ret', -0.22, 0.6, 'center', 'right')):
        cx.text(x_ + dx, SHARE[kind] + dy, f'{SHARE[kind]:.0f}%', fontsize=FS_S, color=INK, va=va, ha=ha)
    XL, YL = (-0.3, X_ALL + 0.3), (0.0, 34.0)
    cx.set_xlim(*XL); cx.set_ylim(*YL)
    cx.set_xticks(M + [X_ALL]); cx.set_xticklabels([str(m_) for m_ in M] + ['All'])
    cx.yaxis.set_major_locator(MultipleLocator(10))
    cx.spines['bottom'].set_bounds(XL[0], 5.3)
    cx.plot([X_ALL - 0.3, X_ALL + 0.3], [YL[0], YL[0]], color='black', lw=0.5, clip_on=False, solid_capstyle='butt', zorder=6)
    cx.set_xlabel('Other local sites used', labelpad=2.5); cx.set_ylabel('Events saved (%)', labelpad=3)
    return cx
