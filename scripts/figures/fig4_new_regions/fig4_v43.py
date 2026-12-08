# -*- coding: utf-8 -*-
"""Fig. 4, final: design 'sibling' (grammar of Fig. 3) with the judges' fixes.
  key   one shared key above the panels; colour = situation, shape = prior family; squares flagged 'summary only'
  a     events needed per region and pollutant (Fig. 3b grammar); each row a two-step path, blue segment = gain from
        the US-mean prior, pink segment = further gain from local sites; one compact Mean row with all five priors
        and a small 'Events saved' table (14/27 %, 10/29 %)
  b     single TSS sites, events saved with and without the country term; region by shape (circle/triangle/diamond)
  c     events saved as other local sites are added, own key
Nothing is recomputed: all numbers come from fig4_parts (P.KT, P.MEANK, P.SHARE, P.per_site, P.lc, P.pairs)."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig4_parts as P  # noqa: E402
from fig4_parts import C, KT, COL, MEANK, SHARE, REG, mk  # noqa: E402
P.STYLE['us'].update(color=C.TR_NONE_MODEL)     # blue = no local data
P.STYLE['usm'].update(color=C.TR_NONE_MODEL)
P.STYLE['cor'].update(color=C.ADAPTED)          # deep pink = with local data
P.STYLE['ret'].update(color=C.ADAPTED)
for k_ in ('usm', 'ret'):                         # squares outlined like the circles
    P.STYLE[k_].update(edgecolor=P.MEDGE, lw=0.5)
GLINE = C.TR_NONE_MODEL                          # lines of the US-mean prior in panel b
from matplotlib.ticker import FixedLocator, NullLocator, MultipleLocator  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = 'v43'
FS, FS_S = 7.0, 6.5
INK, INK2 = P.INK, P.INK2
TXT = {'mon': C.MONITORING, 'us': C.TR_NONE_MODEL, 'usm': C.TR_NONE_MODEL, 'cor': C.ADAPTED, 'ret': C.ADAPTED}
DOT = {'us': dict(s=15), 'cor': dict(s=15), 'mon': dict(s=14)}
SEG = {'us': to_rgba(C.TR_NONE_MODEL, 0.55), 'cor': to_rgba(C.ADAPTED, 0.55)}   # palette colours at reduced alpha
SEG_LW = 0.75
RMK = {'Netherlands': ('o', 1.0), 'Sweden': ('^', 1.05), 'Australia': ('D', 0.70)}
XMAX_A = 17.9
MM_PER_EVENT = 94.0 / 18.5                                             # same scale as the sibling draft and Fig. 3b


# ---------------------------------------------------------------- panel a
def rows_height(pitch, head, mean_h):
    n_rows = sum(len(ps) for _, ps in REG)
    return len(REG) * head + n_rows * pitch + 1.2 + mean_h + 1.1


def panel_rows(F, l, b, w, pitch=5.0, step=1.55, head=3.7, mean_h=8.0, xlim=(-0.6, XMAX_A)):
    h = rows_height(pitch, head, mean_h)
    ax = F.axes(l, b, w, h)
    ax.set_xlim(*xlim); ax.set_ylim(0, h)
    y, tk, labs = h, [], []
    for rg, ps in REG:
        y -= head
        ax.text(xlim[0] + 0.3, y + 0.75, rg, fontsize=FS, fontweight='bold', color=INK, va='bottom', ha='left')
        if rg == REG[0][0]:
            ax.text(xlim[1] - 0.15, y + 0.75, 'Sites', fontsize=FS_S, color=INK2, va='bottom', ha='right')
        for p in ps:
            yc = y - pitch / 2
            k = {kind: float(KT.at[(rg, p), COL[kind]]) for kind in ('mon', 'us', 'cor')}
            for i_, kind in enumerate(('mon', 'us', 'cor')):
                mk(ax, k[kind], yc + step * (1 - i_), kind, zorder=6 - i_, **DOT[kind])
            if k['us'] > k['mon']:
                g = P.pairs[(P.pairs.region == rg) & (P.pairs.pollutant == p)].set_index('prior')
                r_ = g.loc[P.USP, 'prior_centre_over_observed_median']
                ax.text(max(k.values()) + 0.5, yc + 0.35, f'US mean {r_:.2g}-fold higher' if r_ > 1 else f'US mean {1 / r_:.2g}-fold lower',
                        fontsize=FS_S, color=INK2, va='center', ha='left')
            tk.append(yc); labs.append('TN\u2020' if (rg, p) == ('Netherlands', 'TN') else p)
            ax.text(xlim[1] - 0.15, yc, f'{int(P.SITES[(rg, p)])}', fontsize=FS_S, color=INK2, va='center', ha='right')
            y -= pitch
            if not (rg == REG[-1][0] and p == ps[-1]):
                ax.axhline(y, color=C.GRID, lw=0.5, zorder=0)
    # Mean row: all five means, stepped downwards (the model priors appear only here)
    y -= 0.6
    ax.axhline(y, color='0.35', lw=0.6, zorder=1)
    y -= 0.6
    order = ('mon', 'us', 'usm', 'cor', 'ret')
    st = (mean_h - 1.2) / 4.6
    ys = {kind: y - 0.6 - st * j for j, kind in enumerate(order)}
    for kind in order:
        mk(ax, MEANK[kind], ys[kind], kind, zorder=6, **DOT.get(kind, {}))
    ymid = 0.5 * (ys['mon'] + ys['ret'])
    tk.append(ymid); labs.append('Mean')
    ax.text(10.6, ymid, 'Events saved', fontsize=FS_S, color=INK2, va='center', ha='right')
    for yy_, (k1, k2) in ((ymid + 1.45, ('us', 'cor')), (ymid - 1.45, ('usm', 'ret'))):
        for x_, kind in zip((11.3, 13.6), (k1, k2)):
            mk(ax, x_, yy_, kind, zorder=6, **DOT.get(kind, {}))
            ax.text(x_ + 0.36, yy_, f'{SHARE[kind]:.0f}%', fontsize=FS_S, color=TXT[kind], va='center', ha='left')
    ax.set_yticks(tk); ax.set_yticklabels(labs); ax.tick_params(axis='y', length=0, pad=3.5)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.xaxis.set_major_locator(FixedLocator(list(range(0, 17, 2)))); ax.xaxis.set_minor_locator(FixedLocator(list(range(1, 16, 2))))
    ax.spines['bottom'].set_bounds(xlim[0], 16)
    ax.set_xlabel('Number of monitored events', labelpad=2.5)
    return ax, h


# ---------------------------------------------------------------- panel b
def panel_sites(F, l, b, w, h, xlim=(0.1, 10.0), ylim=(-8.6, 8.8)):
    PB, var = 'TSS', P.var
    R_, Pn_, t2_ = (var.at[PB, c_] for c_ in ('R_between_storms_within_site', 'P_new_state', 'tau2_between_countries'))
    ps_ = P.per_site[P.per_site.pollutant == PB]
    RT_ = float(ps_.s2_within.median())
    xr = np.exp(np.linspace(np.log(xlim[0]), np.log(xlim[1]), 241)); kmon_ = P._needed(0.0, None, R_, 0.0, RT_)
    sv0 = np.array([kmon_ - P._needed(float(np.log(x_)), Pn_, R_, 0.0, RT_) for x_ in xr])
    sv1 = np.array([kmon_ - P._needed(float(np.log(x_)), Pn_ + t2_, R_, 0.0, RT_) for x_ in xr])
    ax = F.axes(l, b, w, h)
    ax.axhline(0, color=C.MONITORING, lw=0.6, zorder=2)
    ax.plot(xr, sv0, color=GLINE, lw=0.9, ls=(0, (3.2, 1.8)), zorder=3)
    ax.plot(xr, sv1, color=GLINE, lw=1.2, zorder=4)
    for r_ in ps_.itertuples():
        y0_ = r_.k_monitoring_only - r_.k_us_prior_no_country_term; y1_ = r_.k_monitoring_only - r_.k_us_prior_country_term
        m_, f_ = RMK[r_.region]
        ax.scatter(r_.obs_over_us, y0_, s=10 * f_, marker=m_, color='white', edgecolor=GLINE, lw=0.7, zorder=6)
        mk(ax, r_.obs_over_us, y1_, 'us', zorder=7, s=13 * f_, marker=m_)
    # line key (bottom centre)
    kx, ky = 0.30, (0.145, 0.06)
    for k_, (yy_, ls_, lw_, lab_) in enumerate(((ky[0], '-', 1.2, 'US-mean prior'), (ky[1], (0, (3.2, 1.8)), 0.9, 'Without the country term'))):
        ax.plot([kx, kx + 0.075], [yy_, yy_], color=GLINE, lw=lw_, ls=ls_, transform=ax.transAxes, zorder=5)
        if k_ == 0:
            mk(ax, kx + 0.0375, yy_, 'us', s=13, transform=ax.transAxes, zorder=6)
        else:
            ax.scatter(kx + 0.0375, yy_, s=10, marker='o', color='white', edgecolor=GLINE, lw=0.7, transform=ax.transAxes, zorder=6)
        ax.text(kx + 0.095, yy_, lab_, transform=ax.transAxes, fontsize=FS_S, color=INK, va='center', ha='left')
    # region key (top left)
    for k_, rg in enumerate(('Netherlands', 'Sweden', 'Australia')):
        ax.scatter(0.035, 0.95 - 0.075 * k_, s=13 * RMK[rg][1], marker=RMK[rg][0], color='0.80', edgecolor='0.3', lw=0.5,
                   transform=ax.transAxes, zorder=6)
        ax.text(0.062, 0.95 - 0.075 * k_, rg, transform=ax.transAxes, fontsize=FS_S, color=INK, va='center', ha='left')
    ax.text(xlim[1] / 1.04, 0.3, 'Monitoring only', fontsize=FS_S, color=INK2, va='bottom', ha='right')
    ax.set_xscale('log'); ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    tks = [0.1, 0.2, 0.5, 1, 2, 5, 10]
    ax.xaxis.set_major_locator(FixedLocator(tks)); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticklabels([str(t_) for t_ in tks])
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.set_xlabel('Site level relative to US mean', labelpad=2.5); ax.set_ylabel('Events saved at a site, TSS', labelpad=2.5)
    return ax


# ---------------------------------------------------------------- panel c
def panel_local(F, l, b, w, h):
    ax = F.axes(l, b, w, h)
    M, X_ALL = [0, 1, 2, 3, 4, 5], 6.3
    g = P.lc[P.lc.variant == 'term']
    kmon = g.groupby(['region', 'pollutant']).k_mon.first()
    kk = g.pivot_table(index=['region', 'pollutant'], columns='m', values='k')
    kk = kk.reindex(columns=range(int(kk.columns.max()) + 1)).ffill(axis=1)
    share = lambda col: 100 * float((kmon - col).sum() / kmon.sum())  # noqa: E731   share of all events over the 13 pairs
    PM = {kind: float(SHARE[kind]) for kind in ('us', 'usm', 'cor', 'ret')}
    t_m, t_all = np.array([share(kk[m_]) for m_ in M]), share(kk.iloc[:, -1])
    assert abs(t_m[0] - PM['us']) < 0.05 and abs(t_all - PM['cor']) < 0.05, (t_m[0], PM['us'], t_all, PM['cor'])
    print('c: mean of pair shares', np.round(t_m, 1), round(t_all, 1), {k_: round(v_, 1) for k_, v_ in PM.items()})
    gl = P.lc[P.lc.variant == 'local']                                   # the same local sites without the US mean
    kl = gl.pivot_table(index=['region', 'pollutant'], columns='m', values='k')
    kl[0] = kmon                                                         # no local site and no US mean: monitoring only
    kl = kl.reindex(columns=range(int(kl.columns.max()) + 1)).ffill(axis=1)
    l_m, l_all = np.array([share(kl[m_]) for m_ in M]), share(kl.iloc[:, -1])
    print('c: without the US mean', np.round(l_m, 1), round(l_all, 1))
    DASH = (0, (3.2, 1.8))
    ax.plot(M, l_m, color=P.GREY, lw=0.8, ls=DASH, zorder=2)
    ax.plot([M[-1], X_ALL], [l_m[-1], l_all], color=P.GREY, lw=0.8, ls=(0, (0.8, 1.6)), zorder=2)
    ax.scatter(M[1:] + [X_ALL], list(l_m[1:]) + [l_all], s=11, marker='o', color='white', edgecolor=P.GREY, lw=0.6, zorder=4, clip_on=False)
    mk(ax, 0, 0.0, 'mon', zorder=5, clip_on=False)
    ax.plot(M, t_m, color=P.LINE, lw=1.0, zorder=3)
    ax.plot([M[-1], X_ALL], [t_m[-1], t_all], color=P.LINE, lw=1.0, ls=(0, (0.8, 1.6)), zorder=3)
    mk(ax, M[1:] + [X_ALL], list(t_m[1:]) + [t_all], 'cor', zorder=5, clip_on=False, s=15)
    mk(ax, 0, t_m[0], 'us', zorder=6, clip_on=False, s=15)
    for x_, kind in ((0, 'us'), (X_ALL, 'cor')):
        ax.text(x_, PM[kind] + 2.1, f'{PM[kind]:.0f}%', fontsize=FS_S, color=TXT[kind], va='bottom', ha='center')
    # own key in the empty lower right: the two curves and the model priors
    XL, YL = (-0.35, X_ALL + 0.35), (0.0, 34.0)
    kx, ky = 1.80, (7.4, 3.0)
    ax.plot([kx, kx + 0.7], [ky[0]] * 2, color=P.LINE, lw=1.0, zorder=3); mk(ax, kx + 0.35, ky[0], 'cor', zorder=6, s=15)
    ax.plot([kx, kx + 0.7], [ky[1]] * 2, color=P.GREY, lw=0.8, ls=DASH, zorder=2)
    ax.scatter(kx + 0.35, ky[1], s=11, marker='o', color='white', edgecolor=P.GREY, lw=0.6, zorder=4)
    for yy_, lab_ in zip(ky, ('Corrected US-mean prior', 'Without the US mean')):
        ax.text(kx + 0.9, yy_, lab_, fontsize=FS_S, color=INK, va='center', ha='left')
    ax.set_xlim(*XL); ax.set_ylim(*YL)
    ax.set_xticks(M + [X_ALL]); ax.set_xticklabels([str(m_) for m_ in M] + ['All'])
    ax.yaxis.set_major_locator(MultipleLocator(10)); ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.spines['bottom'].set_bounds(XL[0], 5.35)
    ax.plot([X_ALL - 0.35, X_ALL + 0.35], [YL[0], YL[0]], color='black', lw=0.5, clip_on=False, solid_capstyle='butt', zorder=6)
    ax.set_xlabel('Number of other local sites used', labelpad=2.5); ax.set_ylabel('Events saved (%)', labelpad=2.5)
    return ax


# ---------------------------------------------------------------- shared key
def shared_key(F, x0, y1, y2):
    xs = [x0, x0 + 31.0, x0 + 68.5, x0 + 108.5]
    mk(F.ov, xs[0] + 1.0, y1, 'mon', s=14); F.text(xs[0] + 3.2, y1, P.NAME['mon'], fontsize=FS)
    F.text(xs[1], y1, 'Without local monitoring data:', fontsize=FS, color=INK2)
    F.text(xs[1], y2, 'With local monitoring data:', fontsize=FS, color=INK2)
    for col_, (k1, k2) in enumerate((('us', 'cor'), ('usm', 'ret')), start=2):
        for yy_, kind in ((y1, k1), (y2, k2)):
            mk(F.ov, xs[col_] + 1.0, yy_, kind, **DOT.get(kind, {})); F.text(xs[col_] + 3.2, yy_, P.NAME[kind], fontsize=FS)
    return xs


# ---------------------------------------------------------------- layout
def build():
    W = 183.0
    PITCH, HEAD, MH = 5.0, 3.7, 8.0
    BOT, TOPPAD = 10.5, 10.4
    hA = rows_height(PITCH, HEAD, MH)
    H = BOT + hA + TOPPAD
    F = P.Fig(W, H)
    TOP = BOT + hA
    yT = TOP + 3.2
    LA = 11.0
    WA = (XMAX_A + 0.6) * MM_PER_EVENT
    panel_rows(F, LA, BOT, WA, pitch=PITCH, head=HEAD, mean_h=MH)
    y1, y2 = TOP + 6.6, TOP + 3.2                                                        # key of a: two rows above the panel
    F.text(LA + 0.2, y2, 'Mean row only:', fontsize=FS_S, color=INK2)
    F.letter('a', 1.2, y1)
    for x_, yy_, kind in ((LA + 1.2, y1, 'mon'), (LA + 27.5, y1, 'us'), (LA + 51.5, y1, 'cor'), (LA + 27.5, y2, 'usm'), (LA + 51.5, y2, 'ret')):
        mk(F.ov, x_, yy_, kind, **DOT.get(kind, {})); F.text(x_ + 2.3, yy_, P.NAME[kind], fontsize=FS_S)
    LB = 121.0; WB = 181.0 - LB
    HB, HC = 46.4, 29.9
    panel_sites(F, LB, TOP + 3.4 - HB, WB, HB)
    F.letter('b', 109.0, y1)
    panel_local(F, LB, BOT, WB, HC)
    F.letter('c', 109.0, BOT + HC + 3.2)
    name = f'fig4_{KEY}'
    for ext in ('png', 'pdf'):
        os.makedirs(str(P.config.FIG_DIR), exist_ok=True)
        F.fig.savefig(os.path.join(str(P.config.FIG_DIR), f'{name}.{ext}'), dpi=300)
    print(f'saved {name}: {W:.0f} x {H:.1f} mm; a width {WA:.1f} mm')
    print({k: round(v, 2) for k, v in MEANK.items()}, {k: round(v, 1) for k, v in SHARE.items()})
    return F


if __name__ == '__main__':
    build()
