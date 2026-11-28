"""Figures for the extended experiments (revision 2).  python figs_ext.py"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); EXT = os.path.join(RES, 'ext'); FIG = os.path.join(HERE, 'figures')
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COL = {'P&O': '#2a78d6', 'PSO': '#1baf7a', 'CS': '#eda100', 'GWO-P&O': '#e87ba4', 'TD3-direct': '#008300',
       'ACS-IC': '#6250d6', 'TD3-IC': '#e34948', 'IncCond': '#eb6834', 'Scan-IC': '#52514e',
       'ACS-IC-H': '#6250d6', 'TD3-IC-H': '#e34948', 'SA-IC': '#8a5a2b', 'LL-2S': '#0e9aa7',
       'DDPG-direct': '#7a8b00', 'QL-MPPT': '#7d7d9c'}
MK = {'P&O': 'o', 'PSO': 's', 'CS': '^', 'GWO-P&O': 'v', 'TD3-direct': 'D', 'ACS-IC': 'P', 'TD3-IC': 'X',
      'ACS-IC-H': 'P', 'TD3-IC-H': 'X', 'SA-IC': '<', 'LL-2S': '>', 'DDPG-direct': 'd', 'QL-MPPT': 'h', 'Scan-IC': '.'}
LS = {'ACS-IC-H': '--', 'TD3-IC-H': '--'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
S = json.load(open(os.path.join(RES, 'ext_summary.json')))
ST = json.load(open(os.path.join(RES, 'stat.json')))
TSJ = json.load(open(os.path.join(RES, 'sens_ts.json')))


def succ(r):
    return 100 * np.mean([x['eta_ss'] >= 0.99 for x in r])


def seed2024(m):
    p = os.path.join(EXT, 'stat_%s_2024.json' % m.replace('&', 'n'))
    return json.load(open(p))['res'] if os.path.exists(p) else ST[m]['2024']


# ------------------------------------------------------------------ Fig. 11 (revised): trade-off incl. added methods
def fig_tradeoff():
    """Labels are placed in empty areas and connected to their markers by thin leader lines."""
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ms = ['PSO', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'DDPG-direct', 'TD3-direct', 'ACS-IC', 'ACS-IC-H', 'TD3-IC', 'TD3-IC-H']
    pos = {'CS': (87.05, 85.7, 'left'), 'GWO-P&O': (89.25, 97.4, 'left'), 'SA-IC': (93.05, 86.4, 'left'),
           'LL-2S': (94.35, 69.7, 'left'), 'PSO': (93.63, 97.6, 'center'), 'ACS-IC': (94.7, 89.5, 'center'),
           'ACS-IC-H': (95.05, 97.6, 'left'), 'TD3-IC-H': (96.6, 95.5, 'center'), 'TD3-direct': (98.1, 94.0, 'left'),
           'TD3-IC': (96.4, 85.4, 'center'), 'DDPG-direct': (98.1, 87.4, 'left')}
    near = {'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'PSO', 'ACS-IC'}      # labels next to their marker: no leader line
    for m in ms:
        s = S['stat'][m]; x, y = s['eta'][0], s['succ'][0]
        ax.errorbar(x, y, xerr=[[x - s['eta'][1]], [s['eta'][2] - x]], yerr=[[y - s['succ'][1]], [s['succ'][2] - y]],
                    fmt='none', ecolor=COL[m], elinewidth=1, capsize=2, zorder=2)
        if not m.endswith('-H'):
            ax.scatter(x, y, s=18 + 2.5 * s['evals'], color=COL[m], marker=MK[m], edgecolor='white', linewidth=0.8, zorder=3)
        else:
            ax.scatter(x, y, s=18 + 2.5 * s['evals'], marker=MK[m], facecolors='none', edgecolors=COL[m], linewidth=1.3, zorder=4)
        tx, ty, ha = pos[m]
        ax.annotate('%s (%.0f)' % (m, s['evals']), xy=(x, y), xytext=(tx, ty), textcoords='data', fontsize=7.2, color=INK,
                    ha=ha, va='center', zorder=5,
                    bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'),
                    arrowprops=None if m in near else dict(arrowstyle='-', lw=0.5, color=INK2, shrinkA=1, shrinkB=5))
    ax.set_xlabel('tracking efficiency η$_{track}$ over 3 s (%)'); ax.set_ylabel('success rate, P$_{ss}$ ≥ 99 % GMPP (%)')
    ax.set_xlim(85, 100.5); ax.set_ylim(66, 100)
    ax.set_title('1000 unseen patterns, mean and 95 % CI (number of search samples in brackets)', fontsize=8.2, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig11_tradeoff_v2.png')); plt.close(fig)


# ------------------------------------------------------------------ Fig. 12 (revised): noise up to 2 % and Ts
def fig_sens():
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0))
    ms = ['PSO', 'GWO-P&O', 'CS', 'ACS-IC', 'ACS-IC-H', 'TD3-IC', 'TD3-IC-H']
    lev = ['0', '0.002', '0.005', '0.01', '0.015', '0.02']
    for m in ms:
        d = S['noise'][m]; xs, ys = [], []
        for s in lev:
            if s in d:
                xs.append(100 * float(s)); ys.append(d[s]['succ'])
            elif s == '0.002':
                xs.append(0.2); ys.append(succ(seed2024(m)))
        axs[0].plot(xs, ys, marker=MK[m], color=COL[m], ls=LS.get(m, '-'), lw=1.6 if 'IC' in m else 1.1, ms=4.5, label=m,
                    mfc='white' if m.endswith('-H') else COL[m])
    axs[0].set_xlabel('measurement noise σ (%)'); axs[0].set_ylabel('success rate (%)'); axs[0].set_ylim(0, 100)
    axs[0].set_title('(a) success vs sensor noise', fontsize=8.5, loc='left')
    tx = [10, 25, 50]
    for m in ['PSO', 'GWO-P&O', 'CS', 'ACS-IC', 'TD3-IC']:
        y = []
        for T in ['0.01', None, '0.05']:
            r = ST[m]['2024'] if T is None else TSJ[m][T]
            y.append(100 * np.mean([x['eta_track'] for x in r]))
        axs[1].plot(tx, y, marker=MK[m], color=COL[m], lw=1.6 if 'IC' in m else 1.1, ms=4.5)
    axs[1].set_xlabel('MPPT sampling period T$_s$ (ms)'); axs[1].set_ylabel('η$_{track}$ over 3 s (%)'); axs[1].set_xticks(tx)
    axs[1].set_title('(b) tracking efficiency vs T$_s$', fontsize=8.5, loc='left')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=7, fontsize=7.3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, 'fig12_sensitivity_v2.png')); plt.close(fig)


# ------------------------------------------------------------------ Fig. 14: seven-day operation
def fig_week():
    W = S['week']; prof = S['week_profile']
    ms = ['P&O', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC']
    fig = plt.figure(figsize=(7.6, 7.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.1, 1.6], hspace=0.5)
    ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1]); ax2 = fig.add_subplot(gs[2])
    # (a) available power and harvested power (TD3-IC, P&O), daytime only
    for d in range(7):
        p = prof[d]; t = np.array(p['t']) / 3600.0 + 24 * d
        ax0.plot(t, p['pg'], color=GRID, lw=2.2, label='available (GMPP)' if d == 0 else None)
        for m in ['P&O', 'TD3-IC']:
            pp = np.array(W[m]['Ppv'][d]); tt = t[::6][:len(pp)]
            ax0.plot(tt, pp, color=COL[m], lw=0.6, label=m if d == 0 else None)
        ax0.text(24 * d + 12.5, 520, p['type'], ha='center', fontsize=7, color=INK2)
    ax0.set_ylim(0, 560); ax0.set_xlim(0, 168); ax0.set_ylabel('PV power (W)')
    ax0.set_xticks(np.arange(0, 169, 24)); ax0.set_xticklabels(['day %d' % (k + 1) for k in range(7)] + [''], fontsize=7, ha='left')
    ax0.legend(loc='upper right', ncol=3, fontsize=7, bbox_to_anchor=(1, 1.28))
    ax0.set_title('(a) available and harvested PV power (daytime)', fontsize=8.5, loc='left')
    # (b) SOC (daytime samples)
    for m in ms:
        for d in range(7):
            s = np.array(W[m]['SOC'][d]); t = np.array(prof[d]['t'])[::6][:len(s)] / 3600.0 + 24 * d
            ax1.plot(t, 100 * s, color=COL[m], lw=1.0 if m != 'TD3-IC' else 1.5, label=m if d == 0 else None)
    ax1.axhline(10, color=INK2, lw=0.8, ls=':'); ax1.set_xlim(0, 168); ax1.set_ylim(0, 100)
    ax1.set_xticks(np.arange(0, 169, 24)); ax1.set_xticklabels(['day %d' % (k + 1) for k in range(7)] + [''], fontsize=7, ha='left')
    ax1.set_ylabel('SOC (%)'); ax1.legend(loc='upper right', ncol=5, fontsize=7)
    ax1.set_title('(b) battery SOC during daytime (dotted: lower limit)', fontsize=8.5, loc='left')
    # (c) unmet load over the week, all methods
    order = sorted(W, key=lambda m: W[m]['E_unmet'])
    y = np.arange(len(order))
    ax2.barh(y, [W[m]['E_unmet'] / 1000 for m in order], color=[COL.get(m, INK2) for m in order], height=0.65)
    for k, m in enumerate(order):
        ax2.text(W[m]['E_unmet'] / 1000 + 0.01, k, '%.0f Wh  (η$_{week}$ %.2f %%)' % (W[m]['E_unmet'], 100 * W[m]['E_harv'] / W[m]['E_avail']),
                 va='center', fontsize=6.6, color=INK)
    ax2.set_yticks(y); ax2.set_yticklabels(order, fontsize=6.8); ax2.invert_yaxis(); ax2.set_xlim(0, 1.35)
    ax2.set_xlabel('unserved load over seven days (kWh)'); ax2.grid(axis='y', visible=False)
    ax2.set_title('(c) unserved load and weekly harvest efficiency', fontsize=8.5, loc='left')
    fig.savefig(os.path.join(FIG, 'fig14_week.png')); plt.close(fig)


# ------------------------------------------------------------------ Fig. 15: scalability
def fig_topo():
    T = S['topo']
    topos = ['2s1p', '2s3p', '3s1p', '4s1p']
    lab = {'2s1p': '2s1p\n(6)', '2s3p': '2s3p\n(3 × 6)', '3s1p': '3s1p\n(9)', '4s1p': '4s1p\n(12)'}
    ms = ['PSO', 'GWO-P&O', 'SA-IC', 'LL-2S', 'ACS-IC', 'TD3-IC']
    base = {}
    for m in ms:
        r = seed2024(m)
        base[m] = dict(eta=100 * np.mean([x['eta_track'] for x in r]), succ=succ(r), evals=np.mean([x['evals'] for x in r]))
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.9))
    w = 0.13; x0 = np.arange(len(topos))
    for k, m in enumerate(ms):
        vals = [base[m] if t == '2s1p' else T[t][m] for t in topos]
        for a, key in zip(axs[:2], ['eta', 'succ']):
            a.bar(x0 + (k - 2.5) * w, [v[key] for v in vals], w, color=COL[m], label=m)
        axs[2].plot(x0, [v['evals'] for v in vals], marker=MK[m], color=COL[m], lw=1.2, ms=4.5)
    axs[0].set_ylim(85, 100); axs[0].set_ylabel('η$_{track}$ over 3 s (%)'); axs[0].set_title('(a) tracking efficiency', fontsize=8.5, loc='left')
    axs[1].set_ylim(50, 100); axs[1].set_ylabel('success rate (%)'); axs[1].set_title('(b) success rate', fontsize=8.5, loc='left')
    axs[2].set_ylabel('search samples'); axs[2].set_title('(c) samples per search', fontsize=8.5, loc='left')
    for a in axs:
        a.set_xticks(x0); a.set_xticklabels([lab[t] for t in topos], fontsize=6.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=7.3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, 'fig15_scalability.png')); plt.close(fig)
    json.dump(base, open(os.path.join(EXT, 'topo_2s1p_ref.json'), 'w'))


if __name__ == '__main__':
    fig_tradeoff(); fig_sens(); fig_week(); fig_topo(); print('ext figs done')
