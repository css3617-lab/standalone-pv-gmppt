"""Figures and tables for the paper from results/*.json.   python figs.py"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pvmodel import V_GRID

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
TS = 0.025
METHODS = ['P&O', 'IncCond', 'PSO', 'CS', 'ACS-IC', 'TD3-IC']
# fixed categorical order (reference palette) + line style as secondary encoding for print
COL = dict(zip(METHODS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']))
COL['ACS-IC'], COL['TD3-IC'] = '#6250d6', '#e34948'      # proposed methods: violet / red slots
LS = {'P&O': ':', 'IncCond': ':', 'PSO': '--', 'CS': '--', 'ACS-IC': '-', 'TD3-IC': '-'}
LW = {m: (1.6 if m in ('ACS-IC', 'TD3-IC') else 1.2) for m in METHODS}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'savefig.dpi': 220, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_system():
    fig, ax = plt.subplots(figsize=(7.4, 3.4)); ax.axis('off'); ax.set_xlim(-3, 105); ax.set_ylim(-1, 48)

    def box(x, y, w, h, t, fc='#f4f3ef', fs=8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=INK2, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=INK,
                fontweight='bold' if bold else 'normal', linespacing=1.3)

    def arr(x1, y1, x2, y2, t=None, dx=0, dy=1.3):
        ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
        if t: ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, t, ha='center', fontsize=7.5, color=INK2)

    box(0, 31, 21, 15, 'PV array\n2 × 249 W modules\n6 sub-strings with\nbypass diodes')
    box(28, 31, 20, 15, 'Boost converter\nL = 1.5 mH\nC$_{in}$ = 220 µF')
    box(55, 31, 20, 15, 'LFP battery\n96 V, 25 Ah\n(2.4 kWh)')
    box(82, 31, 20, 15, 'DC load\n(household\nprofile)')
    arr(21.6, 38.5, 27.4, 38.5, 'v$_{pv}$\ni$_{pv}$', dy=1.4)
    arr(48.6, 38.5, 54.4, 38.5); arr(75.6, 38.5, 81.4, 38.5)
    box(28, 15, 20, 10, 'Cascaded control\nPI voltage loop →\ncurrent loop → D', fs=7.6)
    box(55, 15, 47, 10, 'Energy management\nSOC ≥ 95 % → PV power limited to load\nre-scan if |ΔP|/P > 10 % or every 60 s', fs=7.4)
    box(0, 0, 48, 10, 'Two-stage GMPPT\nglobal stage (ACS or TD3 actor) → local IncCond',
        fc='#ece9fb', fs=7.2, bold=True)
    arr(38, 25.6, 38, 30.4, 'D', dx=2, dy=-0.8)
    arr(38, 10.6, 38, 14.4, 'V$_{ref}$', dx=3.5, dy=-0.8)
    arr(10.5, 30.4, 10.5, 10.6, 'v, i', dx=-3.5, dy=0)
    arr(65, 30.4, 65, 25.6, 'SOC', dx=4, dy=-0.8)
    fig.savefig(os.path.join(FIG, 'fig1_system.png')); plt.close(fig)


def fig_pv_curves(e1):
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    cols = ['#0b0b0b', '#2a78d6', '#eb6834', '#1baf7a', '#6250d6']
    for k, n in enumerate(e1['scenarios']):
        P = np.array(e1['pv_curves'][n])
        ax.plot(V_GRID, P, color=cols[k], lw=1.4, label=n)
        ax.plot(e1['vg'][k], e1['gmpp'][k], 'o', ms=5, color=cols[k], mec='white', mew=1)
    ax.set_xlim(0, 80); ax.set_ylim(0, 540)
    ax.set_xlabel('PV array voltage (V)'); ax.set_ylabel('PV power (W)')
    ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=8)
    fig.savefig(os.path.join(FIG, 'fig2_pv_curves.png')); plt.close(fig)


def fig_e1(e1):
    names = e1['scenarios']
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True)
    for k, n in enumerate(names):
        ax = axs.flat[k]
        for m in METHODS:
            P = np.array(e1['traces'][m][k]); t = np.arange(len(P)) * TS
            ax.plot(t, P, LS[m], color=COL[m], lw=LW[m], label=m)
        ax.axhline(e1['gmpp'][k], color=INK, lw=0.8, ls=(0, (1, 2)))
        ax.set_title('%s  (GMPP %.0f W)' % (n, e1['gmpp'][k]), fontsize=8.5, color=INK)
        ax.set_ylim(0, e1['gmpp'][k] * 1.12)
        if k % 3 == 0: ax.set_ylabel('P$_{pv}$ (W)')
        if k >= 3: ax.set_xlabel('time (s)')
    ax = axs.flat[5]; ax.axis('off')
    h, l = axs.flat[0].get_legend_handles_labels()
    ax.legend(h, l, loc='center', fontsize=9, title='Method', title_fontsize=9)
    axs.flat[2].set_xlabel('time (s)'); axs.flat[2].xaxis.set_tick_params(labelbottom=True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig4_static_scenarios.png')); plt.close(fig)


def fig_e2(e2):
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True)
    t = np.arange(len(e2['gmpp_t'])) * TS
    groups = [['P&O', 'IncCond', 'PSO', 'CS'], ['ACS-IC', 'TD3-IC']]
    for ax, g, ttl in zip(axs, groups, ['(a) conventional and metaheuristic baselines', '(b) proposed two-stage methods']):
        ax.plot(t, e2['gmpp_t'], color=INK, lw=0.9, ls=(0, (1, 2)), label='GMPP')
        for m in g:
            ax.plot(t, e2['P'][m], LS[m], color=COL[m], lw=LW[m], label='%s (η=%.1f %%)' % (m, 100 * e2['eta'][m]))
        for t0, n in e2['seq']:
            ax.axvline(t0, color=GRID, lw=0.8); ax.text(t0 + 0.05, 515, n, fontsize=7, color=INK2)
        ax.set_ylim(0, 540); ax.set_ylabel('P$_{pv}$ (W)')
        ax.set_title(ttl, fontsize=8.5, loc='left', color=INK)
        ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), fontsize=7.2, ncol=5)
        ax.set_title(ttl, fontsize=8.5, loc='left', color=INK, pad=22)
    axs[1].set_xlabel('time (s)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig5_dynamic_sequence.png')); plt.close(fig)


def fig_e3(e3):
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8))
    data = [[100 * d['eta_track'] for d in e3[m]] for m in METHODS]
    bp = axs[0].boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        flierprops=dict(ms=2.5, mec=INK2), medianprops=dict(color=INK))
    for p, m in zip(bp['boxes'], METHODS):
        p.set_facecolor(COL[m]); p.set_alpha(0.75); p.set_edgecolor(INK2)
    axs[0].set_ylabel('tracking efficiency η$_{track}$ (%)'); axs[0].set_title('(a) 3-s tracking efficiency', fontsize=8.5, loc='left')
    sr = [100 * np.mean([d['success'] for d in e3[m]]) for m in METHODS]
    ev = [np.mean([d['t_settle'] for d in e3[m]]) for m in METHODS]
    x = np.arange(len(METHODS))
    for ax, vals, ttl, fmt in [(axs[1], sr, '(b) success rate (P$_{ss}$ ≥ 99 % GMPP)', '%.0f'),
                               (axs[2], ev, '(c) mean settling time (s)', '%.2f')]:
        fmt = '%.1f' if ax is axs[1] else fmt
        ax.bar(x, vals, color=[COL[m] for m in METHODS], width=0.62, edgecolor='white', linewidth=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v, fmt % v, ha='center', va='bottom', fontsize=7, color=INK)
        ax.set_title(ttl, fontsize=8.5, loc='left'); ax.grid(axis='x', visible=False)
    for ax in axs:
        ax.set_xticks(x + (1 if ax is axs[0] else 0)); ax.set_xticklabels(METHODS, rotation=35, ha='right', fontsize=7.5)
    axs[1].set_ylim(0, 110)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig6_monte_carlo.png')); plt.close(fig)


def fig_learning():
    log = load('td3_actor_log.json')
    if not log: return
    v = [r for r in log if 'val_mean' in r]
    ep = [r['episode'] for r in v]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    axs[0].plot([r['episode'] for r in log], [100 * r['best_ratio'] for r in log], color=COL['TD3-IC'], lw=1.2)
    axs[0].set_title('(a) training episodes (with exploration noise)', fontsize=8.5, loc='left')
    axs[0].set_ylabel('hand-over hill power / GMPP (%)'); axs[0].set_xlabel('episode')
    axs[1].plot(ep, [100 * r['val_success'] for r in v], 'o-', color=COL['TD3-IC'], lw=1.4, ms=4, label='success ≥ 99 %')
    sel = [r for r in v if r.get('saved')][-1]
    axs[1].plot(sel['episode'], 100 * sel['val_success'], 'o', ms=10, mfc='none', mec=INK, mew=1.2)
    axs[1].annotate('selected policy', (sel['episode'], 100 * sel['val_success']), (sel['episode'] + 600, 100 * sel['val_success'] + 1.5),
                    fontsize=7.5, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    axs[1].set_title('(b) greedy policy on 200 validation patterns', fontsize=8.5, loc='left')
    axs[1].set_ylabel('validation success rate (%)'); axs[1].set_xlabel('episode'); axs[1].set_ylim(80, 100)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig3_td3_learning.png')); plt.close(fig)


def fig_e4(e4):
    t = np.array(e4['t_tab']) / 3600.0
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    ax = axs[0]
    ax.fill_between(t, e4['pg'], color=GRID, lw=0, label='available (GMPP)')
    for m in ['P&O', 'ACS-IC', 'TD3-IC']:
        ax.plot(t, e4[m]['Ppv'], LS[m], color=COL[m], lw=1.0, label='%s (η=%.1f %%)' % (m, 100 * e4[m]['eta']))
    ax.plot(t, e4['load'], color=INK, lw=0.9, ls='-.', label='load')
    ax.set_ylabel('power (W)'); ax.set_ylim(0, 540); ax.legend(fontsize=7.2, ncol=3, loc='upper left')
    ax.set_title('(a) PV power harvested over the day', fontsize=8.5, loc='left')
    ax = axs[1]
    for m in METHODS:
        ax.plot(t, 100 * np.array(e4[m]['SOC']), LS[m], color=COL[m], lw=LW[m], label=m)
    ax.axhline(95, color=INK2, lw=0.7, ls=(0, (1, 2))); ax.text(6.1, 96, 'SOC$_{max}$', fontsize=7, color=INK2)
    ax.set_ylabel('battery SOC (%)'); ax.set_xlabel('time of day (h)'); ax.legend(fontsize=7.2, ncol=6, loc='lower right')
    ax.set_title('(b) state of charge', fontsize=8.5, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig7_day_operation.png')); plt.close(fig)


def tables(e1, e2, e3, e4):
    L = []
    if e1:
        L.append('## Table A. Named scenarios (dynamic model, 3 s from cold start)\n')
        L.append('| Method | ' + ' | '.join(e1['scenarios']) + ' |')
        L.append('|---|' + '---|' * len(e1['scenarios']))
        for m in METHODS:
            L.append('| %s | ' % m + ' | '.join('%.1f / %.1f / %.2f' % (100 * d['eta_track'], 100 * d['eta_ss'], d['t_settle'])
                                                for d in e1['res'][m]) + ' |')
        L.append('\ncell = η_track (%) / P_ss/GMPP (%) / settling time (s); GMPP (W): ' +
                 ', '.join('%s %.1f' % (n, g) for n, g in zip(e1['scenarios'], e1['gmpp'])) + '\n')
    if e2:
        L.append('## Table B. Time-varying shading sequence (9.5 s)\n')
        L.append('| Method | overall tracking efficiency (%) |\n|---|---|')
        for m in METHODS:
            L.append('| %s | %.2f |' % (m, 100 * e2['eta'][m]))
        L.append('')
    if e3:
        n = len(e3['gmpp'])
        L.append('## Table C. Monte-Carlo, %d unseen random shading patterns\n' % n)
        L.append('| Method | η_track mean (%) | P_ss/GMPP mean (%) | P_ss/GMPP worst (%) | success ≥99 % (%) | settling time mean (s) | search samples mean |')
        L.append('|---|---|---|---|---|---|---|')
        for m in METHODS:
            r = e3[m]; g = lambda k: np.array([d[k] for d in r], float)
            L.append('| %s | %.2f | %.2f | %.1f | %.1f | %.2f | %.1f |' % (m, 100 * g('eta_track').mean(), 100 * g('eta_ss').mean(),
                     100 * g('eta_ss').min(), 100 * g('success').mean(), g('t_settle').mean(), g('evals').mean()))
        if 'Scan-IC' in e3:
            r = e3['Scan-IC']; g = lambda k: np.array([d[k] for d in r], float)
            L.append('| Scan-IC (ablation) | %.2f | %.2f | %.1f | %.1f | %.2f | %.1f |' % (100 * g('eta_track').mean(), 100 * g('eta_ss').mean(),
                     100 * g('eta_ss').min(), 100 * g('success').mean(), g('t_settle').mean(), g('evals').mean()))
        npk = np.array(e3['npeaks'])
        L.append('\npeaks per pattern: ' + ', '.join('%d: %d' % (k, (npk == k).sum()) for k in sorted(set(npk))) + '\n')
    if e4:
        L.append('## Table D. One-day standalone operation (06:00-19:00)\n')
        L.append('| Method | harvested (Wh) | available (Wh) | daily η (%) | curtailed (Wh) | SOC at 19:00 (%) | global searches |')
        L.append('|---|---|---|---|---|---|---|')
        for m in METHODS:
            r = e4[m]
            L.append('| %s | %.0f | %.0f | %.2f | %.0f | %.1f | %d |' % (m, r['E_harv'], r['E_avail'], 100 * r['eta'], r['E_curt'],
                     100 * r['SOC_end'], r['searches']))
    open(os.path.join(RES, 'tables.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    e1, e2, e3, e4 = load('e1.json'), load('e2.json'), load('e3.json'), load('e4.json')
    fig_system()
    if e1: fig_pv_curves(e1); fig_e1(e1)
    if e2: fig_e2(e2)
    if e3 and all(m in e3 for m in METHODS): fig_e3(e3)
    if e4 and all(m in e4 for m in METHODS): fig_e4(e4)
    fig_learning()
    tables(e1, e2, e3 if e3 and all(m in e3 for m in METHODS) else None,
           e4 if e4 and all(m in e4 for m in METHODS) else None)
