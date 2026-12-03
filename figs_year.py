"""Figures of the storage study (JES manuscript).  YEAR_RES=<dir> python figs_year.py  -> figures/jes/"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import figs_ees as FE
from figs_ees import COL, MK, INK, INK2, GRID, lab, img

HERE = os.path.dirname(os.path.abspath(__file__))
YR = os.environ.get('YEAR_RES', os.path.join(HERE, 'results', 'year'))
OUT = os.path.join(HERE, 'figures', 'jes'); os.makedirs(OUT, exist_ok=True)
try:
    G = json.load(open(os.path.join(YR, 'grid.json')))
    KPV, CAP = np.array(G['kpv']), np.array(G['cap']) / 1000
except FileNotFoundError:
    G = None
METH = ['P&O', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC']
MON = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
W = 7.2
RI, RJ = 2, 3            # reference design: k_PV = 1.5 (747 W), 7.2 kWh


def R(m, ems='base', T=25):
    return G['res']['%s|%s|%d' % (m, ems, T)]


def A(m, key, ems='base', T=25):
    return np.array(R(m, ems, T)[key])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 1 system and workflow
def fig1():
    fig = plt.figure(figsize=(W, 3.0))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.05)
    img(fig.add_subplot(gs[0]), 'fig1_system.png', 'a', -0.02, 0.98)
    ax = fig.add_subplot(gs[1]); ax.axis('off'); lab(ax, 'b', -0.02, 0.98)
    boxes = [(0.02, 0.70, 'Weather and shading\n12 representative weeks\n10-s states, 84 days', '#f3f2ee'),
             (0.36, 0.70, 'GMPPT simulation\n5 trackers, 0.1 s steps\n→ PV power profiles', '#ebe8fb'),
             (0.70, 0.70, 'Exact replay\nPV power independent\nof battery state', '#f3f2ee'),
             (0.02, 0.18, 'Design grid\nPV 0.5–1.5 kW\nbattery 2.4–19.2 kWh', '#f3f2ee'),
             (0.36, 0.18, 'EMS-B, EMS-S, EMS-C\nperiodic weekly SOC\n25 °C and 35 °C', '#e4f1fb'),
             (0.70, 0.18, 'LPSP, curtailment\ncycling, LFP ageing\nlifetime, cost', '#fdecea')]
    for x, y, t, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.28, 0.24, fc=c, ec=INK2, lw=0.8, transform=ax.transAxes))
        ax.text(x + 0.14, y + 0.12, t, ha='center', va='center', fontsize=4.9, transform=ax.transAxes)
    arr = dict(arrowstyle='->', color=INK2, lw=0.9)
    for (x0, y0), (x1, y1) in [((0.30, 0.82), (0.36, 0.82)), ((0.64, 0.82), (0.70, 0.82)), ((0.84, 0.70), (0.84, 0.42)),
                               ((0.30, 0.30), (0.36, 0.30)), ((0.64, 0.30), (0.70, 0.30))]:
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), xycoords='axes fraction', arrowprops=arr)
    ax.annotate('', xy=(0.16, 0.42), xytext=(0.84, 0.56), xycoords='axes fraction',
                arrowprops=dict(arrowstyle='->', color=INK2, lw=0.9, connectionstyle='arc3,rad=0.0'))
    save(fig, 'Fig1.png')


# ------------------------------------------------------------------ Fig. 2 tracking (condensed from figs_ees)
def fig2():
    X, E = FE.X, FE.E
    fig = plt.figure(figsize=(W, 5.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.42)
    T = E['traj']['random']; V = np.array(T['V']); P = np.array(T['P']); Pn = P / T['Pg']
    ms = ['PSO', 'GWO-P&O', 'SA-IC', 'LL-2S', 'ACS-IC', 'Scan-IC', 'TD3-IC']
    ax = fig.add_subplot(gs[0, 0]); lab(ax, 'a', -0.25)
    for i, m in enumerate(ms):
        y0 = len(ms) - 1 - i; ok = Pn > 0.002
        ax.fill_between(V[ok], y0 - 0.38, y0 - 0.38 + 0.72 * Pn[ok], color=GRID, lw=0)
        s = np.array(T['methods'][m]['samples'])
        ax.scatter(s[:, 0], np.full(len(s), y0), s=6, color=COL[m], alpha=0.65, lw=0, zorder=2)
        vf = T['methods'][m]['v_final']; hit = abs(vf - T['Vg']) < 2.5
        ax.plot(vf, y0, marker=MK[m] if m != 'Scan-IC' else 'o', ms=6, mfc=COL[m] if hit else 'white', mec=COL[m], mew=1.1, zorder=3)
        ax.text(78, y0, '%d' % len(s), va='center', fontsize=6, color=INK2, clip_on=False)
    ax.axvline(T['Vg'], color='#e34948', lw=0.6, ls=':')
    ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms[::-1]); ax.set_ylim(-0.7, len(ms) - 0.3); ax.set_xlim(0, 75)
    ax.set_xlabel('sampled PV voltage (V)'); ax.grid(axis='y', visible=False)
    ax.set_title('search samples on a four-peak pattern', loc='left')
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b', -0.2)
    tm = ['PSO', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'DDPG-direct', 'TD3-direct', 'ACS-IC', 'TD3-IC']
    pos = {'CS': (87.05, 85.7, 'left'), 'GWO-P&O': (89.25, 97.4, 'left'), 'SA-IC': (92.95, 86.4, 'left'),
           'LL-2S': (94.3, 69.7, 'left'), 'PSO': (93.15, 94.5, 'right'), 'ACS-IC': (95.15, 95.2, 'left'),
           'TD3-direct': (98.0, 92.6, 'left'), 'TD3-IC': (96.85, 89.9, 'right'), 'DDPG-direct': (98.0, 89.4, 'left')}
    for m in tm:
        s = X['stat'][m]; x, y = s['eta'][0], s['succ'][0]
        ax.errorbar(x, y, xerr=[[x - s['eta'][1]], [s['eta'][2] - x]], yerr=[[y - s['succ'][1]], [s['succ'][2] - y]],
                    fmt='none', ecolor=COL[m], elinewidth=0.8, capsize=1.5)
        ax.scatter(x, y, s=10 + 1.6 * s['evals'], marker=MK[m], color=COL[m], edgecolor='white', linewidth=0.6, zorder=3)
        tx, ty, ha = pos[m]; ax.annotate('%s (%.0f)' % (m, s['evals']), xy=(x, y), xytext=(tx, ty), fontsize=5.8, ha=ha, va='center')
    ax.set_xlim(85, 101.5); ax.set_ylim(66, 100)
    ax.set_xlabel('tracking efficiency (%)'); ax.set_ylabel('success rate (%)')
    ax.set_title('1000 unseen patterns (samples per search)', loc='left')
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.25)
    dm = ['P&O', 'IncCond', 'QL-MPPT', 'GWO-P&O', 'CS', 'SA-IC', 'LL-2S', 'PSO', 'ACS-IC', 'DDPG-direct', 'TD3-IC', 'TD3-direct']
    vals = sorted([(FE.e2eta(m), m) for m in dm])
    for i, (v, m) in enumerate(vals):
        ax.barh(i, v, color=COL[m], height=0.68); ax.text(v + 0.3, i, '%.1f' % v, va='center', fontsize=5.6, color=INK2)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels([m for _, m in vals], fontsize=6); ax.set_xlim(70, 100.5)
    ax.set_xlabel('energy efficiency, shading sequence (%)'); ax.grid(axis='y', visible=False)
    ax.set_title('dynamic shading', loc='left')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.2)
    nz = ['0', '0.005', '0.01', '0.015', '0.02']; xn = [0, 0.5, 1.0, 1.5, 2.0]
    for m in ['PSO', 'GWO-P&O', 'CS', 'ACS-IC', 'TD3-IC', 'TD3-IC-H']:
        ax.plot(xn, [X['noise'][m][k]['succ'] for k in nz], marker=MK[m], color=COL[m], ms=3.2, ls='--' if m.endswith('-H') else '-',
                mfc='white' if m.endswith('-H') else COL[m], label=m)
    ax.set_xlabel('sensor noise σ (%)'); ax.set_ylabel('success rate (%)'); ax.set_ylim(0, 100)
    ax.legend(fontsize=5.4, loc='lower left'); ax.set_title('robustness to sensor noise', loc='left')
    save(fig, 'Fig2.png')


# ------------------------------------------------------------------ Fig. 3 representative year
def fig3():
    fig = plt.figure(figsize=(W, 4.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.32)
    ax = fig.add_subplot(gs[0, :]); lab(ax, 'a', -0.07)
    pg = [np.load(os.path.join(YR, 'pg_m%02d.npy' % m)).sum(1) * 10 / 3600 / 1000 for m in range(1, 13)]
    harv = {mt: [np.load(os.path.join(YR, 'ppv_m%02d_%s.npy' % (m, mt.replace('&', 'n')))).sum(1) * 10 / 3600 / 1000 for m in range(1, 13)] for mt in METH}
    x0 = 0
    for m in range(12):
        xs = x0 + np.arange(7)
        ax.bar(xs, pg[m], 0.8, color='#c9c7c0')
        ax.bar(xs, harv['P&O'][m], 0.8, color=COL['P&O'], alpha=0.85)
        ax.plot(xs, harv['TD3-IC'][m], '_', color=COL['TD3-IC'], ms=5, mew=1.4)
        ax.text(x0 + 3, 3.65, MON[m], ha='center', fontsize=7, color=INK2)
        x0 += 8
    ax.axhline(2.69, color=INK, lw=0.8, ls='--'); ax.text(x0 - 1, 2.76, 'daily load', ha='right', fontsize=6)
    ax.set_xticks([]); ax.set_ylim(0, 3.9); ax.set_ylabel('kWh day$^{-1}$'); ax.grid(axis='x', visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#c9c7c0'), plt.Rectangle((0, 0), 1, 1, color=COL['P&O']),
                       plt.Line2D([], [], color=COL['TD3-IC'], marker='_', ls='', ms=7, mew=1.4)],
              labels=['available (GMPP)', 'harvested, P&O', 'harvested, TD3-IC'], ncol=1, fontsize=5.8, loc='upper left',
              bbox_to_anchor=(0.0, 0.93), frameon=True, framealpha=0.9, edgecolor='none')
    ax.set_title('daily PV energy, representative year, 498 W array', loc='left')
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'b', -0.2)
    for mt in METH:
        ax.plot(range(12), [100 * harv[mt][m].sum() / pg[m].sum() for m in range(12)], marker=MK[mt], color=COL[mt], ms=3.3, label=mt,
                lw=1.4 if mt == 'TD3-IC' else 0.9)
    ax.set_xticks(range(12)); ax.set_xticklabels(MON); ax.set_ylabel('harvest / available (%)'); ax.set_ylim(75, 100.5)
    ax.legend(fontsize=5.6, loc='lower left', ncol=2); ax.set_title('monthly tracking efficiency', loc='left')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'c', -0.2)
    for mt in METH:
        mo = R(mt)['monthly']
        ax.plot(range(12), [100 * np.array(x['unmet'])[RI, RJ] / np.array(x['load'])[RI, RJ] for x in mo], marker=MK[mt], color=COL[mt],
                ms=3.3, lw=1.4 if mt == 'TD3-IC' else 0.9, label=mt)
    ax.set_xticks(range(12)); ax.set_xticklabels(MON); ax.set_ylabel('unserved load (%)')
    ax.set_title('monthly LPSP, 747 W / 7.2 kWh', loc='left')
    save(fig, 'Fig3.png')


# ------------------------------------------------------------------ Fig. 4 storage sizing
def fine(m):
    return json.load(open(os.path.join(YR, 'fine_%s.json' % m.replace('&', 'n'))))


def fig4():
    fig = plt.figure(figsize=(W, 5.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0]); lab(ax, 'a', -0.2)
    for mt in METH:
        f = fine(mt); C = np.array(f['cap']) / 1000; L = 100 * np.array(f['lpsp'])
        i = int(np.argmin(np.abs(np.array(f['kpv']) - 2.0)))
        ax.plot(C, L[i], marker=MK[mt], color=COL[mt], ms=3, lw=1.4 if mt == 'TD3-IC' else 0.9, label=mt)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('LPSP (%)'); ax.set_title('PV 996 W: storage saturates', loc='left')
    ax.set_ylim(bottom=0); ax.legend(fontsize=5.6)
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b', -0.2)
    for mt in METH:
        f = fine(mt); C = np.array(f['cap']) / 1000; L = 100 * np.array(f['lpsp']); K = np.array(f['kpv'])
        i = int(np.argmin(np.abs(C - 7.2)))
        ax.plot(498 * K, L[:, i], marker=MK[mt], color=COL[mt], ms=3, lw=1.4 if mt == 'TD3-IC' else 0.9, label=mt)
    ax.axhline(5, color=INK2, lw=0.6, ls='--'); ax.set_yscale('log'); ax.set_ylim(0.3, 60)
    ax.set_xlabel('PV capacity (W)'); ax.set_ylabel('LPSP (%)'); ax.set_title('battery 7.2 kWh: PV limits reliability', loc='left')
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.2)
    cf = json.load(open(os.path.join(YR, 'cost_fine.json')))
    for mt in METH:
        for t, ls in (('0.05', '-'), ('0.02', ':')):
            y = [np.nan if v is None else v for v in cf[mt]['min_pv'][t]]
            ax.plot(np.array(fine(mt)['cap']) / 1000, y, marker=MK[mt], color=COL[mt], ms=2.8, ls=ls, lw=1.3 if mt == 'TD3-IC' else 0.8)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('minimum PV capacity (W)')
    ax.set_title('PV needed for LPSP ≤ 5% (—) and ≤ 2% (···)', loc='left'); ax.set_xlim(1.5, 19.5)
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.2)
    tg = ['0.10', '0.05', '0.02', '0.01']; w = 0.16
    for i, mt in enumerate(METH):
        ax.bar(np.arange(4) + (i - 2) * w, [cf[mt]['base'][t]['cost'] for t in tg], w * 0.92, color=COL[mt], label=mt)
    ax.set_xticks(range(4)); ax.set_xticklabels(['≤ 10%', '≤ 5%', '≤ 2%', '≤ 1%']); ax.set_xlabel('LPSP target')
    ax.set_ylabel('min. annualized cost (USD yr$^{-1}$)'); ax.grid(axis='x', visible=False); ax.set_title('least-cost PV + battery design', loc='left')
    save(fig, 'Fig4.png')


# ------------------------------------------------------------------ SI figures
def figS9():
    T = json.load(open(os.path.join(YR, 'traces.json')))
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.2), sharey=True); plt.subplots_adjust(hspace=0.45, wspace=0.08)
    for r, m in enumerate(('01', '07')):
        for c, (kpv, cap) in enumerate(((1, 4800), (1.5, 7200))):
            ax = axs[r, c]
            for mt in ('P&O', 'TD3-IC'):
                y = np.array(T['%s|m%s|%g|%d' % (mt, m, kpv, cap)]); ax.plot(np.arange(len(y)) / 60.0 / 24, 100 * y, color=COL[mt], lw=0.9, label=mt)
            ax.set_title('(%s) %s, %d W / %.1f kWh' % ('abcd'[2 * r + c], 'January' if m == '01' else 'July', 498 * kpv, cap / 1000), loc='left')
            ax.set_xlabel('day of the representative week'); ax.axhline(10, color=INK2, lw=0.5, ls='--'); ax.axhline(95, color=INK2, lw=0.5, ls='--')
    axs[0, 0].set_ylabel('SOC (%)'); axs[1, 0].set_ylabel('SOC (%)'); axs[0, 1].legend(fontsize=6)
    save(fig, 'FigS9.png')


def figS10():
    cf = json.load(open(os.path.join(YR, 'cost_fine.json')))
    cases = ['base', 'pv-50%', 'pv+50%', 'bat-50%', 'bat+50%']
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.6)); w = 0.16
    for i, mt in enumerate(METH):
        ax.bar(np.arange(len(cases)) + (i - 2) * w, [100 * (cf[mt][c]['0.05']['cost'] / cf['P&O'][c]['0.05']['cost'] - 1) for c in cases],
               w * 0.92, color=COL[mt], label=mt)
    ax.set_xticks(range(len(cases))); ax.set_xticklabels(['base', 'PV −50%', 'PV +50%', 'battery −50%', 'battery +50%'], fontsize=6.5)
    ax.set_ylabel('cost difference to P&O (%)'); ax.axhline(0, color=INK2, lw=0.6); ax.legend(fontsize=5.6, ncol=3)
    ax.set_title('least-cost design for LPSP ≤ 5%: cost sensitivity', loc='left'); ax.grid(axis='x', visible=False)
    save(fig, 'FigS10.png')


# ------------------------------------------------------------------ Fig. 5 battery use and ageing
def fig5():
    fig = plt.figure(figsize=(W, 5.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0]); lab(ax, 'a', -0.2)
    for mt in METH:
        ax.plot(CAP, A(mt, 'efc')[RI], marker=MK[mt], color=COL[mt], ms=3.3, lw=1.4 if mt == 'TD3-IC' else 0.9, label=mt)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('equivalent full cycles per year'); ax.set_title('cycling, PV 747 W', loc='left')
    ax.legend(fontsize=5.6)
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b', -0.2)
    ctr = np.arange(20) * 5 + 2.5
    for mt, ls in (('P&O', '-'), ('TD3-IC', '-')):
        h = np.array(R(mt)['hist'])[RI, RJ]
        ax.step(ctr, h / 8760 * 100, where='mid', color=COL[mt], lw=1.2, label=mt)
    ax.set_xlabel('SOC (%)'); ax.set_ylabel('share of the year (%)'); ax.set_title('SOC residence, 747 W / 7.2 kWh', loc='left')
    ax.legend(fontsize=5.8)
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.2)
    comp = ['Qcal1', 'Qhi1', 'Qlo1', 'Qhs1']; cn = ['calendar', 'cycle (SEI)', 'cycle (low T)', 'cycle (high SOC)']
    cc = ['#8fb8de', '#e8a33d', '#9b8fd6', '#d65f5f']
    for i, mt in enumerate(METH):
        r = R(mt); bottom = 0
        for c, nm, col in zip(comp, cn, cc):
            v = 100 * np.array(r[c])[RI, RJ] * (np.sqrt(10) if c != 'Qhs1' else 10)
            ax.bar(i, v, 0.6, bottom=bottom, color=col, label=nm if i == 0 else None); bottom += v
    ax.set_xticks(range(len(METH))); ax.set_xticklabels(METH, fontsize=6); ax.set_ylabel('capacity loss after 10 years (%)')
    ax.legend(fontsize=5.6, loc='lower right'); ax.grid(axis='x', visible=False); ax.set_title('ageing components, 25 °C', loc='left')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.2)
    for mt in METH:
        ax.plot(CAP, A(mt, 'life')[RI], marker=MK[mt], color=COL[mt], ms=3.3, lw=1.4 if mt == 'TD3-IC' else 0.9, label=mt)
        ax.plot(CAP, A(mt, 'life', T=35)[RI], marker=MK[mt], color=COL[mt], ms=2.5, lw=0.7, ls=':')
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('years to 80% capacity'); ax.set_title('lifetime: 25 °C (—), 35 °C (···)', loc='left')
    save(fig, 'Fig5.png')


# ------------------------------------------------------------------ Fig. 6 MPPT-EMS co-design
def fig6():
    fig = plt.figure(figsize=(W, 4.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.35)
    EMS = [('base', 'EMS-B'), ('shift', 'EMS-S'), ('cap80', 'EMS-C')]
    for k, (key, yl, tt, sc) in enumerate((('lpsp', 'LPSP (%)', 'unserved load', 100), ('curt', 'curtailed PV (kWh yr$^{-1}$)', 'curtailment', 1e-3),
                                           ('life', 'years to 80% capacity', 'battery lifetime', 1))):
        ax = fig.add_subplot(gs[k // 2, k % 2]); lab(ax, 'abc'[k], -0.2); w = 0.16
        for i, mt in enumerate(METH):
            ax.bar(np.arange(3) + (i - 2) * w, [sc * A(mt, key, e)[RI, RJ] if key != 'lpsp' else sc * A(mt, key, e)[RI, RJ] for e, _ in EMS],
                   w * 0.92, color=COL[mt], label=mt)
        ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in EMS]); ax.set_ylabel(yl); ax.grid(axis='x', visible=False)
        ax.set_title('%s, 747 W / 7.2 kWh' % tt, loc='left')
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in METH], labels=METH, ncol=5, fontsize=6.2,
               loc='upper center', bbox_to_anchor=(0.5, 1.03))
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.2)
    for (e, n), c, mk in zip(EMS, (INK, '#1baf7a', '#6250d6'), ('o', 's', '^')):
        gain = (A('P&O', 'unmet', e)[RI] - A('TD3-IC', 'unmet', e)[RI]) / 1000
        ax.plot(CAP, gain, marker=mk, ms=3.3, color=c, label=n)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('unserved load avoided by TD3-IC\nvs P&O (kWh yr$^{-1}$)')
    ax.legend(fontsize=5.8); ax.set_title('value of tracking vs EMS, PV 747 W', loc='left')
    save(fig, 'Fig6.png')


if __name__ == '__main__':
    import sys
    sel = sys.argv[1:] or ['1', '2', '3', '4', '5', '6', 'S9', 'S10']
    for f in [globals()['fig' + k] for k in sel]:
        f(); print('ok', f.__name__)
