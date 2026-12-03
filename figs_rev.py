"""Figures of the revised storage study (JES revision).  python figs_rev.py -> figures/jes_rev/"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from figs_ees import COL as COL0, MK as MK0, INK, INK2, GRID, lab

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures', 'jes_rev'); os.makedirs(OUT, exist_ok=True)
RES = os.path.join(HERE, 'results')
YR = os.path.join(RES, 'year')
W = 7.2
MON = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
LAB = {'P&O': 'P&O', 'P&O-sweep-300': 'P&O-sweep (5 min)', 'P&O-sweep': 'P&O-sweep-60', 'Scan-IC': 'Scan-IC',
       'GWO-P&O': 'GWO-P&O', 'PSO': 'PSO', 'ACS-IC': 'ACS-IC', 'TD3-IC': 'TD3-IC', 'GMPP': 'ideal string MPPT',
       'MLPE': 'MLPE bound'}
COL = dict(COL0, **{'P&O-sweep-300': '#eda100', 'P&O-sweep': '#b08a4a', 'Scan-IC': '#52514e', 'GMPP': INK, 'MLPE': '#0e9aa7'})
MK = dict(MK0, **{'P&O-sweep-300': '^', 'P&O-sweep': '<', 'Scan-IC': 'o', 'GMPP': '', 'MLPE': ''})
LS = {'GMPP': '--', 'MLPE': ':'}
MAIN = ['P&O', 'P&O-sweep-300', 'Scan-IC', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC', 'GMPP', 'MLPE']
S = json.load(open(os.path.join(RES, 'rev_summary.json')))
ISO = {k: json.load(open(os.path.join(RES, d, 'revision_iso.json'))) for k, d in
       (('ref', 'year'), ('short', 'year_sh05'), ('long', 'year_sh15'), ('weather2', 'year_w2'))
       if os.path.exists(os.path.join(RES, d, 'revision_iso.json'))}
G = json.load(open(os.path.join(YR, 'grid.json')))
GK, GC = np.array(G['kpv']), np.array(G['cap'])
RI, RJ = list(GK).index(1.75), list(GC).index(7200.0)          # reference design 872 W / 7.2 kWh


def fs(m):
    return m.replace('&', 'n')


def fine(m, d=YR):
    g = json.load(open(os.path.join(d, 'fine_%s.json' % fs(m))))
    return np.array(g['kpv']), np.array(g['cap']) / 1000, {k: np.array(g[k]) for k in ('lpsp', 'life', 'unmet', 'load', 'dis', 'curt')}


def line(ax, x, y, m, **kw):
    ax.plot(x, y, color=COL[m], ls=LS.get(m, '-'), marker=MK.get(m, ''), ms=kw.pop('ms', 3), mfc=kw.pop('mfc', COL[m]),
            lw=kw.pop('lw', 1.6 if m == 'TD3-IC' else 1.0), label=LAB[m], **kw)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 2 annual energy by tracker class
def fig2():
    R = S['ref']
    fig = plt.figure(figsize=(W, 4.7))
    gs = GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.5, width_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0, 0]); lab(ax, 'a', -0.17)
    for m in ['P&O', 'GWO-P&O', 'PSO', 'Scan-IC', 'P&O-sweep-300', 'TD3-IC', 'MLPE']:
        line(ax, range(12), 100 * np.array(R['harvest'][m]['month_ratio']), m)
    ax.axhline(100, color=INK, lw=0.8, ls='--')
    ax.set_xticks(range(12)); ax.set_xticklabels(MON); ax.set_ylabel('harvest / string GMPP (%)'); ax.set_ylim(78, 114)
    ax.legend(ncol=2, fontsize=5.5, loc='lower center'); ax.set_title('monthly harvest relative to ideal string MPPT', loc='left')
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b', -0.2)
    ms = ['P&O', 'GWO-P&O', 'P&O-sweep', 'ACS-IC', 'PSO', 'P&O-sweep-300', 'Scan-IC', 'TD3-IC', 'MLPE']
    for i, m in enumerate(ms):
        v = 100 * R['harvest'][m]['ratio']
        ax.barh(i, v, color=COL[m], height=0.68, hatch='///' if m == 'MLPE' else None, edgecolor='white' if m == 'MLPE' else None)
        ax.text(v + 0.25, i, '%.1f' % v, va='center', fontsize=5.6, color=INK2, zorder=4,
                bbox=dict(fc='white', ec='none', pad=0.3))
    ax.axvline(100, color=INK, lw=0.8, ls='--', zorder=1)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([LAB[m] for m in ms], fontsize=6); ax.set_xlim(88, 106.5)
    ax.set_xlabel('annual harvest / string GMPP energy (%)'); ax.grid(axis='y', visible=False)
    ax.set_title('annual harvest (string GMPP: %.0f kWh)' % R['avail_kwh'], loc='left')
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.17)
    for m in ['P&O', 'GWO-P&O', 'P&O-sweep-300', 'Scan-IC', 'TD3-IC', 'MLPE']:
        line(ax, range(12), 100 * np.array(R['monthly'][m]), m)
    ax.set_xticks(range(12)); ax.set_xticklabels(MON); ax.set_ylabel('unserved load (%)')
    ax.legend(fontsize=5.5, ncol=2); ax.set_title('monthly LPSP, 872 W / 7.2 kWh, EMS-B', loc='left')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.2)
    ms2 = ['P&O', 'GWO-P&O', 'P&O-sweep', 'ACS-IC', 'PSO', 'P&O-sweep-300', 'Scan-IC', 'TD3-IC', 'GMPP', 'MLPE']
    for i, m in enumerate(ms2):
        v = 100 * R['ref'][m]['lpsp']
        ax.barh(i, v, color=COL[m], height=0.68, hatch='///' if m == 'MLPE' else None, edgecolor='white' if m == 'MLPE' else None)
        ax.text(v + 0.1, i, '%.2f' % v, va='center', fontsize=5.6, color=INK2)
    ax.set_yticks(range(len(ms2))); ax.set_yticklabels([LAB[m] for m in ms2], fontsize=6); ax.set_xlim(0, 10)
    ax.set_xlabel('annual LPSP (%)'); ax.grid(axis='y', visible=False)
    ax.set_title('annual LPSP, 872 W / 7.2 kWh', loc='left')
    save(fig, 'Fig2.png')


# ------------------------------------------------------------------ Fig. 3 sizing and cost
def fig3():
    I = ISO['ref']['ref']
    fig = plt.figure(figsize=(W, 4.9))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.32)
    ms = ['P&O', 'P&O-sweep-300', 'Scan-IC', 'GWO-P&O', 'PSO', 'TD3-IC', 'GMPP', 'MLPE']
    ax = fig.add_subplot(gs[0, 0]); lab(ax, 'a', -0.17)
    for m in ms:
        K, C, F = fine(m); i = int(np.argmin(abs(K - 2.0)))
        line(ax, C, 100 * F['lpsp'][i], m, ms=2.4)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('LPSP (%)'); ax.set_ylim(0, 20)
    ax.legend(fontsize=5.3, ncol=2); ax.set_title('PV 996 W: storage saturates', loc='left')
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b', -0.17)
    for m in ms:
        K, C, F = fine(m); j = int(np.argmin(abs(C - 7.2)))
        line(ax, 498 * K, 100 * F['lpsp'][:, j], m, ms=2.4)
    ax.axhline(5, color=INK2, lw=0.7, ls='--'); ax.set_yscale('log'); ax.set_ylim(0.2, 40)
    ax.set_xlabel('PV capacity (W)'); ax.set_ylabel('LPSP (%)'); ax.set_title('battery 7.2 kWh: PV limits reliability', loc='left')
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.17)
    for m in ms:
        C = np.array(I[m]['cap']) / 1000
        for t, ls in (('0.05', '-'), ('0.02', ':')):
            y = np.array([np.nan if v is None else v for v in I[m]['sizing'][t]['pv_w']], float)
            ax.plot(C, y, color=COL[m], ls=ls if m not in LS else LS[m], lw=1.6 if m == 'TD3-IC' else 1.0, marker=MK[m] if ls == '-' else '',
                    ms=2.4, label=LAB[m] if ls == '-' else None)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('PV capacity needed (W)'); ax.set_ylim(700, 1500)
    ax.set_title('PV needed for LPSP ≤ 5% (—) and ≤ 2% (···)', loc='left')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.17)
    mb = ['P&O', 'P&O-sweep-300', 'Scan-IC', 'GWO-P&O', 'PSO', 'TD3-IC', 'GMPP', 'MLPE']
    ts = ['0.10', '0.05', '0.02', '0.01']; w = 0.105
    for k, m in enumerate(mb):
        v = [I[m]['least'][t]['cost'] for t in ts] + [I[m]['total']['cost']]
        ax.bar(np.arange(5) + (k - 3.5) * w, v, w, color=COL[m], hatch='///' if m == 'MLPE' else None,
               edgecolor='white' if m == 'MLPE' else None, label=LAB[m])
    ax.set_xticks(range(5)); ax.set_xticklabels(['≤ 10%', '≤ 5%', '≤ 2%', '≤ 1%', 'incl. backup'])
    ax.set_ylabel('annualized cost (USD yr$^{-1}$)'); ax.set_xlabel('LPSP target / total cost with backup energy')
    ax.grid(axis='x', visible=False); ax.set_title('least-cost PV + battery design', loc='left')
    save(fig, 'Fig3.png')


# ------------------------------------------------------------------ Fig. 4 battery utilization and ageing
def fig4():
    I = ISO['ref']['ref']
    fig = plt.figure(figsize=(W, 4.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0]); lab(ax, 'a', -0.17)
    for m in ['P&O', 'P&O-sweep-300', 'Scan-IC', 'PSO', 'TD3-IC']:
        K, C, F = fine(m); i = int(np.argmin(abs(K - 1.75)))
        line(ax, C, F['dis'][i] / (C * 1000), m, ms=2.4)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('equivalent full cycles per year')
    ax.legend(fontsize=5.6); ax.set_title('cycling, PV 872 W', loc='left')
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b', -0.17)
    for m in ['P&O', 'TD3-IC']:
        h = np.array(G['res']['%s|base|25' % m]['hist'])[RI, RJ]; h = 100 * h / h.sum()
        ax.step(np.arange(20) * 5 + 2.5, h, where='mid', color=COL[m], lw=1.3, label=LAB[m])
    ax.set_xlabel('SOC (%)'); ax.set_ylabel('share of the year (%)'); ax.set_xlim(0, 100); ax.legend(fontsize=5.8)
    ax.set_title('SOC residence, 872 W / 7.2 kWh', loc='left')
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.17)
    ms = ['P&O', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC']
    comp = [('Qcal1', 'calendar', '#8fb8de'), ('Qhi1', 'cycle (SEI)', '#e8a33d'), ('Qlo1', 'cycle (low T)', '#9b8fd6'), ('Qhs1', 'cycle (high SOC)', '#d65a5a')]
    for k, m in enumerate(ms):
        r = G['res']['%s|base|25' % m]; b = 0
        for key, nm, c in comp:
            v = np.array(r[key])[RI, RJ]; v = 100 * (np.sqrt(10) * v if key != 'Qhs1' else 10 * v)
            ax.bar(k, v, 0.6, bottom=b, color=c, label=nm if k == 0 else None); b += v
        ax.text(k, b + 0.2, '%.1f y' % np.array(r['life'])[RI, RJ], ha='center', fontsize=5.6, color=INK2)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, fontsize=6); ax.set_ylabel('capacity loss after 10 years (%)')
    ax.set_ylim(0, 22); ax.legend(fontsize=5.4, loc='upper center', ncol=4, columnspacing=0.8, handlelength=1.2); ax.grid(axis='x', visible=False)
    ax.set_title('same design, 872 W / 7.2 kWh, 25 °C', loc='left')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.17)
    for m in ['P&O', 'P&O-sweep-300', 'Scan-IC', 'PSO', 'TD3-IC']:
        C = np.array(I[m]['cap']) / 1000
        for t, ls in (('0.05', '-'), ('0.02', ':')):
            y = np.array([np.nan if v is None else v for v in I[m]['sizing'][t]['life']], float)
            ax.plot(C, y, color=COL[m], ls=ls, lw=1.6 if m == 'TD3-IC' else 1.0, marker=MK[m] if ls == '-' else '', ms=2.4,
                    label=LAB[m] if ls == '-' else None)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('years to 80% capacity'); ax.legend(fontsize=5.6)
    ax.set_title('equal reliability: LPSP = 5% (—), 2% (···), 25 °C', loc='left')
    save(fig, 'Fig4.png')


# ------------------------------------------------------------------ Fig. 5 tracking and energy management
def fig5():
    ms = ['P&O', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC']; ems = [('base', 'EMS-B'), ('shift', 'EMS-S'), ('cap80', 'EMS-C')]
    fig = plt.figure(figsize=(W, 4.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.32)
    for p, (key, ylab, sc, title) in enumerate([('lpsp', 'LPSP (%)', 100, 'unserved load'), ('curt', 'curtailed PV (kWh yr$^{-1}$)', 1e-3, 'curtailment'),
                                                ('life', 'years to 80% capacity', 1, 'battery lifetime')]):
        ax = fig.add_subplot(gs[p // 2, p % 2]); lab(ax, 'abc'[p], -0.17)
        for k, m in enumerate(ms):
            ax.bar(np.arange(3) + (k - 2) * 0.16, [sc * np.array(G['res']['%s|%s|25' % (m, e)][key])[RI, RJ] for e, _ in ems], 0.16,
                   color=COL[m], label=m if p == 0 else None)
        ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in ems]); ax.set_ylabel(ylab); ax.grid(axis='x', visible=False)
        ax.set_title('%s, 872 W / 7.2 kWh' % title, loc='left')
        if p == 0:
            ax.legend(fontsize=5.6, ncol=5, loc='upper left', bbox_to_anchor=(0.0, 1.32))
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.2)
    for e, n in ems:
        un = lambda m: np.array(G['res']['%s|%s|25' % (m, e)]['unmet'])[RI] / 1000
        ax.plot(GC / 1000, un('P&O') - un('TD3-IC'), marker='o', ms=3, label=n, color={'base': INK, 'shift': '#1baf7a', 'cap80': '#6250d6'}[e])
    ax.set_ylim(0, 50); ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('avoided unserved load (kWh yr$^{-1}$)')
    ax.legend(fontsize=5.8, loc='lower right'); ax.set_title('TD3-IC vs P&O, PV 872 W', loc='left')
    save(fig, 'Fig5.png')


# ------------------------------------------------------------------ Fig. 6 sensitivity to shading and weather
def fig6():
    sc = [s for s in ('short', 'ref', 'long', 'weather2') if s in S and s in ISO]
    name = {'short': 'short\nshadows', 'ref': 'reference', 'long': 'long\nshadows', 'weather2': 'weather 2'}
    ms = ['P&O', 'P&O-sweep-300', 'Scan-IC', 'TD3-IC', 'MLPE']
    fig = plt.figure(figsize=(W, 4.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0]); lab(ax, 'a', -0.17)
    for k, m in enumerate(ms):
        v = [100 * S[s]['harvest'][m]['ratio'] if m in S[s]['harvest'] else np.nan for s in sc]
        ax.bar(np.arange(len(sc)) + (k - 2) * 0.16, v, 0.16, color=COL[m], label=LAB[m],
               hatch='///' if m == 'MLPE' else None, edgecolor='white' if m == 'MLPE' else None)
    ax.axhline(100, color=INK, lw=0.8, ls='--'); ax.set_ylim(80, 110)
    ax.set_xticks(range(len(sc))); ax.set_xticklabels([name[s] for s in sc]); ax.set_ylabel('harvest / string GMPP (%)')
    ax.legend(fontsize=5.3, ncol=3, loc='upper left'); ax.grid(axis='x', visible=False); ax.set_title('annual harvest', loc='left')
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b', -0.17)
    for k, m in enumerate(ms):
        v = []
        for s in sc:
            I = ISO[s]['ref']; j = I[m]['cap'].index(7200.0) if m in I else None
            v.append(np.nan if j is None or I[m]['sizing']['0.05']['pv_w'][j] is None else I[m]['sizing']['0.05']['pv_w'][j])
        ax.bar(np.arange(len(sc)) + (k - 2) * 0.16, v, 0.16, color=COL[m], hatch='///' if m == 'MLPE' else None,
               edgecolor='white' if m == 'MLPE' else None)
    ax.set_xticks(range(len(sc))); ax.set_xticklabels([name[s] for s in sc]); ax.set_ylabel('PV capacity (W)'); ax.set_ylim(600, None)
    ax.grid(axis='x', visible=False); ax.set_title('PV needed for LPSP ≤ 5%, 7.2 kWh', loc='left')
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.17)
    for k, m in enumerate(ms[1:]):
        v = []
        for s in sc:
            I = ISO[s]['ref']
            v.append(np.nan if m not in I else 100 * (1 - I[m]['least']['0.05']['cost'] / I['P&O']['least']['0.05']['cost']))
        ax.bar(np.arange(len(sc)) + (k - 1.5) * 0.18, v, 0.18, color=COL[m], hatch='///' if m == 'MLPE' else None,
               edgecolor='white' if m == 'MLPE' else None)
    ax.set_xticks(range(len(sc))); ax.set_xticklabels([name[s] for s in sc]); ax.set_ylabel('cost saving vs P&O (%)')
    ax.grid(axis='x', visible=False); ax.set_title('least capital cost, LPSP ≤ 5%', loc='left')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.17)
    for k, m in enumerate(ms[:4]):
        v = []
        for s in sc:
            I = ISO[s]['ref']; j = I[m]['cap'].index(7200.0) if m in I else None
            v.append(np.nan if j is None or I[m]['sizing']['0.05']['life'][j] is None else I[m]['sizing']['0.05']['life'][j])
        ax.bar(np.arange(len(sc)) + (k - 1.5) * 0.18, v, 0.18, color=COL[m])
        for x_, y_ in zip(np.arange(len(sc)) + (k - 1.5) * 0.18, v):
            if np.isfinite(y_):
                ax.text(x_, y_ + 0.05, '%.1f' % y_, ha='center', fontsize=4.8, color=INK2, rotation=90, va='bottom')
    ax.set_ylim(12, 16.6)
    ax.set_xticks(range(len(sc))); ax.set_xticklabels([name[s] for s in sc]); ax.set_ylabel('years to 80% capacity')
    ax.grid(axis='x', visible=False); ax.set_title('lifetime at LPSP = 5%, 7.2 kWh, 25 °C', loc='left')
    save(fig, 'Fig6.png')




# ------------------------------------------------------------------ supplementary figures
def figS1():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5)); plt.subplots_adjust(wspace=0.3)
    ax = axs[0]; lab(ax, 'a', -0.17)
    for m in ['P&O', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC']:
        for T, ls in ((25, '-'), (35, ':')):
            ax.plot(GC / 1000, np.array(G['res']['%s|base|%d' % (m, T)]['life'])[RI], color=COL[m], ls=ls, marker=MK[m] if ls == '-' else '',
                    ms=3, lw=1.5 if m == 'TD3-IC' else 1.0, label=m if T == 25 else None)
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('years to 80% capacity'); ax.legend(fontsize=5.6)
    ax.set_title('same PV (872 W): 25 °C (—), 35 °C (···)', loc='left')
    ax = axs[1]; lab(ax, 'b', -0.17)
    R = ISO['ref']; cases = [('ref', 'reference'), ('pv-50', 'PV −50%'), ('pv+50', 'PV +50%'), ('bat-50', 'battery −50%'),
                             ('bat+50', 'battery +50%'), ('bat466', 'incl. inverter')]
    ms = ['P&O-sweep-300', 'Scan-IC', 'PSO', 'TD3-IC', 'MLPE']
    for k, m in enumerate(ms):
        v = [100 * (1 - R[c][m]['least']['0.05']['cost'] / R[c]['P&O']['least']['0.05']['cost']) for c, _ in cases]
        ax.bar(np.arange(len(cases)) + (k - 2) * 0.16, v, 0.16, color=COL[m], label=LAB[m], hatch='///' if m == 'MLPE' else None,
               edgecolor='white' if m == 'MLPE' else None)
    ax.set_xticks(range(len(cases))); ax.set_xticklabels([n for _, n in cases], fontsize=5.6, rotation=20)
    ax.set_ylabel('least-cost saving vs P&O (%)'); ax.set_ylim(0, 23); ax.legend(fontsize=5.3, ncol=3, loc='upper left'); ax.grid(axis='x', visible=False)
    ax.set_title('LPSP ≤ 5%: cost sensitivity', loc='left')
    save(fig, 'FigS1.png')


if __name__ == '__main__':
    import sys
    for f in (sys.argv[1:] or ['fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'figS1']):
        globals()[f]()
