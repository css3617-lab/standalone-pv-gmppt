"""Composite figures in the multi-panel journal format (main Figs 1-6, extra SI figures).
python figs_ees.py   ->  figures/ees/Fig1.png ... Fig6.png, FigS*.png"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); FIG = os.path.join(HERE, 'figures'); OUT = os.path.join(FIG, 'ees')
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COL = {'P&O': '#2a78d6', 'PSO': '#1baf7a', 'CS': '#eda100', 'GWO-P&O': '#e87ba4', 'TD3-direct': '#008300',
       'ACS-IC': '#6250d6', 'TD3-IC': '#e34948', 'IncCond': '#eb6834', 'Scan-IC': '#52514e',
       'ACS-IC-H': '#6250d6', 'TD3-IC-H': '#e34948', 'SA-IC': '#8a5a2b', 'LL-2S': '#0e9aa7',
       'DDPG-direct': '#7a8b00', 'QL-MPPT': '#7d7d9c'}
MK = {'P&O': 'o', 'PSO': 's', 'CS': '^', 'GWO-P&O': 'v', 'TD3-direct': 'D', 'ACS-IC': 'P', 'TD3-IC': 'X', 'IncCond': 'o',
      'ACS-IC-H': 'P', 'TD3-IC-H': 'X', 'SA-IC': '<', 'LL-2S': '>', 'DDPG-direct': 'd', 'QL-MPPT': 'h', 'Scan-IC': '.'}
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.3, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 300, 'font.family': 'DejaVu Sans',
                     'lines.linewidth': 1.2, 'lines.markersize': 4})
W = 7.2  # double-column width (in)

E = json.load(open(os.path.join(RES, 'ees_summary.json')))
X = json.load(open(os.path.join(RES, 'ext_summary.json')))
ST = json.load(open(os.path.join(RES, 'stat.json')))
E1 = json.load(open(os.path.join(RES, 'e1.json')))
E2 = json.load(open(os.path.join(RES, 'e2.json')))
E2X = json.load(open(os.path.join(RES, 'ext', 'e2.json')))
TS = json.load(open(os.path.join(RES, 'sens_ts.json')))
RAMP = json.load(open(os.path.join(RES, 'ramp.json')))


def lab(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, '(%s)' % s, transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom', ha='left')


def img(ax, name, s, x=-0.02, y=1.0):
    ax.imshow(plt.imread(os.path.join(FIG, name))); ax.axis('off'); lab(ax, s, x, y)


def stat_all(m):
    return sum((ST[m][s] for s in sorted(ST[m])), [])


def succ_pct(r):
    return 100 * np.mean([x['eta_ss'] >= 0.99 for x in r])


def e2eta(m):
    return 100 * (E2['eta'][m] if m in E2['eta'] else E2X[m]['eta'])


def season_eta(m):
    return float(np.mean([100 * E['season'][s][m]['E_harv'] / E['season'][s][m]['E_avail'] for s in E['season']]))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight'); plt.close(fig)


# =====================================================================  Fig. 1  strategy & working principle
def fig1():
    fig = plt.figure(figsize=(W, 7.4))
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.25, 1], height_ratios=[0.85, 1.05, 1.0], hspace=0.5, wspace=0.28)
    img(fig.add_subplot(gs[0, 0]), 'fig1_system.png', 'a', -0.03, 0.97)

    T = E['traj']['random']; V = np.array(T['V']); P = np.array(T['P'])
    ax = fig.add_subplot(gs[0, 1]); lab(ax, 'b')
    ax.plot(V, P, color=INK2, lw=1.1)
    for vp, pp in T['peaks']:
        ax.plot(vp, pp, 'o', ms=4, mfc='white', mec=INK2, zorder=3)
    ax.plot(T['Vg'], T['Pg'], '*', ms=10, color='#e34948', mec='white', mew=0.6, zorder=4)
    ax.annotate('GMPP %.0f W' % T['Pg'], (T['Vg'], T['Pg']), xytext=(6, 2), textcoords='offset points', fontsize=6.3)
    loc = [p for p in T['peaks'] if abs(p[0] - T['Vg']) > 1]
    for vp, pp in loc:
        ax.annotate('local', (vp, pp), xytext=(5, 3), textcoords='offset points', fontsize=6, color=INK2, ha='left')
    ax.set_xlim(0, 75); ax.set_ylim(0, T['Pg'] * 1.25)
    ax.set_xlabel('PV voltage (V)'); ax.set_ylabel('PV power (W)')
    ax.set_title('four-peak partial-shading P–V curve', loc='left')

    ms = ['PSO', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'ACS-IC', 'Scan-IC', 'TD3-IC']
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.1)
    Pn = P / T['Pg']
    for i, m in enumerate(ms):
        y0 = len(ms) - 1 - i
        ok = Pn > 0.002
        ax.fill_between(V[ok], y0 - 0.38, y0 - 0.38 + 0.72 * Pn[ok], color=GRID, lw=0, zorder=1)
        s = np.array(T['methods'][m]['samples'])
        ax.scatter(s[:, 0], np.full(len(s), y0) + 0.0, s=7, color=COL[m], alpha=0.65, lw=0, zorder=2)
        vf = T['methods'][m]['v_final']; hit = abs(vf - T['Vg']) < 2.5
        ax.plot(vf, y0, marker=MK[m] if m != 'Scan-IC' else 'o', ms=6.5, mfc=COL[m] if hit else 'white', mec=COL[m], mew=1.1, zorder=3)
        ax.text(78, y0, '%d' % len(s), va='center', fontsize=6.3, color=INK2, clip_on=False)
    ax.axvline(T['Vg'], color='#e34948', lw=0.6, ls=':', zorder=0)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms[::-1]); ax.set_ylim(-0.7, len(ms) - 0.3)
    ax.set_xlim(0, 75); ax.set_xlabel('sampled PV voltage V$_{ref}$ (V)'); ax.grid(axis='y', visible=False)
    ax.set_title('search samples (dots), final point (filled = GMPP), N samples', loc='left', fontsize=7)

    # radar
    rm = ['TD3-IC', 'ACS-IC', 'PSO', 'GWO-P&O', 'CS']
    axes = ['η$_{track}$', 'success', 'sample\neconomy', 'noise\nrobustness', 'dynamic η', 'speed', 'seasonal\nharvest']
    raw = {m: [X['stat'][m]['eta'][0], X['stat'][m]['succ'][0], 1 / X['stat'][m]['evals'], X['noise'][m]['0.01']['succ'],
               e2eta(m), 1 / X['stat'][m]['settle'], season_eta(m)] for m in rm}
    A = np.array([raw[m] for m in rm]); lo, hi = A.min(0), A.max(0)
    ang = np.linspace(0, 2 * np.pi, len(axes), endpoint=False); ang = np.r_[ang, ang[0]]
    ax = fig.add_subplot(gs[1, 1], projection='polar'); lab(ax, 'd', -0.2, 1.06)
    for m in rm[::-1]:
        r = 0.25 + 0.75 * (np.array(raw[m]) - lo) / (hi - lo); r = np.r_[r, r[0]]
        ax.plot(ang, r, color=COL[m], lw=1.6 if m in ('TD3-IC', 'ACS-IC') else 1.0, marker=MK[m], ms=3.2, label=m)
        if m in ('TD3-IC', 'ACS-IC'):
            ax.fill(ang, r, color=COL[m], alpha=0.10)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(axes, fontsize=6.3); ax.tick_params(axis='x', pad=7); ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels([])
    ax.set_ylim(0, 1.05); ax.spines['polar'].set_color(GRID)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.08), fontsize=6.2, handlelength=1.5)

    # trade-off (all strategies, 1000 patterns)
    ax = fig.add_subplot(gs[2, 0]); lab(ax, 'e', -0.1)
    tm = ['PSO', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'DDPG-direct', 'TD3-direct', 'ACS-IC', 'TD3-IC']
    pos = {'CS': (87.05, 85.7, 'left'), 'GWO-P&O': (89.25, 97.4, 'left'), 'SA-IC': (92.95, 86.4, 'left'),
           'LL-2S': (94.3, 69.7, 'left'), 'PSO': (93.15, 94.5, 'right'), 'ACS-IC': (95.15, 93.9, 'left'),
           'TD3-direct': (98.0, 92.6, 'left'), 'TD3-IC': (96.85, 89.9, 'right'), 'DDPG-direct': (98.0, 89.4, 'left')}
    for m in tm:
        s = X['stat'][m]; x, y = s['eta'][0], s['succ'][0]
        ax.errorbar(x, y, xerr=[[x - s['eta'][1]], [s['eta'][2] - x]], yerr=[[y - s['succ'][1]], [s['succ'][2] - y]],
                    fmt='none', ecolor=COL[m], elinewidth=0.8, capsize=1.5, zorder=2)
        kw = dict(facecolors='none', edgecolors=COL[m], linewidth=1.1) if m.endswith('-H') else dict(color=COL[m], edgecolor='white', linewidth=0.6)
        ax.scatter(x, y, s=10 + 1.6 * s['evals'], marker=MK[m], zorder=3, **kw)
        tx, ty, ha = pos[m]
        ax.annotate('%s (%.0f)' % (m, s['evals']), xy=(x, y), xytext=(tx, ty), textcoords='data', fontsize=6, ha=ha, va='center')
    ax.set_xlim(85, 100.8); ax.set_ylim(66, 100)
    ax.set_xlabel('tracking efficiency η$_{track}$ (%)'); ax.set_ylabel('success rate (%)')
    ax.set_title('1000 patterns: mean ± 95 % CI (samples)', loc='left')

    # dynamic η for all strategies
    ax = fig.add_subplot(gs[2, 1]); lab(ax, 'f', -0.36)
    dm = ['P&O', 'IncCond', 'QL-MPPT', 'GWO-P&O', 'CS', 'SA-IC', 'LL-2S', 'PSO', 'ACS-IC', 'ACS-IC-H', 'DDPG-direct', 'TD3-IC', 'TD3-IC-H', 'TD3-direct']
    vals = sorted([(e2eta(m), m) for m in dm])
    y = np.arange(len(vals))
    for i, (v, m) in enumerate(vals):
        ax.barh(i, v, color=COL[m], height=0.68, alpha=0.95 if not m.endswith('-H') else 0.55)
        ax.text(v + 0.3, i, '%.1f' % v, va='center', fontsize=5.8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([m for _, m in vals], fontsize=6.2); ax.set_xlim(70, 100.5)
    ax.set_xlabel('energy efficiency over the 9.5 s shading sequence (%)'); ax.grid(axis='y', visible=False)
    ax.set_title('dynamic partial shading', loc='left')
    save(fig, 'Fig1.png')


# =====================================================================  Fig. 2  system design & validation
def fig2():
    fig = plt.figure(figsize=(W, 9.6))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[0.95, 1.3, 0.95, 0.62], hspace=0.3, wspace=0.14)
    img(fig.add_subplot(gs[0, 0]), 'figS1_power_stage.png', 'a')
    img(fig.add_subplot(gs[0, 1]), 'figS2_control_block.png', 'b')
    img(fig.add_subplot(gs[1, 0]), 'figS3_flowchart.png', 'c')
    ax = fig.add_subplot(gs[1, 1]); lab(ax, 'd', -0.16)
    Vg = np.linspace(0, 90, 4501); cl = ['#52514e', '#2a78d6', '#1baf7a', '#e34948', '#eda100']
    for i, (k, p) in enumerate(E1['pv_curves'].items()):
        p = np.array(p); j = np.argmax(p)
        ax.plot(Vg, p, color=cl[i], lw=1.1, label=k); ax.plot(Vg[j], p[j], 'o', color=cl[i], ms=3.5)
    ax.set_xlim(0, 78); ax.set_ylim(0, 560); ax.set_xlabel('PV voltage (V)'); ax.set_ylabel('PV power (W)')
    ax.legend(ncol=2, loc='upper left', fontsize=6); ax.set_title('benchmark P–V curves (dots: GMPP)', loc='left')
    ax.set_box_aspect(0.85)
    img(fig.add_subplot(gs[2, :]), 'figS4_td3_architecture.png', 'e', 0.08, 0.98)
    sw = json.load(open(os.path.join(RES, 'switch.json')))
    for j, (key, ylab) in enumerate([('iL', 'inductor current (A)'), ('v', 'PV voltage (V)')]):
        ax = fig.add_subplot(gs[3, j]); lab(ax, 'fg'[j], -0.12)
        t1 = 1e3 * np.array(sw['switch']['t']); t2 = 1e3 * np.array(sw['avg']['t'])
        ax.plot(t1, sw['switch'][key], color='#2a78d6', lw=0.5, label='switching model (20 kHz)')
        ax.plot(t2, sw['avg'][key], color='#e34948', lw=1.1, ls='--', label='averaged model')
        ax.set_xlim(0, t2[-1]); ax.set_xlabel('time (ms)'); ax.set_ylabel(ylab)
        if j == 0:
            ax.legend(loc='lower right', fontsize=6)
    save(fig, 'Fig2.png')


# =====================================================================  Fig. 3  tracking performance & mechanism
def fig3():
    fig = plt.figure(figsize=(W, 7.6))
    gs = GridSpec(3, 3, figure=fig, hspace=0.6, wspace=0.42)
    ms = ['P&O', 'PSO', 'CS', 'ACS-IC', 'TD3-IC']
    ax = fig.add_subplot(gs[0, 0:2]); lab(ax, 'a', -0.08)
    w = 0.16
    for i, m in enumerate(ms):
        v = [100 * r['eta_track'] for r in E1['res'][m]]
        ax.bar(np.arange(5) + (i - 2) * w, v, w * 0.92, color=COL[m], label=m)
    ax.set_xticks(range(5)); ax.set_xticklabels(['%s\n(%.0f W)' % (s, g) for s, g in zip(E1['scenarios'], E1['gmpp'])])
    ax.set_ylim(40, 112); ax.set_yticks(range(40, 101, 10)); ax.set_ylabel('η$_{track}$ (%)'); ax.legend(ncol=5, loc='upper center', fontsize=6, columnspacing=1.2)
    ax.set_title('static benchmark patterns', loc='left'); ax.grid(axis='x', visible=False)

    ax = fig.add_subplot(gs[0, 2]); lab(ax, 'b')
    pk = np.array(sum((ST['_npeaks'][s] for s in sorted(ST['_npeaks'])), []))
    for m in ['P&O', 'PSO', 'GWO-P&O', 'Scan-IC', 'ACS-IC', 'TD3-IC']:
        r = stat_all(m); ok = np.array([x['eta_ss'] >= 0.99 for x in r])
        ks = [k for k in range(1, 7) if (pk == k).sum() >= 15]
        ax.plot(ks, [100 * ok[pk == k].mean() for k in ks], marker=MK[m] if m != 'Scan-IC' else 'o', color=COL[m], label=m,
                lw=1.5 if m in ('TD3-IC', 'ACS-IC') else 0.9, ms=3.5)
    ax.set_xlabel('number of P–V peaks'); ax.set_ylabel('success rate (%)'); ax.set_ylim(0, 103)
    ax.legend(fontsize=5.6, loc='center', ncol=2, handlelength=1.4, columnspacing=0.8, bbox_to_anchor=(0.5, 0.52)); ax.set_title('1000 patterns by peak count', loc='left')

    ax = fig.add_subplot(gs[1, 0:2]); lab(ax, 'c', -0.08)
    t = np.arange(len(E2['gmpp_t'])) * 0.025
    ax.plot(t, E2['gmpp_t'], color=INK, lw=0.8, ls='--', label='GMPP')
    for m in ['P&O', 'PSO', 'ACS-IC', 'TD3-IC']:
        ax.plot(t, E2['P'][m], color=COL[m], lw=0.9, label='%s (η %.1f %%)' % (m, e2eta(m)))
    for tt, nm in E2['seq']:
        ax.text(tt + 0.05, 520, nm, fontsize=6, color=INK2)
    ax.set_xlim(0, t[-1]); ax.set_ylim(0, 560); ax.set_xlabel('time (s)'); ax.set_ylabel('PV power (W)')
    ax.legend(ncol=1, loc='upper right', bbox_to_anchor=(1.0, 0.62), fontsize=5.6, handlelength=1.5)
    ax.set_title('dynamic shading sequence', loc='left')

    ax = fig.add_subplot(gs[1, 2]); lab(ax, 'd')
    lg = json.load(open(os.path.join(RES, 'td3_actor_log.json')))
    ax.plot([x['episode'] for x in lg], [100 * x['best_ratio'] for x in lg], color=COL['TD3-IC'], lw=1.3, label='K = 4 (used)')
    for k, c in zip((2, 6, 8), ('#f2a09a', '#a8302b', '#5c1a16')):
        l = E.get('td3_k%d_log' % k)
        if l:
            ax.plot([x['episode'] for x in l], [100 * x['best_ratio'] for x in l], color=c, lw=0.8, label='K = %d' % k)
    ax.set_xlabel('training episode'); ax.set_ylabel('best sample / GMPP (%)'); ax.set_ylim(97.5, 100.2)
    ax.legend(fontsize=6, loc='lower right'); ax.set_title('TD3 refinement learning', loc='left')

    pm = E['policymap']; Vp = np.array(pm['V'])
    for j, k in enumerate((2, 3)):
        cs = sorted([c for c in pm['cases'] if c['k'] == k], key=lambda c: c['G2'])
        G2 = np.array([c['G2'] for c in cs]); Z = np.array([np.array(c['Pcurve']) / c['Pg'] for c in cs]).T
        ax = fig.add_subplot(gs[2, j]); lab(ax, 'ef'[j], -0.2)
        ax.pcolormesh(G2, Vp, Z, cmap='Greys', vmin=0, vmax=1.15, shading='nearest', rasterized=True)
        for v, _ in cs[0]['scan']:
            ax.axhline(v, color='#2a78d6', lw=0.5, ls=':')
        rx = np.repeat(G2, [len(c['refine']) for c in cs]); ry = np.concatenate([[r[0] for r in c['refine']] for c in cs])
        ax.scatter(rx, ry, s=4, color=COL['TD3-IC'], lw=0, zorder=3, label='TD3 refinement samples')
        ax.plot(G2, [c['Vg'] for c in cs], color='#eda100', lw=1.2, label='GMPP voltage')
        ax.set_ylim(0, 75); ax.set_xlabel('shaded irradiance G$_2$ (W m$^{-2}$)'); ax.set_ylabel('PV voltage (V)')
        ax.set_title('%d of 6 sub-strings unshaded' % k, loc='left'); ax.grid(False)
        if j == 0:
            ax.legend(loc='lower right', fontsize=5.6, framealpha=0.85, frameon=True, edgecolor='none')

    ax = fig.add_subplot(gs[2, 2]); lab(ax, 'g')
    T = E['traj']['PSC-3']; Pg = T['Pg']
    for m in ['PSO', 'GWO-P&O', 'SA-IC', 'ACS-IC', 'TD3-IC']:
        s = np.array(T['methods'][m]['samples'])[:, 1] / Pg * 100
        ax.plot(np.arange(1, len(s) + 1), np.maximum.accumulate(s), color=COL[m], drawstyle='steps-post',
                lw=1.4 if m in ('TD3-IC', 'ACS-IC') else 0.9, label=m)
    ax.set_xscale('log'); ax.set_xlabel('measurement samples'); ax.set_ylabel('best power so far / GMPP (%)')
    ax.set_ylim(50, 102); ax.legend(fontsize=5.6, loc='lower right'); ax.set_title('convergence, PSC-3', loc='left')
    save(fig, 'Fig3.png')


# =====================================================================  Fig. 4  parameter influence
def sw(p):
    d = E['sweep'][p]; ks = sorted(d, key=float)
    return [float(k) for k in ks], [d[k] for k in ks]


def fig4():
    fig, axs = plt.subplots(2, 4, figsize=(W, 4.3)); axs = axs.ravel()
    plt.subplots_adjust(hspace=0.62, wspace=0.55)
    cE, cS, cN = '#e34948', '#2a78d6', '#eda100'

    def two(ax, x, ss, xl, title, labs=None, cat=False, note=True):
        xx = np.arange(len(ss)) if cat else x
        e = np.array([s['eta'] for s in ss]); u = np.array([s['succ'] for s in ss])
        ax.fill_between(xx, e[:, 1], e[:, 2], color=cE, alpha=0.18, lw=0); ax.plot(xx, e[:, 0], 'o-', color=cE, ms=3, label='η$_{track}$')
        ax.fill_between(xx, u[:, 1], u[:, 2], color=cS, alpha=0.15, lw=0); ax.plot(xx, u[:, 0], 's-', color=cS, ms=3, label='success')
        if note:
            for a, s in zip(xx, ss):
                if not cat and a in (4, 5):
                    continue
                ax.text(a, 70.5, '%.0f' % s['evals'], ha='center', fontsize=5.6, color=INK2)
        ax.set_ylim(69, 100); ax.set_xlabel(xl); ax.set_title(title, loc='left')
        if cat:
            ax.set_xticks(xx); ax.set_xticklabels(labs)

    x, s = sw('acs_n'); two(axs[0], x, s, 'number of nests n', 'ACS population'); axs[0].set_ylabel('%')
    axs[0].legend(loc='center right', fontsize=5.8)
    x1, s1 = sw('acs_step'); order = [1, 2, 3, 0]
    two(axs[1], None, [s1[i] for i in order], 'Lévy step bound |Δx|$_{max}$', 'ACS step bound',
        labs=['0.1', '0.25', '0.5', 'none'], cat=True)
    x, s = sw('acs_iters'); two(axs[2], None, s, 'max. ACS generations', 'ACS iteration cap', labs=['%d' % v for v in x], cat=True)
    x, s = sw('td3_k'); two(axs[3], None, s, 'TD3 refinement samples K', 'TD3 sample budget',
                            labs=['scan'] + ['%d' % v for v in x[1:]], cat=True)
    for i in range(4):
        axs[i].text(0.0, -0.02, '', transform=axs[i].transAxes)
    # re-trigger threshold: dynamic efficiency at two noise levels
    ax = axs[4]
    for meth, c in (('retrig_td3', COL['TD3-IC']), ('retrig_acs', COL['ACS-IC'])):
        d = E['sweepdyn'][meth]; ks = sorted(d, key=float)
        for nz, ls, mk in (('0.002', '-', 'o'), ('0.01', '--', 's')):
            ax.plot([100 * float(k) for k in ks], [100 * d[k][nz] for k in ks], ls=ls, marker=mk, color=c, ms=3,
                    label='%s, σ = %.1f %%' % (meth.split('_')[1].upper() + '-IC', 100 * float(nz)))
    ax.set_xlabel('re-trigger threshold ΔP/P (%)'); ax.set_ylabel('dynamic η (%)'); ax.set_ylim(80, 98)
    ax.legend(fontsize=5.2, loc='lower right', handlelength=1.6); ax.set_title('re-trigger threshold', loc='left')
    # dead-band & step gain: success under noise-free and 1 % noise
    for ax, p, xl, tt in ((axs[5], 'db', 'IncCond dead-band (% of P)', 'IncCond dead-band'),
                          (axs[6], 'vs', 'variable-step gain k$_v$', 'IncCond step gain')):
        x, s = sw(p); n = E['sweepn'][p]; kn = sorted(n, key=float)
        xs = [100 * v for v in x] if p == 'db' else x
        ax.plot(xs, [q['succ'][0] for q in s], 'o-', color=cS, ms=3, label='success, σ = 0.2 %')
        ax.plot(xs, [n[k]['succ'][0] for k in kn], 's--', color=cN, ms=3, label='success, σ = 1 %')
        ax.plot(xs, [q['settle'] * 100 for q in s], '^:', color=INK2, ms=3, label='settling time (×10 ms)')
        ax.set_xlabel(xl); ax.set_title(tt, loc='left'); ax.set_ylim(0, 100)
        ax.legend(fontsize=5.2, loc='lower left')
    axs[5].set_ylabel('% or ×10 ms')
    # sampling period
    ax = axs[7]
    for m in ['PSO', 'GWO-P&O', 'CS', 'ACS-IC', 'TD3-IC']:
        y = [100 * np.mean([r['eta_track'] for r in TS[m]['0.01']]), 100 * np.mean([r['eta_track'] for r in ST[m]['2024']]),
             100 * np.mean([r['eta_track'] for r in TS[m]['0.05']])]
        ax.plot([10, 25, 50], y, marker=MK[m], color=COL[m], ms=3.5, label=m, lw=1.4 if m in ('TD3-IC', 'ACS-IC') else 0.9)
    ax.set_xticks([10, 25, 50]); ax.set_xlabel('sampling period T$_s$ (ms)'); ax.set_ylabel('η$_{track}$ (%)')
    ax.legend(fontsize=5.4, loc='lower left'); ax.set_title('MPPT sampling period', loc='left')
    for i, a in enumerate(axs):
        lab(a, 'abcdefgh'[i], -0.3, 1.08)
    save(fig, 'Fig4.png')


# =====================================================================  Fig. 5  robustness, scalability, real-time
def fig5():
    fig = plt.figure(figsize=(W, 5.0))
    gs = GridSpec(2, 4, figure=fig, hspace=0.62, wspace=0.55)
    nm = ['PSO', 'GWO-P&O', 'CS', 'ACS-IC', 'ACS-IC-H', 'TD3-IC', 'TD3-IC-H']
    nz = ['0', '0.005', '0.01', '0.015', '0.02']; xn = [0, 0.5, 1.0, 1.5, 2.0]
    for j, (key, yl, tt) in enumerate((('succ', 'success rate (%)', 'success vs noise'), ('eta', 'η$_{track}$ (%)', 'η$_{track}$ vs noise'))):
        ax = fig.add_subplot(gs[0, j]); lab(ax, 'ab'[j], -0.3, 1.08)
        for m in nm:
            ax.plot(xn, [X['noise'][m][k][key] for k in nz], marker=MK[m], color=COL[m], ms=3.2, ls='--' if m.endswith('-H') else '-',
                    mfc='white' if m.endswith('-H') else COL[m], lw=1.3 if 'IC' in m else 0.8, label=m)
        ax.set_xlabel('noise σ (%)'); ax.set_ylabel(yl); ax.set_title(tt, loc='left')
        if j == 0:
            ax.set_ylim(0, 100); ax.legend(fontsize=5.2, loc='lower left', ncol=1, handlelength=1.6)
    ax = fig.add_subplot(gs[0, 2]); lab(ax, 'c', -0.3, 1.08)
    rr = sorted(RAMP, key=float)
    for m in ['P&O', 'PSO', 'CS', 'GWO-P&O', 'ACS-IC', 'TD3-IC']:
        ax.plot([float(r) for r in rr], [100 * RAMP[r][m] for r in rr], marker=MK[m], color=COL[m], ms=3.2, label=m)
    ax.set_xlabel('irradiance ramp (W m$^{-2}$ s$^{-1}$)'); ax.set_ylabel('η (%)'); ax.set_title('uniform ramps', loc='left')
    ax.set_ylim(99.0, 99.9); ax.legend(fontsize=5.2, loc='lower left', ncol=2, columnspacing=0.6, handlelength=1.4)
    ax = fig.add_subplot(gs[0, 3]); lab(ax, 'd', -0.45, 1.08)
    tm = ['P&O', 'IncCond', 'QL-MPPT', 'PSO', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'ACS-IC', 'Scan-IC', 'TD3-IC', 'TD3-direct']
    for i, m in enumerate(tm):
        g, l = X['timing'][m]['us_global'], X['timing'][m]['us_local']
        ax.barh(i + 0.18, max(g, 1e-3), 0.34, color=COL[m]); ax.barh(i - 0.18, l, 0.34, color=COL[m], alpha=0.45)
    ax.set_yticks(range(len(tm))); ax.set_yticklabels(tm, fontsize=5.8); ax.set_xscale('log'); ax.set_xlim(0.5, 100)
    ax.set_xlabel('μs per controller call'); ax.grid(axis='y', visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=INK2), plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.45)],
              labels=['global step', 'local step'], fontsize=5.4, loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=2)
    ax.set_title('computation (Python)', loc='left')
    topo = ['2s1p', '2s3p', '3s1p', '4s1p']; tl = ['2s1p\n(6)', '2s3p\n(3×6)', '3s1p\n(9)', '4s1p\n(12)']
    tmeth = ['PSO', 'GWO-P&O', 'SA-IC', 'LL-2S', 'ACS-IC', 'TD3-IC']

    def tv(m, t, k):
        return X['stat'][m][k][0] if t == '2s1p' and isinstance(X['stat'][m][k], list) else (X['stat'][m][k] if t == '2s1p' else X['topo'][t][m][k])
    for j, (k, yl, tt, yr) in enumerate((('eta', 'η$_{track}$ (%)', 'scalability: η$_{track}$', (85, 100)),
                                         ('succ', 'success rate (%)', 'success', (50, 100)),
                                         ('evals', 'samples per search', 'search cost', (0, 62)))):
        ax = fig.add_subplot(gs[1, j]); lab(ax, 'efg'[j], -0.3, 1.08)
        for m in tmeth:
            ax.plot(range(4), [tv(m, t, k) for t in topo], marker=MK[m], color=COL[m], ms=3.2, label=m,
                    lw=1.4 if m in ('TD3-IC', 'ACS-IC') else 0.9)
        ax.set_xticks(range(4)); ax.set_xticklabels(tl, fontsize=5.8); ax.set_ylim(*yr); ax.set_ylabel(yl); ax.set_title(tt, loc='left')
    ax.legend(fontsize=5.4, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    save(fig, 'Fig5.png')


# =====================================================================  Fig. 6  battery / ESS integration
SEAS = ['spring', 'summer', 'autumn', 'winter']
RISE = {'spring': 6.0, 'summer': 5.5, 'autumn': 6.5, 'winter': 7.5}


def soc_trace(s, m):
    """Daylight SOC samples (every 300 s from sunrise); night segments joined linearly."""
    t, y = [], []
    for d, seg in enumerate(E['season'][s][m]['SOC']):
        t += list(24 * d + RISE[s] + np.arange(len(seg)) * 300 / 3600); y += seg
    return np.array(t), np.array(y)
SM = ['P&O', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'PSO', 'ACS-IC', 'TD3-direct', 'TD3-IC', 'TD3-IC-H']


def fig6():
    fig = plt.figure(figsize=(W, 7.4))
    gs = GridSpec(3, 3, figure=fig, hspace=0.62, wspace=0.42)
    # (a) daily available PV energy per season vs daily load
    ax = fig.add_subplot(gs[0, 0:2]); lab(ax, 'a', -0.08)
    scol = {'spring': '#1baf7a', 'summer': '#e34948', 'autumn': '#eda100', 'winter': '#2a78d6'}
    load_day = E['season']['spring']['TD3-IC']['E_load'] / 7
    for i, s in enumerate(SEAS):
        days = E['season'][s]['TD3-IC']['days']
        xs = np.arange(7) + i * 8
        ax.bar(xs, [d['E_avail'] / 1000 for d in days], 0.8, color=scol[s], alpha=0.85)
        ax.bar(xs, [(d['E_avail'] - E['season'][s]['P&O']['days'][j]['E_harv']) / 1000 for j, d in enumerate(days)], 0.8,
               bottom=[E['season'][s]['P&O']['days'][j]['E_harv'] / 1000 for j in range(7)], color='white', hatch='//////',
               edgecolor=scol[s], lw=0)
        for x, d in zip(xs, days):
            ax.text(x, d['E_avail'] / 1000 + 0.08, d['type'][0].upper(), ha='center', fontsize=5.4, color=INK2)
        ax.text(i * 8 + 3, 3.75, s, ha='center', fontsize=6.8, color=scol[s], fontweight='bold')
    ax.axhline(load_day / 1000, color=INK, lw=0.8, ls='--'); ax.text(31.2, load_day / 1000 + 0.07, 'daily load', fontsize=6, ha='right')
    ax.set_xticks([]); ax.set_ylim(0, 4.0); ax.set_ylabel('PV energy (kWh day$^{-1}$)'); ax.grid(axis='x', visible=False)
    ax.set_title('available GMPP energy per day (hatched: share lost by P&O)', loc='left')
    # (b) harvesting efficiency per season
    ax = fig.add_subplot(gs[0, 2]); lab(ax, 'b', -0.3)
    for i, m in enumerate(SM):
        y = [100 * E['season'][s][m]['E_harv'] / E['season'][s][m]['E_avail'] for s in SEAS]
        ax.plot(range(4), y, marker=MK[m], color=COL[m], ms=3.2, lw=1.4 if m in ('TD3-IC', 'ACS-IC') else 0.8,
                ls='--' if m.endswith('-H') else '-', mfc='white' if m.endswith('-H') else COL[m], label=m)
    ax.set_xticks(range(4)); ax.set_xticklabels(SEAS, fontsize=6); ax.set_ylabel('weekly harvest / available (%)')
    ax.set_ylim(78, 100.5); ax.set_title('seasonal harvesting', loc='left')
    ax.legend(fontsize=5, loc='lower left', ncol=2, columnspacing=0.6, handlelength=1.4)
    # (c) unmet load reduction vs P&O
    ax = fig.add_subplot(gs[1, 0]); lab(ax, 'c', -0.3)
    cm = ['CS', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC']
    w = 0.16
    for i, m in enumerate(cm):
        y = [(E['season'][s]['P&O']['E_unmet'] - E['season'][s][m]['E_unmet']) / 1000 for s in SEAS]
        ax.bar(np.arange(4) + (i - 2) * w, y, w * 0.92, color=COL[m], label=m)
    ax.set_xticks(range(4)); ax.set_xticklabels(SEAS, fontsize=6); ax.set_ylabel('avoided unserved load (kWh)')
    ax.legend(fontsize=5.4, loc='upper left'); ax.set_title('load supply gain vs P&O', loc='left'); ax.grid(axis='x', visible=False)
    # (d) SOC trajectories winter
    ax = fig.add_subplot(gs[1, 1:3]); lab(ax, 'd', -0.08)
    for m, s_, ls in (('P&O', 'winter', '-'), ('PSO', 'winter', '-'), ('TD3-IC', 'winter', '-'), ('P&O', 'summer', ':'), ('TD3-IC', 'summer', ':')):
        t, soc = soc_trace(s_, m)
        ax.plot(t, 100 * soc, color=COL[m], lw=1.3 if m == 'TD3-IC' else 0.9, ls=ls, label='%s (%s)' % (m, s_))
    ax.axhline(10, color=INK2, lw=0.5, ls='--'); ax.axhline(95, color=INK2, lw=0.5, ls='--')
    ax.set_xlim(0, 168); ax.set_xticks(range(0, 169, 24)); ax.set_xlabel('time (h)'); ax.set_ylabel('SOC (%)'); ax.set_ylim(0, 100)
    ax.legend(fontsize=5.6, ncol=2, loc='upper right'); ax.set_title('battery state of charge, 4.8 kWh (night segments interpolated)', loc='left')
    # (e) SOC residence histogram
    ax = fig.add_subplot(gs[2, 0]); lab(ax, 'e', -0.3)
    edges = np.linspace(0, 100, 21); ctr = 0.5 * (edges[1:] + edges[:-1])
    for m, s, ls in (('P&O', 'winter', '-'), ('TD3-IC', 'winter', '-'), ('P&O', 'summer', ':'), ('TD3-IC', 'summer', ':')):
        h = np.array(E['season'][s][m]['soc_hist'])
        ax.step(ctr, h, where='mid', color=COL[m], ls=ls, lw=1.1, label='%s, %s' % (m, s))
    ax.set_xlabel('SOC bin (%)'); ax.set_ylabel('hours per week'); ax.set_xlim(0, 100)
    ax.legend(fontsize=5.4, loc='upper right'); ax.set_title('SOC residence', loc='left')
    # (f, g) ESS sizing
    caps = [2400, 4800, 7200, 9600]
    for j, s in enumerate(('summer', 'winter')):
        ax = fig.add_subplot(gs[2, 1 + j]); lab(ax, 'fg'[j], -0.3)
        for m in ['P&O', 'PSO', 'ACS-IC', 'TD3-IC']:
            d = E['ess'][s][m]
            ax.plot([c / 1000 for c in caps], [d[str(c)]['E_unmet'] / 1000 for c in caps], marker=MK[m], color=COL[m], ms=3.5,
                    lw=1.4 if m == 'TD3-IC' else 0.9, label=m)
            if s == 'summer':
                ax.plot([c / 1000 for c in caps], [d[str(c)]['E_curt'] / 1000 for c in caps], marker=MK[m], color=COL[m], ms=2.5,
                        lw=0.7, ls=':')
        ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('energy (kWh week$^{-1}$)')
        ax.set_title('ESS sizing, %s week' % s, loc='left')
        ax.text(0.97, 0.95, '— unserved load' + ('\n··· curtailed PV' if s == 'summer' else ''), transform=ax.transAxes,
                ha='right', va='top', fontsize=6, color=INK2)
        ax.set_xticks([2.4, 4.8, 7.2, 9.6]); ax.set_ylim(bottom=0)
        if j == 1:
            ax.legend(fontsize=5.6, loc='lower left')
    save(fig, 'Fig6.png')


# =====================================================================  SI figures
def figS_season_days():
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.6), sharey=True); axs = axs.ravel()
    plt.subplots_adjust(hspace=0.5, wspace=0.12)
    for i, s in enumerate(SEAS):
        ax = axs[i]
        for m in ['P&O', 'CS', 'PSO', 'ACS-IC', 'TD3-IC']:
            d = E['season'][s][m]['days']
            ax.plot(range(1, 8), [100 * x['E_harv'] / x['E_avail'] for x in d], marker=MK[m], color=COL[m], ms=3.3, label=m)
        ax.set_xticks(range(1, 8)); ax.set_xticklabels(['%d\n%s' % (k + 1, x['type'][:5]) for k, x in enumerate(E['season'][s]['TD3-IC']['days'])], fontsize=5.8)
        ax.set_title('(%s) %s week' % ('abcd'[i], s), loc='left'); ax.set_ylim(60, 101)
        if i % 2 == 0:
            ax.set_ylabel('daily harvest / available (%)')
    axs[1].legend(fontsize=6, loc='lower left')
    save(fig, 'FigS_season_days.png')


def figS_policymap_k4():
    pm = E['policymap']; Vp = np.array(pm['V'])
    cs = sorted([c for c in pm['cases'] if c['k'] == 4], key=lambda c: c['G2'])
    G2 = np.array([c['G2'] for c in cs]); Z = np.array([np.array(c['Pcurve']) / c['Pg'] for c in cs]).T
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.pcolormesh(G2, Vp, Z, cmap='Greys', vmin=0, vmax=1.15, shading='nearest', rasterized=True)
    for v, _ in cs[0]['scan']:
        ax.axhline(v, color='#2a78d6', lw=0.5, ls=':')
    rx = np.repeat(G2, [len(c['refine']) for c in cs]); ry = np.concatenate([[r[0] for r in c['refine']] for c in cs])
    ax.scatter(rx, ry, s=4, color=COL['TD3-IC'], lw=0, zorder=3); ax.plot(G2, [c['Vg'] for c in cs], color='#eda100', lw=1.2)
    ax.set_ylim(0, 75); ax.set_xlabel('shaded irradiance G$_2$ (W m$^{-2}$)'); ax.set_ylabel('PV voltage (V)'); ax.grid(False)
    ax.set_title('4 of 6 sub-strings unshaded', loc='left')
    save(fig, 'FigS_policymap_k4.png')


def figS_ess_throughput():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5)); plt.subplots_adjust(wspace=0.32)
    ax = axs[0]; w = 0.16
    for i, m in enumerate(['P&O', 'CS', 'PSO', 'ACS-IC', 'TD3-IC']):
        ax.bar(np.arange(4) + (i - 2) * w, [E['season'][s][m]['EFC'] for s in SEAS], w * 0.92, color=COL[m], label=m)
    ax.set_xticks(range(4)); ax.set_xticklabels(SEAS); ax.set_ylabel('equivalent full cycles per week'); ax.grid(axis='x', visible=False)
    ax.legend(fontsize=5.8, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.15)); ax.text(-0.13, 1.05, '(a)', transform=ax.transAxes, fontweight='bold')
    ax = axs[1]; caps = [2400, 4800, 7200, 9600]
    for s, ls in (('summer', '-'), ('winter', '--')):
        for m in ['P&O', 'TD3-IC']:
            ax.plot([c / 1000 for c in caps], [E['ess'][s][m][str(c)]['EFC'] for c in caps], marker=MK[m], color=COL[m], ls=ls, ms=3.5, label='%s, %s' % (m, s))
    ax.set_xlabel('battery capacity (kWh)'); ax.set_ylabel('equivalent full cycles per week'); ax.legend(fontsize=5.8)
    ax.set_xticks([2.4, 4.8, 7.2, 9.6]); ax.text(-0.13, 1.05, '(b)', transform=ax.transAxes, fontweight='bold')
    save(fig, 'FigS_ess_cycles.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, figS_season_days, figS_policymap_k4, figS_ess_throughput):
        f(); print('ok', f.__name__)
