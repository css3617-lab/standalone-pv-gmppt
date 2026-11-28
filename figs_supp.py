"""Supplementary figures and tables (statistics with 95 % CI, ablation, sensitivity, switching validation).
python figs_supp.py"""
import os, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); FIG = os.path.join(HERE, 'figures')
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COL = {'P&O': '#2a78d6', 'PSO': '#1baf7a', 'CS': '#eda100', 'GWO-P&O': '#e87ba4', 'TD3-direct': '#008300',
       'ACS-IC': '#6250d6', 'TD3-IC': '#e34948', 'IncCond': '#eb6834', 'Scan-IC': '#52514e'}
MK = {'P&O': 'o', 'PSO': 's', 'CS': '^', 'GWO-P&O': 'v', 'TD3-direct': 'D', 'ACS-IC': 'P', 'TD3-IC': 'X'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
MAIN = ['P&O', 'IncCond', 'PSO', 'CS', 'GWO-P&O', 'TD3-direct', 'Scan-IC', 'ACS-IC', 'TD3-IC']
ABL = ['ACS-IC', 'ACS w/o phys-init', 'ACS w/o step bound', 'ACS w/o IncCond']
rng = np.random.default_rng(0)


def J(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


def pooled(st, m, key):
    return np.concatenate([[r[key] for r in st[m][s]] for s in sorted(st[m])]).astype(float)


def boot_ci(x, B=4000, f=np.mean):
    idx = rng.integers(0, len(x), (B, len(x)))
    v = f(x[idx], axis=1) if f is np.mean else np.array([f(x[i]) for i in idx])
    return np.percentile(v, [2.5, 97.5])


def sign_test_p(d):
    """two-sided exact sign test on paired differences (ties dropped)"""
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum()); n = n_pos + n_neg
    if n == 0: return 1.0
    k = min(n_pos, n_neg)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def tables():
    L = []
    st = J('stat.json')
    n_tot = sum(len(st['P&O'][s]) for s in st['P&O'])
    L.append('## Table S1. %d unseen shading patterns (5 test seeds × 200), mean [95 %% bootstrap CI]\n' % n_tot)
    L.append('| Method | η_track (%) | P_ss/GMPP (%) | success ≥ 99 % (%) | settling time (s) | search samples |')
    L.append('|---|---|---|---|---|---|')
    summ = {}
    for m in MAIN + ABL[1:]:
        if m not in st: continue
        e = pooled(st, m, 'eta_track'); s = pooled(st, m, 'eta_ss'); t = pooled(st, m, 't_settle'); ev = pooled(st, m, 'evals')
        sc = (s >= 0.99).astype(float)
        ce, cs_, cc = boot_ci(e), boot_ci(s), boot_ci(sc)
        summ[m] = dict(eta=e.mean(), ss=s.mean(), succ=sc.mean(), t=t.mean(), ev=ev.mean())
        L.append('| %s | %.2f [%.2f, %.2f] | %.2f [%.2f, %.2f] | %.1f [%.1f, %.1f] | %.2f | %.1f |' %
                 (m, 100 * e.mean(), 100 * ce[0], 100 * ce[1], 100 * s.mean(), 100 * cs_[0], 100 * cs_[1],
                  100 * sc.mean(), 100 * cc[0], 100 * cc[1], t.mean(), ev.mean()))
    L.append('')
    # paired comparisons
    L.append('## Table S2. Paired differences on the same %d patterns (proposed − baseline), paired bootstrap 95 %% CI\n' % n_tot)
    L.append('| Comparison | Δη_track (%p) [95 % CI] | Δsuccess (%p) [95 % CI] |')
    L.append('|---|---|---|')
    for a in ['TD3-IC', 'ACS-IC']:
        for b in ['PSO', 'CS', 'GWO-P&O', 'TD3-direct', 'Scan-IC', 'ACS-IC', 'TD3-IC']:
            if a == b or b not in st: continue
            if a == 'ACS-IC' and b in ('TD3-IC', 'Scan-IC', 'TD3-direct'): continue
            d = pooled(st, a, 'eta_track') - pooled(st, b, 'eta_track')
            ds = (pooled(st, a, 'eta_ss') >= 0.99).astype(float) - (pooled(st, b, 'eta_ss') >= 0.99).astype(float)
            c1, c2 = boot_ci(d), boot_ci(ds)
            L.append('| %s − %s | %+.2f [%+.2f, %+.2f] | %+.1f [%+.1f, %+.1f] |' %
                     (a, b, 100 * d.mean(), 100 * c1[0], 100 * c1[1], 100 * ds.mean(), 100 * c2[0], 100 * c2[1]))
    L.append('')
    # TD3 training seeds
    ts_ = J('td3seeds.json') or {}
    rows = {}
    rows['1'] = dict(success=np.mean([np.mean([r['eta_ss'] >= 0.99 for r in st['TD3-IC'][s]]) for s in st['TD3-IC']]),
                     eta=np.mean([np.mean([r['eta_track'] for r in st['TD3-IC'][s]]) for s in st['TD3-IC']]))
    for k, v in ts_.items():
        rows[k] = dict(success=np.mean([x['success'] for x in v.values()]), eta=np.mean([x['eta_track'] for x in v.values()]))
    L.append('## Table S3. TD3-IC trained with 5 different training seeds (each on the 1000 test patterns)\n')
    L.append('| training seed | η_track (%) | success (%) | offline hill test ≥ 0.99 (%) |\n|---|---|---|---|')
    for k in sorted(rows, key=int):
        tj = J('td3_seed%s_test.json' % k) or {}
        L.append('| %s | %.2f | %.1f | %.1f |' % (k, 100 * rows[k]['eta'], 100 * rows[k]['success'], 100 * tj.get('success', float('nan'))))
    sv = np.array([rows[k]['success'] for k in rows]); ev = np.array([rows[k]['eta'] for k in rows])
    L.append('| mean ± s.d. | %.2f ± %.2f | %.1f ± %.1f | |' % (100 * ev.mean(), 100 * ev.std(ddof=1), 100 * sv.mean(), 100 * sv.std(ddof=1)))
    L.append('')
    # sensitivity
    noise = J('sens_noise.json'); tsj = J('sens_ts.json')
    meths = ['P&O', 'PSO', 'CS', 'GWO-P&O', 'ACS-IC', 'TD3-IC', 'TD3-direct']
    seed0 = '2024'
    def base(m, k):
        r = st[m][seed0]
        return np.mean([x['eta_track'] for x in r]) if k == 'eta' else np.mean([x['eta_ss'] >= 0.99 for x in r])
    L.append('## Table S4. Measurement-noise sensitivity (seed-2024 set, 200 patterns): η_track (%) / success (%)\n')
    L.append('| Method | σ = 0 | σ = 0.2 % | σ = 0.5 % | σ = 1.0 % |\n|---|---|---|---|---|')
    for m in meths:
        cells = []
        for sg in ['0.0', 'base', '0.005', '0.01']:
            if sg == 'base':
                cells.append('%.1f / %.1f' % (100 * base(m, 'eta'), 100 * base(m, 'succ')))
            else:
                r = noise[m][sg]; cells.append('%.1f / %.1f' % (100 * np.mean([x['eta_track'] for x in r]), 100 * np.mean([x['eta_ss'] >= 0.99 for x in r])))
        L.append('| %s | %s |' % (m, ' | '.join(cells)))
    L.append('')
    L.append('## Table S5. Sampling-period sensitivity (3-s window): η_track (%) / success (%) / settling (s)\n')
    L.append('| Method | T_s = 10 ms | T_s = 25 ms | T_s = 50 ms |\n|---|---|---|---|')
    for m in meths:
        cells = []
        for T in ['0.01', 'base', '0.05']:
            r = st[m][seed0] if T == 'base' else tsj[m][T]
            cells.append('%.1f / %.1f / %.2f' % (100 * np.mean([x['eta_track'] for x in r]), 100 * np.mean([x['eta_ss'] >= 0.99 for x in r]),
                                                 np.mean([x['t_settle'] for x in r])))
        L.append('| %s | %s |' % (m, ' | '.join(cells)))
    L.append('')
    p2 = J('sens_2s2p.json')
    if p2:
        npk = np.array(p2['_npeaks'])
        L.append('## Table S6. Unseen topology: 2s2p array (996 W, 200 patterns, no retraining)\n')
        L.append('| Method | η_track (%) | P_ss/GMPP (%) | success (%) | settling (s) |\n|---|---|---|---|---|')
        for m in meths:
            r = p2[m]
            L.append('| %s | %.2f | %.2f | %.1f | %.2f |' % (m, 100 * np.mean([x['eta_track'] for x in r]), 100 * np.mean([x['eta_ss'] for x in r]),
                                                       100 * np.mean([x['eta_ss'] >= 0.99 for x in r]), np.mean([x['t_settle'] for x in r])))
        L.append('\npeaks per pattern: ' + ', '.join('%d: %d' % (k, (npk == k).sum()) for k in sorted(set(npk))) + '\n')
    rp = J('ramp.json')
    if rp:
        L.append('## Table S7. EN 50530-type irradiance ramps (uniform, 300 ↔ 1000 W/m², quasi-static, T_s = 25 ms): dynamic MPPT efficiency (%)\n')
        ms = list(next(iter(rp.values())).keys())
        L.append('| slope (W/m²/s) | ' + ' | '.join(ms) + ' |\n|---|' + '---|' * len(ms))
        for s_, v in rp.items():
            L.append('| %s | %s |' % (s_, ' | '.join('%.2f' % (100 * v[m]) for m in ms)))
        L.append('')
    e2 = J('e2.json'); e4 = J('e4.json')
    if e2 and e4:
        L.append('## Table S8. Time-varying shading (E2) and one-day operation (E4) incl. added baselines\n')
        L.append('| Method | E2 tracking efficiency (%) | E4 harvested (Wh) | E4 daily η (%) | SOC at 19:00 (%) |\n|---|---|---|---|---|')
        for m in ['P&O', 'IncCond', 'PSO', 'CS', 'GWO-P&O', 'TD3-direct', 'ACS-IC', 'TD3-IC']:
            if m in e2['eta'] and m in e4:
                L.append('| %s | %.2f | %.0f | %.2f | %.1f |' % (m, 100 * e2['eta'][m], e4[m]['E_harv'], 100 * e4[m]['eta'], 100 * e4[m]['SOC_end']))
        L.append('\nE4 available energy: %.0f Wh\n' % e4['TD3-IC']['E_avail'])
    sw = J('switch.json'); des = J('design.json')
    if sw and des:
        m_ = sw['metrics']
        L.append('## Table S9. Design values and averaged-model validation\n')
        L.append('| Quantity | Value |\n|---|---|')
        for k, lab, f in [('D_mpp', 'duty at MPP (60 V → %.1f V)' % des['V_bat_nom'], '%.3f'), ('delta_iL_pp', 'inductor ripple ΔI_L (A pp)', '%.2f'),
                          ('delta_iL_pct', 'ΔI_L / I_mp (%)', '%.1f'), ('delta_vpv_pp', 'PV-voltage ripple (V pp)', '%.3f'),
                          ('switch_V_stress', 'switch/diode voltage stress (V)', '%.1f'), ('switch_I_peak', 'switch peak current, 70 °C / 1100 W/m² (A)', '%.1f'),
                          ('current_loop_bw_Hz', 'current-loop bandwidth (Hz)', '%.0f'), ('voltage_loop_bw_Hz', 'voltage-loop crossover (Hz)', '%.0f'),
                          ('res_freq_Hz', 'L–C_in resonance (Hz)', '%.0f')]:
            L.append('| %s | %s |' % (lab, f % des[k]))
        L.append('| switching model ΔI_L at 30 V (A pp) | %.2f |' % m_['diL_pp_sw'])
        L.append('| steady-state i_L: switching / averaged (A) | %.3f / %.3f |' % (m_['iL_mean_sw'], m_['iL_mean_avg']))
        L.append('| RMS error of v_pv, cycle-averaged switching vs averaged (V) | %.3f |' % m_['v_rms_err'])
        L.append('| 2 %% settling after 50 → 30 V step: switching / averaged (ms) | %.1f / %.1f |' % (1e3 * m_['settle_sw'], 1e3 * m_['settle_avg']))
    open(os.path.join(RES, 'tables_supp.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))
    return summ


def fig_switch():
    sw = J('switch.json')
    if not sw: return
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7))
    for ax, key, lab in [(axs[0], 'v', 'v$_{pv}$ (V)'), (axs[1], 'iL', 'i$_L$ (A)')]:
        ax.plot(1e3 * np.array(sw['switch']['t']), sw['switch'][key], color='#86b6ef', lw=0.6, label='switching (20 kHz)')
        ax.plot(1e3 * np.array(sw['avg']['t']), sw['avg'][key], color=INK, lw=1.2, label='averaged model')
        ax.set_xlim(15, 35); ax.set_xlabel('time (ms)'); ax.set_ylabel(lab)
    axs[0].legend(loc='upper right', fontsize=7.5)
    axs[0].set_title('(a) PV voltage, V$_{ref}$ step 50 → 30 V', fontsize=8.5, loc='left')
    axs[1].set_title('(b) inductor current', fontsize=8.5, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'figS5_switching_validation.png')); plt.close(fig)


def fig_sens():
    st = J('stat.json'); noise = J('sens_noise.json'); tsj = J('sens_ts.json')
    meths = ['PSO', 'CS', 'GWO-P&O', 'TD3-direct', 'ACS-IC', 'TD3-IC']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    xs = [0, 0.2, 0.5, 1.0]
    for m in meths:
        y = []
        for sg in ['0.0', None, '0.005', '0.01']:
            r = st[m]['2024'] if sg is None else noise[m][sg]
            y.append(100 * np.mean([x['eta_ss'] >= 0.99 for x in r]))
        axs[0].plot(xs, y, marker=MK[m], color=COL[m], lw=1.6 if m in ('ACS-IC', 'TD3-IC') else 1.1, ms=5, label=m)
    axs[0].set_xlabel('measurement noise σ (%)'); axs[0].set_ylabel('success rate (%)'); axs[0].set_ylim(0, 100)
    axs[0].set_title('(a) success vs sensor noise', fontsize=8.5, loc='left')
    tx = [10, 25, 50]
    for m in meths:
        y = []
        for T in ['0.01', None, '0.05']:
            r = st[m]['2024'] if T is None else tsj[m][T]
            y.append(100 * np.mean([x['eta_track'] for x in r]))
        axs[1].plot(tx, y, marker=MK[m], color=COL[m], lw=1.6 if m in ('ACS-IC', 'TD3-IC') else 1.1, ms=5, label=m)
    axs[1].set_xlabel('MPPT sampling period T$_s$ (ms)'); axs[1].set_ylabel('η$_{track}$ over 3 s (%)'); axs[1].set_xticks(tx)
    axs[1].set_title('(b) tracking efficiency vs T$_s$', fontsize=8.5, loc='left')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, 'figS6_sensitivity.png')); plt.close(fig)


def fig_stats(summ):
    """trade-off: tracking efficiency vs success, marker size ~ search samples, with 95 % CI bars"""
    st = J('stat.json')
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m in ['PSO', 'CS', 'GWO-P&O', 'TD3-direct', 'Scan-IC', 'ACS-IC', 'TD3-IC']:
        e = pooled(st, m, 'eta_track'); sc = (pooled(st, m, 'eta_ss') >= 0.99).astype(float)
        ce, cc = boot_ci(e), boot_ci(sc)
        x, y = 100 * e.mean(), 100 * sc.mean()
        ax.errorbar(x, y, xerr=[[x - 100 * ce[0]], [100 * ce[1] - x]], yerr=[[y - 100 * cc[0]], [100 * cc[1] - y]],
                    fmt='none', ecolor=COL.get(m, INK2), elinewidth=1, capsize=2)
        ax.scatter(x, y, s=18 + 3 * summ[m]['ev'], color=COL.get(m, INK2), edgecolor='white', linewidth=1.2, zorder=3)
        off = {'TD3-IC': (-8, -16), 'TD3-direct': (8, 6)}.get(m, (6, 5))
        ax.annotate('%s (%.0f samples)' % (m, summ[m]['ev']), (x, y), off, textcoords='offset points', fontsize=7.2, color=INK,
                    ha='right' if m == 'TD3-IC' else 'left')
    ax.set_xlabel('tracking efficiency η$_{track}$ over 3 s (%)'); ax.set_ylabel('success rate, P$_{ss}$ ≥ 99 % GMPP (%)')
    ax.set_title('Accuracy–speed trade-off on 1000 unseen patterns (95 % CI)', fontsize=8.5, loc='left')
    ax.set_xlim(85, 100); ax.set_ylim(80, 100)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'figS7_tradeoff.png')); plt.close(fig)


if __name__ == '__main__':
    s = tables(); fig_switch(); fig_sens(); fig_stats(s); print('supp figs done')
