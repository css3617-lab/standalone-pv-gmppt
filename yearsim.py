"""
Storage study on the representative year (post-processing of the PV power profiles of year.py).

    python yearsim.py validate      # 10-s replay of the four seasonal weeks of ees.py (must reproduce them)
    python yearsim.py grid          # PV x battery design grid, three EMS variants, two battery temperatures
    python yearsim.py               # both

Battery: 30-series LFP pack, OCV(SOC) of plant.py, power balance with 0.97 conversion efficiency,
SOC limits 10 % (load shedding) and 95 % (PV limited to the load) as in ees.py.
Ageing: semi-empirical LFP model of Schimpe et al., J. Electrochem. Soc. 165 (2018) A181 (Sony/Murata
US26650 cell, 3 Ah): calendar k_Cal(T,SOC) sqrt(t) + cycle terms in sqrt(Q_tot), sqrt(Q_ch) and Q_ch (high SOC),
evaluated with the rate-based (virtual time / throughput) formulation; the pack is scaled to 3-Ah cells.
Each monthly week is repeated until its start/end SOC are periodic, and scaled by 365/12/7 weeks.
"""
import os, sys, json, glob
import numpy as np
import ext
from plant import ocv
from year import month_params, ANCHOR

HERE = os.path.dirname(os.path.abspath(__file__))
YR = os.environ.get('YEAR_RES', os.path.join(HERE, 'results', 'year'))   # e.g. D:\\태양광\\JES_storage_study\\year
os.makedirs(YR, exist_ok=True)
METHODS = ('P&O', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC')
SOC_MIN, SOC_MAX0, ETA = 0.10, 0.95, 0.97
ETA_BAT = float(os.environ.get('ETA_BAT', 0.975))   # one-way battery efficiency (round trip 95 %); 1.0 = ees.py model
V_NOM = 96.0
WEEKS_PER_MONTH = 365.0 / 12 / 7

# ---------------- Schimpe et al. (2018) ageing model (capacity loss as a fraction of nominal capacity)
RG, F, TREF = 8.314, 96485.0, 298.15
K_CAL_REF, EA_CAL, ALPHA, K0, UA_REF = 3.694e-4, 20592.0, 0.384, 0.142, 0.123      # h^-0.5, J/mol, -, -, V
K_HI_REF, EA_HI = 1.456e-4, 32699.0                                                # Ah^-0.5
K_LO_REF, EA_LO, B_LO = 4.009e-4, 55546.0, 2.64                                    # Ah^-0.5, J/mol, h
K_HS_REF, EA_HS, B_HS, SOC_HS = 2.031e-6, 2.3e5, 7.8, 0.82                         # Ah^-1
C0 = 3.0                                                                           # Ah per cell (I_ref = 1C)
XA0, XA1 = 8.5e-3, 7.8e-1


def ua(soc):
    """Graphite open-circuit potential versus full-cell SOC (Safari et al., as given by Schimpe et al.)."""
    x = XA0 + soc * (XA1 - XA0)
    return (0.6379 + 0.5416 * np.exp(-305.5309 * x) + 0.044 * np.tanh(-(x - 0.1958) / 0.1088)
            - 0.1978 * np.tanh((x - 1.0571) / 0.0854) - 0.6875 * np.tanh((x + 0.0117) / 0.0529)
            - 0.0175 * np.tanh((x - 0.5692) / 0.0875))


def arr(ea, T, sign=-1.0):
    return np.exp(sign * ea / RG * (1.0 / T - 1.0 / TREF))


def k_cal(T, soc):
    return K_CAL_REF * arr(EA_CAL, T) * (np.exp(ALPHA * F / RG * (UA_REF - ua(soc)) / TREF) + K0)


def lifetime(A_cal, A_hi, A_lo, L, eol=0.2):
    """Years until the capacity loss reaches eol for a repeated annual profile (sqrt terms + linear term)."""
    b = np.sqrt(A_cal) + np.sqrt(A_hi) + np.sqrt(A_lo)
    s = np.where(L > 1e-15, (-b + np.sqrt(b * b + 4 * L * eol)) / (2 * np.maximum(L, 1e-15)), eol / b)
    return s * s


# ---------------- time base of one representative week
def week_series(m, P, step):
    """Daily PV profile (10 s, sunrise..sunset) -> list of (dt_h, pv, hour) arrays for 7 days incl. nights."""
    key, S = month_params(m)
    rise, sset = S['rise'], S['set']
    out = []
    for d in range(P.shape[0]):
        n = P.shape[1]; t = rise * 3600 + np.arange(n) * ext.TAB_DT
        if step > ext.TAB_DT:
            g = int(step / ext.TAB_DT); n2 = n // g
            pv = P[d, :n2 * g].reshape(n2, g).mean(1); tt = t[:n2 * g:g]
            ld = ext.week_load(t[:n2 * g] / 3600.0).reshape(n2, g).mean(1)
            if n2 * g < n:                                      # remainder
                pv = np.r_[pv, P[d, n2 * g:].mean()]; tt = np.r_[tt, t[n2 * g]]
                ld = np.r_[ld, ext.week_load(t[n2 * g:] / 3600.0).mean()]
                dts = np.r_[np.full(n2, step), (n - n2 * g) * ext.TAB_DT]
            else:
                dts = np.full(n2, step)
        else:
            pv, tt, ld, dts = P[d].astype(float), t, ext.week_load(t / 3600.0), np.full(n, ext.TAB_DT)
        tn = np.arange(sset * 3600, (24 + rise) * 3600, ext.NIGHT_DT)
        out.append((np.r_[dts, np.full(len(tn), ext.NIGHT_DT)] / 3600.0, np.r_[pv, np.zeros(len(tn))],
                    np.r_[tt, tn] / 3600.0, np.r_[ld, ext.week_load(tn / 3600.0)]))
    return out


def simulate(series, kpv, cap_wh, ems="base", T=298.15, soc0=0.6, iters=10, record=False, eta_b=None):
    """Vectorised over designs (kpv, cap_wh arrays). Returns weekly accumulators of the last (periodic) pass."""
    eta_b = ETA_BAT if eta_b is None else eta_b
    kpv = np.asarray(kpv, float); cap = np.asarray(cap_wh, float); D = kpv.shape
    socmax = 0.80 if ems == 'cap80' else SOC_MAX0
    cah = cap / V_NOM                                  # pack Ah (nominal)
    cell = C0 / cah                                    # pack Ah -> 3-Ah cell Ah
    soc = np.full(D, soc0)
    for it in range(iters):
        start = soc.copy()
        acc = {k: np.zeros(D) for k in ('harv', 'use', 'unmet', 'curt', 'load', 'chg', 'dis', 'ah_c', 'ah_d', 'low',
                                         'socdt', 'hrs', 'Acal', 'Ahi', 'Alo', 'Lhs', 'pmax_c', 'pmax_d')}
        hist = np.zeros(D + (20,)); trace = []
        for (dt, pv0, hh, ld0) in series:
            def_left = np.full(D, 0.6 * 1000.0) if ems == 'shift' else None   # Wh of deferrable load per day
            for j in range(len(dt)):
                h = dt[j]; pv = kpv * pv0[j]; L = np.full(D, ld0[j]); hr = hh[j] % 24.0
                if ems == 'shift':
                    if 18.0 <= hr < 22.0:
                        L = L - 150.0                                   # evening block minus deferrable part
                        rem_h = 22.0 - hr
                        run = np.minimum(def_left, def_left / max(rem_h, h) * h)   # spread the rest until 22:00
                        L = L + run / h; def_left = def_left - run
                    elif 8.0 <= hr < 18.0:
                        ok = (pv * ETA - L >= 300.0) & (def_left > 0)          # run directly on PV surplus
                        run = np.where(ok, np.minimum(300.0 * h, def_left), 0.0)
                        L = L + run / h; def_left = def_left - run
                acc['harv'] += pv * h; acc['load'] += L * h
                p_use = np.where(soc >= socmax, np.minimum(pv, L), pv)
                acc['curt'] += (pv - p_use) * h
                net = p_use * ETA - L
                shed = (net < 0) & (soc <= SOC_MIN)
                acc['unmet'] += np.where(shed, -net * h, 0.0); net = np.where(shed, 0.0, net)
                net = np.where(net > 0, net * eta_b, net / eta_b)      # power at the battery terminals
                vb = ocv(soc); i_pack = net / vb                       # A (+ charge)
                ch = net > 0
                acc['chg'] += np.where(ch, net * h, 0.0); acc['dis'] += np.where(ch, 0.0, -net * h)
                acc['ah_c'] += np.where(ch, i_pack * h, 0.0); acc['ah_d'] += np.where(ch, 0.0, -i_pack * h)
                acc['pmax_c'] = np.maximum(acc['pmax_c'], net); acc['pmax_d'] = np.maximum(acc['pmax_d'], -net)
                # ageing integrands (3-Ah cell): rate-based sqrt laws -> squares of stress factors
                dq = np.abs(i_pack) * h * cell; dqc = np.where(ch, dq, 0.0)
                ich = np.where(ch, i_pack * cell, 0.0)
                kc = k_cal(T, soc); acc['Acal'] += kc * kc * h
                khi = K_HI_REF * arr(EA_HI, T); acc['Ahi'] += khi * khi * dq
                klo = K_LO_REF * arr(EA_LO, T, +1.0) * np.exp(B_LO * (ich - C0) / C0); acc['Alo'] += klo * klo * dqc
                khs = K_HS_REF * arr(EA_HS, T, +1.0) * np.exp(B_HS * (ich - C0) / C0) * (soc > SOC_HS)
                acc['Lhs'] += khs * dqc
                soc = np.clip(soc + net * h / cap, 0.0, 1.0)
                acc['low'] += h * (soc < 0.2); acc['socdt'] += soc * h; acc['hrs'] += h
                idx = np.minimum((soc * 20).astype(int), 19)
                hist.reshape(-1, 20)[np.arange(soc.size), idx.ravel()] += h
                if record:
                    trace.append(soc.copy())
        if np.all(np.abs(soc - start) < 0.002):
            break
    acc['hist'] = hist; acc['soc_end'] = soc; acc['soc_start'] = start; acc['iters'] = it + 1
    if record:
        acc['trace'] = np.array(trace)
    return acc


def load_ppv(m, meth):
    return np.load(os.path.join(YR, 'ppv_m%02d_%s.npy' % (m, ext.fs(meth)))).astype(float)


def validate():
    """10-s replay of the anchor weeks with SOC0 = 0.6, single pass; compare with results/ees/season_*.json."""
    rows = []
    for m, sname in ANCHOR.items():
        for meth in METHODS:
            p = os.path.join(YR, 'ppv_m%02d_%s.npy' % (m, ext.fs(meth)))
            ref = os.path.join(HERE, 'results', 'ees', 'season_%s_%s.json' % (sname, ext.fs(meth)))
            if not (os.path.exists(p) and os.path.exists(ref)):
                continue
            P = load_ppv(m, meth); a = simulate(week_series(m, P, ext.TAB_DT), [1.0], [4800.0], iters=1, eta_b=1.0)
            r = json.load(open(ref))['days']
            rows.append(dict(month=m, method=meth, harv=float(a['harv'][0]), harv_ref=sum(x['E_harv'] for x in r),
                             unmet=float(a['unmet'][0]), unmet_ref=sum(x['E_unmet'] for x in r),
                             curt=float(a['curt'][0]), curt_ref=sum(x['E_curt'] for x in r)))
            print('VALID m%02d %-8s harv %.1f/%.1f unmet %.1f/%.1f curt %.1f/%.1f' % (
                m, meth, rows[-1]['harv'], rows[-1]['harv_ref'], rows[-1]['unmet'], rows[-1]['unmet_ref'],
                rows[-1]['curt'], rows[-1]['curt_ref']), flush=True)
    json.dump(rows, open(os.path.join(YR, 'validate.json'), 'w'), indent=1)


KPV = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
CAP = np.array([2.4, 3.6, 4.8, 7.2, 9.6, 12.0, 14.4, 19.2]) * 1000.0


def grid(step=60.0, methods=METHODS, name='grid.json'):
    G1, G2 = np.meshgrid(KPV, CAP, indexing='ij')
    out = dict(kpv=KPV.tolist(), cap=CAP.tolist(), pv_w=(498.0 * KPV).tolist(), res={})
    keys = ('harv', 'use', 'unmet', 'curt', 'load', 'chg', 'dis', 'ah_c', 'ah_d', 'low', 'socdt', 'hrs',
            'Acal', 'Ahi', 'Alo', 'Lhs')
    for meth in methods:
        for ems, T in (('base', 298.15), ('shift', 298.15), ('cap80', 298.15), ('base', 308.15)):
            tag = '%s|%s|%d' % (meth, ems, round(T - 273.15))
            ann = {k: np.zeros(G1.shape) for k in keys}; monthly = []; hist = np.zeros(G1.shape + (20,))
            pmax = np.zeros(G1.shape)
            for m in range(1, 13):
                P = load_ppv(m, meth)
                a = simulate(week_series(m, P, step), G1, G2, ems=ems, T=T)
                for k in keys:
                    if k in a:
                        ann[k] += WEEKS_PER_MONTH * a[k]
                hist += WEEKS_PER_MONTH * a['hist']; pmax = np.maximum(pmax, np.maximum(a['pmax_c'], a['pmax_d']))
                monthly.append({k: a[k].tolist() for k in ('harv', 'unmet', 'curt', 'load', 'dis')} |
                               dict(month=m, iters=a['iters'], soc_start=a['soc_start'].tolist()))
            life = lifetime(ann['Acal'], ann['Ahi'], ann['Alo'], ann['Lhs'])
            out['res'][tag] = {k: v.tolist() for k, v in ann.items()} | dict(
                life=life.tolist(), lpsp=(ann['unmet'] / ann['load']).tolist(), hist=hist.tolist(),
                pmax=pmax.tolist(), monthly=monthly,
                efc=(ann['dis'] / G2).tolist(),
                Qcal1=np.sqrt(ann['Acal']).tolist(), Qhi1=np.sqrt(ann['Ahi']).tolist(),
                Qlo1=np.sqrt(ann['Alo']).tolist(), Qhs1=ann['Lhs'].tolist())
            i, j = list(KPV).index(1.0), list(CAP).index(4800.0)
            print('GRID %-22s base design: harv %.0f kWh unmet %.0f kWh LPSP %.3f life %.1f y | (1.5x, 7.2 kWh) LPSP %.3f life %.1f'
                  % (tag, ann['harv'][i, j] / 1000, ann['unmet'][i, j] / 1000, ann['unmet'][i, j] / ann['load'][i, j], life[i, j],
                     (ann['unmet'] / ann['load'])[2, 3], life[2, 3]), flush=True)
    json.dump(out, open(os.path.join(YR, name), 'w'))


def traces():
    """SOC traces (60 s) of the reference designs for figures."""
    out = {}
    for meth in ('P&O', 'TD3-IC'):
        for m in (1, 7):
            P = load_ppv(m, meth)
            for kpv, cap in ((1.0, 4800.0), (1.5, 7200.0)):
                a = simulate(week_series(m, P, 60.0), [kpv], [cap], record=True)
                out['%s|m%02d|%g|%d' % (meth, m, kpv, cap)] = a['trace'][:, 0].tolist()
    json.dump(out, open(os.path.join(YR, 'traces.json'), 'w'))


def crf(r, n):
    n = np.maximum(n, 1e-6)
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def cost(r=0.05, c_pv=3.25, c_bat=466.0, horizon=20.0):
    """Least annualized PV+battery cost meeting an LPSP target, per tracker (grid.json -> cost.json)."""
    g = json.load(open(os.path.join(YR, 'grid.json')))
    kpv, cap = np.array(g['kpv']), np.array(g['cap'])
    K, C = np.meshgrid(kpv, cap, indexing='ij')
    out = {}
    cases = {'base': (c_pv, c_bat, 25), 'pv-50%': (0.5 * c_pv, c_bat, 25), 'pv+50%': (1.5 * c_pv, c_bat, 25),
             'bat-50%': (c_pv, 0.5 * c_bat, 25), 'bat+50%': (c_pv, 1.5 * c_bat, 25), '35C': (c_pv, c_bat, 35)}
    for meth in METHODS:
        out[meth] = {}
        for case, (cp, cb, T) in cases.items():
            r_ = g['res']['%s|base|%d' % (meth, T)]
            lpsp, life = np.array(r_['lpsp']), np.array(r_['life'])
            ann = crf(r, horizon) * cp * 498.0 * K + crf(r, np.minimum(life, horizon)) * cb * C / 1000.0
            for t in (0.10, 0.05, 0.02, 0.01):
                ok = lpsp <= t
                if not ok.any():
                    continue
                i, j = np.unravel_index(np.argmin(np.where(ok, ann, np.inf)), ann.shape)
                rec = dict(cost=float(ann[i, j]), kpv=float(K[i, j]), cap=float(C[i, j]), life=float(life[i, j]),
                           lpsp=float(lpsp[i, j]))
                if case == 'base':
                    out[meth]['%.2f' % t] = rec
                out[meth].setdefault('sens', {}).setdefault(case, {})['%.2f' % t] = rec
    json.dump(out, open(os.path.join(YR, 'cost.json'), 'w'), indent=1)
    for meth in METHODS:
        print('COST %-8s' % meth, {t: (round(v['cost']), v['kpv'], v['cap'] / 1000, round(v['life'], 1)) for t, v in out[meth].items() if t != 'sens'})


KPV_F = np.round(np.arange(1.0, 3.001, 0.1), 2)
CAP_F = np.round(np.arange(1.2, 19.21, 1.2), 2) * 1000.0


def finegrid(meth, step=60.0):
    """Fine PV x battery grid for EMS-B at 25 C (sizing and cost)."""
    G1, G2 = np.meshgrid(KPV_F, CAP_F, indexing='ij')
    keys = ('harv', 'unmet', 'curt', 'load', 'dis', 'Acal', 'Ahi', 'Alo', 'Lhs')
    ann = {k: np.zeros(G1.shape) for k in keys}
    for m in range(1, 13):
        a = simulate(week_series(m, load_ppv(m, meth), step), G1, G2)
        for k in keys:
            ann[k] += WEEKS_PER_MONTH * a[k]
    life = lifetime(ann['Acal'], ann['Ahi'], ann['Alo'], ann['Lhs'])
    out = dict(kpv=KPV_F.tolist(), cap=CAP_F.tolist(), lpsp=(ann['unmet'] / ann['load']).tolist(), life=life.tolist(),
               **{k: ann[k].tolist() for k in ('harv', 'unmet', 'curt', 'load', 'dis')})
    json.dump(out, open(os.path.join(YR, 'fine_%s.json' % ext.fs(meth)), 'w'))
    print('FINE', meth, 'done', flush=True)


def finecost(r=0.05, c_pv=3.25, c_bat=466.0, horizon=20.0):
    out = {}
    cases = {'base': (1, 1), 'pv-50%': (0.5, 1), 'pv+50%': (1.5, 1), 'bat-50%': (1, 0.5), 'bat+50%': (1, 1.5)}
    for meth in METHODS:
        g = json.load(open(os.path.join(YR, 'fine_%s.json' % ext.fs(meth))))
        K, C = np.meshgrid(np.array(g['kpv']), np.array(g['cap']), indexing='ij')
        lpsp, life = np.array(g['lpsp']), np.array(g['life'])
        out[meth] = {}
        for case, (fp, fb) in cases.items():
            ann = crf(r, horizon) * fp * c_pv * 498.0 * K + crf(r, np.minimum(life, horizon)) * fb * c_bat * C / 1000.0
            for t in (0.10, 0.05, 0.02, 0.01):
                ok = lpsp <= t
                if not ok.any():
                    continue
                i, j = np.unravel_index(np.argmin(np.where(ok, ann, np.inf)), ann.shape)
                out[meth].setdefault(case, {})['%.2f' % t] = dict(cost=float(ann[i, j]), kpv=float(K[i, j]), cap=float(C[i, j]),
                                                                    life=float(life[i, j]), lpsp=float(lpsp[i, j]))
        out[meth]['min_cap'] = {'%.2f' % t: [float(C[i][lpsp[i] <= t].min()) if (lpsp[i] <= t).any() else None for i in range(K.shape[0])]
                                for t in (0.10, 0.05, 0.02)}
        out[meth]['min_pv'] = {'%.2f' % t: [float(498 * K[:, j][lpsp[:, j] <= t].min()) if (lpsp[:, j] <= t).any() else None
                                            for j in range(K.shape[1])] for t in (0.10, 0.05, 0.02)}
    json.dump(out, open(os.path.join(YR, 'cost_fine.json'), 'w'), indent=1)
    for meth in METHODS:
        print('FINECOST %-8s' % meth, {t: (round(v['cost']), v['kpv'], v['cap'] / 1000, round(v['life'], 1)) for t, v in out[meth]['base'].items()})


if __name__ == '__main__':
    if abs(ua(0.5) - UA_REF) > 0.01:
        raise SystemExit('anode potential function inconsistent: Ua(0.5) = %.4f' % ua(0.5))
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd in ('validate', 'all'):
        validate()
    if cmd in ('grid', 'all'):
        grid()
    if cmd == 'gridpart':                 # python yearsim.py gridpart <method>
        grid(methods=(sys.argv[2],), name='grid_%s.json' % ext.fs(sys.argv[2]))
    if cmd == 'merge':
        out = None
        for meth in METHODS:
            g = json.load(open(os.path.join(YR, 'grid_%s.json' % ext.fs(meth))))
            out = g if out is None else (out['res'].update(g['res']) or out)
        json.dump(out, open(os.path.join(YR, 'grid.json'), 'w'))
    if cmd in ('traces', 'all'):
        traces()
    if cmd in ('cost', 'all'):
        cost()
    if cmd == 'fine':
        finegrid(sys.argv[2])
    if cmd == 'finecost':
        finecost()
