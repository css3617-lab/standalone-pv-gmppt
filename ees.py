"""
Experiments added for the EES-style manuscript (revision 3). One result file per job in results/ees/.

    python ees.py sweep <param> <value> <seed_idx>   # parameter study, 200 patterns of one test seed
    python ees.py sweepn <param> <value>            # noise-sensitive sweeps at 1 % noise (seed 2024)
    python ees.py sweepdyn <param> <value>          # time-varying sequence of E2 for retrig / dead-band
    python ees.py traj                              # search trajectories on two patterns
    python ees.py policymap                         # TD3 refinement samples over a family of 2-level patterns
    python ees.py acsconv                           # ACS nest positions per iteration
    python ees.py seasontab <season> <day>          # PV tables of one representative day (float16 cache in WORK)
    python ees.py season <method> <season>          # 7-day operation of one season (resumable per day)

Parameters of `sweep`:  acs_n, acs_step, acs_iters (ACS-IC);  td3_k (TD3-IC, policy td3_k<k>.npz,
needs TD3_KRL=<k> in the environment);  retrig_acs, retrig_td3;  db (dead-band, TD3-IC);  vs (step gain, TD3-IC).
"""
import sys, os, json, time
import numpy as np
import ext
from ext import run, summary, pattern_set, SEEDS, make, WORK, E2_SEQ, E2_T, TS
import pvmodel as pm
from pvmodel import array_iv_table, table_stats, SCENARIOS, V_GRID, N_SUB, random_pattern, hill_power
from plant import BoostPlant, QuasiStaticPV, ocv
import mppt
from mppt import X_MIN, X_MAX, V_ARR_STC

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results', 'ees'); os.makedirs(RES, exist_ok=True)


def save(name, d):
    json.dump(d, open(os.path.join(RES, name), 'w'))


# ------------------------------------------------------------------ parameter study
def configure(param, value):
    """Return (method, td3_path, attribute dict) for one sweep point."""
    v = float(value)
    if param == 'acs_n':
        return 'ACS-IC', None, dict(n=int(v))
    if param == 'acs_step':
        return 'ACS-IC', None, dict(step_max=v)          # 0 = unbounded Levy flight
    if param == 'acs_iters':
        return 'ACS-IC', None, dict(iters=int(v))
    if param == 'td3_k':
        k = int(v)
        if k == 0:
            return 'Scan-IC', None, {}
        assert mppt.K_RL == k, 'set TD3_KRL=%d' % k
        return 'TD3-IC', ('td3_actor.npz' if k == 4 else 'td3_k%d.npz' % k), {}
    if param == 'retrig_acs':
        return 'ACS-IC', None, dict(retrig=v)
    if param == 'retrig_td3':
        return 'TD3-IC', None, dict(retrig=v)
    if param == 'db':
        return 'TD3-IC', None, dict(db=v)
    if param == 'vs':
        return 'TD3-IC', None, dict(vs_gain=v)
    raise ValueError(param)


def run_cfg(param, value, tables, pg, noise=0.002):
    m, td3p, attrs = configure(param, value)
    orig = ext.make

    def mk(name, seed, td3_path='td3_actor.npz'):
        c = orig(name, seed, td3p or td3_path)
        if name == 'ACS-IC' and 'n' in attrs:          # nest count must be set before the search starts
            c.n = attrs['n']
        for k, val in attrs.items():
            setattr(c, k, val)
        return c
    ext.make = mk
    try:
        return run(m, tables, pg, noise=noise, td3_path=td3p or 'td3_actor.npz')
    finally:
        ext.make = orig


def sweep(param, value, seed_idx):
    t0 = time.time(); seed = SEEDS[int(seed_idx)]
    tabs, pg, _ = pattern_set(seed)
    r = run_cfg(param, value, tabs, pg)
    save('sweep_%s_%s_%d.json' % (param, value, seed), dict(param=param, value=float(value), seed=seed, res=r))
    s = summary(r)
    print('SWEEP %s=%s seed %d eta %.4f ss %.4f succ %.3f settle %.2f evals %.1f (%.0fs)' %
          (param, value, seed, s['eta_track'], s['eta_ss'], s['success'], s['t_settle'], s['evals'], time.time() - t0), flush=True)


def sweepn(param, value):
    t0 = time.time()
    tabs, pg, _ = pattern_set(SEEDS[0])
    r = run_cfg(param, value, tabs, pg, noise=0.01)
    save('sweepn_%s_%s.json' % (param, value), dict(param=param, value=float(value), noise=0.01, res=r))
    s = summary(r)
    print('SWEEPN %s=%s eta %.4f succ %.3f evals %.1f (%.0fs)' % (param, value, s['eta_track'], s['success'], s['evals'], time.time() - t0), flush=True)


def sweepdyn(param, value):
    """E2 time-varying sequence (9.5 s) with the swept parameter; also 1 % noise."""
    m, td3p, attrs = configure(param, value)
    tabs = [array_iv_table(*SCENARIOS[n]) for _, n in E2_SEQ]
    gm = [table_stats(t)['Pg'] for t in tabs]
    out = {}
    for noise in (0.002, 0.01):
        pl = BoostPlant(tabs[0][None].copy(), rng=np.random.default_rng(123), rec_every=0, Ts=TS, dt=2e-5, noise=noise)
        c = make(m, 0, td3p or 'td3_actor.npz')
        for k, val in attrs.items():
            setattr(c, k, val)
        vr = c.start(ocv(0.6)); nT = int(round(E2_T / TS)); P = np.zeros(nT); PG = np.zeros(nT); j = 0
        for k in range(nT):
            t = k * TS
            while j + 1 < len(E2_SEQ) and t >= E2_SEQ[j + 1][0] - 1e-9:
                j += 1; pl.tables = tabs[j][None].copy()
            v, i, vbm, pavg = pl.step(np.array([vr])); P[k] = pavg[0]; PG[k] = gm[j]
            vr = c.step(v[0], i[0], vbm[0])
        out[str(noise)] = dict(eta=float(P.sum() / PG.sum()), searches=int(getattr(c, 'searches', 0)))
    save('sweepdyn_%s_%s.json' % (param, value), dict(param=param, value=float(value), res=out))
    print('SWEEPDYN %s=%s %s' % (param, value, {k: round(v['eta'], 4) for k, v in out.items()}), flush=True)


# ------------------------------------------------------------------ mechanism visualisation
def _trace_global(c, tab, noise=0.0, seed=0, steps=120):
    """Samples (V_ref, P) of the first global search on a quasi-static PV table, and the final reference."""
    env = QuasiStaticPV(tab, noise=noise, rng=np.random.default_rng(seed))
    vb = ocv(0.6); vr = c.start(vb); out = []; done = False
    for k in range(steps):
        glob = getattr(c, 'mode', 'local') == 'global'
        v, i, p = env.operate(vr, vb)
        if glob and not done:
            out.append((float(vr), float(p)))
        elif out:
            done = True
        vr = c.step(v, i, vb)
    return out, float(vr)


def traj():
    cases = {'PSC-3': SCENARIOS['PSC-3']}
    rng = np.random.default_rng(31)
    while True:          # a >=3-peak random pattern on which the scan alone misses the GMPP but TD3-IC finds it
        G, T, tab, st = random_pattern(rng)
        if len(st['peaks']) < 3:
            continue
        H = hill_power(tab)
        ok = {}
        for m in ('Scan-IC', 'TD3-IC'):
            _, vf = _trace_global(make(m, 0), tab)
            ok[m] = np.interp(vf, V_GRID, H) / st['Pg']
        if ok['Scan-IC'] < 0.97 and ok['TD3-IC'] >= 0.99:
            break
    out = {}
    for name, (Gs, Tc) in list(cases.items()) + [('random', (G.tolist(), T))]:
        tab = array_iv_table(np.asarray(Gs, float), Tc); st = table_stats(tab)
        d = dict(V=V_GRID[::10].tolist(), P=(V_GRID * tab)[::10].tolist(), Pg=st['Pg'], Vg=st['Vg'],
                 peaks=st['peaks'], methods={})
        for m in ('PSO', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'ACS-IC', 'Scan-IC', 'TD3-IC'):
            c = make(m, 0)
            s, vfin = _trace_global(c, tab)
            d['methods'][m] = dict(samples=s, v_final=vfin)
        out[name] = d
        print('TRAJ', name, {m: len(v['samples']) for m, v in d['methods'].items()}, flush=True)
    save('traj.json', out)


def policymap():
    """Two-level shading family: k sub-strings at 1000 W/m2, the rest at G2 (100-950), 25 C."""
    actor = ext.actor('td3_actor.npz')
    out = []
    for k in (2, 3, 4):
        for G2 in np.arange(100, 951, 25):
            G = np.array([1000.0] * k + [float(G2)] * (N_SUB - k))
            tab = array_iv_table(G, 25.0); st = table_stats(tab)
            c = mppt.TD3_IC(actor); s, _ = _trace_global(c, tab)
            out.append(dict(k=k, G2=float(G2), Vg=st['Vg'], Pg=st['Pg'], peaks=st['peaks'],
                            scan=s[:N_SUB], refine=s[N_SUB:N_SUB + mppt.K_RL],
                            Pcurve=(V_GRID * tab)[::25].tolist()))
    save('policymap.json', dict(V=V_GRID[::25].tolist(), cases=out))
    print('POLICYMAP', len(out), 'cases', flush=True)


def acsconv():
    """Nest positions of ACS-IC per iteration on PSC-3 and on the random 4-peak pattern of traj()."""
    from mppt import ACS_IC
    out = {}
    tab = array_iv_table(np.asarray(SCENARIOS['PSC-3'][0], float), SCENARIOS['PSC-3'][1])
    st = table_stats(tab)
    c = ACS_IC(seed=0); s, _ = _trace_global(c, tab)
    out['PSC-3'] = dict(samples=s, Vg=st['Vg'], Pg=st['Pg'])
    save('acsconv.json', out)
    print('ACSCONV', len(s), 'samples', flush=True)


# ------------------------------------------------------------------ four representative seasonal weeks
SEASONS = {
    'spring': dict(rise=6.0, set=19.0, gpk=950.0, tb=10.0, ta=10.0, p=(0.40, 0.30, 0.15, 0.15), sh=1.0),
    'summer': dict(rise=5.5, set=19.5, gpk=1000.0, tb=22.0, ta=9.0, p=(0.30, 0.30, 0.25, 0.15), sh=0.8),
    'autumn': dict(rise=6.5, set=18.0, gpk=850.0, tb=10.0, ta=9.0, p=(0.50, 0.30, 0.10, 0.10), sh=1.1),
    'winter': dict(rise=7.5, set=17.5, gpk=650.0, tb=-3.0, ta=7.0, p=(0.50, 0.25, 0.20, 0.05), sh=1.4),
}
TYPES = ('clear', 'partly', 'overcast', 'broken')
SEED0 = {'spring': 500, 'summer': 600, 'autumn': 700, 'winter': 800}


def season_types(season):
    rng = np.random.default_rng(SEED0[season])
    return [TYPES[k] for k in rng.choice(4, 7, p=SEASONS[season]['p'])]


def season_day(season, d):
    S = SEASONS[season]; typ = season_types(season)[d]
    t = np.arange(S['rise'] * 3600, S['set'] * 3600, ext.TAB_DT); h = t / 3600.0
    L = S['set'] - S['rise']
    clear = np.clip(np.sin(np.pi * (h - S['rise']) / L), 0, None) ** 1.3 * S['gpk']
    rng = np.random.default_rng(SEED0[season] + 10 + d)
    k_t = np.ones_like(h)

    def events(n, dmin, dmax, tmin, tmax):
        for _ in range(n):
            c0 = rng.uniform(S['rise'] + 1, S['set'] - 1); dur = rng.uniform(dmin, dmax) / 60.0
            m = (h >= c0) & (h < c0 + dur)
            k_t[m] = np.minimum(k_t[m], rng.uniform(tmin, tmax))
    if typ == 'partly':
        events(10, 3, 15, 0.3, 0.7)
    elif typ == 'overcast':
        k_t[:] = 0.30 + 0.06 * np.sin(2 * np.pi * h / 2.3 + d)
    elif typ == 'broken':
        state, k = 1, 0
        while k < len(h):
            dur = int(rng.uniform(60, 360) / ext.TAB_DT)
            if state == 0:
                k_t[k:k + dur] = rng.uniform(0.25, 0.5)
            k += dur; state = 1 - state
    Gsun = clear * k_t
    beam = 0.85 * np.clip((k_t - 0.25) / 0.75, 0, 1)
    G = np.repeat(Gsun[:, None], N_SUB, 1)
    sh = rng.uniform(-0.3, 0.3); f = S['sh']
    m0, m1 = S['rise'] + 1.0 + sh, S['rise'] + 1.0 + 3.0 * f + sh       # morning shadow (longer in winter)
    a0, a1 = S['set'] - 1.0 - 2.5 * f + sh, S['set'] - 1.0 + sh       # afternoon shadow
    for k in range(len(h)):
        if m0 <= h[k] < m1:
            pos = (h[k] - m0) / (m1 - m0) * 4.0
            for j in range(N_SUB):
                G[k, j] *= 1 - 0.8 * beam[k] * np.clip(pos - (N_SUB - 1 - j), 0, 1)
        if a0 <= h[k] < a1:
            pos = (h[k] - a0) / (a1 - a0) * 3.0
            for j in range(N_SUB):
                G[k, j] *= 1 - 0.7 * beam[k] * np.clip(pos - j, 0, 1)
    amp = S['ta'] if typ in ('clear', 'partly', 'broken') else 0.4 * S['ta']
    Tamb = S['tb'] + amp * np.clip(np.sin(np.pi * (h - S['rise'] - 2) / (L - 1)), 0, None)
    Tc = Tamb + 25.0 / 800.0 * Gsun
    return t, G, Tc, typ


def seasontab(season, d):
    d = int(d); t0 = time.time()
    t, G, Tc, typ = season_day(season, d)
    tabs = np.stack([array_iv_table(G[k], Tc[k]) for k in range(len(t))])
    pg = np.array([table_stats(tb)['Pg'] for tb in tabs])
    os.makedirs(os.path.join(WORK, 'season'), exist_ok=True)
    np.save(os.path.join(WORK, 'season', 'tab_%s_%d.npy' % (season, d)), tabs.astype(np.float16))
    np.save(os.path.join(WORK, 'season', 'pg_%s_%d.npy' % (season, d)), pg)
    save('season_profile_%s_%d.json' % (season, d), dict(t=t.tolist(), G_mean=G.mean(1).tolist(), pg=pg.tolist(),
                                                           type=typ, E_avail=float(pg.sum() * ext.TAB_DT / 3600)))
    print('SEASONTAB %s day %d (%s): %d tables, E_avail %.0f Wh (%.0fs)' %
          (season, d, typ, len(t), pg.sum() * ext.TAB_DT / 3600, time.time() - t0), flush=True)


def season(m, sname, cap='4800'):
    """7-day operation of one season. cap = usable battery energy (Wh) of the LFP ESS; 4800 Wh is the reference."""
    S = SEASONS[sname]; cap = float(cap)
    tag = '' if cap == 4800 else '_cap%d' % cap
    path = os.path.join(RES, 'season_%s_%s%s.json' % (sname, ext.fs(m), tag))
    out = json.load(open(path)) if os.path.exists(path) else dict(method=m, season=sname, cap=cap, days=[], soc=ext.SOC0)
    deadline = float(os.environ.get('DEADLINE', 1e18)); nsub = int(ext.TAB_DT / ext.DAY_TS)
    while len(out['days']) < 7:
        d = len(out['days'])
        if time.time() > deadline - 45:
            json.dump(out, open(path, 'w')); print('SEASON %s %s cap %d paused at day %d' % (m, sname, cap, d), flush=True); sys.exit(3)
        t0 = time.time()
        tabs = np.load(os.path.join(WORK, 'season', 'tab_%s_%d.npy' % (sname, d)))
        pg = np.load(os.path.join(WORK, 'season', 'pg_%s_%d.npy' % (sname, d)))
        t_tab = np.arange(S['rise'] * 3600, S['set'] * 3600, ext.TAB_DT)
        c = make(m, d)
        if hasattr(c, 'period'):
            c.period = ext.RESCAN
        env = QuasiStaticPV(tabs[0].astype(float), noise=0.002, rng=np.random.default_rng(20 + d))
        soc = out['soc']; vb = ocv(soc); vref = c.start(vb)
        acc_e = dict(h=0.0, unmet=0.0, curt=0.0, load=0.0, chg=0.0, dis=0.0, low=0.0, socdt=0.0, hrs=0.0,
                     ah_c=0.0, ah_d=0.0, pmax_c=0.0, pmax_d=0.0); smin = [soc]
        soc_hist = np.zeros(20)                     # hours spent in each 5 % SOC bin

        def bal(p_pv, p_load, dt_h):
            nonlocal soc
            p_use = min(p_pv, p_load) if soc >= ext.SOC_MAX else p_pv
            acc_e['curt'] += (p_pv - p_use) * dt_h
            net = p_use * 0.97 - p_load
            if net < 0 and soc <= ext.SOC_MIN:
                acc_e['unmet'] += -net * dt_h; net = 0.0
            if net > 0:
                acc_e['chg'] += net * dt_h; acc_e['pmax_c'] = max(acc_e['pmax_c'], net)
            else:
                acc_e['dis'] += -net * dt_h; acc_e['pmax_d'] = max(acc_e['pmax_d'], -net)
            vb_ = ocv(soc)
            acc_e['ah_c' if net > 0 else 'ah_d'] += abs(net) / vb_ * dt_h
            soc = float(np.clip(soc + net * dt_h / cap, 0.0, 1.0)); smin[0] = min(smin[0], soc)
            acc_e['load'] += p_load * dt_h
            acc_e['low'] += dt_h * (soc < 0.2); acc_e['socdt'] += soc * dt_h; acc_e['hrs'] += dt_h
            soc_hist[min(int(soc * 20), 19)] += dt_h
        SOC = np.zeros(len(t_tab)); Ppv = np.zeros(len(t_tab))
        for k in range(len(t_tab)):
            env.set_table(tabs[k].astype(float)); acc = 0.0
            for j in range(nsub):
                v, i, p = env.operate(vref, vb); acc += p
                vref = c.step(v, i, vb)
            pm_ = acc / nsub; acc_e['h'] += pm_ * ext.TAB_DT / 3600
            bal(pm_, float(ext.week_load(t_tab[k] / 3600.0)), ext.TAB_DT / 3600.0)
            vb = ocv(soc); SOC[k] = soc; Ppv[k] = pm_
        for tn in np.arange(S['set'] * 3600, (24 + S['rise']) * 3600, ext.NIGHT_DT):
            bal(0.0, float(ext.week_load(tn / 3600.0)), ext.NIGHT_DT / 3600.0)
        e_av = float(pg.sum() * ext.TAB_DT / 3600)
        out['days'].append(dict(day=d, type=season_types(sname)[d], E_avail=e_av, E_harv=acc_e['h'], eta=acc_e['h'] / e_av,
                                E_unmet=acc_e['unmet'], E_curt=acc_e['curt'], E_load=acc_e['load'], SOC_end=soc,
                                SOC_min=smin[0], searches=int(getattr(c, 'searches', 0)), SOC=SOC[::30].tolist(),
                                E_chg=acc_e['chg'], E_dis=acc_e['dis'], Ah_chg=acc_e['ah_c'], Ah_dis=acc_e['ah_d'],
                                P_chg_max=acc_e['pmax_c'], P_dis_max=acc_e['pmax_d'], h_low=acc_e['low'],
                                SOC_mean=acc_e['socdt'] / acc_e['hrs'], soc_hist=soc_hist.tolist()))
        out['soc'] = soc
        json.dump(out, open(path, 'w'))
        print('SEASON %-10s %s cap %d day %d %-8s E_av %.0f harv %.0f (%.4f) unmet %.0f SOC %.3f (%.0fs)' %
              (m, sname, cap, d, out['days'][-1]['type'], e_av, acc_e['h'], acc_e['h'] / e_av, acc_e['unmet'], soc,
               time.time() - t0), flush=True)


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    dict(sweep=sweep, sweepn=sweepn, sweepdyn=sweepdyn, traj=lambda: traj(), policymap=lambda: policymap(),
         acsconv=lambda: acsconv(), seasontab=seasontab, season=season)[cmd](*args)
