"""
Extended experiments (revision 2). Every job writes its own result file in results/ext/ so that
several workers can run in parallel.

    python ext.py stat <method> <seed_idx>        # 1000-pattern statistics for the added methods
    python ext.py noise <method> <sigma>          # sensor-noise sensitivity (seed-2024 set)
    python ext.py val <method> <sigma>            # validation set (seed 5, 100 patterns) for tuning
    python ext.py e2                              # time-varying shading, added methods
    python ext.py qltrain                         # tabular Q-learning MPPT training
    python ext.py topo <topology> <method>        # array scalability (3s1p, 4s1p, 2s3p)
    python ext.py timing                          # execution time per controller call
    python ext.py weektab <day>                   # 7-day weather: PV tables of one day (cached in WORK)
    python ext.py week <method>                   # 7-day standalone operation (resumable per day)
"""
import sys, os

TOPO = {'2s1p': {}, '3s1p': dict(PV_NMOD='3', BAT_NCELL='60'), '4s1p': dict(PV_NMOD='4', BAT_NCELL='60'),
        '2s3p': dict(PV_NPAR='3')}
if len(sys.argv) > 2 and sys.argv[1] == 'topo':
    os.environ.update(TOPO[sys.argv[2]])

import json, time
import numpy as np
import pvmodel as pm
from pvmodel import array_iv_table, table_stats, random_pattern, V_GRID, N_SUB, SCENARIOS
import plant
from plant import BoostPlant, QuasiStaticPV, ocv
from mppt import (PandO, IncCond, PSO, CuckooSearch, ACS_IC, TD3_IC, ScanIC, SweepPO, GWO_PO, TD3Direct, K_DIRECT,
                  SA_IC, LoadLine2S, QLearningMPPT)
from td3 import Actor

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results', 'ext'); os.makedirs(RES, exist_ok=True)
WORK = os.environ.get('WORK', os.path.join(os.path.expanduser('~'), 'work'))
SEEDS = [2024, 2025, 2026, 2027, 2028]
N_PAT, T_WIN = 200, 3.0
_ACT = {}


def actor(path, obs_dim=None):
    if path not in _ACT:
        full = path if os.path.isabs(path) else os.path.join(HERE, path)
        _ACT[path] = Actor.load(full, obs_dim=obs_dim) if obs_dim else Actor.load(full)
    return _ACT[path]


def make(name, seed, td3_path='td3_actor.npz'):
    if name == 'P&O': return PandO()
    if name == 'IncCond': return IncCond()
    if name == 'PSO': return PSO(seed=seed)
    if name == 'CS': return CuckooSearch(seed=seed)
    if name == 'GWO-P&O': return GWO_PO(seed=seed)
    if name == 'SA-IC': return SA_IC(seed=seed)
    if name == 'LL-2S': return LoadLine2S(seed=seed)
    if name == 'QL-MPPT': return QLearningMPPT(Q=np.load(os.path.join(HERE, 'ql_table.npy')), seed=seed)
    if name == 'Scan-IC': return ScanIC(seed=seed)
    if name in ('P&O-sweep', 'P&O-sweep-300'): return SweepPO(seed=seed)
    if name == 'ACS-IC': return ACS_IC(n=N_SUB, seed=seed)
    if name == 'ACS-IC-H':
        c = ACS_IC(n=N_SUB, seed=seed); c.local = 'ich'; c.robust = True; return c
    if name == 'TD3-IC': return TD3_IC(actor(td3_path), seed=seed)
    if name == 'TD3-IC-H':
        c = TD3_IC(actor(td3_path), seed=seed); c.local = 'ich'; c.robust = True; return c
    if name == 'TD3-direct': return TD3Direct(actor('td3_direct.npz', 3 + 3 * K_DIRECT), seed=seed)
    if name == 'DDPG-direct': return TD3Direct(actor('ddpg_direct.npz', 3 + 3 * K_DIRECT), seed=seed)
    raise ValueError(name)


def run(name, tables, pg, Ts=0.025, noise=0.002, T_win=T_WIN, td3_path='td3_actor.npz', dt=2e-5):
    """Cold start on every pattern (vectorised averaged plant); per-pattern metrics."""
    N = tables.shape[0]
    pl = BoostPlant(tables.copy(), rng=np.random.default_rng(123), rec_every=0, Ts=Ts, dt=dt, noise=noise)
    cs = [make(name, s, td3_path) for s in range(N)]
    vb = ocv(0.6)
    vr = np.array([c.start(vb) for c in cs])
    nT = int(round(T_win / Ts)); P = np.zeros((nT, N))
    for k in range(nT):
        v, i, vbm, pavg = pl.step(vr)
        P[k] = pavg
        vr = np.array([c.step(v[n], i[n], vbm[n]) for n, c in enumerate(cs)])
    nfin = max(1, int(round(0.5 / Ts)))
    out = []
    for n in range(N):
        p = P[:, n]; fin = p[-nfin:].mean()
        bad = np.where(np.abs(p - fin) > 0.03 * max(fin, 1.0))[0]
        out.append(dict(eta_track=float(p.mean() / pg[n]), eta_ss=float(fin / pg[n]),
                        t_settle=float((bad[-1] + 1) * Ts if len(bad) else 0.0),
                        evals=int(getattr(cs[n], 'evals', 0))))
    return out


def summary(r):
    a = lambda k: float(np.mean([x[k] for x in r]))
    return dict(eta_track=a('eta_track'), eta_ss=a('eta_ss'), success=float(np.mean([x['eta_ss'] >= 0.99 for x in r])),
                t_settle=a('t_settle'), evals=a('evals'))


def pattern_set(seed, n=N_PAT):
    rng = np.random.default_rng(seed)
    pats = [random_pattern(rng) for _ in range(n)]
    return np.stack([p[2] for p in pats]), np.array([p[3]['Pg'] for p in pats]), [len(p[3]['peaks']) for p in pats]


def save(fname, d):
    json.dump(d, open(os.path.join(RES, fname), 'w'))


def fs(m):
    return m.replace('&', 'n').replace('/', '_')


def report(tag, m, r, t0):
    s = summary(r)
    print('%s %-12s eta %.4f ss %.4f succ %.3f settle %.2f evals %.1f (%.0fs)' %
          (tag, m, s['eta_track'], s['eta_ss'], s['success'], s['t_settle'], s['evals'], time.time() - t0), flush=True)


# ------------------------------------------------------------------ statistics / noise / validation
def stat(m, seed_idx):
    seed = SEEDS[int(seed_idx)]; t0 = time.time()
    tabs, pg, npk = pattern_set(seed)
    r = run(m, tabs, pg)
    save('stat_%s_%d.json' % (fs(m), seed), dict(method=m, seed=seed, res=r)); report('STAT %d' % seed, m, r, t0)


def noise(m, sigma):
    t0 = time.time()
    tabs, pg, _ = pattern_set(SEEDS[0])
    r = run(m, tabs, pg, noise=float(sigma))
    save('noise_%s_%s.json' % (fs(m), sigma), dict(method=m, sigma=float(sigma), res=r)); report('NOISE %s' % sigma, m, r, t0)


def val(m, sigma):
    t0 = time.time()
    tabs, pg, _ = pattern_set(5, 100)
    r = run(m, tabs, pg, noise=float(sigma))
    save('val_%s_%s.json' % (fs(m), sigma), dict(method=m, sigma=float(sigma), res=summary(r))); report('VAL %s' % sigma, m, r, t0)


# ------------------------------------------------------------------ time-varying shading (same sequence as E2)
E2_SEQ = [(0.0, 'Uniform'), (1.5, 'PSC-1'), (3.5, 'PSC-3'), (5.5, 'PSC-2'), (7.5, 'PSC-4')]
E2_T, TS = 9.5, 0.025


def e2(methods=('SA-IC', 'LL-2S', 'QL-MPPT', 'DDPG-direct', 'ACS-IC-H', 'TD3-IC-H')):
    tabs = [array_iv_table(*SCENARIOS[n]) for _, n in E2_SEQ]
    gm = [table_stats(t)['Pg'] for t in tabs]
    out = {}
    for m in methods:
        pl = BoostPlant(tabs[0][None].copy(), rng=np.random.default_rng(123), rec_every=0, Ts=TS, dt=2e-5)
        c = make(m, 0); vb = ocv(0.6); vr = c.start(vb)
        nT = int(round(E2_T / TS)); P = np.zeros(nT); PG = np.zeros(nT); j = 0
        for k in range(nT):
            t = k * TS
            while j + 1 < len(E2_SEQ) and t >= E2_SEQ[j + 1][0] - 1e-9:
                j += 1; pl.tables = tabs[j][None].copy()
            v, i, vbm, pavg = pl.step(np.array([vr]))
            P[k] = pavg[0]; PG[k] = gm[j]
            vr = c.step(v[0], i[0], vbm[0])
        out[m] = dict(eta=float(P.sum() / PG.sum()), P=P.tolist(), searches=getattr(c, 'searches', 0))
        print('E2 %-12s %.4f' % (m, out[m]['eta']), flush=True)
    save('e2.json', out)


# ------------------------------------------------------------------ tabular Q-learning training
def qltrain(episodes=4000, steps=120, alpha=0.1, gamma=0.9, seed=11):
    from td3 import make_pool
    t0 = time.time()
    pool = make_pool(1500, 1001)          # same training pool as TD3 (seed 1)
    rng = np.random.default_rng(seed)
    c = QLearningMPPT(seed=seed)
    log = []
    for ep in range(episodes):
        tab, st, _ = pool[rng.integers(len(pool))]
        env = QuasiStaticPV(tab, noise=0.002, rng=rng)
        c.eps = max(0.02, 0.4 * (1 - ep / (0.7 * episodes)))
        c.x0 = rng.uniform(0.08, 1.0)                 # start anywhere in the voltage range
        vb = ocv(rng.uniform(0.15, 0.95)); vr = c.start(vb); acc = 0.0
        for k in range(steps):
            v, i, p = env.operate(vr, vb); acc += p
            vr = c.step(v, i, vb)
            if c.s_prev is not None:
                c.Q[c.s_prev, c.a_prev] += alpha * (c.r + gamma * c.Q[c.s].max() - c.Q[c.s_prev, c.a_prev])
        log.append(acc / steps / st['Pg'])
    np.save(os.path.join(HERE, 'ql_table.npy'), c.Q)
    save('qltrain.json', dict(curve=[float(np.mean(log[k:k + 100])) for k in range(0, episodes, 100)],
                              episodes=episodes, time=time.time() - t0))
    print('QL trained: last-100 mean efficiency %.4f (%.0fs)' % (np.mean(log[-100:]), time.time() - t0), flush=True)


# ------------------------------------------------------------------ array scalability
def topo(name, m):
    t0 = time.time()
    tabs, pg, npk = pattern_set(SEEDS[0])
    td3p = 'td3_actor.npz' if pm.N_MOD == 2 else 'td3_%s.npz' % name
    r = run(m, tabs, pg, td3_path=td3p)
    save('topo_%s_%s.json' % (name, fs(m)), dict(topo=name, method=m, res=r, npeaks=npk, P_stc=pm.P_ARR_STC))
    report('TOPO %s' % name, m, r, t0)


# ------------------------------------------------------------------ execution time per call
def timing(methods=('P&O', 'IncCond', 'QL-MPPT', 'PSO', 'CS', 'GWO-P&O', 'SA-IC', 'LL-2S', 'ACS-IC',
                    'ACS-IC-H', 'Scan-IC', 'TD3-IC', 'TD3-IC-H', 'TD3-direct', 'DDPG-direct')):
    tabs, pg, _ = pattern_set(SEEDS[0], 50)
    out = {}
    for m in methods:
        tg, ng, tl, nl, tot = 0.0, 0, 0.0, 0, 0.0
        for n in range(len(tabs)):
            c = make(m, n); env = QuasiStaticPV(tabs[n], noise=0.002, rng=np.random.default_rng(n))
            vb = ocv(0.6); vr = c.start(vb)
            for k in range(120):
                v, i, p = env.operate(vr, vb)
                glob = getattr(c, 'mode', 'local') == 'global'
                t1 = time.perf_counter(); vr = c.step(v, i, vb); dt_ = time.perf_counter() - t1
                if glob: tg += dt_; ng += 1
                else: tl += dt_; nl += 1
        out[m] = dict(us_global=1e6 * tg / max(ng, 1), us_local=1e6 * tl / max(nl, 1), n_global=ng / len(tabs),
                      ms_search=1e3 * tg / len(tabs))
        print('TIME %-12s global %.1f us/call (%.1f calls)  local %.1f us/call  search %.2f ms' %
              (m, out[m]['us_global'], out[m]['n_global'], out[m]['us_local'], out[m]['ms_search']), flush=True)
    save('timing.json', out)


# ------------------------------------------------------------------ 7-day standalone operation
WEEK = ['clear', 'partly', 'overcast', 'broken', 'clear', 'partly', 'mixed']
TAB_DT, DAY_TS, NIGHT_DT = 10.0, 0.1, 60.0
BAT_WH = 50.0 * 96.0          # two 25 Ah packs in parallel (4.8 kWh) for multi-day autonomy
SOC0, SOC_MAX, SOC_MIN = 0.60, 0.95, 0.10
RESCAN = 600


def week_weather(d):
    """Synthetic day d (0..6): times (s), per-sub-string irradiance (n, N_SUB), cell temperature, type."""
    typ = WEEK[d]
    t = np.arange(6 * 3600, 19 * 3600, TAB_DT); h = t / 3600.0
    clear = np.clip(np.sin(np.pi * (h - 6.0) / 13.0), 0, None) ** 1.3 * 1000.0
    rng = np.random.default_rng(100 + d)
    k_t = np.ones_like(h)                                  # cloud transmittance of the beam + diffuse
    def events(n, dmin, dmax, tmin, tmax):
        for _ in range(n):
            c0 = rng.uniform(7.0, 18.0); dur = rng.uniform(dmin, dmax) / 60.0
            m = (h >= c0) & (h < c0 + dur)
            k_t[m] = np.minimum(k_t[m], rng.uniform(tmin, tmax))
    if typ == 'partly':
        events(10, 3, 15, 0.3, 0.7)
    elif typ == 'overcast':
        k_t[:] = 0.30 + 0.06 * np.sin(2 * np.pi * h / 2.3 + d)
    elif typ == 'broken':                                  # two-state Markov clouds, 1-6 min dwell
        state, k = 1, 0
        while k < len(h):
            dur = int(rng.uniform(60, 360) / TAB_DT)
            if state == 0:
                k_t[k:k + dur] = rng.uniform(0.25, 0.5)
            k += dur; state = 1 - state
    elif typ == 'mixed':
        k_t[h < 11.0] = 0.35
        events(6, 3, 12, 0.3, 0.7)
    Gsun = clear * k_t
    beam = 0.85 * np.clip((k_t - 0.25) / 0.75, 0, 1)       # beam fraction: obstacle shadows fade under cloud
    G = np.repeat(Gsun[:, None], N_SUB, 1)
    sh = rng.uniform(-0.3, 0.3)                            # day-to-day shift of the obstacle shadows (h)
    for k in range(len(h)):
        if 7.0 + sh <= h[k] < 10.0 + sh:
            pos = (h[k] - 7.0 - sh) / 3.0 * 4.0
            for j in range(N_SUB):
                G[k, j] *= 1 - 0.8 * beam[k] * np.clip(pos - (N_SUB - 1 - j), 0, 1)
        if 15.0 + sh <= h[k] < 17.5 + sh:
            pos = (h[k] - 15.0 - sh) / 2.5 * 3.0
            for j in range(N_SUB):
                G[k, j] *= 1 - 0.7 * beam[k] * np.clip(pos - j, 0, 1)
    amp = 10.0 if typ in ('clear', 'partly', 'broken') else 4.0
    Tamb = 17 + amp * np.clip(np.sin(np.pi * (h - 8) / 12), 0, None)
    Tc = Tamb + 25.0 / 800.0 * Gsun
    return t, G, Tc, typ


def week_load(h):
    """24-h DC demand (W): base 35 W, morning +250 W, noon +150 W, evening +300 W (2.69 kWh/day)."""
    h = np.mod(h, 24.0)
    return 35.0 + 250 * ((h >= 7) & (h < 9)) + 150 * ((h >= 12) & (h < 13)) + 300 * ((h >= 18) & (h < 22))


def weektab(d):
    d = int(d); t0 = time.time()
    t, G, Tc, typ = week_weather(d)
    tabs = np.stack([array_iv_table(G[k], Tc[k]) for k in range(len(t))]).astype(np.float32)
    pg = np.array([table_stats(tb.astype(float))['Pg'] for tb in tabs])
    os.makedirs(os.path.join(WORK, 'week'), exist_ok=True)
    np.save(os.path.join(WORK, 'week', 'tab_%d.npy' % d), tabs)
    np.save(os.path.join(WORK, 'week', 'pg_%d.npy' % d), pg)
    save('week_profile_%d.json' % d, dict(t=t.tolist(), G_mean=G.mean(1).tolist(), G_min=G.min(1).tolist(), pg=pg.tolist(),
                                          type=typ, E_avail=float(pg.sum() * TAB_DT / 3600)))
    print('WEEKTAB day %d (%s): %d tables, E_avail %.0f Wh (%.0fs)' % (d, typ, len(t), pg.sum() * TAB_DT / 3600,
                                                                      time.time() - t0), flush=True)


def week(m, tag='r1'):
    """Resumable: state after each day is stored in results/ext/weekB_<m>.json. Exit code 3 = unfinished.
    A different tag restarts the run (used after retraining a controller)."""
    path = os.path.join(RES, 'weekB_%s.json' % fs(m))
    out = json.load(open(path)) if os.path.exists(path) else {}
    if out.get('tag', 'r1') != tag or not out:
        out = dict(method=m, days=[], soc=SOC0, tag=tag)
    deadline = float(os.environ.get('DEADLINE', 1e18))
    nsub = int(TAB_DT / DAY_TS)
    while len(out['days']) < len(WEEK):
        d = len(out['days'])
        if time.time() > deadline - 40:
            json.dump(out, open(path, 'w')); print('WEEK %s paused at day %d' % (m, d), flush=True); sys.exit(3)
        t0 = time.time()
        tabs = np.load(os.path.join(WORK, 'week', 'tab_%d.npy' % d))
        pg = np.load(os.path.join(WORK, 'week', 'pg_%d.npy' % d))
        t_tab = np.arange(6 * 3600, 19 * 3600, TAB_DT)
        c = make(m, d)
        if hasattr(c, 'period'):
            c.period = RESCAN
        env = QuasiStaticPV(tabs[0].astype(float), noise=0.002, rng=np.random.default_rng(10 + d))
        soc = out['soc']; vb = ocv(soc); vref = c.start(vb)
        e_h = e_unmet = e_curt = e_load = 0.0; soc_min = soc
        Ppv = np.zeros(len(t_tab)); SOC = np.zeros(len(t_tab))
        def bal(p_pv, p_load, dt_h):
            nonlocal soc, e_unmet, e_curt, e_load, soc_min
            p_use = min(p_pv, p_load) if soc >= SOC_MAX else p_pv
            e_curt += (p_pv - p_use) * dt_h
            net = p_use * 0.97 - p_load
            if net < 0 and soc <= SOC_MIN:                 # battery empty: load shedding
                e_unmet += -net * dt_h; net = 0.0
            soc = float(np.clip(soc + net * dt_h / BAT_WH, 0.0, 1.0)); soc_min = min(soc_min, soc)
            e_load += p_load * dt_h
        for k in range(len(t_tab)):
            env.set_table(tabs[k].astype(float))
            acc = 0.0
            for j in range(nsub):
                v, i, p = env.operate(vref, vb); acc += p
                vref = c.step(v, i, vb)
            p_mppt = acc / nsub; e_h += p_mppt * TAB_DT / 3600
            bal(p_mppt, float(week_load(t_tab[k] / 3600.0)), TAB_DT / 3600.0)
            vb = ocv(soc); Ppv[k] = p_mppt; SOC[k] = soc
        for tn in np.arange(19 * 3600, 30 * 3600, NIGHT_DT):  # night until 06:00 of the next day
            bal(0.0, float(week_load(tn / 3600.0)), NIGHT_DT / 3600.0)
        e_av = float(pg.sum() * TAB_DT / 3600)
        out['days'].append(dict(day=d, type=WEEK[d], E_avail=e_av, E_harv=e_h, eta=e_h / e_av, E_unmet=e_unmet,
                                E_curt=e_curt, E_load=e_load, SOC_end=soc, SOC_min=soc_min,
                                searches=getattr(c, 'searches', 0), Ppv=Ppv[::6].tolist(), SOC=SOC[::6].tolist()))
        out['soc'] = soc
        json.dump(out, open(path, 'w'))
        print('WEEK %-12s day %d %-8s E_av %.0f harv %.0f (%.4f) unmet %.0f curt %.0f SOC %.3f (%.0fs)' %
              (m, d, WEEK[d], e_av, e_h, e_h / e_av, e_unmet, e_curt, soc, time.time() - t0), flush=True)


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    dict(stat=stat, noise=noise, val=val, e2=lambda: e2(), qltrain=lambda: qltrain(), topo=topo,
         timing=lambda: timing(), weektab=weektab, week=week)[cmd](*args)
