"""
Supplementary experiments requested for the Electrical Engineering (Springer) submission.

    python supplement.py stat <method> <seed_idx>    # 5 test seeds x 200 patterns (statistics, 95 % CI)
    python supplement.py td3seed <train_seed>        # TD3-IC trained with another seed, on all 5 test sets
    python supplement.py noise <method> <sigma>      # measurement-noise sensitivity (seed 2024 set)
    python supplement.py ts <method> <Ts>            # sampling-period sensitivity
    python supplement.py p2 <method>                 # 2s2p array (two parallel strings), unseen topology
    python supplement.py ramp                        # EN 50530-type irradiance ramps (uniform)
    python supplement.py switch                      # averaged vs 20 kHz switching model
    python supplement.py design                      # design calculations
"""
import sys, os, json, time
import numpy as np
import pvmodel as pm
from pvmodel import (array_iv_table, table_stats, random_pattern, V_GRID, N_SUB, SCENARIOS, GN, DS)
import plant
from plant import BoostPlant, QuasiStaticPV, ocv, L, RL, CIN, VF, KP_V, KI_V, RC, D_MIN, D_MAX
from mppt import (PandO, IncCond, PSO, CuckooSearch, ACS_IC, TD3_IC, ScanIC, GWO_PO, TD3Direct, K_DIRECT)
from td3 import Actor

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); os.makedirs(RES, exist_ok=True)
SEEDS = [2024, 2025, 2026, 2027, 2028]
N_PAT, T_WIN = 200, 3.0
ALL = ['P&O', 'IncCond', 'PSO', 'CS', 'GWO-P&O', 'TD3-direct', 'Scan-IC', 'ACS-IC', 'TD3-IC',
       'ACS w/o phys-init', 'ACS w/o step bound', 'ACS w/o IncCond']
_ACT = {}


def actor(path='td3_actor.npz', obs_dim=None):
    if path not in _ACT:
        _ACT[path] = Actor.load(os.path.join(HERE, path), obs_dim=obs_dim) if obs_dim else Actor.load(os.path.join(HERE, path))
    return _ACT[path]


def make(name, seed, td3_path='td3_actor.npz'):
    if name == 'P&O': return PandO()
    if name == 'IncCond': return IncCond()
    if name == 'PSO': return PSO(seed=seed)
    if name == 'CS': return CuckooSearch(seed=seed)
    if name == 'GWO-P&O': return GWO_PO(seed=seed)
    if name == 'Scan-IC': return ScanIC(seed=seed)
    if name == 'ACS-IC': return ACS_IC(seed=seed)
    if name == 'ACS w/o phys-init': return ACS_IC(seed=seed, init='linspace')
    if name == 'ACS w/o step bound': return ACS_IC(seed=seed, step_max=None)
    if name == 'ACS w/o IncCond':
        c = ACS_IC(seed=seed); c.local = 'hold'; return c
    if name == 'TD3-IC': return TD3_IC(actor(td3_path), seed=seed)
    if name == 'TD3-direct': return TD3Direct(actor('td3_direct.npz', 3 + 3 * K_DIRECT), seed=seed)
    raise ValueError(name)


def run(name, tables, pg, Ts=0.025, noise=0.002, T_win=T_WIN, td3_path='td3_actor.npz', dt=2e-5):
    """Cold start on every pattern (vectorised plant); returns per-pattern metrics."""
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


def pattern_set(seed, n=N_PAT):
    rng = np.random.default_rng(seed)
    pats = [random_pattern(rng) for _ in range(n)]
    return np.stack([p[2] for p in pats]), np.array([p[3]['Pg'] for p in pats]), [len(p[3]['peaks']) for p in pats]


def jload(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def jsave(name, d):
    json.dump(d, open(os.path.join(RES, name), 'w'))


# ------------------------------------------------------------------ statistics
def stat(method, seed_idx):
    seed = SEEDS[int(seed_idx)]
    tabs, pg, npk = pattern_set(seed)
    t0 = time.time()
    r = run(method, tabs, pg)
    d = jload('stat.json'); d.setdefault(method, {})[str(seed)] = r
    d.setdefault('_npeaks', {})[str(seed)] = npk
    jsave('stat.json', d)
    a = lambda k: np.mean([x[k] for x in r])
    print('STAT %-20s seed %d  eta %.4f  ss %.4f  succ %.3f  settle %.2f  evals %.1f (%.0fs)' %
          (method, seed, a('eta_track'), a('eta_ss'), np.mean([x['eta_ss'] >= 0.99 for x in r]), a('t_settle'),
           a('evals'), time.time() - t0), flush=True)


def td3seed(train_seed):
    path = 'td3_seed%d.npz' % int(train_seed)
    d = jload('td3seeds.json'); rec = {}
    for seed in SEEDS:
        tabs, pg, _ = pattern_set(seed)
        r = run('TD3-IC', tabs, pg, td3_path=path)
        rec[str(seed)] = dict(eta_track=float(np.mean([x['eta_track'] for x in r])),
                              eta_ss=float(np.mean([x['eta_ss'] for x in r])),
                              success=float(np.mean([x['eta_ss'] >= 0.99 for x in r])),
                              t_settle=float(np.mean([x['t_settle'] for x in r])))
    d[str(train_seed)] = rec; jsave('td3seeds.json', d)
    print('TD3 train seed %s:' % train_seed, {k: round(v['success'], 3) for k, v in rec.items()}, flush=True)


# ------------------------------------------------------------------ sensitivity
def noise(method, sigma):
    tabs, pg, _ = pattern_set(SEEDS[0])
    r = run(method, tabs, pg, noise=float(sigma))
    d = jload('sens_noise.json'); d.setdefault(method, {})[str(sigma)] = r; jsave('sens_noise.json', d)
    print('NOISE %-10s sigma %.3f  eta %.4f succ %.3f' % (method, float(sigma), np.mean([x['eta_track'] for x in r]),
                                                       np.mean([x['eta_ss'] >= 0.99 for x in r])), flush=True)


def ts(method, Ts):
    tabs, pg, _ = pattern_set(SEEDS[0])
    r = run(method, tabs, pg, Ts=float(Ts))
    d = jload('sens_ts.json'); d.setdefault(method, {})[str(Ts)] = r; jsave('sens_ts.json', d)
    print('TS %-10s Ts %.3f  eta %.4f succ %.3f settle %.2f' % (method, float(Ts), np.mean([x['eta_track'] for x in r]),
          np.mean([x['eta_ss'] >= 0.99 for x in r]), np.mean([x['t_settle'] for x in r])), flush=True)


def p2_patterns(seed=3030, n=N_PAT):
    """Two parallel strings (2s2p, 996 W); each string shaded independently under a common sun level."""
    rng = np.random.default_rng(seed)
    tabs, pg, npk = [], [], []
    while len(tabs) < n:
        Gsun = rng.uniform(500, 1000); T = rng.uniform(20, 50)
        tab = np.zeros_like(V_GRID)
        for s in range(2):
            G = np.full(N_SUB, Gsun)
            k = rng.integers(0, N_SUB)                 # 0..5 shaded sub-strings per string
            if k:
                idx = rng.choice(N_SUB, k, replace=False)
                G[idx] = Gsun * rng.choice([0.15, 0.3, 0.45, 0.6, 0.75], k) * rng.uniform(0.9, 1.1, k)
            tab = tab + array_iv_table(G, T)
        st = table_stats(tab)
        if len(st['peaks']) >= 2:
            tabs.append(tab); pg.append(st['Pg']); npk.append(len(st['peaks']))
    return np.stack(tabs), np.array(pg), npk


def p2(method):
    plant.I_MAX = 25.0                                  # two strings -> current limit raised
    tabs, pg, npk = p2_patterns()
    r = run(method, tabs, pg)
    d = jload('sens_2s2p.json'); d[method] = r; d['_npeaks'] = npk; jsave('sens_2s2p.json', d)
    print('2S2P %-10s eta %.4f ss %.4f succ %.3f settle %.2f' % (method, np.mean([x['eta_track'] for x in r]),
          np.mean([x['eta_ss'] for x in r]), np.mean([x['eta_ss'] >= 0.99 for x in r]),
          np.mean([x['t_settle'] for x in r])), flush=True)


# ------------------------------------------------------------------ EN 50530-type ramps (uniform irradiance)
def ramp_profile(slope, Ts=0.025, lo=300.0, hi=1000.0, dwell=10.0):
    seg = [(dwell, lo, lo), ((hi - lo) / slope, lo, hi), (dwell, hi, hi), ((hi - lo) / slope, hi, lo), (dwell, lo, lo)]
    G = []
    for dur, a, b in seg:
        n = int(round(dur / Ts)); G += list(np.linspace(a, b, n, endpoint=False))
    return np.array(G)


def ramp():
    Ts = 0.025
    levels = np.arange(300, 1000.1, 2.0)
    tabs = {float(g): array_iv_table([g] * N_SUB, 25.0) for g in levels}
    pmax = {g: table_stats(t)['Pg'] for g, t in tabs.items()}
    out = {}
    for slope in [10, 50, 100]:
        G = ramp_profile(slope, Ts)
        Gq = np.round(G / 2.0) * 2.0
        res = {}
        for m in ['P&O', 'IncCond', 'PSO', 'CS', 'GWO-P&O', 'ACS-IC', 'TD3-IC']:
            c = make(m, 0); env = QuasiStaticPV(tabs[float(Gq[0])], noise=0.002, rng=np.random.default_rng(1))
            vb = ocv(0.6); vr = c.start(vb); e = 0.0; emax = 0.0
            for g in Gq:
                env.set_table(tabs[float(g)])
                v, i, p = env.operate(vr, vb); e += p; emax += pmax[float(g)]
                vr = c.step(v, i, vb)
            res[m] = e / emax
        out[str(slope)] = res
        print('RAMP %3d W/m2/s:' % slope, {k: round(100 * v, 2) for k, v in res.items()}, flush=True)
    jsave('ramp.json', out)


# ------------------------------------------------------------------ averaged vs switching model
FSW = 20e3


def switch():
    tab = array_iv_table(*SCENARIOS['PSC-3'])
    vb = float(ocv(0.6))
    t_end, t_step = 0.06, 0.02
    res = {}
    # switching model: D sampled once per switching period, triangular carrier
    dt = 0.25e-6
    n = int(t_end / dt); per = int(round(1 / FSW / dt))
    v, iL, integ, D = 50.0, 4.0, 4.0, 0.5
    tt, vv, ii = [], [], []
    for k in range(n):
        t = k * dt
        vref = 50.0 if t < t_step else 30.0
        if k % per == 0:                                      # digital control update at carrier valley
            e = v - vref
            iref = min(max(KP_V * e + integ, 0.0), plant.I_MAX)
            integ = min(max(integ + KI_V * e / FSW, 0.0), plant.I_MAX)
            D = min(max(1.0 - (v - RC * (iref - iL)) / (vb + VF), D_MIN), D_MAX)
        car = (k % per) / per
        sw = 1.0 if car < D else 0.0
        ipv = float(np.interp(v, V_GRID, tab))
        vL = v - RL * iL - (1 - sw) * (vb + VF)
        iL = max(iL + dt / L * vL, 0.0)
        v = max(v + dt / CIN * (ipv - iL), 0.0)
        if k % 8 == 0:
            tt.append(t); vv.append(v); ii.append(iL)
    res['switch'] = dict(t=tt, v=vv, iL=ii)
    # averaged model with the same sampled controller (zero-order hold at f_sw)
    dt2 = 2e-6; n2 = int(t_end / dt2); per2 = int(round(1 / FSW / dt2))
    v, iL, integ, D = 50.0, 4.0, 4.0, 0.5
    tt, vv, ii = [], [], []
    for k in range(n2):
        t = k * dt2
        vref = 50.0 if t < t_step else 30.0
        if k % per2 == 0:
            e = v - vref
            iref = min(max(KP_V * e + integ, 0.0), plant.I_MAX)
            integ = min(max(integ + KI_V * e / FSW, 0.0), plant.I_MAX)
            D = min(max(1.0 - (v - RC * (iref - iL)) / (vb + VF), D_MIN), D_MAX)
        ipv = float(np.interp(v, V_GRID, tab))
        iL = max(iL + dt2 / L * (v - RL * iL - (1 - D) * (vb + VF)), 0.0)
        v = max(v + dt2 / CIN * (ipv - iL), 0.0)
        tt.append(t); vv.append(v); ii.append(iL)
    res['avg'] = dict(t=tt[::2], v=vv[::2], iL=ii[::2])
    # metrics: steady-state (last 10 ms) means and ripple, and error of the averaged model
    sw = res['switch']; av = res['avg']
    ts_ = np.array(sw['t']); ta = np.array(av['t'])
    m_s = ts_ > t_end - 0.01; m_a = ta > t_end - 0.01
    met = dict(v_mean_sw=float(np.mean(np.array(sw['v'])[m_s])), v_mean_avg=float(np.mean(np.array(av['v'])[m_a])),
               iL_mean_sw=float(np.mean(np.array(sw['iL'])[m_s])), iL_mean_avg=float(np.mean(np.array(av['iL'])[m_a])),
               diL_pp_sw=float(np.ptp(np.array(sw['iL'])[m_s])), dv_pp_sw=float(np.ptp(np.array(sw['v'])[m_s])))
    # cycle-averaged switching trace vs averaged trace (RMS error over the whole run)
    win = int(round((1 / FSW) / (ts_[1] - ts_[0])))
    v_ca = np.convolve(sw['v'], np.ones(win) / win, mode='same')
    v_av_on_sw = np.interp(ts_, ta, av['v'])
    m = (ts_ > 1e-3) & (ts_ < t_end - 1e-3)
    met['v_rms_err'] = float(np.sqrt(np.mean((v_ca[m] - v_av_on_sw[m]) ** 2)))
    # settling (2 %) after the step, both models
    for key, T_, V_ in [('sw', ts_, np.array(v_ca)), ('avg', ta, np.array(av['v']))]:
        mm = (T_ > t_step) & (T_ < t_end - 2 / FSW)          # exclude the moving-average edge
        bad = np.where(np.abs(V_[mm] - 30.0) > 0.6)[0]
        met['settle_' + key] = float(T_[mm][bad[-1]] - t_step) if len(bad) else 0.0
    res['metrics'] = met
    jsave('switch.json', res)
    print('SWITCH', {k: round(v, 4) for k, v in met.items()}, flush=True)


# ------------------------------------------------------------------ design calculations
def design():
    vb_nom, vb_max = float(ocv(0.6)), float(ocv(1.0))
    Vmp, Imp, Isc = 2 * DS['Vmp'], DS['Imp'], DS['Isc']
    D = 1 - Vmp / (vb_nom + VF)
    diL = Vmp * D / (L * FSW)
    dv = diL / (8 * FSW * CIN)
    Isc_hot = (DS['Isc'] + DS['Ki'] * 45) * 1.1          # 70 C cell, 1100 W/m2
    d = dict(f_sw_kHz=FSW / 1e3, V_bat_nom=vb_nom, V_bat_max=vb_max, D_mpp=D, delta_iL_pp=diL,
             delta_iL_pct=100 * diL / Imp, delta_vpv_pp=dv,
             switch_V_stress=vb_max + VF, switch_I_peak=Isc_hot + diL / 2,
             L_energy_mJ=1e3 * 0.5 * L * (Isc_hot + diL / 2) ** 2,
             current_loop_bw_Hz=RC / (2 * np.pi * L), voltage_loop_bw_Hz=KP_V / (2 * np.pi * CIN),
             pi_zero_Hz=KI_V / KP_V / (2 * np.pi), res_freq_Hz=1 / (2 * np.pi * np.sqrt(L * CIN)))
    jsave('design.json', d)
    print('DESIGN', {k: round(v, 4) for k, v in d.items()})


# ------------------------------------------------------------------ extra baselines in E2 / E4
def _patch_experiments():
    import experiments as E
    E.make = lambda name, seed, actor=None: make(name, seed)
    if 'GWO-P&O' not in E.METHODS:
        E.METHODS = E.METHODS + ['GWO-P&O', 'TD3-direct']
    return E


def e2x(method):
    E = _patch_experiments(); E.e2(str(E.METHODS.index(method)))


def e4x(method):
    E = _patch_experiments(); E.e4(str(E.METHODS.index(method)))


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    dict(stat=stat, td3seed=td3seed, noise=noise, ts=ts, p2=p2, ramp=ramp, switch=switch, design=design, e2x=e2x, e4x=e4x)[cmd](*args)
