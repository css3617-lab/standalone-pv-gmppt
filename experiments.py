"""
Experiments for the paper.
    python experiments.py e1   # named shading scenarios (dynamic averaged model)
    python experiments.py e2   # time-varying shading sequence
    python experiments.py e3 [method_index]   # Monte-Carlo on unseen random patterns
    python experiments.py e4   # one-day standalone operation with battery SOC / EMS
    python experiments.py figs # all figures + tables from saved results
"""
import sys, os, json, time
import numpy as np
from pvmodel import (SCENARIOS, array_iv_table, table_stats, random_pattern, V_GRID, N_SUB,
                     P_ARR_STC, PAR)
from plant import BoostPlant, QuasiStaticPV, ocv
from mppt import PandO, IncCond, PSO, CuckooSearch, ACS_IC, TD3_IC, ScanIC
from td3 import Actor

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); FIG = os.path.join(HERE, 'figures')
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
TS = 0.025
METHODS = ['P&O', 'IncCond', 'PSO', 'CS', 'ACS-IC', 'TD3-IC']


def load_actor():
    return Actor.load(os.path.join(HERE, 'td3_actor.npz'))


def make(name, seed, actor=None):
    if name == 'P&O': return PandO()
    if name == 'IncCond': return IncCond()
    if name == 'PSO': return PSO(seed=seed)
    if name == 'CS': return CuckooSearch(seed=seed)
    if name == 'ACS-IC': return ACS_IC(seed=seed)
    if name == 'TD3-IC': return TD3_IC(actor, seed=seed)
    if name == 'Scan-IC': return ScanIC(seed=seed)
    raise ValueError(name)


def run_dynamic(name, table_seq, T_end, actor=None, seeds=None, rec_every=12):
    """table_seq: list of (t_start, tables[N,M]). Returns per-sample arrays."""
    tables0 = table_seq[0][1]
    N = tables0.shape[0]
    seeds = list(range(N)) if seeds is None else seeds
    pl = BoostPlant(tables0.copy(), rng=np.random.default_rng(123), rec_every=rec_every, Ts=TS, dt=2e-5)
    ctrls = [make(name, s, actor) for s in seeds]
    vb = ocv(0.6)
    vref = np.array([c.start(vb) for c in ctrls])
    nT = int(round(T_end / TS))
    P = np.zeros((nT, N)); VR = np.zeros((nT, N))
    seq = list(table_seq)
    for k in range(nT):
        t = k * TS
        if len(seq) > 1 and t >= seq[1][0] - 1e-9:
            seq.pop(0); pl.tables = seq[0][1].copy()
        v, i, vbm, pavg = pl.step(vref)
        P[k] = pavg; VR[k] = vref
        vref = np.array([c.step(v[n], i[n], vbm[n]) for n, c in enumerate(ctrls)])
    evals = np.array([getattr(c, 'evals', 0) for c in ctrls])
    return dict(P=P, Vref=VR, trace_t=np.array(pl.trace_t), trace_p=np.array(pl.trace_p), evals=evals)


def settle_time(p, pg, tol=0.03):
    """time after which the per-sample power stays within tol of its final value (last 0.5 s)"""
    fin = p[-int(0.5 / TS):].mean()
    bad = np.where(np.abs(p - fin) > tol * max(fin, 1.0))[0]
    return (bad[-1] + 1) * TS if len(bad) else 0.0


def metrics(P, pg, t_win=None):
    """P (nT,) per-sample average power, pg GMPP."""
    fin = P[-int(0.5 / TS):].mean() / pg
    return dict(eta_track=float(P.mean() / pg), eta_ss=float(fin), success=bool(fin >= 0.99),
                t_settle=float(settle_time(P, pg)))


# ------------------------------------------------------------------ E1
def e1():
    actor = load_actor()
    names = list(SCENARIOS)
    tabs = np.stack([array_iv_table(*SCENARIOS[n]) for n in names])
    stats = [table_stats(t) for t in tabs]
    out = dict(scenarios=names, gmpp=[s['Pg'] for s in stats], vg=[s['Vg'] for s in stats],
               peaks=[s['peaks'] for s in stats], res={}, traces={})
    T = 3.0
    for m in METHODS:
        t0 = time.time()
        r = run_dynamic(m, [(0.0, tabs)], T, actor=actor, seeds=[0] * len(names))
        out['res'][m] = [dict(metrics(r['P'][:, n], stats[n]['Pg']), evals=int(r['evals'][n]))
                         for n in range(len(names))]
        out['traces'][m] = r['P'].T.tolist()
        print('E1 %-8s' % m, ' '.join('%s:%.3f/%.3f/%.2fs' % (names[n], d['eta_track'], d['eta_ss'], d['t_settle'])
                                     for n, d in enumerate(out['res'][m])), '(%.0fs)' % (time.time() - t0), flush=True)
    # P-V curves
    out['pv_curves'] = {n: (V_GRID * tabs[k]).tolist() for k, n in enumerate(names)}
    json.dump(out, open(os.path.join(RES, 'e1.json'), 'w'))


# ------------------------------------------------------------------ E2
E2_SEQ = [(0.0, 'Uniform'), (1.5, 'PSC-1'), (3.5, 'PSC-3'), (5.5, 'PSC-2'), (7.5, 'PSC-4')]
E2_T = 9.5


def e2(which=None):
    actor = load_actor()
    seq = []; gm = []
    for t0, n in E2_SEQ:
        tab = array_iv_table(*SCENARIOS[n])
        seq.append((t0, tab[None])); gm.append(table_stats(tab)['Pg'])
    path = os.path.join(RES, 'e2.json')
    out = json.load(open(path)) if os.path.exists(path) else dict(P={}, Vref={}, eta={})
    out['seq'] = E2_SEQ; out['gmpp'] = gm
    ms = METHODS if which is None else [METHODS[int(which)]]
    for m in ms:
        r = run_dynamic(m, seq, E2_T, actor=actor, seeds=[0])
        out['P'][m] = r['P'][:, 0].tolist(); out['Vref'][m] = r['Vref'][:, 0].tolist()
        t = np.arange(len(r['P'])) * TS
        pg_t = np.array([gm[max(j for j, (t0, _) in enumerate(E2_SEQ) if tt >= t0 - 1e-9)] for tt in t])
        out['eta'][m] = float(r['P'][:, 0].sum() / pg_t.sum())
        out['gmpp_t'] = pg_t.tolist()
        print('E2 %-8s overall tracking efficiency %.4f' % (m, out['eta'][m]), flush=True)
        json.dump(out, open(path, 'w'))


# ------------------------------------------------------------------ E3
E3_N, E3_SEED, E3_T = 200, 2024, 3.0


def e3_patterns():
    rng = np.random.default_rng(E3_SEED)
    pats = [random_pattern(rng) for _ in range(E3_N)]
    return pats


def e3(which=None):
    actor = load_actor()
    pats = e3_patterns()
    tabs = np.stack([p[2] for p in pats]); pg = np.array([p[3]['Pg'] for p in pats])
    npk = [len(p[3]['peaks']) for p in pats]
    path = os.path.join(RES, 'e3.json')
    out = json.load(open(path)) if os.path.exists(path) else {}
    out['npeaks'] = npk; out['gmpp'] = pg.tolist()
    ms = METHODS if which is None else [(METHODS + ['Scan-IC'])[int(which)]]
    for m in ms:
        t0 = time.time()
        r = run_dynamic(m, [(0.0, tabs)], E3_T, actor=actor, rec_every=0)
        res = [dict(metrics(r['P'][:, n], pg[n]), evals=int(r['evals'][n])) for n in range(len(pats))]
        out[m] = res
        a = lambda k: np.mean([d[k] for d in res])
        print('E3 %-8s eta_track %.4f eta_ss %.4f success %.3f t_settle %.2f evals %.1f (%.0fs)'
              % (m, a('eta_track'), a('eta_ss'), a('success'), a('t_settle'), a('evals'), time.time() - t0), flush=True)
        json.dump(out, open(path, 'w'))


# ------------------------------------------------------------------ E4: one-day standalone operation
DAY_TS = 0.1           # s, MPPT period in the day-scale (quasi-static) simulation
TAB_DT = 10.0          # s, irradiance/shading update interval
BAT_AH = 25.0          # Ah  (2.4 kWh, 96 V LFP)
SOC0, SOC_MAX, SOC_MIN = 0.30, 0.95, 0.10
RESCAN = 600           # periodic global rescan every 600 samples (60 s) for global methods


def day_profile():
    """Synthetic clear/partly-cloudy day: returns times (s) and per-sub-string G (n, N_SUB), Tcell."""
    t = np.arange(6 * 3600, 19 * 3600, TAB_DT)
    h = t / 3600.0
    clear = np.clip(np.sin(np.pi * (h - 6.0) / 13.0), 0, None) ** 1.3 * 1000.0
    rng = np.random.default_rng(7)
    cloud = np.ones_like(h)
    for c0, dur, depth in [(10.2, 0.25, 0.45), (11.0, 0.10, 0.60), (13.4, 0.35, 0.35), (14.6, 0.15, 0.55)]:
        m = (h >= c0) & (h < c0 + dur)
        cloud[m] = 1 - depth * (0.7 + 0.3 * rng.random(m.sum()))
    Gsun = clear * cloud
    G = np.repeat(Gsun[:, None], N_SUB, 1)
    # moving shadow (pole/tree): morning it sweeps sub-strings 6->3, afternoon 1->3
    for k in range(len(h)):
        if 7.0 <= h[k] < 10.0:
            pos = (h[k] - 7.0) / 3.0 * 4.0                # 0..4 sub-strings covered from the right
            for j in range(N_SUB):
                cov = np.clip(pos - (N_SUB - 1 - j), 0, 1)
                G[k, j] *= 1 - 0.7 * cov
        if 15.0 <= h[k] < 17.5:
            pos = (h[k] - 15.0) / 2.5 * 3.0
            for j in range(N_SUB):
                cov = np.clip(pos - j, 0, 1)
                G[k, j] *= 1 - 0.6 * cov
    Tamb = 18 + 10 * np.clip(np.sin(np.pi * (h - 8) / 12), 0, None)
    Tc = Tamb + (45 - 20) / 800.0 * Gsun                 # NOCT model
    return t, G, Tc


def load_profile(h):
    """Household DC-equivalent demand (W)."""
    base = 60.0
    p = np.full_like(h, base)
    p += 250 * ((h >= 7) & (h < 9)) + 120 * ((h >= 12) & (h < 13)) + 350 * ((h >= 18) & (h < 22.5))
    return p


def e4(which=None):
    actor = load_actor()
    t_tab, G, Tc = day_profile()
    path_tab = os.path.join(RES, 'e4_tables.npz')
    if os.path.exists(path_tab):
        d = np.load(path_tab); tabs = d['tabs']; pg = d['pg']
    else:
        t0 = time.time()
        tabs = np.stack([array_iv_table(G[k], Tc[k]) for k in range(len(t_tab))])
        pg = np.array([table_stats(tb)['Pg'] for tb in tabs])
        np.savez_compressed(path_tab, tabs=tabs, pg=pg)
        print('day tables: %d in %.0fs' % (len(tabs), time.time() - t0), flush=True)
    path = os.path.join(RES, 'e4.json')
    out = json.load(open(path)) if os.path.exists(path) else {}
    out['t_tab'] = t_tab.tolist(); out['pg'] = pg.tolist(); out['G_mean'] = G.mean(1).tolist()
    ms = METHODS if which is None else [METHODS[int(which)]]
    cap_wh = BAT_AH * 96.0
    nsub = int(TAB_DT / DAY_TS)
    for m in ms:
        t0 = time.time()
        c = make(m, 0, actor)
        if hasattr(c, 'period'):
            c.period = RESCAN
        env = QuasiStaticPV(tabs[0], noise=0.002, rng=np.random.default_rng(1))
        soc = SOC0
        vb = ocv(soc); vref = c.start(vb)
        Ppv = np.zeros(len(t_tab)); Pused = np.zeros(len(t_tab)); SOC = np.zeros(len(t_tab))
        e_curt = 0.0
        for k in range(len(t_tab)):
            env.set_table(tabs[k])
            pl = load_profile(np.array([t_tab[k] / 3600.0]))[0]
            acc = 0.0
            for j in range(nsub):
                v, i, p = env.operate(vref, vb)
                acc += p
                vref = c.step(v, i, vb)
            p_mppt = acc / nsub
            # EMS: battery full -> PV curtailed to the load demand
            p_use = min(p_mppt, pl) if soc >= SOC_MAX else p_mppt
            e_curt += (p_mppt - p_use) * TAB_DT / 3600.0
            soc = float(np.clip(soc + (p_use * 0.97 - pl) * TAB_DT / 3600.0 / cap_wh, 0.0, 1.0))
            vb = ocv(soc)
            Ppv[k], Pused[k], SOC[k] = p_mppt, p_use, soc
        e_av = pg.sum() * TAB_DT / 3600.0
        e_h = Ppv.sum() * TAB_DT / 3600.0
        out[m] = dict(Ppv=Ppv.tolist(), SOC=SOC.tolist(), E_avail=e_av, E_harv=e_h, eta=e_h / e_av,
                      E_curt=e_curt, SOC_end=SOC[-1], searches=getattr(c, 'searches', 0))
        print('E4 %-8s E_avail %.0f Wh  E_harv %.0f Wh  eta %.4f  curtailed %.0f Wh  SOC_end %.3f  (%.0fs)'
              % (m, e_av, e_h, e_h / e_av, e_curt, SOC[-1], time.time() - t0), flush=True)
        json.dump(out, open(path, 'w'))
    out['load'] = load_profile(np.array(out['t_tab']) / 3600.0).tolist()
    json.dump(out, open(path, 'w'))


if __name__ == '__main__':
    cmd = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    {'e1': lambda: e1(), 'e2': lambda: e2(arg), 'e3': lambda: e3(arg), 'e4': lambda: e4(arg)}[cmd]()
