"""
Scenario runs for the storage study (revision): additional baselines, shading severity and weather variability.

    python sens.py day <scenario> <month> <day>     # tables in memory -> harvested power of every tracker of the
                                                    # scenario + GMPP and module-level MPPT bounds
    python sens.py assemble <scenario>              # per-day files -> ppv_mXX_<method>.npy / pg_mXX.npy (yearsim format)

Scenarios (the weather of a month is identical in all scenarios except 'w2', which redraws it):
    base   reference year; adds Scan-IC, P&O with a periodic full sweep (60 s and 300 s) and the MLPE bound
    sh05   obstacle shadows half as long as in the reference year
    sh15   obstacle shadows 1.5 times as long
    w2     reference shading, weather drawn with different seeds (second weather realization)
Output: results/year_<scenario>/ (base: results/year/ for the new methods).
"""
import sys, os, time, json, copy
import numpy as np
import ext, ees, fasttab
from ees import SEASONS, SEED0
from year import month_params, ANCHOR
from plant import QuasiStaticPV
from pvmodel import V_GRID, array_iv_table, table_stats, substring_params, _solve_v, bypass_v, N_SUB, N_SUB_PER_MOD, DS

HERE = os.path.dirname(os.path.abspath(__file__))
SCEN = {
    'base': dict(f_sh=1.0, dseed=0, methods=('P&O', 'Scan-IC', 'P&O-sweep', 'P&O-sweep-300')),
    'sh05': dict(f_sh=0.5, dseed=0, methods=('P&O', 'P&O-sweep-300', 'Scan-IC', 'TD3-IC')),
    'sh15': dict(f_sh=1.5, dseed=0, methods=('P&O', 'P&O-sweep-300', 'Scan-IC', 'TD3-IC')),
    'w2': dict(f_sh=1.0, dseed=5000, methods=('P&O', 'P&O-sweep-300', 'TD3-IC')),
}


def outdir(scen):
    d = os.path.join(HERE, 'results', 'year' if scen == 'base' else 'year_' + scen)
    os.makedirs(os.path.join(d, 'days'), exist_ok=True)
    return d


def register(scen, m):
    """Season key of month m in a scenario; the weather seeds equal those of the reference year (except w2)."""
    base_key, S = month_params(m)
    if m not in ANCHOR:
        SEASONS.setdefault(base_key, S); SEED0.setdefault(base_key, 900 + 10 * m)
    key = '%s_%s' % (scen, base_key)
    S2 = copy.deepcopy(S); S2['sh'] = S['sh'] * SCEN[scen]['f_sh']
    SEASONS[key] = S2; SEED0[key] = SEED0[base_key] + SCEN[scen]['dseed']
    return key


def module_mpp(G, Tc):
    """Sum of the module-level maximum powers (ideal module-level power electronics, e.g. DC optimizers)."""
    tot = 0.0
    for mod in range(N_SUB // N_SUB_PER_MOD):
        g = G[mod * N_SUB_PER_MOD:(mod + 1) * N_SUB_PER_MOD]
        Imax = max(1e-3, np.max(g) / 1000.0 * DS['Isc'] * 1.05 + 0.2)
        I = np.linspace(0.0, Imax, 600); V = np.zeros_like(I)
        for gi in g:
            if gi < 1.0:
                V += bypass_v(I)
            else:
                Iph, I0, Rs, Rsh, nVt = substring_params(gi, Tc)
                V += np.maximum(_solve_v(I, Iph, I0, Rs, Rsh, nVt), bypass_v(I))
        tot += float(np.max(V * I))
    return tot


def day(scen, m, d):
    m, d = int(m), int(d); key = register(scen, m); out = outdir(scen)
    tag = os.path.join(out, 'days', 'm%02d_d%d' % (m, d))
    todo = [meth for meth in SCEN[scen]['methods'] if not os.path.exists('%s_%s.npy' % (tag, ext.fs(meth)))]
    if not todo and os.path.exists(tag + '_pg.npy'):
        print('exists', scen, m, d); return
    t0 = time.time()
    t, G, Tc, typ = ees.season_day(key, d)
    tabs = fasttab.day_tables(G, Tc)                     # identical to array_iv_table (vectorized over time)
    pg = (V_GRID * tabs).max(1)
    pmod = fasttab.day_module_mpp(G, Tc)
    np.save(tag + '_pg.npy', pg.astype(np.float32)); np.save(tag + '_pmod.npy', pmod.astype(np.float32))
    tabs = tabs.astype(np.float16)                       # identical to the cached tables of year.py
    t1 = time.time(); nsub = int(ext.TAB_DT / ext.DAY_TS)
    for meth in todo:
        c = ext.make(meth, d)
        if hasattr(c, 'period'):
            c.period = 3000 if meth == 'P&O-sweep-300' else ext.RESCAN
        env = QuasiStaticPV(tabs[0].astype(float), noise=0.002, rng=np.random.default_rng(20 + d))
        vb = 98.0; vref = c.start(vb); P = np.zeros(len(tabs), np.float32)
        for k in range(len(tabs)):
            env.set_table(tabs[k].astype(float)); acc = 0.0
            for j in range(nsub):
                v, i, p = env.operate(vref, vb); acc += p
                vref = c.step(v, i, vb)
            P[k] = acc / nsub
        np.save('%s_%s.npy' % (tag, ext.fs(meth)), P)
    json.dump(dict(type=typ, E_avail=float(pg.sum() * ext.TAB_DT / 3600), E_mod=float(pmod.sum() * ext.TAB_DT / 3600)),
              open(tag + '_meta.json', 'w'))
    print('DAY %s m%02d d%d (%s) Eg %.0f Wh Emod %.0f Wh tables %.0fs trackers %.0fs' % (
        scen, m, d, typ, pg.sum() * ext.TAB_DT / 3600, pmod.sum() * ext.TAB_DT / 3600, t1 - t0, time.time() - t1), flush=True)


def assemble(scen):
    out = outdir(scen)
    for m in range(1, 13):
        tag = lambda d: os.path.join(out, 'days', 'm%02d_d%d' % (m, d))
        for meth in SCEN[scen]['methods'] + ('MLPE',):
            f = '_pmod' if meth == 'MLPE' else '_' + ext.fs(meth)
            if scen == 'base' and meth == 'P&O':
                continue                                   # the reference P&O profile already exists
            np.save(os.path.join(out, 'ppv_m%02d_%s.npy' % (m, ext.fs(meth))),
                    np.stack([np.load(tag(d) + f + '.npy') for d in range(7)]).astype(np.float32))
        if scen != 'base':
            np.save(os.path.join(out, 'pg_m%02d.npy' % m), np.stack([np.load(tag(d) + '_pg.npy') for d in range(7)]))
            np.save(os.path.join(out, 'ppv_m%02d_GMPP.npy' % m), np.stack([np.load(tag(d) + '_pg.npy') for d in range(7)]))
    print('assembled', scen)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'day':
        day(*sys.argv[2:5])
    elif cmd == 'assemble':
        assemble(sys.argv[2])
