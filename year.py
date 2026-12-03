"""
Representative year for the storage study (one representative week per month).

    python year.py tab <month> <day>       # PV I(V) tables of one day (float16 cache in WORK/season)
    python year.py ppv <method> <month>    # 7-day MPPT run; harvested power every 10 s -> results/year/ppv_<m>_<method>.npy

Months 1, 4, 7 and 10 re-use the winter, spring, summer and autumn weeks of ees.py (same seeds and tables);
the other months interpolate the seasonal parameters (day length, peak irradiance, temperature, weather
probabilities, shadow length) cyclically between these anchors and use their own seeds.
The harvested PV power does not depend on the battery (the quasi-static PV model ignores the battery
voltage), so battery, energy-management, sizing and ageing studies are run afterwards on the saved
power profiles (yearsim.py).
"""
import sys, os, time
import numpy as np
import ext
import ees
from ees import SEASONS, SEED0, TYPES, season_day, seasontab
from ext import make, WORK
from plant import QuasiStaticPV

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('YEAR_RES', os.path.join(HERE, 'results', 'year'))   # e.g. D:\\태양광\\JES_storage_study\\year
os.makedirs(RES, exist_ok=True)
ANCHOR = {1: 'winter', 4: 'spring', 7: 'summer', 10: 'autumn'}
KEYS = ('rise', 'set', 'gpk', 'tb', 'ta', 'sh')


def month_params(m):
    """Linear interpolation between the anchor months (cyclic)."""
    if m in ANCHOR:
        return ANCHOR[m], SEASONS[ANCHOR[m]]
    a = max(k for k in ANCHOR if k < m) if m > 1 else 10
    b = min((k for k in ANCHOR if k > m), default=13)
    w = (m - a) / (b - a)
    A, B = SEASONS[ANCHOR[a]], SEASONS[ANCHOR[1 if b == 13 else b]]
    S = {k: (1 - w) * A[k] + w * B[k] for k in KEYS}
    p = np.array(A['p']) * (1 - w) + np.array(B['p']) * w
    S['p'] = tuple(float(x) for x in p / p.sum())
    return 'm%02d' % m, S


def register(m):
    key, S = month_params(m)
    if key not in SEASONS:
        SEASONS[key] = S; SEED0[key] = 900 + 10 * m
    return key


def tab(m, d):
    key = register(int(m))
    seasontab(key, int(d))


def ppv(method, m):
    m = int(m); key = register(m); S = SEASONS[key]
    path = os.path.join(RES, 'ppv_m%02d_%s.npy' % (m, ext.fs(method)))
    if os.path.exists(path):
        print('exists', path); return
    deadline = float(os.environ.get('DEADLINE', 1e18)); nsub = int(ext.TAB_DT / ext.DAY_TS)
    part = path + '.part.npz'
    st = dict(np.load(part)) if os.path.exists(part) else {}
    days = [st['d%d' % d] for d in range(7) if 'd%d' % d in st]
    while len(days) < 7:
        d = len(days)
        if time.time() > deadline - 30:
            np.savez(part, **{'d%d' % k: v for k, v in enumerate(days)})
            print('PPV %s m%02d paused at day %d' % (method, m, d), flush=True); sys.exit(3)
        t0 = time.time()
        tabs = np.load(os.path.join(WORK, 'season', 'tab_%s_%d.npy' % (key, d)))
        c = make(method, d)
        if hasattr(c, 'period'):
            c.period = ext.RESCAN
        env = QuasiStaticPV(tabs[0].astype(float), noise=0.002, rng=np.random.default_rng(20 + d))
        vb = 98.0; vref = c.start(vb); P = np.zeros(len(tabs), np.float32)
        for k in range(len(tabs)):
            env.set_table(tabs[k].astype(float)); acc = 0.0
            for j in range(nsub):
                v, i, p = env.operate(vref, vb); acc += p
                vref = c.step(v, i, vb)
            P[k] = acc / nsub
        days.append(P)
        print('PPV %-8s m%02d day %d  %.0f Wh (%.0fs)' % (method, m, d, P.sum() * ext.TAB_DT / 3600, time.time() - t0), flush=True)
    np.save(path, np.stack(days).astype(np.float32))
    if os.path.exists(part):
        os.replace(part, part + '.done')
    pg = [np.load(os.path.join(WORK, 'season', 'pg_%s_%d.npy' % (key, d))).astype(np.float32) for d in range(7)]
    pgp = os.path.join(RES, 'pg_m%02d.npy' % m)
    if not os.path.exists(pgp):
        np.save(pgp, np.stack(pg))
        typ = ees.season_types(key)
        open(os.path.join(RES, 'meta_m%02d.txt' % m), 'w').write(
            '%s %s rise %.3f set %.3f gpk %.1f tb %.2f ta %.2f sh %.3f p %s types %s\n' %
            (key, 'anchor' if m in ANCHOR else 'interp', S['rise'], S['set'], S['gpk'], S['tb'], S['ta'], S['sh'],
             ','.join('%.3f' % x for x in S['p']), ','.join(typ)))


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    dict(tab=tab, ppv=ppv)[cmd](*args)
