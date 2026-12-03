"""
Data for the revised storage study (after sens.py).

    python rev_data.py prep <resdir>            # GMPP profiles from pg files
    python rev_data.py fine <resdir> <method>   # fine design grid of one tracker (yearsim.finegrid)
    python rev_data.py summary                  # harvest, monthly LPSP of the reference design, iso-LPSP analysis
                                                # for all scenarios -> results/rev_summary.json
"""
import os, sys, json, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCEN_DIRS = {'ref': 'year', 'short': 'year_sh05', 'long': 'year_sh15', 'weather2': 'year_w2'}
ALL = ('P&O', 'P&O-sweep-300', 'P&O-sweep', 'Scan-IC', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC', 'GMPP', 'MLPE')
REF_KPV, REF_CAP = 1.75, 7200.0


def fs(m):
    return m.replace('&', 'n').replace('/', '_')


def rd(s):
    return os.path.join(HERE, 'results', SCEN_DIRS.get(s, s))


def prep(resdir):
    for m in range(1, 13):
        np.save(os.path.join(resdir, 'ppv_m%02d_GMPP.npy' % m), np.load(os.path.join(resdir, 'pg_m%02d.npy' % m)).astype(np.float32))


def methods(resdir):
    return [m for m in ALL if os.path.exists(os.path.join(resdir, 'ppv_m12_%s.npy' % fs(m)))]


def summary(only=None):
    path = os.path.join(HERE, 'results', 'rev_summary.json')
    out = json.load(open(path)) if (only and os.path.exists(path)) else {}
    for scen in (only or SCEN_DIRS):
        d = rd(scen)
        if not os.path.exists(os.path.join(d, 'ppv_m12_GMPP.npy')):
            continue
        os.environ['YEAR_RES'] = d
        import importlib, yearsim
        importlib.reload(yearsim)
        W = yearsim.WEEKS_PER_MONTH
        res = dict(methods=methods(d), harvest={}, monthly={}, ref={})
        avail = np.array([np.load(os.path.join(d, 'ppv_m%02d_GMPP.npy' % m)).sum() * 10 / 3600 * W for m in range(1, 13)])
        res['avail_month_kwh'] = (avail / 1000).tolist(); res['avail_kwh'] = float(avail.sum() / 1000)
        for meth in res['methods']:
            e = np.array([np.load(os.path.join(d, 'ppv_m%02d_%s.npy' % (m, fs(meth)))).sum() * 10 / 3600 * W for m in range(1, 13)])
            res['harvest'][meth] = dict(kwh=float(e.sum() / 1000), ratio=float(e.sum() / avail.sum()), month_ratio=(e / avail).tolist())
            un = ld = 0.0; mon = []
            for m in range(1, 13):
                a = yearsim.simulate(yearsim.week_series(m, yearsim.load_ppv(m, meth), 60.0), [REF_KPV], [REF_CAP])
                un += W * a['unmet'][0]; ld += W * a['load'][0]
                mon.append(float(a['unmet'][0] / a['load'][0]))
            res['monthly'][meth] = mon; res['ref'][meth] = dict(lpsp=un / ld, unmet_kwh=un / 1000)
            print(scen, meth, '%.2f%% harvest, ref LPSP %.2f%%' % (100 * res['harvest'][meth]['ratio'], 100 * un / ld), flush=True)
        out[scen] = res
    json.dump(out, open(os.path.join(HERE, 'results', 'rev_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prep':
        prep(sys.argv[2])
    elif cmd == 'fine':
        env = dict(os.environ, YEAR_RES=sys.argv[2])
        subprocess.run([sys.executable, os.path.join(HERE, 'yearsim.py'), 'fine', sys.argv[3]], env=env, check=True)
    elif cmd == 'summary':
        summary(sys.argv[2:] or None)
