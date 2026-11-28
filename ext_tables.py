"""Aggregate the extended experiments into results/ext_summary.json (means, bootstrap 95 % CI, paired differences)."""
import os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); EXT = os.path.join(RES, 'ext')
SEEDS = [2024, 2025, 2026, 2027, 2028]
rng = np.random.default_rng(0)
NB = 4000


def ci(x):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def fs(m):
    return m.replace('&', 'n').replace('/', '_')


def per_pattern(m):
    """1000-pattern list of dicts for a method (old methods from stat.json, new ones from ext files)."""
    p0 = os.path.join(EXT, 'stat_%s_%d.json' % (fs(m), SEEDS[0]))
    if os.path.exists(p0):
        r = []
        for s in SEEDS:
            r += json.load(open(os.path.join(EXT, 'stat_%s_%d.json' % (fs(m), s))))['res']
        return r
    st = json.load(open(os.path.join(RES, 'stat.json')))
    return sum((st[m][str(s)] for s in SEEDS), [])


def arr(r, k):
    if k == 'success':
        return np.array([x['eta_ss'] >= 0.99 for x in r], float)
    return np.array([x[k] for x in r], float)


out = {}
# ---------------------------------------------------------------- 1000-pattern statistics
methods = ['TD3-direct', 'DDPG-direct', 'Scan-IC', 'TD3-IC', 'TD3-IC-H', 'ACS-IC', 'ACS-IC-H', 'PSO', 'LL-2S',
           'SA-IC', 'GWO-P&O', 'CS', 'QL-MPPT', 'IncCond', 'P&O']
R = {m: per_pattern(m) for m in methods}
out['stat'] = {m: dict(eta=ci(100 * arr(r, 'eta_track')), ss=ci(100 * arr(r, 'eta_ss')), succ=ci(100 * arr(r, 'success')),
                       succ98=float(100 * np.mean(arr(r, 'eta_ss') >= 0.98)),
                       settle=float(arr(r, 't_settle').mean()), evals=float(arr(r, 'evals').mean()), n=len(r))
               for m, r in R.items()}
pairs = [('TD3-IC-H', 'TD3-IC'), ('ACS-IC-H', 'ACS-IC'), ('TD3-direct', 'DDPG-direct'), ('TD3-IC', 'DDPG-direct'),
         ('TD3-IC', 'LL-2S'), ('TD3-IC', 'SA-IC'), ('ACS-IC', 'SA-IC'), ('ACS-IC', 'LL-2S'), ('TD3-IC-H', 'PSO'),
         ('ACS-IC-H', 'PSO')]
out['paired'] = {}
for a, b in pairs:
    out['paired']['%s - %s' % (a, b)] = dict(
        eta=ci(100 * (arr(R[a], 'eta_track') - arr(R[b], 'eta_track'))),
        succ=ci(100 * (arr(R[a], 'success') - arr(R[b], 'success'))),
        settle=ci(arr(R[a], 't_settle') - arr(R[b], 't_settle')))
# ---------------------------------------------------------------- noise
old = json.load(open(os.path.join(RES, 'sens_noise.json')))
out['noise'] = {}
for m in ['PSO', 'GWO-P&O', 'CS', 'ACS-IC', 'ACS-IC-H', 'TD3-IC', 'TD3-IC-H', 'TD3-direct']:
    d = {}
    for s in ['0', '0.002', '0.005', '0.01', '0.015', '0.02']:
        f = os.path.join(EXT, 'noise_%s_%s.json' % (fs(m), s))
        if os.path.exists(f):
            r = json.load(open(f))['res']
        else:
            key = [k for k in old.get(m, {}) if abs(float(k) - float(s)) < 1e-9]
            if not key:
                continue
            r = old[m][key[0]]
        d[s] = dict(eta=100 * float(arr(r, 'eta_track').mean()), succ=100 * float(arr(r, 'success').mean()),
                    succ98=100 * float(np.mean(arr(r, 'eta_ss') >= 0.98)), settle=float(arr(r, 't_settle').mean()),
                    evals=float(arr(r, 'evals').mean()))
    out['noise'][m] = d
# ---------------------------------------------------------------- topology
out['topo'] = {}
for f in sorted(glob.glob(os.path.join(EXT, 'topo_*.json'))):
    d = json.load(open(f)); r = d['res']
    out['topo'].setdefault(d['topo'], {})[d['method']] = dict(
        eta=100 * float(arr(r, 'eta_track').mean()), ss=100 * float(arr(r, 'eta_ss').mean()),
        succ=100 * float(arr(r, 'success').mean()), settle=float(arr(r, 't_settle').mean()),
        evals=float(arr(r, 'evals').mean()), P_stc=d['P_stc'], peaks_mean=float(np.mean(d['npeaks'])),
        peaks_max=int(np.max(d['npeaks'])))
# ---------------------------------------------------------------- week
out['week'] = {}
for f in sorted(glob.glob(os.path.join(EXT, 'weekB_*.json'))):
    d = json.load(open(f)); days = d['days']
    out['week'][d['method']] = dict(
        E_avail=sum(x['E_avail'] for x in days), E_harv=sum(x['E_harv'] for x in days),
        E_unmet=sum(x['E_unmet'] for x in days), E_curt=sum(x['E_curt'] for x in days),
        E_load=sum(x['E_load'] for x in days), SOC_end=days[-1]['SOC_end'], SOC_min=min(x['SOC_min'] for x in days),
        searches=sum(x['searches'] for x in days),
        days=[{k: x[k] for k in ('day', 'type', 'E_avail', 'E_harv', 'eta', 'E_unmet', 'E_curt', 'SOC_end', 'SOC_min', 'searches')}
              for x in days],
        SOC=[x['SOC'] for x in days], Ppv=[x['Ppv'] for x in days])
out['week_profile'] = [json.load(open(os.path.join(EXT, 'week_profile_%d.json' % d))) for d in range(7)]
# ---------------------------------------------------------------- e2, timing, training logs
out['e2'] = {m: v['eta'] for m, v in json.load(open(os.path.join(EXT, 'e2.json'))).items()}
out['timing'] = json.load(open(os.path.join(EXT, 'timing.json')))
out['qltrain'] = json.load(open(os.path.join(EXT, 'qltrain.json')))
for name in ['ddpg_direct', 'td3_3s1p', 'td3_4s1p']:
    for suf in ['test', 'log']:
        p = os.path.join(HERE, '%s_%s.json' % (name, suf))
        if os.path.exists(p):
            out['%s_%s' % (name, suf)] = json.load(open(p))
json.dump(out, open(os.path.join(RES, 'ext_summary.json'), 'w'))
print('written; stat methods', len(out['stat']), 'topo', {k: len(v) for k, v in out['topo'].items()}, 'week', len(out['week']))
for m, s in out['stat'].items():
    print('%-12s eta %.2f [%.2f,%.2f] ss %.2f succ %.1f [%.1f,%.1f] s98 %.1f settle %.2f evals %.1f' %
          (m, *s['eta'], s['ss'][0], *s['succ'], s['succ98'], s['settle'], s['evals']))
for k, v in out['paired'].items():
    print('%-26s deta %+.2f [%+.2f,%+.2f] dsucc %+.1f [%+.1f,%+.1f] dsettle %+.2f' % (k, *v['eta'], *v['succ'], v['settle'][0]))
