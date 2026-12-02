"""Aggregate results/ees/*.json into results/ees_summary.json and print the key numbers."""
import os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results', 'ees')
SEEDS = [2024, 2025, 2026, 2027, 2028]
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def summ(r):
    e = np.array([x['eta_track'] for x in r]); s = np.array([x['eta_ss'] >= 0.99 for x in r], float)
    return dict(eta=ci(100 * e), succ=ci(100 * s), ss=100 * float(np.mean([x['eta_ss'] for x in r])),
                settle=float(np.mean([x['t_settle'] for x in r])), evals=float(np.mean([x['evals'] for x in r])), n=len(r))


out = dict(sweep={}, sweepn={}, sweepdyn={}, season={}, ess={})
grid = {}
for f in glob.glob(os.path.join(R, 'sweep_*.json')):
    d = json.load(open(f)); grid.setdefault((d['param'], d['value']), []).append(d)
for (p, v), lst in sorted(grid.items()):
    r = sum((d['res'] for d in sorted(lst, key=lambda d: d['seed'])), [])
    out['sweep'].setdefault(p, {})[repr(v)] = summ(r)
for f in glob.glob(os.path.join(R, 'sweepn_*.json')):
    d = json.load(open(f)); out['sweepn'].setdefault(d['param'], {})[repr(d['value'])] = summ(d['res'])
for f in glob.glob(os.path.join(R, 'sweepdyn_*.json')):
    d = json.load(open(f)); out['sweepdyn'].setdefault(d['param'], {})[repr(d['value'])] = {k: v['eta'] for k, v in d['res'].items()}
for f in glob.glob(os.path.join(R, 'season_*.json')):
    if 'profile' in f:
        continue
    d = json.load(open(f)); days = d['days']
    if len(days) < 7:
        continue
    cap = d.get('cap', 4800.0)
    agg = dict(E_avail=sum(x['E_avail'] for x in days), E_harv=sum(x['E_harv'] for x in days),
               E_unmet=sum(x['E_unmet'] for x in days), E_curt=sum(x['E_curt'] for x in days),
               E_load=sum(x['E_load'] for x in days), E_chg=sum(x.get('E_chg', 0) for x in days),
               E_dis=sum(x.get('E_dis', 0) for x in days), Ah_dis=sum(x.get('Ah_dis', 0) for x in days),
               EFC=sum(x.get('E_dis', 0) for x in days) / cap, h_low=sum(x.get('h_low', 0) for x in days),
               SOC_mean=float(np.mean([x.get('SOC_mean', 0) for x in days])), searches=sum(x['searches'] for x in days),
               P_chg_max=max(x.get('P_chg_max', 0) for x in days), P_dis_max=max(x.get('P_dis_max', 0) for x in days),
               soc_hist=np.sum([x.get('soc_hist', [0] * 20) for x in days], 0).tolist(),
               days=[{k: x[k] for k in ('type', 'E_avail', 'E_harv', 'E_unmet', 'SOC_end', 'SOC_min')} for x in days],
               SOC=[x['SOC'] for x in days])
    if cap == 4800.0:
        out['season'].setdefault(d['season'], {})[d['method']] = agg
    out['ess'].setdefault(d['season'], {}).setdefault(d['method'], {})[str(int(cap))] = {k: agg[k] for k in agg if k not in ('SOC', 'days', 'soc_hist')}
out['season_profile'] = {}
for f in glob.glob(os.path.join(R, 'season_profile_*.json')):
    s, dd = os.path.basename(f)[15:-5].rsplit('_', 1)
    p = json.load(open(f)); out['season_profile'].setdefault(s, {})[dd] = dict(type=p['type'], E_avail=p['E_avail'],
                                                                                  pg=p['pg'][::6], t=p['t'][::6])
for name in ('traj', 'policymap', 'acsconv'):
    out[name] = json.load(open(os.path.join(R, name + '.json')))
for k in (2, 6, 8):
    for suf in ('log', 'test'):
        p = os.path.join(HERE, 'td3_k%d_%s.json' % (k, suf))
        if os.path.exists(p):
            out['td3_k%d_%s' % (k, suf)] = json.load(open(p))
json.dump(out, open(os.path.join(HERE, 'results', 'ees_summary.json'), 'w'))

for p, d in out['sweep'].items():
    print('SWEEP', p)
    for v, s in sorted(d.items(), key=lambda kv: float(kv[0])):
        print('   %-7s eta %.2f [%.2f,%.2f] succ %.1f [%.1f,%.1f] ss %.2f settle %.2f evals %.1f' % (v, *s['eta'], *s['succ'], s['ss'], s['settle'], s['evals']))
for p, d in out['sweepn'].items():
    print('SWEEPN', p, {v: (round(s['eta'][0], 2), round(s['succ'][0], 1), round(s['evals'], 1)) for v, s in sorted(d.items(), key=lambda kv: float(kv[0]))})
for p, d in out['sweepdyn'].items():
    print('SWEEPDYN', p, {v: {k: round(100 * e, 2) for k, e in s.items()} for v, s in sorted(d.items(), key=lambda kv: float(kv[0]))})
for s, d in out['season'].items():
    print('SEASON', s, 'avail %.0f load %.0f' % (list(d.values())[0]['E_avail'], list(d.values())[0]['E_load']))
    for m, a in sorted(d.items(), key=lambda kv: -kv[1]['E_harv']):
        print('   %-10s harv %.0f (%.2f%%) unmet %.0f curt %.0f EFC %.2f Ahdis %.1f h_low %.0f SOCm %.2f' %
              (m, a['E_harv'], 100 * a['E_harv'] / a['E_avail'], a['E_unmet'], a['E_curt'], a['EFC'], a['Ah_dis'], a['h_low'], a['SOC_mean']))
for s, d in out['ess'].items():
    print('ESS', s)
    for m, c in d.items():
        print('   %-8s' % m, {k: (round(v['E_unmet']), round(v['EFC'], 2), round(v['E_curt'])) for k, v in sorted(c.items(), key=lambda kv: int(kv[0]))})
