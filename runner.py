"""
File-based job queue for the extended experiments (runs inside one shell call of limited length).

    python runner.py init            # write the job list into $WORK/jobs/todo
    python runner.py reset           # move interrupted jobs back to todo
    python runner.py work <budget_s> <worker_id>
    python runner.py status

Job file: lines  est=<seconds>, needs=<path>[;<path>...], cmd=<shell command>.  Exit code 3 = resumable job
that paused before the deadline (put back into todo); 0 = done; other = failed.
"""
import os, sys, time, glob, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('WORK', os.path.join(os.path.expanduser('~'), 'work'))
Q = os.path.join(WORK, 'jobs')
DIRS = {k: os.path.join(Q, k) for k in ('todo', 'run', 'done', 'failed', 'log')}


def jobs():
    P = '"%s"' % HERE
    W = '"%s"' % WORK
    J = []
    J.append(('00_qltrain', 90, '', 'python3 ext.py qltrain'))
    J.append(('01_ddpg', 160, '',
              'cd %s && ( [ -f ddpg_direct_pool.npz ] || cp td3_direct_pool.npz ddpg_direct_pool.npz ) && '
              '( [ -f ddpg_direct_val.npz ] || cp td3_direct_val.npz ddpg_direct_val.npz ) && '
              'python3 %s/td3.py 6000 ddpg_direct 110 1 direct ddpg > ddpg.log 2>&1; tail -2 ddpg.log; '
              'grep -q TRAINING_FINISHED ddpg.log || exit 3; cp ddpg_direct.npz ddpg_direct_log.json ddpg_direct_test.json %s/'
              % (W, P, P)))
    for topo, env in (('3s1p', 'PV_NMOD=3 BAT_NCELL=60'), ('4s1p', 'PV_NMOD=4 BAT_NCELL=60')):
        J.append(('02_td3_%s' % topo, 160, '',
                  'cd %s && %s python3 %s/td3.py 6000 td3_%s 110 1 > td3_%s.log 2>&1; tail -2 td3_%s.log; '
                  'grep -q TRAINING_FINISHED td3_%s.log || exit 3; cp td3_%s.npz td3_%s_log.json td3_%s_test.json %s/'
                  % (W, env, P, topo, topo, topo, topo, topo, topo, topo, P)))
    for d in range(7):
        J.append(('10_weektab_%d' % d, 90, '', 'python3 ext.py weektab %d' % d))
    for m in ('TD3-IC-H', 'ACS-IC-H', 'SA-IC', 'LL-2S', 'QL-MPPT', 'DDPG-direct'):
        need = {'QL-MPPT': 'ql_table.npy', 'DDPG-direct': 'ddpg_direct.npz'}.get(m, '')
        for k in range(5):
            J.append(('20_stat_%s_%d' % (m, k), 60, need, 'python3 ext.py stat "%s" %d' % (m, k)))
    for m in ('ACS-IC-H', 'TD3-IC-H'):
        for s in ('0', '0.002', '0.005', '0.01', '0.015', '0.02'):
            J.append(('30_noise_%s_%s' % (m, s), 60, '', 'python3 ext.py noise "%s" %s' % (m, s)))
    for m in ('PSO', 'GWO-P&O', 'CS', 'ACS-IC', 'TD3-IC', 'TD3-direct'):
        for s in ('0.015', '0.02'):
            J.append(('31_noise_%s_%s' % (m.replace('&', 'n'), s), 60, '', 'python3 ext.py noise "%s" %s' % (m, s)))
    J.append(('40_e2', 60, 'ql_table.npy;ddpg_direct.npz', 'python3 ext.py e2'))
    for topo in ('2s3p', '3s1p', '4s1p'):
        for m in ('P&O', 'PSO', 'GWO-P&O', 'CS', 'SA-IC', 'LL-2S', 'ACS-IC', 'Scan-IC', 'TD3-IC', 'TD3-IC-H'):
            need = 'td3_%s.npz' % topo if (topo != '2s3p' and m.startswith('TD3')) else ''
            J.append(('50_topo_%s_%s' % (topo, m.replace('&', 'n')), 90 if topo == '4s1p' else 60, need,
                      'python3 ext.py topo %s "%s"' % (topo, m)))
    weekneed = ';'.join(os.path.join(WORK, 'week', 'pg_%d.npy' % d) for d in range(7))
    for m in ('P&O', 'PSO', 'GWO-P&O', 'CS', 'SA-IC', 'LL-2S', 'QL-MPPT', 'DDPG-direct', 'ACS-IC', 'ACS-IC-H',
              'TD3-IC', 'TD3-IC-H', 'TD3-direct'):
        need = weekneed + {'QL-MPPT': ';ql_table.npy', 'DDPG-direct': ';ddpg_direct.npz'}.get(m, '')
        J.append(('61_weekB_%s' % m.replace('&', 'n'), 30, need, 'python3 ext.py week "%s"' % m))
    J.append(('90_timing', 100, 'ql_table.npy;ddpg_direct.npz', 'python3 ext.py timing'))
    return J


def jobs_ees():
    P = '"%s"' % HERE
    W = '"%s"' % WORK
    J = []
    for k in (2, 6, 8):
        J.append(('00_ees_td3_k%d' % k, 150, '',
                  'cd %s && TD3_KRL=%d python3 %s/td3.py 6000 td3_k%d 110 1 > td3_k%d.log 2>&1; tail -2 td3_k%d.log; '
                  'grep -q TRAINING_FINISHED td3_k%d.log || exit 3; cp td3_k%d.npz td3_k%d_log.json td3_k%d_test.json %s/'
                  % (W, k, P, k, k, k, k, k, k, k, P)))
    J += [('10_ees_traj', 120, '', 'python3 ees.py traj'), ('10_ees_policymap', 90, '', 'python3 ees.py policymap'),
          ('10_ees_acsconv', 20, '', 'python3 ees.py acsconv')]
    grid = {'acs_n': ['3', '4', '5', '6', '9', '12'], 'acs_step': ['0.1', '0.25', '0.5', '0'], 'acs_iters': ['2', '4', '8', '12'],
            'td3_k': ['0', '2', '4', '6', '8'], 'retrig_acs': ['0.05', '0.1', '0.15', '0.2'],
            'retrig_td3': ['0.05', '0.1', '0.15', '0.2'], 'db': ['0', '0.0025', '0.005', '0.01', '0.02'],
            'vs': ['0', '0.05', '0.15', '0.3']}
    for prm, vals in grid.items():
        for v in vals:
            env, need = '', ''
            if prm == 'td3_k' and v not in ('0', '4'):
                env, need = 'TD3_KRL=%s ' % v, 'td3_k%s.npz' % v
            for s in range(5):
                J.append(('20_ees_sweep_%s_%s_%d' % (prm, v, s), 20, need, '%spython3 ees.py sweep %s %s %d' % (env, prm, v, s)))
            if prm in ('retrig_acs', 'retrig_td3', 'db', 'vs'):
                J.append(('21_ees_sweepn_%s_%s' % (prm, v), 20, '', 'python3 ees.py sweepn %s %s' % (prm, v)))
                J.append(('22_ees_sweepdyn_%s_%s' % (prm, v), 60, '', 'python3 ees.py sweepdyn %s %s' % (prm, v)))
    seasons = ('spring', 'summer', 'autumn', 'winter')
    for sn in seasons:
        for d in range(7):
            J.append(('30_ees_seasontab_%s_%d' % (sn, d), 60, '', 'python3 ees.py seasontab %s %d' % (sn, d)))
    for sn in seasons:
        need = ';'.join(os.path.join(WORK, 'season', 'pg_%s_%d.npy' % (sn, d)) for d in range(7))
        for m in ('P&O', 'PSO', 'GWO-P&O', 'CS', 'SA-IC', 'LL-2S', 'ACS-IC', 'TD3-IC', 'TD3-IC-H', 'TD3-direct'):
            J.append(('40_ees_season_%s_%s' % (sn, m.replace('&', 'n')), 30, need, 'python3 ees.py season "%s" %s' % (m, sn)))
    for sn in ('summer', 'winter'):         # ESS sizing study (summer and winter weeks)
        need = ';'.join(os.path.join(WORK, 'season', 'pg_%s_%d.npy' % (sn, d)) for d in range(7))
        for m in ('P&O', 'PSO', 'ACS-IC', 'TD3-IC'):
            for cap in ('2400', '7200', '9600'):
                J.append(('41_ees_ess_%s_%s_%s' % (sn, m.replace('&', 'n'), cap), 30, need,
                          'python3 ees.py season "%s" %s %s' % (m, sn, cap)))
    return J


def jobs_year():
    """Representative year: one week per month, PV power profiles of five trackers (year.py)."""
    J = []
    for m in (2, 3, 5, 6, 8, 9, 11, 12):
        for d in range(7):
            J.append(('50_year_tab_m%02d_%d' % (m, d), 60, '', 'python3 year.py tab %d %d' % (m, d)))
    key = {1: 'winter', 4: 'spring', 7: 'summer', 10: 'autumn'}
    for m in range(1, 13):
        need = ';'.join(os.path.join(WORK, 'season', 'pg_%s_%d.npy' % (key.get(m, 'm%02d' % m), d)) for d in range(7))
        for meth in ('TD3-IC', 'P&O', 'PSO', 'ACS-IC', 'GWO-P&O'):
            J.append(('51_year_ppv_m%02d_%s' % (m, meth.replace('&', 'n')), 45, need, 'python3 year.py ppv "%s" %d' % (meth, m)))
    return J


def init(which='ext'):
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)
    existing = {os.path.basename(f) for k in ('todo', 'run', 'done') for f in glob.glob(os.path.join(DIRS[k], '*'))}
    n = 0
    for name, est, need, cmd in {'ees': jobs_ees, 'year': jobs_year}.get(which, jobs)():
        if name in existing:
            continue
        open(os.path.join(DIRS['todo'], name), 'w').write('est=%d\nneeds=%s\ncmd=%s\n' % (est, need, cmd)); n += 1
    print('jobs added:', n)


def reset():
    for f in glob.glob(os.path.join(DIRS['run'], '*')):
        os.rename(f, os.path.join(DIRS['todo'], os.path.basename(f).split('@')[0]))


def parse(path):
    d = {}
    for line in open(path):
        if '=' in line:
            k, v = line.rstrip('\n').split('=', 1); d[k] = v
    return d


def ready(job):
    for p in filter(None, job.get('needs', '').split(';')):
        if not os.path.exists(p if os.path.isabs(p) else os.path.join(HERE, p)):
            return False
    return True


def work(budget, wid):
    t_end = time.time() + float(budget)
    while True:
        left = t_end - time.time()
        picked = None
        for f in sorted(glob.glob(os.path.join(DIRS['todo'], '*'))):
            try:
                job = parse(f)
            except OSError:
                continue
            if float(job['est']) > left or not ready(job):
                continue
            dst = os.path.join(DIRS['run'], os.path.basename(f) + '@' + wid)
            try:
                os.rename(f, dst)
            except OSError:
                continue
            picked = (dst, job); break
        if picked is None:
            return
        dst, job = picked
        name = os.path.basename(dst).split('@')[0]
        env = dict(os.environ, DEADLINE=str(t_end), WORK=WORK, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1')
        t0 = time.time()
        try:
            r = subprocess.run(['bash', '-c', job['cmd']], cwd=HERE, env=env, capture_output=True, text=True,
                               timeout=max(5.0, t_end - time.time()))
            code, out = r.returncode, (r.stdout + r.stderr)
        except subprocess.TimeoutExpired as e:
            code, out = 3, 'TIMEOUT\n'
        open(os.path.join(DIRS['log'], name + '.log'), 'a').write(out)
        tgt = 'done' if code == 0 else ('todo' if code == 3 else 'failed')
        os.rename(dst, os.path.join(DIRS[tgt], name))
        last = [l for l in out.strip().splitlines() if l.strip()][-1:] or ['']
        print('[w%s] %-34s %-6s %5.0fs  %s' % (wid, name, tgt, time.time() - t0, last[0][:110]), flush=True)


def status():
    for k in ('todo', 'run', 'done', 'failed'):
        fs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(DIRS[k], '*')))
        print('%-7s %3d  %s' % (k, len(fs), ' '.join(fs[:12]) + (' ...' if len(fs) > 12 else '')))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'init': init(sys.argv[2] if len(sys.argv) > 2 else 'ext')
    elif c == 'reset': reset()
    elif c == 'work': work(sys.argv[2], sys.argv[3])
    else: status()
