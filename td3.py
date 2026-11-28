"""
TD3 (Twin Delayed DDPG) implemented in pure numpy, trained to perform the global-search stage of
GMPPT on randomly shaded PV arrays (quasi-static plant).

usage:  python td3.py [episodes] [out_prefix]
"""
import sys, time, json
import numpy as np
from pvmodel import random_pattern, array_iv_table, table_stats, hill_power, V_GRID, N_SUB
from plant import QuasiStaticPV, ocv
from mppt import drl_obs, a2x, x2d, K_DRL, X_SCAN, K_RL, K_DIRECT


# ------------------------------------------------------------------ tiny numpy MLP + Adam
class MLP:
    def __init__(self, sizes, rng, out_act=None):
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            lim = np.sqrt(6.0 / (sizes[i] + sizes[i + 1]))
            self.W.append(rng.uniform(-lim, lim, (sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))
        if out_act == 'tanh':
            self.W[-1] *= 0.1
        self.out_act = out_act
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = 0

    def params(self):
        return self.W + self.b

    def set_params(self, ps):
        n = len(self.W)
        self.W = [p.copy() for p in ps[:n]]
        self.b = [p.copy() for p in ps[n:]]

    def forward(self, x):
        self.cache = [x]
        h = x
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                h = np.maximum(z, 0.0)
            else:
                h = np.tanh(z) if self.out_act == 'tanh' else z
            self.cache.append(h)
        return h

    def backward(self, dy):
        """returns (grads list aligned with params(), dx)"""
        gW = [None] * len(self.W); gb = [None] * len(self.b)
        d = dy
        if self.out_act == 'tanh':
            d = d * (1.0 - self.cache[-1] ** 2)
        for i in reversed(range(len(self.W))):
            hin = self.cache[i]
            gW[i] = hin.T @ d
            gb[i] = d.sum(0)
            d = d @ self.W[i].T
            if i > 0:
                d = d * (self.cache[i] > 0)
        return gW + gb, d

    def adam(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8, clip=5.0):
        self.t += 1
        norm = np.sqrt(sum((g ** 2).sum() for g in grads))
        if norm > clip:
            grads = [g * clip / norm for g in grads]
        ps = self.params()
        for k, (p, g) in enumerate(zip(ps, grads)):
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + eps)

    def soft_update(self, src, tau):
        for p, q in zip(self.params(), src.params()):
            p *= (1 - tau); p += tau * q


class Actor:
    """Callable wrapper used by the controller (deterministic policy)."""

    def __init__(self, net):
        self.net = net

    def __call__(self, obs):
        return float(self.net.forward(obs[None, :])[0, 0])

    def save(self, path):
        np.savez(path, *self.net.params())

    @staticmethod
    def load(path, obs_dim=3 + 3 * K_DRL, hidden=(128, 128)):
        net = MLP([obs_dim, *hidden, 1], np.random.default_rng(0), out_act='tanh')
        d = np.load(path)
        net.set_params([d['arr_%d' % k] for k in range(len(d.files))])
        return Actor(net)


# ------------------------------------------------------------------ environment
STEP_W, TERM_W = 0.05, 6.0    # reward: energy during search (small) + hill reached at hand-over (dominant)

class GlobalSearchEnv:
    """Episode = one random shading pattern; the agent picks K_DRL operating voltages."""

    def __init__(self, pool, rng, noise=0.002, scan=tuple(X_SCAN), k_rl=K_RL):
        self.pool, self.rng, self.noise = pool, rng, noise
        self.scan, self.k_rl = tuple(scan), k_rl
        self.K = len(self.scan) + k_rl

    def reset(self):
        tab, st, hill = self.pool[self.rng.integers(len(self.pool))]
        self.Pg = st['Pg']; self.hill = hill
        self.pv = QuasiStaticPV(tab, noise=self.noise, rng=self.rng)
        self.vb = ocv(self.rng.uniform(0.15, 0.95))
        self.hx, self.hp, self.ptrue = [], [], []
        for x in self.scan:                     # coarse scan is part of the environment
            v, i, p = self.pv.operate(x2d(x), self.vb)
            self.hx.append(float(x)); self.hp.append(v * i); self.ptrue.append(p)
        return drl_obs(self.hx, self.hp, self.K)

    def step(self, a):
        x = a2x(a)
        v, i, p = self.pv.operate(x2d(x, self.vb), self.vb)
        self.hx.append(x); self.hp.append(v * i); self.ptrue.append(p)
        r = STEP_W * p / self.Pg
        done = len(self.hx) >= self.K
        if done:
            b = int(np.argmax(self.hp))
            # terminal reward: power of the hill on which the local IncCond stage will start
            r += TERM_W * float(np.interp(x2d(self.hx[b]), V_GRID, self.hill)) / self.Pg
        return drl_obs(self.hx, self.hp, self.K), r, done


def make_pool(n, seed, frac_uniform=0.1):
    rng = np.random.default_rng(seed)
    pool = []
    for k in range(n):
        if rng.random() < frac_uniform:
            G = np.full(N_SUB, rng.uniform(300, 1000)); T = rng.uniform(20, 50)
            tab = array_iv_table(G, T); st = table_stats(tab)
        else:
            G, T, tab, st = random_pattern(rng)
        pool.append((tab, st, hill_power(tab)))
    return pool


# ------------------------------------------------------------------ TD3 (resumable, chunked training)
import pickle, os

HP = dict(gamma=0.9, tau=0.005, lr_a=3e-4, lr_c=1e-3, batch=128, pol_noise=0.2, noise_clip=0.5, delay=2,
          warm=300, cap=200000, hidden=(128, 128), val_every=250, log_every=100)


def _pool_cache(path, n, seed):
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        tab, st, hill = d['tab'], d['st'], d['hill']          # read each array once (NpzFile reloads per access)
        return [(tab[k].astype(float), st[k], hill[k].astype(float)) for k in range(len(tab))]
    pool = make_pool(n, seed)
    np.savez(path, tab=np.array([p[0] for p in pool], np.float32), st=np.array([p[1] for p in pool], dtype=object),
             hill=np.array([p[2] for p in pool], np.float32))
    return pool


def init_state(seed, obs_dim):
    rng = np.random.default_rng(seed)
    h = HP['hidden']
    st = dict(rng=rng, ep=0, it=0, n=0, best_val=-1.0, log=[], ep_ret=[], ep_eff=[],
              actor=MLP([obs_dim, *h, 1], rng, out_act='tanh'), actor_t=MLP([obs_dim, *h, 1], rng, out_act='tanh'),
              q1=MLP([obs_dim + 1, *h, 1], rng), q2=MLP([obs_dim + 1, *h, 1], rng),
              q1_t=MLP([obs_dim + 1, *h, 1], rng), q2_t=MLP([obs_dim + 1, *h, 1], rng),
              S=np.zeros((HP['cap'], obs_dim), np.float32), A=np.zeros((HP['cap'], 1), np.float32),
              R=np.zeros((HP['cap'], 1), np.float32), S2=np.zeros((HP['cap'], obs_dim), np.float32),
              Dn=np.zeros((HP['cap'], 1), np.float32), t_used=0.0)
    st['actor_t'].set_params(st['actor'].params())
    st['q1_t'].set_params(st['q1'].params()); st['q2_t'].set_params(st['q2'].params())
    return st


def train(episodes=6000, seed=1, out='td3_actor', pool_n=1500, budget=None, direct=False, algo='td3'):
    """Train (or resume) TD3. Stops after `budget` seconds of wall time (state is saved) or when done.
    Returns True when training is finished."""
    t_start = time.time()
    cfg = dict(scan=(), k_rl=K_DIRECT) if direct else dict(scan=tuple(X_SCAN), k_rl=K_RL)
    obs_dim = 3 + 3 * (len(cfg['scan']) + cfg['k_rl'])
    pool = _pool_cache(out + '_pool.npz', pool_n, 1000 + seed)
    val = _pool_cache(out + '_val.npz', 200, 5000 + seed)
    ckpt = out + '_state.pkl'
    if os.path.exists(ckpt):
        st = pickle.load(open(ckpt, 'rb'))
        print('resumed at episode %d' % st['ep'], flush=True)
    else:
        st = init_state(seed, obs_dim)
        print('new training run: %d training / %d validation patterns' % (len(pool), len(val)), flush=True)
    rng = st['rng']
    env = GlobalSearchEnv(pool, rng, **cfg)
    actor, actor_t, q1, q2, q1_t, q2_t = (st[k] for k in ('actor', 'actor_t', 'q1', 'q2', 'q1_t', 'q2_t'))
    S, A, R, S2, Dn = (st[k] for k in ('S', 'A', 'R', 'S2', 'Dn'))
    g = HP; cap, batch = g['cap'], g['batch']
    while st['ep'] < episodes:
        ep = st['ep']
        s = env.reset(); done = False; ret = 0.0
        sig = max(0.1, 0.5 * (1 - ep / (0.7 * episodes)))
        while not done:
            if ep < g['warm']:
                a = rng.uniform(-1, 1)
            else:
                a = float(np.clip(actor.forward(s[None])[0, 0] + sig * rng.standard_normal(), -1, 1))
            s2, r, done = env.step(a)
            k = st['n'] % cap
            S[k], A[k], R[k], S2[k], Dn[k] = s, a, r, s2, float(done)
            st['n'] += 1; s = s2; ret += r
            if ep >= g['warm'] // 2:
                st['it'] += 1
                idx = rng.integers(0, min(st['n'], cap), batch)
                bs, ba, br, bs2, bd = (X[idx].astype(float) for X in (S, A, R, S2, Dn))
                a2 = actor_t.forward(bs2)
                if algo == 'ddpg':                 # DDPG: single critic, no target smoothing, no delay
                    y = br + g['gamma'] * (1 - bd) * q1_t.forward(np.hstack([bs2, a2]))
                    crit = (q1,)
                else:
                    a2 = np.clip(a2 + np.clip(g['pol_noise'] * rng.standard_normal(a2.shape), -g['noise_clip'], g['noise_clip']), -1, 1)
                    x2 = np.hstack([bs2, a2])
                    y = br + g['gamma'] * (1 - bd) * np.minimum(q1_t.forward(x2), q2_t.forward(x2))
                    crit = (q1, q2)
                xb = np.hstack([bs, ba])
                for q in crit:
                    qv = q.forward(xb)
                    gr, _ = q.backward(2 * (qv - y) / batch)
                    q.adam(gr, g['lr_c'])
                if algo == 'ddpg' or st['it'] % g['delay'] == 0:
                    ap = actor.forward(bs)
                    q1.forward(np.hstack([bs, ap]))
                    _, dx = q1.backward(-np.ones((batch, 1)) / batch)
                    gr, _ = actor.backward(dx[:, -1:])
                    actor.adam(gr, g['lr_a'])
                    actor_t.soft_update(actor, g['tau']); q1_t.soft_update(q1, g['tau']); q2_t.soft_update(q2, g['tau'])
        b = int(np.argmax(env.hp))
        st['ep_ret'].append(ret)
        st['ep_eff'].append(float(np.interp(x2d(env.hx[b]), V_GRID, env.hill)) / env.Pg)
        st['ep'] += 1
        if st['ep'] % g['log_every'] == 0:
            le = g['log_every']
            rec = dict(episode=st['ep'], ret=float(np.mean(st['ep_ret'][-le:])),
                       best_ratio=float(np.mean(st['ep_eff'][-le:])), sigma=sig,
                       t=st['t_used'] + time.time() - t_start)
            if st['ep'] % g['val_every'] == 0 and st['ep'] > g['warm']:
                vr = evaluate(Actor(actor), val, **cfg)
                rec['val_mean'], rec['val_success'] = float(vr.mean()), float((vr >= 0.99).mean())
                if rec['val_success'] + rec['val_mean'] > st['best_val']:
                    st['best_val'] = rec['val_success'] + rec['val_mean']
                    Actor(actor).save(out + '.npz'); rec['saved'] = True
            st['log'].append(rec)
            print('ep %5d  return %.3f  hill/GMPP %.4f  sigma %.2f  %.0fs %s' %
                  (rec['episode'], rec['ret'], rec['best_ratio'], sig, rec['t'],
                   ('| val %.4f succ %.3f%s' % (rec['val_mean'], rec['val_success'], ' *' if rec.get('saved') else ''))
                   if 'val_mean' in rec else ''), flush=True)
            if budget and time.time() - t_start > budget:
                break
    st['t_used'] += time.time() - t_start
    json.dump(st['log'], open(out + '_log.json', 'w'), indent=1)
    finished = st['ep'] >= episodes
    pickle.dump(st, open(ckpt, 'wb'), protocol=4)
    return finished


def evaluate(actor, pool, seed=7, scan=tuple(X_SCAN), k_rl=K_RL):
    """Greedy evaluation: returns hand-over hill power / GMPP for every pattern."""
    ratios = []
    for k, (tab, st, hill) in enumerate(pool):
        env = GlobalSearchEnv([(tab, st, hill)], np.random.default_rng(seed + k), scan=scan, k_rl=k_rl)
        s = env.reset(); env.vb = ocv(0.6); done = False
        while not done:
            s, r, done = env.step(actor(s))
        ratios.append(float(np.interp(x2d(env.hx[int(np.argmax(env.hp))]), V_GRID, hill)) / st['Pg'])
    return np.array(ratios)


def scan_only(pool):
    """Reference: hill reached when IncCond starts from the best of the coarse scan only."""
    out = []
    for tab, st, hill in pool:
        env = GlobalSearchEnv([(tab, st, hill)], np.random.default_rng(0)); env.reset()
        out.append(float(np.interp(x2d(env.hx[int(np.argmax(env.hp))]), V_GRID, hill)) / st['Pg'])
    return np.array(out)


if __name__ == '__main__':
    # python td3.py <episodes> <out_prefix> [budget_seconds] [seed] [direct]  (re-run to resume until finished)
    eps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    out = sys.argv[2] if len(sys.argv) > 2 else 'td3_actor'
    budget = float(sys.argv[3]) if len(sys.argv) > 3 and float(sys.argv[3]) > 0 else None
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    direct = len(sys.argv) > 5 and sys.argv[5] == 'direct'
    algo = sys.argv[6] if len(sys.argv) > 6 else 'td3'
    done = train(eps, seed=seed, out=out, budget=budget, direct=direct, algo=algo)
    print('TRAINING_FINISHED' if done else 'CHUNK_DONE', flush=True)
    if done:
        cfg = dict(scan=(), k_rl=K_DIRECT) if direct else dict(scan=tuple(X_SCAN), k_rl=K_RL)
        actor = Actor.load(out + '.npz', obs_dim=3 + 3 * (len(cfg['scan']) + cfg['k_rl']))
        test = make_pool(300, seed=99999)
        r = evaluate(actor, test, **cfg)
        so = scan_only(test)
        res = dict(mean=float(r.mean()), success=float((r >= 0.99).mean()), ge95=float((r >= 0.95).mean()),
                   scan_only_mean=float(so.mean()), scan_only_success=float((so >= 0.99).mean()))
        json.dump(res, open(out + '_test.json', 'w'))
        print('scan-only reference: mean %.4f, >=0.99: %.3f' % (so.mean(), (so >= 0.99).mean()))
        print('TEST (unseen patterns): mean hill/GMPP %.4f, >=0.99: %.3f, >=0.95: %.3f' % (res['mean'], res['success'], res['ge95']))
