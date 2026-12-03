"""
MPPT controllers. Interface (all controllers output a PV-voltage reference for the cascaded
voltage/current loop of the boost converter):
    Vref0 = ctrl.start(vbat)            # first reference
    Vref  = ctrl.step(v, i, vbat)       # called once per sampling period with measurements
Global methods search in normalised PV voltage x = V / V_oc,array(STC).
"""
import os
import numpy as np
from pvmodel import V_ARR_STC, P_ARR_STC, N_SUB

X_MIN, X_MAX = 0.08, 1.0
V_MIN, V_MAX = X_MIN * V_ARR_STC, X_MAX * V_ARR_STC


def x2d(x, vbat=None):
    """normalised voltage -> PV voltage reference [V]"""
    return float(np.clip(x * V_ARR_STC, V_MIN, V_MAX))


# ------------------------------------------------------------------ conventional
class PandO:
    name = 'P&O'

    def __init__(self, dV=0.6, x0=0.8):
        self.dD, self.x0 = dV, x0

    def start(self, vbat):
        self.D = x2d(self.x0); self.Pp = None; self.dir = 1.0   # +1: raise V
        return self.D

    def step(self, v, i, vbat):
        P = v * i
        if self.Pp is not None and P < self.Pp:
            self.dir = -self.dir
        self.Pp = P
        self.D = float(np.clip(self.D + self.dir * self.dD, V_MIN, V_MAX))
        return self.D


class IncCond:
    name = 'IncCond'

    def __init__(self, dV=0.6, x0=0.8, eps=0.02):
        self.dD, self.x0, self.eps = dV, x0, eps

    def start(self, vbat):
        self.D = x2d(self.x0); self.vp = None; self.ip = None
        return self.D

    def step(self, v, i, vbat):
        self.D = ic_update(self, v, i, self.dD, self.eps)
        return self.D


def ic_update(obj, v, i, dV, eps, vs_gain=0.0, dV_max=1.5):
    """One incremental-conductance move on the voltage reference obj.D (volts).
    vs_gain > 0 gives a variable step  dV_k = clip(vs_gain*|dP/dV|, dV, dV_max)."""
    V = obj.D
    if i < 0.02:                                    # open-circuit guard: reference above V_oc -> step down
        obj.vp, obj.ip = v, i
        return float(np.clip(min(V, v) - dV, V_MIN, V_MAX))
    if obj.vp is not None:
        dv, di = v - obj.vp, i - obj.ip
        if abs(dv) < 0.2 * dV:
            if abs(di) > 0.01 * max(i, 0.1):
                V += dV if di > 0 else -dV          # irradiance up -> raise V
        else:
            g = di / dv + i / max(v, 1e-3)
            if abs(g) > eps * i / max(v, 1e-3):
                step = dV
                if vs_gain:
                    dPdV = (v * i - obj.vp * obj.ip) / dv
                    # predicted power change of one move kept below 5 % (< re-trigger threshold)
                    lim = 0.05 * v * i / max(abs(dPdV), 1e-6)
                    step = float(np.clip(min(vs_gain * abs(dPdV), lim), dV, dV_max))
                V += step if g > 0 else -step       # left of MPP (dP/dV>0) -> raise V
    else:
        V += dV
    obj.vp, obj.ip = v, i
    return float(np.clip(V, V_MIN, V_MAX))


def ic_ref_update(obj, v, i, dV, vs_gain=0.0, dV_max=1.5):
    """Reference-based variable-step IncCond for the local stage.
    The cascaded loop tracks V_ref closely, so dP/dV is formed from the commanded increment
    (P_k - P_{k-1}) / (V_ref,k - V_ref,k-1) instead of the noisy measured dv; sign(dP/dV) equals
    sign(dI/dV + I/V), i.e. the incremental-conductance condition."""
    V = obj.D
    if i < 0.02:                                    # open-circuit guard
        obj.vp, obj.ip = v, i
        return float(np.clip(min(V, v) - dV, V_MIN, V_MAX))
    P = v * i
    if obj.Vprev is not None and abs(V - obj.Vprev) > 1e-6:
        dPdV = (P - obj.Pp) / (V - obj.Vprev)
        step = dV
        if vs_gain and abs(P - obj.Pp) > getattr(obj, 'db', 0.005) * P:  # noise dead-band: small dP -> minimum step
            lim = 0.05 * P / max(abs(dPdV), 1e-6)   # predicted power change of one move <= 5 %
            step = float(np.clip(min(vs_gain * abs(dPdV), lim), dV, dV_max))
        Vn = V + (step if dPdV > 0 else -step)
    else:
        Vn = V + dV
    obj.vp, obj.ip, obj.Pp, obj.Vprev = v, i, P, V
    return float(np.clip(Vn, V_MIN, V_MAX))


# ------------------------------------------------------------------ global framework
class GlobalLocal:
    """Global search (generator) -> local stage (hold or IncCond) -> re-trigger on power change."""
    local = 'hold'
    dD_local = 0.15      # V, minimum step of the variable-step IncCond local stage
    vs_gain = 0.15       # V per (W/V)
    retrig = 0.10
    period = None        # optional periodic re-scan (number of local-stage samples)

    def search(self, rng):           # generator: yields x, receives P
        raise NotImplementedError

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def start(self, vbat):
        self.evals = 0
        self.searches = 0
        return self._begin(vbat)

    def _begin(self, vbat):
        self.mode = 'global'
        self.searches += 1
        self.gen = self.search(self.rng)
        self.x = next(self.gen)
        self.best_x, self.best_p = self.x, -1.0
        return x2d(self.x, vbat)

    robust = False       # noise-robust variant: confirmed re-trigger (two consecutive deviating samples)
    hold_max = 80        # hold-mode re-check period (samples)

    def step(self, v, i, vbat):
        P = v * i
        self.meas = (v, i)                        # available to search generators that need V and I
        if self.mode == 'global':
            self.evals += 1
            if P > self.best_p:
                self.best_p, self.best_x = P, self.x
            try:
                self.x = self.gen.send(P)
                return x2d(self.x, vbat)
            except StopIteration:
                self.mode = 'local'
                self.Pref = self.best_p
                hx = getattr(self, 'force_x', None)   # methods whose first stage ends at a computed point
                self.force_x = None
                self.D = x2d(self.best_x if hx is None else hx, vbat)
                self.vp = None; self.ip = None; self.first_local = True; self.nloc = 0
                self.po_prev = None; self.po_dir = 1.0; self.Vprev = None; self.Pp = None
                self.holding = False; self.rev = 0; self.last_dir = 0.0; self.hist = []; self.dirs = []; self.pending = False
                self.plast = []
                return self.D
        # ---- local / hold stage ----
        if self.first_local:                      # first sample at the chosen point: verify against search
            if abs(P - self.best_p) > self.retrig * max(self.best_p, 1.0) and not getattr(self, 'no_verify', False):
                if not self.robust or self.pending:
                    return self._begin(vbat)
                self.pending = True               # robust variant: verify with a second sample
                return self.D
            self.first_local = False
        elif abs(P - self._pref()) > self.retrig * max(self._pref(), 1.0):
            if not self.robust or self.pending:
                return self._begin(vbat)          # sudden change between consecutive samples -> new search
            self.pending = True                   # robust variant: wait for a second deviating sample
            return self.D
        self.pending = False
        self.Pprev = P
        self.plast = (getattr(self, 'plast', []) + [P])[-4:] if self.robust else [P]
        self.nloc += 1
        if self.period and self.nloc >= self.period:
            return self._begin(vbat)
        if self.local == 'ich':
            return self._ic_hold(v, i, P)
        if self.local == 'ic':
            self.D = ic_ref_update(self, v, i, self.dD_local, vs_gain=self.vs_gain)
        elif self.local == 'po':                  # fixed-step P&O local stage (used by GWO-P&O)
            if getattr(self, 'po_prev', None) is not None and P < self.po_prev:
                self.po_dir = -self.po_dir
            self.po_prev = P
            self.D = float(np.clip(self.D + self.po_dir * self.dV_po, V_MIN, V_MAX))
        return self.D

    def _pref(self):
        """Reference power of the re-trigger test: previous sample (standard) or mean of the last four (robust)."""
        return float(np.mean(self.plast)) if self.robust and getattr(self, 'plast', None) else self.Pprev

    def _ic_hold(self, v, i, P):
        """Noise-robust local stage: variable-step IncCond until the direction has reversed at least three times
        within the last six moves; then a least-squares probe (references V_c - d, V_c, V_c + d, three cycles, extended to
        at most twelve cycles while the standard error of the vertex exceeds d/3) fits a parabola
        P = a dV^2 + b dV + c and moves to its vertex (repeated while |shift| > d/2, at most six probes, |shift| <= 3d; uphill by 3d without curvature); the reference is
        then held. The hold is left when the power leaves an adaptive band max(3 %, 4 sigma_hat) for three
        consecutive samples or after hold_max samples, and a new probe starts at the held reference."""
        dlt = self.probe_rel * V_ARR_STC
        if self.holding == 'probe':
            self.pbuf.append((self.D - self.Vc, P))
            if len(self.pbuf) % 9:
                self.D = self.Vc + (-dlt, 0.0, dlt)[len(self.pbuf) % 3]
                return self.D
            dv, pp = np.array(self.pbuf).T
            (a2, b1, c0), cov = np.polyfit(dv, pp, 2, cov='unscaled')
            res = pp - np.polyval((a2, b1, c0), dv)
            s2 = float(np.sum(res ** 2)) / max(len(pp) - 3, 1)
            self.sig = max(float(np.sqrt(s2)) / max(float(np.mean(pp)), 1.0), 0.003)
            shift = -b1 / (2 * a2) if a2 < 0 else np.sign(b1) * 3 * dlt   # no curvature: move uphill by 3d
            # standard error of the vertex; extend the probe (up to 36 samples) while it exceeds d/3
            se = np.sqrt(s2 * cov[1, 1]) / (2 * abs(a2)) if a2 < 0 else np.inf
            if se > dlt / 3 and len(self.pbuf) < 36 and abs(shift) < 3 * dlt:
                self.D = self.Vc - dlt
                return self.D
            shift = float(np.clip(shift, -3 * dlt, 3 * dlt))
            self.nprobe += 1
            Vn = float(np.clip(self.Vc + shift, V_MIN, V_MAX))
            if abs(shift) > 0.5 * dlt and self.nprobe < self.max_probe:
                self._probe(Vn, dlt); return self.D
            self.D = Vn; self.holding = 'hold'; self.hold_buf = []; self.hold_out = 0
            return self.D
        if self.holding == 'hold':
            buf = self.hold_buf; buf.append(P)
            if len(buf) <= 2:
                self.Phold = float(np.mean(buf)); return self.D
            band = max(0.03, 4.0 * self.sig)
            if abs(P - self.Phold) > band * max(self.Phold, 1.0):
                self.hold_out += 1
            else:
                self.hold_out = 0
                self.Phold = 0.9 * self.Phold + 0.1 * P
            if self.hold_out < 3 and len(buf) < self.hold_max:
                return self.D
            self.nprobe = 0; self._probe(self.D, dlt); return self.D
        V_old = self.D
        self.D = ic_ref_update(self, v, i, self.dD_local, vs_gain=self.vs_gain)
        d = float(np.sign(self.D - V_old))
        self.hist.append(V_old)
        self.dirs = getattr(self, 'dirs', [])[-5:] + [d]
        rev = sum(1 for a_, b_ in zip(self.dirs[:-1], self.dirs[1:]) if a_ * b_ < 0)
        self.last_dir = d
        if rev >= 3 and len(self.hist) >= 4:          # >= 3 reversals within the last six moves
            self.dirs = []
            self.nprobe = 0; self._probe(float(np.mean(self.hist[-4:])), dlt)
        return self.D

    max_probe = 6              # probes per hold entry
    probe_rel = 0.008          # probe amplitude relative to V_oc,array(STC) (0.59 V for the 2s array)

    def _probe(self, Vc, dlt):
        self.holding = 'probe'; self.Vc = Vc; self.pbuf = []
        self.D = float(np.clip(Vc - dlt, V_MIN, V_MAX))


class PSO(GlobalLocal):
    name = 'PSO'

    def __init__(self, n=5, w=0.4, c1=1.2, c2=1.6, iters=12, tol=0.01, seed=0):
        super().__init__(seed)
        self.n, self.w, self.c1, self.c2, self.iters, self.tol = n, w, c1, c2, iters, tol

    def search(self, rng):
        n = self.n
        x = np.linspace(0.15, 0.95, n)
        vel = np.zeros(n)
        pb_x, pb_p = x.copy(), np.full(n, -1.0)
        for it in range(self.iters):
            for k in range(n):
                p = yield float(x[k])
                if p > pb_p[k]:
                    pb_p[k], pb_x[k] = p, x[k]
            g = pb_x[np.argmax(pb_p)]
            if np.max(np.abs(x - g)) < self.tol:
                break
            r1, r2 = rng.random(n), rng.random(n)
            vel = self.w * vel + self.c1 * r1 * (pb_x - x) + self.c2 * r2 * (g - x)
            x = np.clip(x + vel, X_MIN, X_MAX)


class GWO_PO(GlobalLocal):
    """Grey-wolf optimiser global search followed by fixed-step P&O (after Bilal et al. 2025)."""
    name = 'GWO-P&O'
    local = 'po'
    dV_po = 0.3

    def __init__(self, n=5, iters=10, tol=0.01, seed=0):
        super().__init__(seed)
        self.n, self.iters, self.tol = n, iters, tol

    def search(self, rng):
        n = self.n
        x = np.linspace(0.15, 0.95, n)
        f = np.zeros(n)
        for k in range(n):
            f[k] = yield float(x[k])
        for it in range(self.iters):
            a = 2.0 * (1 - it / self.iters)
            lead = x[np.argsort(f)[::-1][:3]]                  # alpha, beta, delta wolves
            xn = np.zeros(n)
            for k in range(n):
                cand = []
                for L in lead:
                    A = 2 * a * rng.random() - a; C = 2 * rng.random()
                    cand.append(L - A * abs(C * L - x[k]))
                xn[k] = np.clip(np.mean(cand), X_MIN, X_MAX)
            for k in range(n):
                p = yield float(xn[k])
                x[k], f[k] = xn[k], p
            if np.ptp(x) < self.tol:
                break


def levy(rng, beta, size):
    from math import gamma, sin, pi
    sig = (gamma(1 + beta) * sin(pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.standard_normal(size) * sig
    v = rng.standard_normal(size)
    return u / np.abs(v) ** (1 / beta)


class CuckooSearch(GlobalLocal):
    """Standard CS-MPPT (random init, fixed alpha and pa, hold at best) - baseline of Sahu et al."""
    name = 'CS'

    def __init__(self, n=5, alpha=0.8, pa=0.25, beta=1.5, iters=12, tol=0.01, seed=0):
        super().__init__(seed)
        self.n, self.alpha, self.pa, self.beta, self.iters, self.tol = n, alpha, pa, beta, iters, tol

    def search(self, rng):
        n = self.n
        x = rng.uniform(0.1, 0.95, n)
        f = np.zeros(n)
        for k in range(n):
            f[k] = yield float(x[k])
        for it in range(self.iters):
            b = np.argmax(f)
            # Levy flights around the best nest
            xn = np.clip(x + self.alpha * levy(rng, self.beta, n) * (x[b] - x), X_MIN, X_MAX)
            for k in range(n):
                if k == b:
                    continue
                p = yield float(xn[k])
                if p > f[k]:
                    x[k], f[k] = xn[k], p
            # abandon a fraction pa of worse nests
            ab = rng.random(n) < self.pa
            ab[np.argmax(f)] = False
            if ab.any():
                i1, i2 = rng.permutation(n), rng.permutation(n)
                xn = np.clip(x + rng.random(n) * (x[i1] - x[i2]), X_MIN, X_MAX)
                for k in np.where(ab)[0]:
                    p = yield float(xn[k])
                    if p > f[k]:
                        x[k], f[k] = xn[k], p
            if np.max(x) - np.min(x) < self.tol:
                break


class ACS_IC(GlobalLocal):
    """Proposed hybrid: adaptive cuckoo search (deterministic spread init, decaying Levy step and pa,
    stagnation-based early stop) followed by fine incremental-conductance tracking."""
    name = 'ACS-IC (proposed)'
    local = 'ic'

    def __init__(self, n=6, a_max=0.9, a_min=0.15, pa_max=0.35, pa_min=0.05, beta=1.5,
                 iters=8, tol=0.03, stall=1, init='peak', step_max=0.25, seed=0):
        super().__init__(seed)
        self.__dict__.update(dict(n=n, a_max=a_max, a_min=a_min, pa_max=pa_max, pa_min=pa_min,
                                  beta=beta, iters=iters, tol=tol, stall=stall, init=init, step_max=step_max))

    def search(self, rng):
        n = self.n
        if self.init == 'peak':
            # physics-informed init: candidate peaks lie near m*0.8*Voc,sub (m = 1..N_SUB) -> one nest each
            x = np.arange(1, N_SUB + 1) * 0.8 / N_SUB * 1.04
            if n < N_SUB:
                x = x[np.linspace(0, N_SUB - 1, n).round().astype(int)]
            elif n > N_SUB:                       # parameter study: extra nests between the peak positions
                x = np.linspace(x[0], x[-1], n)
            n = len(x)
        else:
            x = np.linspace(0.15, 0.90, n)
        f = np.zeros(n)
        for k in range(n):
            f[k] = yield float(x[k])
        best, stall = f.max(), 0
        for it in range(self.iters):
            r = it / max(self.iters - 1, 1)
            alpha = self.a_max * (self.a_min / self.a_max) ** r
            pa = self.pa_max - (self.pa_max - self.pa_min) * r
            b = np.argmax(f)
            step = alpha * levy(rng, self.beta, n) * (x[b] - x)
            if self.step_max:
                step = np.clip(step, -self.step_max, self.step_max)   # bounded Levy flight
            xn = np.clip(x + step, X_MIN, X_MAX)
            for k in range(n):
                if k == b:
                    continue
                p = yield float(xn[k])
                if p > f[k]:
                    x[k], f[k] = xn[k], p
            # elite-preserving abandonment: worst nests restart near the elite with a small random walk
            nab = int(round(pa * n))
            if nab:
                worst = np.argsort(f)[:nab]
                b = np.argmax(f)
                for k in worst:
                    xn_k = float(np.clip(x[b] + alpha * 0.25 * rng.standard_normal(), X_MIN, X_MAX))
                    p = yield xn_k
                    if p > f[k]:
                        x[k], f[k] = xn_k, p
            if f.max() > best * 1.002:
                best, stall = f.max(), 0
            else:
                stall += 1
            top = np.argsort(f)[-3:]
            if stall >= self.stall or np.ptp(x[top]) < self.tol:
                break


# ------------------------------------------------------------------ DRL global search
K_SCAN = N_SUB                     # physics-informed coarse scan (one point per possible peak)
X_SCAN = np.arange(1, N_SUB + 1) * 0.8 / N_SUB * 1.04
K_RL = int(os.environ.get('TD3_KRL', 4))   # refinement samples chosen by the TD3 actor (4; sweep via TD3_KRL)
K_DRL = K_SCAN + K_RL              # total samples of the DRL global stage


def a2x(a):
    return X_MIN + (X_MAX - X_MIN) * (float(a) + 1.0) / 2.0


def drl_obs(hx, hp, K=K_DRL):
    """Permutation-invariant observation: samples sorted by voltage, powers relative to the best."""
    t = len(hx)
    o = np.zeros(3 + 3 * K)
    o[0] = t / K
    if t:
        hp_a = np.asarray(hp); hx_a = np.asarray(hx)
        b = int(np.argmax(hp_a)); pb = max(hp_a[b], 1e-6)
        o[1] = hx_a[b]
        o[2] = hp_a[b] / P_ARR_STC
        idx = np.argsort(hx_a)
        for j, k in enumerate(idx):
            o[3 + 3 * j:6 + 3 * j] = (hx_a[k], hp_a[k] / pb, 1.0)
    return o


class TD3_IC(GlobalLocal):
    """Proposed DRL scheme: physics-informed coarse scan (K_SCAN points), then a TD3 actor chooses
    K_RL refinement samples from the observed scan; IncCond starts from the best sample."""
    name = 'TD3-IC (proposed)'
    local = 'ic'
    scan = tuple(X_SCAN)
    k_rl = K_RL

    def __init__(self, actor, seed=0):
        super().__init__(seed)
        self.actor = actor

    def search(self, rng):
        hx, hp = [], []
        K = len(self.scan) + self.k_rl
        for x in self.scan:
            p = yield float(x)
            hx.append(float(x)); hp.append(p)
        for t in range(self.k_rl):
            x = a2x(self.actor(drl_obs(hx, hp, K)))
            p = yield x
            hx.append(x); hp.append(p)


K_DIRECT = 12


class TD3Direct(TD3_IC):
    """Baseline: pure DRL global search (no physics-informed scan), K_DIRECT samples chosen by TD3."""
    name = 'TD3-direct'
    scan = ()
    k_rl = K_DIRECT


class ScanIC(GlobalLocal):
    """Ablation: the same physics-informed coarse scan as TD3-IC but without the learned refinement."""
    name = 'Scan-IC (ablation)'
    local = 'ic'

    def search(self, rng):
        for x in X_SCAN:
            p = yield float(x)


class SweepPO(GlobalLocal):
    """Conventional practice of commercial inverters: a periodic full voltage sweep (n_sweep equally spaced
    points over [X_MIN, X_MAX]) followed by fixed-step P&O at the best sweep point; no learning."""
    name = 'P&O-sweep'
    local = 'po'
    dV_po = 0.6                               # same step as the plain P&O baseline
    n_sweep = 25

    def search(self, rng):
        for x in np.linspace(X_MIN, X_MAX, self.n_sweep):
            p = yield float(x)


# ------------------------------------------------------------------ additional literature baselines
class SA_IC(GlobalLocal):
    """Simulated-annealing global search (after Lyden & Haque 2016) followed by the IncCond local stage."""
    name = 'SA-IC'
    local = 'ic'

    def __init__(self, n_iter=30, x0=0.8, T0=0.10, cool=0.88, s0=0.30, s_min=0.03, seed=0):
        super().__init__(seed)
        self.__dict__.update(dict(n_iter=n_iter, x0=x0, T0=T0, cool=cool, s0=s0, s_min=s_min))

    def search(self, rng):
        cx = self.x0
        cp = yield float(cx)
        bp = cp; T = self.T0; s = self.s0
        for k in range(self.n_iter - 1):
            xn = float(np.clip(cx + s * rng.standard_normal(), X_MIN, X_MAX))
            pn = yield xn
            bp = max(bp, pn)
            d = (pn - cp) / max(bp, 1.0)
            if d > 0 or rng.random() < np.exp(d / T):
                cx, cp = xn, pn
            T *= self.cool; s = max(self.s_min, s * 0.92)


class LoadLine2S(GlobalLocal):
    """Two-stage tracker after Kobayashi et al. (2006): measure V_oc and I_sc, move to the intersection of the
    I-V curve with the load line I = (I_sc/V_oc) V (bisection, 4 samples), then the IncCond local stage."""
    name = 'LL-2S'
    local = 'ic'
    n_bis = 4
    no_verify = True                          # hand-over point is computed, not the best sample

    def search(self, rng):
        yield float(X_MAX)                       # reference above V_oc -> open circuit
        voc = max(self.meas[0], 5.0)
        yield float(X_MIN)                       # near short circuit
        isc = max(self.meas[1], 0.05)
        k = isc / voc
        lo, hi = X_MIN * V_ARR_STC, min(voc, V_MAX)
        for _ in range(self.n_bis):
            mid = 0.5 * (lo + hi)
            yield float(mid / V_ARR_STC)
            v, i = self.meas
            if i > k * v:
                lo = mid
            else:
                hi = mid
        self.force_x = 0.5 * (lo + hi) / V_ARR_STC


class QLearningMPPT:
    """Tabular Q-learning MPPT (after Kofinas et al. 2017 and Chou et al. 2019): state = (voltage bin,
    sign of the last power change, last move direction), action = voltage step; greedy policy at run time."""
    name = 'QL-MPPT'
    ACTIONS = np.array([-2.0, -0.6, -0.15, 0.15, 0.6, 2.0])
    NV = 12

    def __init__(self, Q=None, x0=0.8, eps=0.0, seed=0):
        self.Q = np.zeros((self.NV * 3 * 2, len(self.ACTIONS))) if Q is None else Q
        self.x0, self.eps = x0, eps
        self.rng = np.random.default_rng(seed)

    def state(self, v, dP, P):
        vb = int(np.clip(v / V_ARR_STC * self.NV, 0, self.NV - 1))
        s1 = 0 if dP < -0.005 * max(P, 1.0) else (2 if dP > 0.005 * max(P, 1.0) else 1)
        s2 = 1 if self.last_a >= 3 else 0
        return (vb * 3 + s1) * 2 + s2

    def start(self, vbat):
        self.D = x2d(self.x0); self.Pp = None; self.last_a = 3; self.s = None; self.a = None
        return self.D

    def step(self, v, i, vbat):
        P = v * i
        dP = 0.0 if self.Pp is None else P - self.Pp
        s = self.state(v, dP, P)
        if self.eps and self.rng.random() < self.eps:
            a = int(self.rng.integers(len(self.ACTIONS)))
        else:
            a = int(np.argmax(self.Q[s]))
        self.s_prev, self.a_prev, self.r = self.s, self.a, dP / P_ARR_STC * 100.0
        self.s, self.a = s, a
        self.Pp = P; self.last_a = a
        self.D = float(np.clip(self.D + self.ACTIONS[a], V_MIN, V_MAX))
        return self.D


def make_controllers(actor=None, seed=0):
    c = [PandO(), IncCond(), PSO(seed=seed), CuckooSearch(seed=seed), ACS_IC(seed=seed)]
    if actor is not None:
        c.append(TD3_IC(actor, seed=seed))
    return c
