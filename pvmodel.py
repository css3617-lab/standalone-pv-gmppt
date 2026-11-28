"""
PV model for a partially shaded standalone PV array (numpy only).

Module: 60-cell, 249 W (same datasheet values as Sahu et al., IJAPE 2024, Table 2)
Array : N_MOD modules in series, each module = 3 sub-strings of 20 cells with a bypass diode.
        Every sub-string can receive a different irradiance -> multi-peak P-V curve.
"""
import numpy as np

q = 1.602176634e-19
kB = 1.380649e-23

# ---- datasheet (STC) ----
DS = dict(Ncell=60, Pmax=249.0, Voc=36.8, Vmp=30.0, Isc=8.83, Imp=8.3,
          Ki=0.0005 * 8.83,   # A/K  (+0.05 %/K)
          Kv=-0.0032 * 36.8)  # V/K  (-0.32 %/K)
import os
N_MOD = int(os.environ.get('PV_NMOD', 2))   # modules in series (default 2; 3 or 4 for the scalability study)
N_PAR = int(os.environ.get('PV_NPAR', 1))   # parallel strings (default 1)
N_SUB_PER_MOD = 3    # bypass-diode sub-strings per module
N_SUB = N_MOD * N_SUB_PER_MOD                # sub-strings per string
GN, TN = 1000.0, 25.0


def _vt(T_c, ncell):
    return ncell * kB * (T_c + 273.15) / q


def extract_params(a=1.05, verbose=False):
    """Villalva-type iterative extraction of Rs, Rsh, Iph, I0 for the whole module."""
    d = DS
    Vt = _vt(TN, d['Ncell'])
    I0 = d['Isc'] / (np.exp(d['Voc'] / (a * Vt)) - 1.0)
    best = None
    for Rs in np.arange(0.0, 1.0, 0.0005):
        num = d['Vmp'] * (d['Vmp'] + d['Imp'] * Rs)
        den = (d['Vmp'] * d['Isc'] - d['Vmp'] * I0 * np.exp((d['Vmp'] + d['Imp'] * Rs) / (a * Vt))
               + d['Vmp'] * I0 - d['Pmax'])
        if den <= 0:
            continue
        Rsh = num / den
        if Rsh <= 0:
            continue
        Iph = (Rsh + Rs) / Rsh * d['Isc']
        # model P-V and Pmax
        I = np.linspace(0, d['Isc'], 4000)
        V = _solve_v(I, Iph, I0, Rs, Rsh, a * Vt)
        P = V * I
        k = np.argmax(P)
        err_vmp = abs(V[k] - d['Vmp'])
        if best is None or err_vmp < best[0]:
            best = (err_vmp, Rs, Rsh, Iph, P[k], V[k])
    _, Rs, Rsh, Iph, Pm, Vm = best
    par = dict(a=a, Rs=Rs, Rsh=Rsh, Iph=Iph, I0=I0)
    if verbose:
        print("Extracted: a=%.2f Rs=%.4f ohm Rsh=%.1f ohm Iph=%.4f A I0=%.3e A -> Pmp=%.2f W @ %.2f V"
              % (a, Rs, Rsh, Iph, I0, Pm, Vm))
    return par


def _solve_v(I, Iph, I0, Rs, Rsh, nVt, iters=30):
    """Solve single-diode eq. for V given I (vectorized Newton)."""
    I = np.asarray(I, dtype=float)
    Iph = np.broadcast_to(Iph, I.shape)
    I0 = np.broadcast_to(I0, I.shape)
    arg = (Iph - I) / I0 + 1.0
    V = np.where(arg > 1e-12, nVt * np.log(np.maximum(arg, 1e-12)) - I * Rs, (Iph - I) * Rsh - I * Rs)
    for _ in range(iters):
        x = np.clip((V + I * Rs) / nVt, -50, 60)
        e = np.exp(x)
        f = Iph - I0 * (e - 1.0) - (V + I * Rs) / Rsh - I
        df = -I0 * e / nVt - 1.0 / Rsh
        V = V - f / df
    return V


PAR = extract_params()

# ---------------- array I-V table ----------------
V_GRID = np.arange(0.0, 45.0 * N_MOD + 1e-9, 0.02)   # uniform voltage grid used by every table (0-90 V for 2s)
V_ARR_STC = N_MOD * DS['Voc']                # 73.6 V for 2s
P_ARR_STC = N_MOD * N_PAR * DS['Pmax']       # 498 W for 2s1p


def substring_params(G, T_c):
    """Parameters of one 20-cell sub-string at irradiance G (W/m2) and cell temp T_c."""
    p, d = PAR, DS
    ns = d['Ncell'] // N_SUB_PER_MOD
    dT = T_c - TN
    Vt = _vt(T_c, ns)
    Iph = (p['Iph'] + d['Ki'] * dT) * G / GN
    Voc_sub = (d['Voc'] + d['Kv'] * dT) / N_SUB_PER_MOD
    I0 = (d['Isc'] + d['Ki'] * dT) / (np.exp(Voc_sub / (p['a'] * Vt)) - 1.0)
    return Iph, I0, p['Rs'] / N_SUB_PER_MOD, p['Rsh'] / N_SUB_PER_MOD, p['a'] * Vt


def bypass_v(I):
    """Bypass (Schottky) diode forward drop, returned as a negative sub-string voltage."""
    return -(0.30 + 0.012 * np.maximum(I, 0.0))


def array_iv_table(G, T_c=25.0):
    """Return I(V) on V_GRID for an array with per-sub-string irradiance G (len N_SUB)."""
    G = np.asarray(G, dtype=float)
    Imax = max(1e-3, np.max(G) / GN * DS['Isc'] * 1.05 + 0.2)
    I = np.concatenate([np.linspace(-3.0, 0.0, 200, endpoint=False), np.linspace(0.0, Imax, 2500)])
    Varr = np.zeros_like(I)
    for g in G:
        if g < 1.0:
            Vs = bypass_v(I)
        else:
            Iph, I0, Rs, Rsh, nVt = substring_params(g, T_c)
            Vs = _solve_v(I, Iph, I0, Rs, Rsh, nVt)
            Vs = np.maximum(Vs, bypass_v(I))
        Varr += Vs
    # Varr decreases with I -> flip to make x increasing
    order = np.argsort(Varr)
    Iv = np.interp(V_GRID, Varr[order], I[order])
    Iv = np.where(V_GRID > Varr.max(), I[np.argmax(Varr)] - (V_GRID - Varr.max()) * 2.0, Iv)
    return Iv


def table_stats(Iv):
    """GMPP and local peaks of a table."""
    P = V_GRID * Iv
    k = int(np.argmax(P))
    # local maxima (smooth a bit to avoid numeric jitter)
    pk = [i for i in range(1, len(P) - 1) if P[i] >= P[i - 1] and P[i] > P[i + 1] and P[i] > 0.02 * P[k]]
    # merge peaks closer than 1 V
    peaks = []
    for i in pk:
        if peaks and V_GRID[i] - V_GRID[peaks[-1]] < 1.0:
            if P[i] > P[peaks[-1]]:
                peaks[-1] = i
        else:
            peaks.append(i)
    return dict(Pg=float(P[k]), Vg=float(V_GRID[k]), Ig=float(Iv[k]),
                peaks=[(float(V_GRID[i]), float(P[i])) for i in peaks])


def hill_power(Iv):
    """For every grid voltage, the power of the local maximum reached by hill-climbing from it
    (used to score where a global search hands over to the local IncCond stage)."""
    P = V_GRID * Iv
    dP = np.diff(P)
    # local minima (valley) indices split the curve into hills
    s = np.sign(dP); s[s == 0] = 1
    valleys = [0] + [k + 1 for k in range(len(s) - 1) if s[k] < 0 and s[k + 1] > 0] + [len(P)]
    H = np.empty_like(P)
    for a, b in zip(valleys[:-1], valleys[1:]):
        H[a:b] = P[a:b].max()
    return H


def interp_rows(tables, V):
    """Vectorised I = table[n](V[n]) for stacked tables (N, M) on V_GRID."""
    dv = V_GRID[1] - V_GRID[0]
    x = np.clip(V / dv, 0, len(V_GRID) - 1.000001)
    i0 = x.astype(np.int64)
    f = x - i0
    r = np.arange(tables.shape[0])
    return tables[r, i0] * (1.0 - f) + tables[r, i0 + 1] * f


# ---------------- shading patterns ----------------
def random_pattern(rng, min_peaks=1):
    """Random per-sub-string irradiance + temperature (used for DRL training and Monte-Carlo tests)."""
    if N_PAR > 1:
        return random_pattern_par(rng, min_peaks=max(min_peaks, 2))
    while True:
        Gsun = rng.uniform(500, 1000)
        n_sh = rng.integers(1, N_SUB)                  # 1..5 shaded sub-strings
        G = np.full(N_SUB, Gsun)
        idx = rng.choice(N_SUB, n_sh, replace=False)
        G[idx] = Gsun * rng.choice([0.15, 0.3, 0.45, 0.6, 0.75], n_sh) * rng.uniform(0.9, 1.1, n_sh)
        T = rng.uniform(20, 50)
        Iv = array_iv_table(G, T)
        st = table_stats(Iv)
        if len(st['peaks']) >= min_peaks:
            return G, T, Iv, st


def random_pattern_par(rng, min_peaks=2):
    """N_PAR parallel strings under a common sun level; each string shaded independently (0..N_SUB-1)."""
    while True:
        Gsun = rng.uniform(500, 1000); T = rng.uniform(20, 50)
        tab = np.zeros_like(V_GRID); Gs = []
        for s in range(N_PAR):
            G = np.full(N_SUB, Gsun)
            k = rng.integers(0, N_SUB)
            if k:
                idx = rng.choice(N_SUB, k, replace=False)
                G[idx] = Gsun * rng.choice([0.15, 0.3, 0.45, 0.6, 0.75], k) * rng.uniform(0.9, 1.1, k)
            tab = tab + array_iv_table(G, T); Gs.append(G)
        st = table_stats(tab)
        if len(st['peaks']) >= min_peaks:
            return np.concatenate(Gs), T, tab, st


# named scenarios used in the paper figures
SCENARIOS = {
    'Uniform': ([1000] * 6, 25.0),
    'PSC-1': ([1000, 1000, 1000, 1000, 250, 250], 25.0),   # GMPP at low voltage, LMPP near 0.8 Voc
    'PSC-2': ([1000, 1000, 1000, 1000, 800, 800], 25.0),   # GMPP at high voltage
    'PSC-3': ([1000, 1000, 700, 700, 350, 350], 25.0),     # three peaks, GMPP in the middle
    'PSC-4': ([600, 600, 600, 200, 200, 200], 35.0),       # low irradiance, GMPP at low voltage
}


if __name__ == '__main__':
    extract_params(verbose=True)
    for name, (G, T) in SCENARIOS.items():
        st = table_stats(array_iv_table(G, T))
        print(name, 'GMPP %.1f W @ %.1f V' % (st['Pg'], st['Vg']),
              'peaks:', [(round(v, 1), round(p, 1)) for v, p in st['peaks']])
