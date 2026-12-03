"""Vectorized I(V) tables of a whole day (same model as pvmodel.array_iv_table, all time states at once)."""
import numpy as np
from pvmodel import substring_params, bypass_v, V_GRID, DS, N_SUB, N_SUB_PER_MOD


def _solve_v(I, Iph, I0, Rs, Rsh, nVt, iters=30, tol=1e-11):
    """pvmodel._solve_v with an early stop once every Newton update is below tol (V)."""
    arg = (Iph - I) / I0 + 1.0
    V = np.where(arg > 1e-12, nVt * np.log(np.maximum(arg, 1e-12)) - I * Rs, (Iph - I) * Rsh - I * Rs)
    for _ in range(iters):
        x = np.clip((V + I * Rs) / nVt, -50, 60)
        e = np.exp(x)
        f = Iph - I0 * (e - 1.0) - (V + I * Rs) / Rsh - I
        df = -I0 * e / nVt - 1.0 / Rsh
        d = f / df; V = V - d
        if np.max(np.abs(d)) < tol:
            break
    return V


def _sub_v(I, g, T):
    """Sub-string voltages for rows of currents I (n x m), irradiance g (n,), cell temperature T (n,)."""
    Iph, I0, Rs, Rsh, nVt = substring_params(np.maximum(g, 1.0), T)
    V = _solve_v(I, np.broadcast_to(np.asarray(Iph, float)[:, None], I.shape), np.broadcast_to(np.asarray(I0, float)[:, None], I.shape),
                 Rs, Rsh, np.asarray(nVt, float)[:, None])
    V = np.maximum(V, bypass_v(I))
    return np.where((g < 1.0)[:, None], bypass_v(I), V)


def day_tables(G, Tc, chunk=400):
    n = G.shape[0]; tabs = np.empty((n, len(V_GRID))); lin1 = np.linspace(-3.0, 0.0, 200, endpoint=False)
    for a in range(0, n, chunk):
        g = G[a:a + chunk]; T = Tc[a:a + chunk]; k = g.shape[0]
        Imax = np.maximum(1e-3, g.max(1) / 1000.0 * DS['Isc'] * 1.05 + 0.2)
        I = np.concatenate([np.tile(lin1, (k, 1)), Imax[:, None] * np.linspace(0.0, 1.0, 2500)[None, :]], 1)
        Varr = np.zeros_like(I)
        for j in range(N_SUB):
            Varr += _sub_v(I, g[:, j], T)
        for r in range(k):
            o = np.argsort(Varr[r]); iv = np.interp(V_GRID, Varr[r][o], I[r][o])
            vm = Varr[r].max()
            tabs[a + r] = np.where(V_GRID > vm, I[r][np.argmax(Varr[r])] - (V_GRID - vm) * 2.0, iv)
    return tabs


def day_module_mpp(G, Tc, chunk=800):
    n = G.shape[0]; out = np.zeros(n)
    for a in range(0, n, chunk):
        g = G[a:a + chunk]; T = Tc[a:a + chunk]; k = g.shape[0]
        for mod in range(N_SUB // N_SUB_PER_MOD):
            gm = g[:, mod * N_SUB_PER_MOD:(mod + 1) * N_SUB_PER_MOD]
            Imax = np.maximum(1e-3, gm.max(1) / 1000.0 * DS['Isc'] * 1.05 + 0.2)
            I = Imax[:, None] * np.linspace(0.0, 1.0, 600)[None, :]; V = np.zeros_like(I)
            for j in range(N_SUB_PER_MOD):
                V += _sub_v(I, gm[:, j], T)
            out[a:a + k] += (V * I).max(1)
    return out
