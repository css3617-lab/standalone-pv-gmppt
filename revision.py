"""
Revision analyses of the storage study (post-processing of fine_<method>.json of yearsim.py).

    python revision.py iso [resdir]      # iso-LPSP sizing, lifetime and least cost (continuous PV capacity)
Cost model of the revision:
  * PV: 3.25 USD/W (2024 U.S. residential benchmark), 20-year life
  * battery: 283 USD/kWh pack (NREL ATB 2023); the battery-based inverter is a power-related cost set by the load
    (NREL ATB 2023 gives 183 USD/kWh for a 5 kW/12.5 kWh system, i.e. about 458 USD/kW) and does not depend on the
    tracker or the battery energy, so it is excluded; the earlier 466 USD/kWh is kept as a sensitivity case
  * unserved energy: supplied by a small diesel/petrol generator at 0.35-0.70 USD/kWh (RMI 2018), 0.50 as reference
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R, HOR = 0.05, 20.0
C_PV, C_BAT, C_BAT_OLD, C_UNMET = 3.25, 283.0, 466.0, 0.50
P_STR = 498.0


def crf(r, n):
    n = np.maximum(n, 1e-6)
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def load(resdir, meth):
    g = json.load(open(os.path.join(resdir, 'fine_%s.json' % meth.replace('&', 'n'))))
    K, C = np.array(g['kpv']), np.array(g['cap'])
    return K, C, {k: np.array(g[k]) for k in ('lpsp', 'life', 'unmet', 'load', 'harv', 'curt', 'dis')}


def refine(K, C, A, dk=0.005):
    """Linear interpolation of every field in the PV direction (log for LPSP and lifetime)."""
    Kf = np.arange(K[0], K[-1] + 1e-9, dk)
    out = {}
    for k, v in A.items():
        if k in ('lpsp', 'life'):
            out[k] = np.exp(np.stack([np.interp(Kf, K, np.log(np.maximum(v[:, j], 1e-6))) for j in range(len(C))], 1))
        else:
            out[k] = np.stack([np.interp(Kf, K, v[:, j]) for j in range(len(C))], 1)
    return Kf, out


def iso(resdir, meths, targets=(0.10, 0.05, 0.02, 0.01), c_bat=C_BAT, c_pv=C_PV, c_un=C_UNMET):
    res = {}
    for meth in meths:
        K, C, A = load(resdir, meth)
        Kf, F = refine(K, C, A)
        lp, life, un = F['lpsp'], F['life'], F['unmet']
        capex = crf(R, HOR) * c_pv * P_STR * Kf[:, None] + crf(R, np.minimum(life, HOR)) * c_bat * C[None, :] / 1000.0
        r = dict(cap=C.tolist(), sizing={}, least={}, total={})
        for t in targets:
            ok = lp <= t
            kmin = [float(Kf[ok[:, j]].min()) if ok[:, j].any() else None for j in range(len(C))]
            lf = [float(life[np.argmax(ok[:, j]), j]) if ok[:, j].any() else None for j in range(len(C))]
            r['sizing']['%.2f' % t] = dict(pv_w=[None if k is None else P_STR * k for k in kmin], life=lf)
            cc = np.where(ok, capex, np.inf)
            i, j = np.unravel_index(np.argmin(cc), cc.shape)
            if np.isfinite(cc[i, j]):
                r['least']['%.2f' % t] = dict(cost=float(cc[i, j]), pv_w=float(P_STR * Kf[i]), cap=float(C[j]),
                                              life=float(life[i, j]), lpsp=float(lp[i, j]))
        tot = capex + c_un * un / 1000.0                       # annual cost incl. backup energy
        i, j = np.unravel_index(np.argmin(tot), tot.shape)
        r['total'] = dict(cost=float(tot[i, j]), capex=float(capex[i, j]), backup=float(c_un * un[i, j] / 1000.0),
                          pv_w=float(P_STR * Kf[i]), cap=float(C[j]), lpsp=float(lp[i, j]), life=float(life[i, j]))
        res[meth] = r
    return res


def report(res, cap=7200.0):
    for meth, r in res.items():
        j = r['cap'].index(cap)
        s = r['sizing']
        print('%-14s PV@%.1fkWh: ' % (meth, cap / 1000) + ' '.join(
            'LPSP%s %4.0f W life %4.1f y |' % (t, s[t]['pv_w'][j] or -1, s[t]['life'][j] or -1) for t in s))
        print('%-14s least: ' % meth + ' '.join('%s:%3.0f$ (%3.0fW,%4.1fkWh,%4.1fy)' % (t, v['cost'], v['pv_w'], v['cap'] / 1000, v['life'])
                                              for t, v in r['least'].items()),
              '| total %.0f$ (capex %.0f + backup %.0f; %.0f W, %.1f kWh, LPSP %.1f%%)' % (
                  r['total']['cost'], r['total']['capex'], r['total']['backup'], r['total']['pv_w'], r['total']['cap'] / 1000,
                  100 * r['total']['lpsp']))


if __name__ == '__main__':
    resdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'results', 'year')
    meths = [m for m in ('P&O', 'P&O-sweep', 'P&O-sweep-300', 'Scan-IC', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC', 'MLPE', 'GMPP')
             if os.path.exists(os.path.join(resdir, 'fine_%s.json' % m.replace('&', 'n')))]
    out = {}
    for case, kw in (('ref', {}), ('bat466', dict(c_bat=C_BAT_OLD)), ('unmet035', dict(c_un=0.35)), ('unmet070', dict(c_un=0.70)),
                     ('pv-50', dict(c_pv=0.5 * C_PV)), ('pv+50', dict(c_pv=1.5 * C_PV)), ('bat-50', dict(c_bat=0.5 * C_BAT)),
                     ('bat+50', dict(c_bat=1.5 * C_BAT))):
        out[case] = iso(resdir, meths, **kw)
    json.dump(out, open(os.path.join(resdir, 'revision_iso.json'), 'w'), indent=1)
    report(out['ref'])
