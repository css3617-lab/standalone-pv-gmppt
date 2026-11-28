"""
Averaged boost converter + LFP battery (vectorised over N independent runs), and a
quasi-static (steady-state) environment used for DRL training and long-horizon simulation.
"""
import numpy as np
from pvmodel import V_GRID, interp_rows

# ---- converter (averaged model) ----
L = 1.5e-3      # H
RL = 0.08       # ohm (inductor + switch)
CIN = 220e-6    # F
VF = 0.6        # V   diode forward drop
D_MIN, D_MAX = 0.10, 0.95

# ---- battery: 30s LFP pack (96 V nominal) ----
import os
N_CELL = int(os.environ.get('BAT_NCELL', 30))   # 30s (96 V) by default; 60s (192 V) for 3s/4s arrays
R_PACK = 0.05   # ohm
SOC_PTS = np.array([0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95, 1.0])
OCV_PTS = np.array([2.80, 3.05, 3.18, 3.24, 3.27, 3.29, 3.32, 3.34, 3.38, 3.55])


def ocv(soc):
    return N_CELL * np.interp(soc, SOC_PTS, OCV_PTS)


# ---- cascaded control: outer PI voltage loop -> inner current loop -> duty ----
KP_V, KI_V = 0.5, 250.0      # A/V, A/(V s)
RC = 15.0                    # ohm, virtual resistance of the inner current loop (tau_i = L/RC = 0.1 ms)
I_MAX = 15.0 if int(os.environ.get('PV_NPAR', 1)) == 1 else 12.5 * int(os.environ.get('PV_NPAR', 1))  # A, current-reference limit


class BoostPlant:
    """Averaged boost converter (states v_pv, i_L) with cascaded voltage/current control.
    The MPPT algorithm supplies the PV voltage reference V_ref every sampling period Ts."""

    def __init__(self, tables, soc=0.6, dt=1e-5, Ts=0.025, noise=0.002, rng=None, rec_every=10):
        self.N = tables.shape[0]
        self.tables = tables
        self.dt, self.Ts = dt, Ts
        self.nsub = int(round(Ts / dt))
        self.soc = np.full(self.N, soc, dtype=float)
        self.v = np.zeros(self.N)
        self.iL = np.zeros(self.N)
        self.integ = np.zeros(self.N)
        self.noise = noise
        self.rng = rng or np.random.default_rng(0)
        self.rec_every = rec_every
        self.t = 0.0
        self.trace_t, self.trace_p, self.trace_v = [], [], []

    def step(self, vref):
        """Apply PV-voltage reference (array N) for one period Ts; return measured (v, i, vbat, P_avg)."""
        vref = np.asarray(vref, dtype=float)
        dt, N = self.dt, self.N
        v, iL, integ = self.v, self.iL, self.integ
        voc_b = ocv(self.soc)
        acc_v = np.zeros(N); acc_i = np.zeros(N); acc_p = np.zeros(N); nacc = 0
        k0 = int(self.nsub * 0.8)          # ADC averaging window: last 20 % of Ts
        for k in range(self.nsub):
            ipv = interp_rows(self.tables, v)
            # outer voltage loop (PV side: higher v than ref -> draw more inductor current)
            e = v - vref
            iref = np.clip(KP_V * e + integ, 0.0, I_MAX)
            integ = np.clip(integ + KI_V * e * dt, 0.0, I_MAX)
            # inner current loop -> duty
            vb = voc_b
            D = np.clip(1.0 - (v - RC * (iref - iL)) / (vb + VF), D_MIN, D_MAX)
            iL = iL + dt / L * (v - RL * iL - (1.0 - D) * (vb + VF))
            iL = np.maximum(iL, 0.0)                       # diode blocks reverse current (DCM limit)
            v = np.maximum(v + dt / CIN * (ipv - iL), 0.0)
            p = v * ipv
            acc_p += p
            if k >= k0:
                acc_v += v; acc_i += ipv; nacc += 1
            if self.rec_every and k % self.rec_every == 0:
                self.trace_t.append(self.t + k * dt)
                self.trace_p.append(p.copy())
        self.v, self.iL, self.integ = v, iL, integ
        self.t += self.Ts
        vm = acc_v / nacc * (1 + self.noise * self.rng.standard_normal(N))
        im = acc_i / nacc * (1 + self.noise * self.rng.standard_normal(N))
        return vm, im, voc_b, acc_p / self.nsub


class QuasiStaticPV:
    """Steady-state map D -> (v, i) for a single table; used for DRL training and day simulation."""

    def __init__(self, table, noise=0.0, rng=None):
        self.set_table(table)
        self.noise = noise
        self.rng = rng or np.random.default_rng(0)

    def set_table(self, table):
        self.table = table

    def operate(self, vref, vbat=None):
        """Steady state of the regulated converter: v_pv = V_ref (limited by the open-circuit voltage)."""
        voc = float(np.interp(0.0, -self.table, V_GRID))      # -I(V) increases with V
        v = float(np.clip(vref, 0.5, voc))
        i = max(float(np.interp(v, V_GRID, self.table)), 0.0)
        p = v * i
        if self.noise:
            vm = v * (1 + self.noise * self.rng.standard_normal())
            im = i * (1 + self.noise * self.rng.standard_normal())
        else:
            vm, im = v, i
        return vm, im, p
