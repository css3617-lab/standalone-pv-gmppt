## Table S1. 1000 unseen shading patterns (5 test seeds × 200), mean [95 % bootstrap CI]

| Method | η_track (%) | P_ss/GMPP (%) | success ≥ 99 % (%) | settling time (s) | search samples |
|---|---|---|---|---|---|
| P&O | 61.64 [60.12, 63.20] | 61.80 [60.22, 63.33] | 12.7 [10.7, 14.8] | 0.13 | 0.0 |
| IncCond | 61.64 [60.09, 63.18] | 61.80 [60.23, 63.36] | 12.8 [10.8, 14.9] | 0.13 | 0.0 |
| PSO | 93.63 [93.50, 93.76] | 99.65 [99.55, 99.73] | 94.5 [93.0, 95.9] | 1.21 | 58.1 |
| CS | 86.46 [86.06, 86.86] | 98.93 [98.64, 99.19] | 85.7 [83.4, 87.8] | 1.54 | 64.9 |
| GWO-P&O | 88.76 [88.59, 88.91] | 99.76 [99.72, 99.80] | 97.4 [96.3, 98.3] | 1.35 | 55.0 |
| TD3-direct | 97.57 [97.44, 97.69] | 99.31 [99.19, 99.42] | 91.8 [90.0, 93.5] | 0.52 | 12.0 |
| Scan-IC | 97.26 [97.13, 97.38] | 99.13 [99.00, 99.25] | 87.9 [85.8, 89.8] | 0.45 | 6.0 |
| ACS-IC | 94.70 [94.59, 94.80] | 99.45 [99.38, 99.52] | 92.8 [91.2, 94.4] | 0.65 | 17.1 |
| TD3-IC | 97.19 [97.09, 97.28] | 99.35 [99.25, 99.44] | 91.4 [89.6, 93.1] | 0.48 | 10.0 |
| ACS w/o phys-init | 93.67 [93.54, 93.79] | 99.34 [99.23, 99.44] | 92.3 [90.6, 93.9] | 0.72 | 19.6 |
| ACS w/o step bound | 94.44 [94.32, 94.55] | 99.38 [99.29, 99.46] | 91.5 [89.7, 93.2] | 0.65 | 16.8 |
| ACS w/o IncCond | 93.03 [92.80, 93.26] | 97.47 [97.23, 97.70] | 51.5 [48.4, 54.6] | 0.43 | 17.1 |

## Table S2. Paired differences on the same 1000 patterns (proposed − baseline), paired bootstrap 95 % CI

| Comparison | Δη_track (%p) [95 % CI] | Δsuccess (%p) [95 % CI] |
|---|---|---|
| TD3-IC − PSO | +3.56 [+3.42, +3.70] | -3.1 [-5.2, -1.0] |
| TD3-IC − CS | +10.73 [+10.33, +11.15] | +5.7 [+3.0, +8.4] |
| TD3-IC − GWO-P&O | +8.44 [+8.27, +8.61] | -6.0 [-7.8, -4.3] |
| TD3-IC − TD3-direct | -0.38 [-0.51, -0.25] | -0.4 [-2.4, +1.6] |
| TD3-IC − Scan-IC | -0.07 [-0.20, +0.06] | +3.5 [+1.3, +5.7] |
| TD3-IC − ACS-IC | +2.49 [+2.38, +2.61] | -1.4 [-3.2, +0.4] |
| ACS-IC − PSO | +1.07 [+0.91, +1.22] | -1.7 [-3.6, +0.3] |
| ACS-IC − CS | +8.23 [+7.87, +8.64] | +7.1 [+4.4, +9.6] |
| ACS-IC − GWO-P&O | +5.94 [+5.77, +6.11] | -4.6 [-6.3, -2.9] |

## Table S3. TD3-IC trained with 5 different training seeds (each on the 1000 test patterns)

| training seed | η_track (%) | success (%) | offline hill test ≥ 0.99 (%) |
|---|---|---|---|
| 1 | 97.19 | 91.4 | 93.7 |
| 2 | 96.59 | 90.9 | 93.3 |
| 3 | 97.25 | 91.4 | 94.3 |
| 4 | 97.20 | 91.3 | 92.7 |
| 5 | 97.38 | 94.2 | 95.3 |
| mean ± s.d. | 97.12 ± 0.31 | 91.8 ± 1.3 | |

## Table S4. Measurement-noise sensitivity (seed-2024 set, 200 patterns): η_track (%) / success (%)

| Method | σ = 0 | σ = 0.2 % | σ = 0.5 % | σ = 1.0 % |
|---|---|---|---|---|
| P&O | 61.5 / 11.0 | 61.4 / 11.0 | 61.8 / 11.5 | 62.6 / 9.0 |
| PSO | 93.8 / 93.5 | 93.7 / 92.5 | 93.7 / 92.5 | 93.6 / 84.5 |
| CS | 86.9 / 90.0 | 86.8 / 86.0 | 86.7 / 86.5 | 86.4 / 74.0 |
| GWO-P&O | 89.0 / 98.0 | 89.0 / 97.5 | 88.9 / 94.5 | 88.8 / 80.5 |
| ACS-IC | 95.0 / 94.0 | 94.9 / 93.5 | 94.7 / 90.5 | 94.2 / 73.0 |
| TD3-IC | 97.5 / 92.0 | 97.3 / 91.0 | 97.0 / 88.5 | 96.6 / 69.5 |
| TD3-direct | 97.8 / 90.0 | 97.6 / 89.5 | 97.4 / 86.0 | 97.0 / 68.5 |

## Table S5. Sampling-period sensitivity (3-s window): η_track (%) / success (%) / settling (s)

| Method | T_s = 10 ms | T_s = 25 ms | T_s = 50 ms |
|---|---|---|---|
| P&O | 61.6 / 11.0 / 0.10 | 61.4 / 11.0 / 0.10 | 61.3 / 10.5 / 0.17 |
| PSO | 97.4 / 92.0 / 0.49 | 93.7 / 92.5 / 1.23 | 87.7 / 55.0 / 2.42 |
| CS | 94.5 / 86.5 / 0.62 | 86.8 / 86.0 / 1.55 | 74.9 / 8.0 / 2.89 |
| GWO-P&O | 95.6 / 98.5 / 0.54 | 89.0 / 97.5 / 1.36 | 78.1 / 17.5 / 2.79 |
| ACS-IC | 97.7 / 94.0 / 0.66 | 94.9 / 93.5 / 0.64 | 90.2 / 93.5 / 0.99 |
| TD3-IC | 98.5 / 91.0 / 0.56 | 97.3 / 91.0 / 0.47 | 95.1 / 91.0 / 0.61 |
| TD3-direct | 98.6 / 90.0 / 0.55 | 97.6 / 89.5 / 0.58 | 95.8 / 89.5 / 0.70 |

## Table S6. Unseen topology: 2s2p array (996 W, 200 patterns, no retraining)

| Method | η_track (%) | P_ss/GMPP (%) | success (%) | settling (s) |
|---|---|---|---|---|
| P&O | 74.57 | 74.90 | 20.0 | 0.09 |
| PSO | 95.03 | 99.89 | 98.5 | 1.12 |
| CS | 89.12 | 99.32 | 89.5 | 1.53 |
| GWO-P&O | 90.04 | 99.82 | 98.0 | 1.34 |
| ACS-IC | 95.39 | 99.48 | 94.0 | 0.68 |
| TD3-IC | 97.79 | 99.55 | 96.5 | 0.60 |
| TD3-direct | 98.15 | 99.34 | 92.5 | 0.57 |

peaks per pattern: 2: 22, 3: 40, 4: 51, 5: 53, 6: 26, 7: 7, 8: 1

## Table S7. EN 50530-type irradiance ramps (uniform, 300 ↔ 1000 W/m², quasi-static, T_s = 25 ms): dynamic MPPT efficiency (%)

| slope (W/m²/s) | P&O | IncCond | PSO | CS | GWO-P&O | ACS-IC | TD3-IC |
|---|---|---|---|---|---|---|---|
| 10 | 99.85 | 99.86 | 99.86 | 99.63 | 99.76 | 99.73 | 99.75 |
| 50 | 99.85 | 99.85 | 99.75 | 99.45 | 99.54 | 99.62 | 99.70 |
| 100 | 99.86 | 99.85 | 99.68 | 99.36 | 99.42 | 99.58 | 99.68 |

## Table S8. Time-varying shading (E2) and one-day operation (E4) incl. added baselines

| Method | E2 tracking efficiency (%) | E4 harvested (Wh) | E4 daily η (%) | SOC at 19:00 (%) |
|---|---|---|---|---|
| P&O | 81.77 | 2612 | 92.54 | 62.6 |
| IncCond | 81.78 | 2612 | 92.55 | 62.6 |
| PSO | 90.54 | 2787 | 98.75 | 69.7 |
| CS | 79.62 | 2740 | 97.10 | 67.8 |
| GWO-P&O | 78.66 | 2749 | 97.42 | 68.2 |
| TD3-direct | 96.39 | 2804 | 99.34 | 70.4 |
| ACS-IC | 92.43 | 2783 | 98.63 | 69.6 |
| TD3-IC | 95.83 | 2799 | 99.20 | 70.2 |

E4 available energy: 2822 Wh

## Table S9. Design values and averaged-model validation

| Quantity | Value |
|---|---|
| duty at MPP (60 V → 98.7 V) | 0.396 |
| inductor ripple ΔI_L (A pp) | 0.79 |
| ΔI_L / I_mp (%) | 9.5 |
| PV-voltage ripple (V pp) | 0.022 |
| switch/diode voltage stress (V) | 107.1 |
| switch peak current, 70 °C / 1100 W/m² (A) | 10.3 |
| current-loop bandwidth (Hz) | 1592 |
| voltage-loop crossover (Hz) | 362 |
| L–C_in resonance (Hz) | 277 |
| switching model ΔI_L at 30 V (A pp) | 0.69 |
| steady-state i_L: switching / averaged (A) | 6.160 / 6.160 |
| RMS error of v_pv, cycle-averaged switching vs averaged (V) | 0.094 |
| 2 % settling after 50 → 30 V step: switching / averaged (ms) | 1.7 / 1.7 |