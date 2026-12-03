# Two-stage GMPPT for partially shaded standalone PV–battery systems (ACS-IC and TD3-IC)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24623466.svg)](https://doi.org/10.5281/zenodo.24623466)

Simulation code, trained policies and result files for the manuscript

> S. Cho, Y. Lee, *Two-Stage Global Maximum Power Point Tracking for Partially Shaded Standalone PV–Battery Systems Using an Adaptive Cuckoo Search and Deep Reinforcement Learning* (v1.0.0)

and its extended version

> S. Cho, Y. Lee, *Physics-informed deep reinforcement learning for global maximum power point tracking in partially shaded standalone PV–battery systems* (v1.1.0: parameter studies, search-mechanism visualization, seasonal operation and battery storage sizing)

and the storage study

> S. Cho, Y. Lee, *Global maximum power point tracking for battery sizing, ageing and energy management in partially shaded standalone PV systems* (v1.2.0: representative year, PV–battery design grid, LFP ageing, energy management, cost; v1.3.0: periodic-sweep and scan baselines, module-level MPPT bound, designs at equal LPSP, cost with backup energy, shading-severity and weather scenarios).

All models are written in Python with NumPy only. The power-stage model is an averaged boost converter with cascaded voltage/current control feeding a 96 V LFP battery; it was checked against a 20 kHz switching model (`supplement.py switch`).

## Contents

| File | Purpose |
|---|---|
| `pvmodel.py` | single-diode module model (Villalva extraction), sub-strings with bypass diodes, I(V) tables, random shading patterns. Array size via `PV_NMOD` (series modules) and `PV_NPAR` (parallel strings) |
| `plant.py` | averaged boost converter + cascaded PI control + LFP battery (vectorised), quasi-static PV model. Battery size via `BAT_NCELL` |
| `mppt.py` | all trackers: P&O, IncCond, PSO, CS, GWO-P&O, SA-IC, LL-2S, QL-MPPT, ACS-IC, Scan-IC, TD3-IC, TD3-direct, and the probe-and-hold local stage (`local='ich'`) |
| `td3.py` | NumPy TD3 / DDPG training (resumable in chunks) |
| `experiments.py` | named scenarios, time-varying shading, Monte Carlo set, one-day operation |
| `supplement.py` | 1000-pattern statistics, training seeds, noise and sampling-period sensitivity, 2s2p array, EN 50530 ramps, switching-model validation, design values |
| `ext.py` | extended study: added baselines, noise up to 2 %, array scalability, execution time, seven-day operation |
| `runner.py` | file-based job queue used to run `ext.py` jobs in time-limited chunks |
| `ext_tables.py` | aggregates `results/ext/*.json` into `results/ext_summary.json` (bootstrap 95 % CI, paired differences) |
| `ees.py` | v1.1.0 study: parameter sweeps (ACS nests, Lévy step bound, ACS generations, TD3 refinement samples K, re-trigger threshold, IncCond dead-band and step gain), search trajectories, TD3 policy map, four seasonal weeks with a 4.8 kWh LFP battery and battery-capacity sizing (2.4-9.6 kWh) |
| `ees_tables.py` | aggregates `results/ees/*.json` into `results/ees_summary.json` |
| `figs_ees.py` | composite figures Fig1-Fig6 and supplementary figures in `figures/ees/` |
| `year.py` | v1.2.0 storage study: representative year (one week per month, 10-s weather/shading states) and harvested PV power profiles of P&O, GWO-P&O, PSO, ACS-IC and TD3-IC (`results/year/ppv_*.npy`) |
| `yearsim.py` | exact replay of the PV power profiles through the battery (95 % round trip), three EMS variants (baseline, load shifting, 80 % SOC limit), periodic weekly SOC, LFP ageing model of Schimpe et al. (J. Electrochem. Soc. 165 (2018) A181), PV x battery design grids, LPSP and least-cost designs |
| `figs_year.py` | figures of the storage study in `figures/jes/` |
| `sens.py` | v1.3.0 scenarios: reference year with P&O-sweep (5 min and 60 s), Scan-IC and the module-level MPPT bound; obstacle shadows x0.5 / x1.5 and a second weather realization (`results/year_sh05`, `year_sh15`, `year_w2`) |
| `fasttab.py` | vectorized I(V) tables of a whole day (identical to `pvmodel.array_iv_table`) |
| `rev_data.py`, `revision.py` | fine design grids per scenario, harvest and LPSP summary (`results/rev_summary.json`), designs at equal LPSP, least capital and total cost (`revision_iso.json`) |
| `figs_rev.py`, `rev_tables.py` | figures in `figures/jes_rev/` and supplementary tables (`results/rev_si_tables.md`) |
| `figs.py`, `figs_supp.py`, `figs_ext.py`, `drawings.py` | figures in `figures/` |
| `*.npz`, `ql_table.npy` | trained policies: `td3_actor.npz` (TD3-IC, = `td3_seed1.npz`), `td3_seed2-5.npz`, `td3_direct.npz`, `ddpg_direct.npz`, `td3_3s1p.npz`, `td3_4s1p.npz`, `td3_k2/k6/k8.npz` (TD3-IC with K = 2, 6, 8 refinement samples), tabular Q-learning table |
| `results/` | all result files used in the manuscript tables |

## Requirements

Python ≥ 3.10, NumPy ≥ 1.26, Matplotlib ≥ 3.7 (figures only). Results in the paper were produced with Python 3.10 and NumPy 2.2 on a two-core desktop PC.

```
pip install -r requirements.txt
```

## Reproducing the results

```bash
# main experiments
python experiments.py e1            # named scenarios (Table 5)
python experiments.py e2            # time-varying shading (Table 6)
python experiments.py e4            # one-day operation (Table 14); builds results/e4_tables.npz on first run
python supplement.py stat TD3-IC 0  # 1000-pattern statistics, one call per method and test seed 0..4 (Tables 7-9)
python supplement.py noise TD3-IC 0.01   # sensor noise (Table 10)
python supplement.py ts TD3-IC 0.05      # sampling period (Table 11)
python supplement.py p2 TD3-IC           # unseen 2s2p array (Table 12)
python supplement.py ramp                # EN 50530-type ramps (Table 13)
python supplement.py switch              # averaged vs 20 kHz switching model

# training (resumable; re-run until TRAINING_FINISHED is printed)
python td3.py 6000 td3_actor 0 1              # TD3-IC, training seed 1
python td3.py 6000 td3_direct 0 1 direct      # TD3-direct
python td3.py 6000 ddpg_direct 0 1 direct ddpg   # DDPG-direct
PV_NMOD=3 BAT_NCELL=60 python td3.py 6000 td3_3s1p 0 1   # policy for the 3s1p array

# extended study (Tables 15-17, Figs. 11, 12, 14, 15)
python ext.py qltrain
python ext.py stat TD3-IC-H 0
python ext.py noise TD3-IC-H 0.02
python ext.py topo 4s1p TD3-IC
python ext.py timing
python ext.py weektab 0   # ... 6, tables of the seven-day weather (cached in $WORK, default ~/work)
python ext.py week TD3-IC
python ext_tables.py && python figs_ext.py
# or run everything through the job queue:
python runner.py init && python runner.py work 3600 0

# v1.1.0 study (parameter sweeps, mechanism, seasons, storage sizing; Figs 1-6 of the extended manuscript)
TD3_KRL=6 python td3.py 6000 td3_k6 110 1       # TD3-IC with K = 6 refinement samples (also K = 2, 8)
python ees.py sweep acs_n 9 0                   # one parameter value and test seed 0..4 (1000 patterns in total)
python ees.py sweepn db 0.01                    # 1 % sensor noise, 200 patterns
python ees.py sweepdyn retrig_td3 0.05          # time-varying shading at 0.2 % and 1 % noise
python ees.py traj && python ees.py policymap && python ees.py acsconv
python ees.py seasontab winter 0                # ... 6, irradiance/temperature tables per day (cached in $WORK/season)
python ees.py season TD3-IC winter              # seven-day seasonal operation, 4.8 kWh battery
python ees.py season TD3-IC winter 9600         # battery-capacity sizing
python ees_tables.py && python figs_ees.py

# v1.2.0 storage study (YEAR_RES = output folder, WORK = table cache)
python ees.py seasontab winter 0                # ... anchor weeks (winter, spring, summer, autumn), days 0-6
python year.py tab 2 0                          # ... months 2,3,5,6,8,9,11,12, days 0-6
python year.py ppv TD3-IC 1                     # ... trackers P&O, GWO-P&O, PSO, ACS-IC, TD3-IC; months 1-12
python yearsim.py validate                      # replay vs coupled seasonal simulation (results/year/validate.json)
python yearsim.py gridpart TD3-IC               # ... every tracker, then: python yearsim.py merge
python yearsim.py traces && python yearsim.py cost
python yearsim.py fine TD3-IC                   # ... every tracker, then: python yearsim.py finecost
python figs_year.py

# v1.3.0 revision (baselines, MLPE bound, equal-LPSP designs, scenarios)
python sens.py day base 1 0                     # ... scenarios base, sh05, sh15, w2; months 1-12; days 0-6
python sens.py assemble base                    # ... every scenario
python rev_data.py prep results/year
python rev_data.py fine results/year_sh15 TD3-IC   # ... every tracker (incl. GMPP, MLPE) and scenario
python revision.py iso results/year             # ... every scenario folder
python rev_data.py summary && python figs_rev.py && python rev_tables.py
# or: python runner.py init ees && python runner.py work 3600 0
```

All random seeds are fixed (test patterns: seeds 2024-2028; validation: seed 5; training pool: seed 1001), so the results are reproducible. Some files under `results/` are large JSON lists with per-pattern metrics.

## Citation

Zenodo archive: v1.3.0 (storage study, revision) https://doi.org/10.5281/zenodo.24775271; v1.2.0 (storage study) https://doi.org/10.5281/zenodo.24765459; v1.1.0 (extended study) https://doi.org/10.5281/zenodo.24743336; v1.0.0 https://doi.org/10.5281/zenodo.24623467; all versions https://doi.org/10.5281/zenodo.24623466.

## License

MIT (see `LICENSE`).
