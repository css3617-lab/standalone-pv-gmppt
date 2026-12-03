"""Supplementary tables of the revised storage study (markdown) -> results/rev_si_tables.md"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
S = json.load(open(os.path.join(RES, 'rev_summary.json')))
G = json.load(open(os.path.join(RES, 'year', 'grid.json')))
SCN = [('ref', 'year', 'reference'), ('short', 'year_sh05', 'short shadows'), ('long', 'year_sh15', 'long shadows'),
       ('weather2', 'year_w2', 'weather 2')]
ISO = {k: json.load(open(os.path.join(RES, d, 'revision_iso.json'))) for k, d, _ in SCN
       if os.path.exists(os.path.join(RES, d, 'revision_iso.json'))}
LAB = {'P&O': 'P&O', 'P&O-sweep-300': 'P&O-sweep (5 min)', 'P&O-sweep': 'P&O-sweep-60', 'Scan-IC': 'Scan-IC',
       'GWO-P&O': 'GWO-P&O', 'PSO': 'PSO', 'ACS-IC': 'ACS-IC', 'TD3-IC': 'TD3-IC', 'GMPP': 'Ideal string MPPT',
       'MLPE': 'MLPE bound'}
ORDER = ['P&O', 'P&O-sweep-300', 'P&O-sweep', 'Scan-IC', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC', 'GMPP', 'MLPE']
out = []


def T(title, head, rows):
    num, cap = title.split('** ', 1)
    out.append(': **%s** %s\n' % (num, cap))
    out.append('| ' + ' | '.join(head) + ' |'); out.append('|' + '---|' * len(head))
    for r in rows:
        out.append('| ' + ' | '.join(r) + ' |')
    out.append('')


# Table S4: harvest per scenario
head = ['Tracker'] + [n for k, d, n in SCN if k in S]
rows = [['String GMPP energy (kWh yr^−1^)'] + ['%.1f' % S[k]['avail_kwh'] for k, d, n in SCN if k in S]]
for m in ORDER:
    if m == 'GMPP':
        continue
    rows.append([LAB[m]] + ['%.1f / %.2f' % (S[k]['harvest'][m]['kwh'], 100 * S[k]['harvest'][m]['ratio']) if m in S[k]['harvest'] else '–'
                            for k, d, n in SCN if k in S])
T('Table S4** Annual harvest per scenario: energy (kWh yr^−1^) / share of the string GMPP energy (%). MLPE: sum of the module maxima (ideal module-level converters)', head, rows)

# Table S5: reference design 872 W / 7.2 kWh (grid) for the five trackers with EMS variants
K, C = G['kpv'], G['cap']; i, j = K.index(1.75), C.index(7200.0)
rows = []
for m in ['P&O', 'GWO-P&O', 'PSO', 'ACS-IC', 'TD3-IC']:
    for ems, en in (('base', 'EMS-B'), ('shift', 'EMS-S'), ('cap80', 'EMS-C')):
        for Tc in ((25, 35) if ems == 'base' else (25,)):
            r = G['res']['%s|%s|%d' % (m, ems, Tc)]
            g = lambda k: np.array(r[k])[i, j]
            loss10 = 100 * (np.sqrt(10) * (g('Qcal1') + g('Qhi1') + g('Qlo1')) + 10 * g('Qhs1'))
            rows.append([m, en, '%d °C' % Tc, '%.2f' % (100 * g('lpsp')), '%.1f' % (g('unmet') / 1000), '%.1f' % (g('curt') / 1000),
                         '%.0f' % g('efc'), '%.0f' % g('low'), '%.0f' % (100 * g('socdt') / g('hrs')), '%.1f' % loss10, '%.1f' % g('life')])
T('Table S5** Annual results for the 872 W / 7.2 kWh design: LPSP, unserved and curtailed energy, equivalent full cycles (EFC), hours below 20% SOC, mean SOC, capacity loss after 10 years and years to 80% capacity',
  ['Tracker', 'EMS', 'Cell temperature', 'LPSP (%)', 'Unserved (kWh yr^−1^)', 'Curtailed (kWh yr^−1^)', 'EFC (yr^−1^)',
   'Hours SOC < 20%', 'Mean SOC (%)', 'Loss after 10 years (%)', 'Lifetime (years)'], rows)

# Table S6: iso-LPSP sizing and lifetime
I = ISO['ref']['ref']; caps = [3600.0, 7200.0, 12000.0]
rows = []
for m in ORDER:
    cells = []
    for t in ('0.05', '0.02'):
        for c in caps:
            jj = I[m]['cap'].index(c); pv = I[m]['sizing'][t]['pv_w'][jj]; lf = I[m]['sizing'][t]['life'][jj]
            cells.append('–' if pv is None else '%.0f / %.1f' % (pv, lf))
    rows.append([LAB[m]] + cells)
T('Table S6** Designs at equal reliability (EMS-B, 25 °C): PV capacity needed (W) / battery lifetime (years) for LPSP = 5% and 2% and three battery capacities',
  ['Tracker'] + ['%s, %.1f kWh' % (t, c / 1000) for t in ('5%', '2%') for c in caps], rows)

# Table S7: least-cost designs and cost sensitivity
R = ISO['ref']
rows = []
for m in ORDER:
    r = R['ref'][m]
    cells = ['%.0f / %.0f / %.1f / %.1f' % (r['least'][t]['cost'], r['least'][t]['pv_w'], r['least'][t]['cap'] / 1000, r['least'][t]['life'])
             for t in ('0.10', '0.05', '0.02', '0.01')]
    cells.append('%.0f (%.0f W, %.1f kWh, %.1f%%)' % (r['total']['cost'], r['total']['pv_w'], r['total']['cap'] / 1000, 100 * r['total']['lpsp']))
    cells.append(' / '.join('%.0f' % R[c][m]['least']['0.05']['cost'] for c in ('pv-50', 'pv+50', 'bat-50', 'bat+50', 'bat466')))
    cells.append('%.0f / %.0f' % (R['unmet035'][m]['total']['cost'], R['unmet070'][m]['total']['cost']))
    rows.append([LAB[m]] + cells)
T('Table S7** Least-cost designs: annualized PV and battery cost (USD yr^−1^) / PV capacity (W) / battery capacity (kWh) / battery lifetime (years) for LPSP targets; least total cost including backup energy at 0.50 USD kWh^−1^ (design and LPSP); least capital cost for LPSP ≤ 5% with PV cost −50% / +50%, battery cost −50% / +50% and with the battery-based inverter included (466 USD kWh^−1^); least total cost with backup energy at 0.35 / 0.70 USD kWh^−1^',
  ['Tracker', 'LPSP ≤ 10%', 'LPSP ≤ 5%', 'LPSP ≤ 2%', 'LPSP ≤ 1%', 'Total cost with backup', 'LPSP ≤ 5%, sensitivity', 'Backup 0.35 / 0.70'], rows)

# Table S8: scenarios
rows = []
for k, d, n in SCN:
    if k not in ISO:
        continue
    I = ISO[k]['ref']
    for m in ['P&O', 'P&O-sweep-300', 'Scan-IC', 'TD3-IC', 'GMPP', 'MLPE']:
        if m not in I:
            continue
        jj = I[m]['cap'].index(7200.0); s5 = I[m]['sizing']['0.05']
        rows.append([n, LAB[m], '%.2f' % (100 * S[k]['ref'][m]['lpsp']), '–' if s5['pv_w'][jj] is None else '%.0f' % s5['pv_w'][jj],
                     '–' if s5['life'][jj] is None else '%.1f' % s5['life'][jj],
                     '%.0f' % I[m]['least']['0.05']['cost'], '%.0f' % I[m]['total']['cost']])
T('Table S8** Scenarios: LPSP of the 872 W / 7.2 kWh design, PV capacity needed and battery lifetime for LPSP = 5% with 7.2 kWh, least capital cost for LPSP ≤ 5% and least total cost with backup energy at 0.50 USD kWh^−1^ (USD yr^−1^)',
  ['Scenario', 'Tracker', 'LPSP, 872 W / 7.2 kWh (%)', 'PV for 5%, 7.2 kWh (W)', 'Lifetime (years)', 'Least cost, ≤ 5%', 'Total cost'], rows)

open(os.path.join(RES, 'rev_si_tables.md'), 'w').write('\n'.join(out))
print('\n'.join(out)[:3000])
