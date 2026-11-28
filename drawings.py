"""Design drawings (power-stage schematic, control block diagram, GMPPT flowchart, TD3 architecture).
python drawings.py"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Arc, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
INK, INK2, FILL, ACC, ACC2 = '#0b0b0b', '#52514e', '#f4f3ef', '#ece9fb', '#e7f1fb'
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def new(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.axis('off'); ax.set_aspect('equal')
    return fig, ax


def ln(ax, pts, lw=1.2, c=INK, ls='-'):
    p = np.array(pts); ax.plot(p[:, 0], p[:, 1], color=c, lw=lw, ls=ls, solid_capstyle='round')


def dot(ax, x, y):
    ax.add_patch(Circle((x, y), 0.35, color=INK, zorder=5))


def txt(ax, x, y, s, fs=8.5, ha='center', va='center', c=INK, **k):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=c, **k)


# ---------------------------------------------------------------- circuit symbols
def resistor_v(ax, x, y0, y1, n=6, w=0.9):
    h = (y1 - y0) / (n + 2); pts = [(x, y0), (x, y0 + h)]
    for k in range(n):
        pts.append((x + (w if k % 2 == 0 else -w), y0 + h * (k + 1.5)))
    pts += [(x, y1 - h), (x, y1)]; ln(ax, pts)


def inductor_h(ax, x0, x1, y, n=4):
    w = (x1 - x0) / n
    for k in range(n):
        ax.add_patch(Arc((x0 + w * (k + 0.5), y), w, w * 1.2, theta1=0, theta2=180, color=INK, lw=1.2))


def capacitor_v(ax, x, y0, y1, w=1.6, gap=0.6):
    ym = (y0 + y1) / 2
    ln(ax, [(x, y0), (x, ym - gap / 2)]); ln(ax, [(x, ym + gap / 2), (x, y1)])
    ln(ax, [(x - w, ym - gap / 2), (x + w, ym - gap / 2)], lw=1.8); ln(ax, [(x - w, ym + gap / 2), (x + w, ym + gap / 2)], lw=1.8)


def diode_h(ax, x0, x1, y, s=1.0):
    xm = (x0 + x1) / 2
    ln(ax, [(x0, y), (xm - s, y)]); ln(ax, [(xm + s, y), (x1, y)])
    ax.add_patch(Polygon([(xm - s, y - s), (xm - s, y + s), (xm + s, y)], closed=True, fc='white', ec=INK, lw=1.2))
    ln(ax, [(xm + s, y - s), (xm + s, y + s)], lw=1.4)


def diode_v_up(ax, x, y0, y1, s=0.7):
    """diode with anode at y0 (bottom) and cathode at y1 (top)"""
    ym = (y0 + y1) / 2
    ln(ax, [(x, y0), (x, ym - s)]); ln(ax, [(x, ym + s), (x, y1)])
    ax.add_patch(Polygon([(x - s, ym - s), (x + s, ym - s), (x, ym + s)], closed=True, fc='white', ec=INK, lw=1.1))
    ln(ax, [(x - s, ym + s), (x + s, ym + s)], lw=1.3)


def mosfet_v(ax, x, y0, y1, gate_x):
    ym = (y0 + y1) / 2
    ln(ax, [(x, y0), (x, ym - 1.4)]); ln(ax, [(x, ym + 1.4), (x, y1)])
    ln(ax, [(x - 0.9, ym - 1.4), (x, ym - 1.4)]); ln(ax, [(x - 0.9, ym + 1.4), (x, ym + 1.4)])
    ln(ax, [(x - 0.9, ym - 1.7), (x - 0.9, ym + 1.7)], lw=1.8)
    ln(ax, [(x - 1.5, ym - 1.4), (x - 1.5, ym + 1.4)], lw=1.4)
    ln(ax, [(gate_x, ym - 1.4), (x - 1.5, ym - 1.4)])
    # body diode
    diode_v_up(ax, x + 1.8, ym - 1.4, ym + 1.4, s=0.5)
    ln(ax, [(x, ym - 1.4), (x + 1.8, ym - 1.4)], lw=0.8); ln(ax, [(x, ym + 1.4), (x + 1.8, ym + 1.4)], lw=0.8)


def battery_v(ax, x, y0, y1, cells=3):
    ym = (y0 + y1) / 2; sp = 0.7; top = ym + sp * cells / 2
    ln(ax, [(x, y1), (x, top)]); ln(ax, [(x, ym - sp * cells / 2), (x, y0)])
    for k in range(cells):
        yy = top - k * sp
        ln(ax, [(x - 1.6, yy), (x + 1.6, yy)], lw=1.6); ln(ax, [(x - 0.8, yy - sp / 2), (x + 0.8, yy - sp / 2)], lw=2.6)


def meter(ax, x, y, s):
    ax.add_patch(Circle((x, y), 1.1, fc='white', ec=INK2, lw=1)); txt(ax, x, y, s, fs=7, c=INK2)


# ---------------------------------------------------------------- Fig: power stage
def fig_schematic(des):
    fig, ax = new(7.6, 4.8, (-3, 112), (-20, 52))
    top, bot = 40, 4
    # PV string: 6 sub-strings, each with bypass diode
    xs = 8; hs = (top - bot) / 6
    for k in range(6):
        y0 = bot + k * hs; y1 = y0 + hs
        ax.add_patch(Rectangle((xs - 2.2, y0 + 0.9), 4.4, hs - 1.8, fc=ACC2, ec=INK, lw=1))
        ln(ax, [(xs - 2.2, y0 + 0.9), (xs + 2.2, y1 - 0.9)], lw=0.6, c=INK2)
        txt(ax, xs - 4.6, (y0 + y1) / 2, 'SS%d' % (6 - k), fs=7, c=INK2)
        ln(ax, [(xs, y0), (xs, y0 + 0.9)]); ln(ax, [(xs, y1 - 0.9), (xs, y1)])
        ln(ax, [(xs, y0 + 0.3), (xs + 4.2, y0 + 0.3)], lw=0.8); ln(ax, [(xs, y1 - 0.3), (xs + 4.2, y1 - 0.3)], lw=0.8)
        diode_v_up(ax, xs + 4.2, y0 + 0.3, y1 - 0.3, s=0.6)
    txt(ax, xs + 2, top + 6.5, 'PV array: 2 × 249 W\n6 sub-strings × 20 cells', fs=7.5)
    txt(ax, xs + 7.2, bot + 3 * hs, 'bypass\ndiodes', fs=6.5, c=INK2, ha='left')
    # rails
    ln(ax, [(xs, top), (36, top)]); ln(ax, [(xs, bot), (97, bot)])
    # sensors on the PV side
    meter(ax, 18, top, 'A'); txt(ax, 18, top - 2.6, 'i$_{pv}$', fs=7.5, c=INK2)
    # Cin
    capacitor_v(ax, 26, bot, top); dot(ax, 26, top); dot(ax, 26, bot)
    txt(ax, 29.2, (top + bot) / 2, 'C$_{in}$\n220 µF', fs=7.5, ha='left')
    meter(ax, 22, (top + bot) / 2 - 7, 'V'); ln(ax, [(22, top), (22, (top + bot) / 2 - 5.9)], lw=0.7, c=INK2, ls=':')
    txt(ax, 19.8, (top + bot) / 2 - 7, 'v$_{pv}$', fs=7.5, c=INK2, ha='right')
    # inductor
    inductor_h(ax, 36, 48, top); txt(ax, 42, top + 3.2, 'L = 1.5 mH, R$_L$ = 80 mΩ', fs=7.5)
    ln(ax, [(48, top), (54, top)]); meter(ax, 51, top, 'A'); txt(ax, 51, top - 2.6, 'i$_L$', fs=7.5, c=INK2)
    ln(ax, [(54, top), (58, top)]); dot(ax, 58, top)
    # switch to ground
    mosfet_v(ax, 58, bot, top, 52)
    txt(ax, 61.2, (top + bot) / 2 + 5.0, 'S\n150 V\nMOSFET', fs=7.0, ha='left')
    txt(ax, 51.6, (top + bot) / 2 - 2.8, 'gate', fs=6.5, c=INK2, ha='right')
    dot(ax, 58, bot)
    # diode to output
    diode_h(ax, 58, 72, top, s=1.1); txt(ax, 65, top + 2.6, 'D: 150 V Schottky', fs=7.2)
    ln(ax, [(72, top), (104, top)]); ln(ax, [(97, bot), (104, bot)]); dot(ax, 76, top); dot(ax, 76, bot); dot(ax, 86, top); dot(ax, 86, bot)
    # output capacitor, battery, load
    capacitor_v(ax, 76, bot, top, w=1.3); txt(ax, 78.2, (top + bot) / 2 - 4.5, 'C$_o$', fs=7.5, ha='left')
    battery_v(ax, 86, bot, top, cells=4)
    txt(ax, 88.4, (top + bot) / 2 - 7, 'LFP\n30s\n96 V\n25 Ah', fs=6.8, ha='left')
    ln(ax, [(104, top), (104, top - 6)]); resistor_v(ax, 104, bot + 6, top - 6); ln(ax, [(104, bot + 6), (104, bot)])
    txt(ax, 106.2, (top + bot) / 2, 'DC\nload', fs=7.0, ha='left')
    # controller + gate driver
    ax.add_patch(FancyBboxPatch((24, -11.5), 46, 8.5, boxstyle='round,pad=0.3,rounding_size=1', fc=ACC, ec=INK2, lw=1))
    txt(ax, 47, -7.2, 'DSP: two-stage GMPPT (T$_s$ = 25 ms)\n+ cascaded PI / current loop + PWM 20 kHz', fs=7.0)
    ln(ax, [(52, (top + bot) / 2 - 1.4), (52, -3)], lw=0.9, c=INK2)
    txt(ax, 53, 0, 'D', fs=7.5, c=INK2, ha='left')
    ln(ax, [(22, (top + bot) / 2 - 8.1), (22, -7.2), (23.7, -7.2)], lw=0.8, c=INK2, ls=':')
    txt(ax, 0, -17.5, 'Design point (V$_{mp}$ = 60 V, V$_{bat}$ = %.1f V): D = %.2f, ΔI$_L$ = %.2f A$_{pp}$ (%.1f %%), ΔV$_{pv}$ = %.3f V$_{pp}$'
        % (des['V_bat_nom'], des['D_mpp'], des['delta_iL_pp'], des['delta_iL_pct'], des['delta_vpv_pp']), fs=6.6, c=INK2, ha='left')
    fig.savefig(os.path.join(FIG, 'figS1_power_stage.png')); plt.close(fig)


# ---------------------------------------------------------------- Fig: control block diagram
def box(ax, x, y, w, h, s, fc=FILL, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.2,rounding_size=0.8', fc=fc, ec=INK2, lw=1))
    txt(ax, x, y, s, fs=fs, fontweight='bold' if bold else 'normal')


def summ(ax, x, y, signs):
    ax.add_patch(Circle((x, y), 1.4, fc='white', ec=INK2, lw=1)); txt(ax, x, y, 'Σ', fs=8)
    for (dx, dy), s in signs:
        txt(ax, x + dx, y + dy, s, fs=8, c=INK2)


def arrow(ax, pts, c=INK2, lw=1):
    p = np.array(pts)
    if len(p) > 2:
        ax.plot(p[:-1, 0], p[:-1, 1], color=c, lw=lw)
    ax.annotate('', p[-1], p[-2], arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, mutation_scale=9))


def fig_control(des):
    fig, ax = new(7.4, 3.0, (0, 120), (-6, 40))
    y = 22
    box(ax, 9, y, 14, 9, 'GMPPT\n(ACS-IC or\nTD3-IC)', fc=ACC, fs=7.5, bold=True)
    arrow(ax, [(16, y), (25.6, y)]); txt(ax, 20.5, y + 1.6, 'V$_{ref}$', fs=7.5)
    summ(ax, 27, y, [((-2.2, 1.6), '−'), ((1.8, 2.6), '+')])
    arrow(ax, [(28.4, y), (34, y)]); txt(ax, 31, y + 1.6, 'e$_v$', fs=7.5)
    box(ax, 41, y, 13, 7, 'K$_p$ + K$_i$/s\n0.5, 250', fs=7.5)
    arrow(ax, [(47.5, y), (54.6, y)]); txt(ax, 51, y + 1.6, 'i$_L$*', fs=7.5)
    summ(ax, 56, y, [((-2.2, 1.6), '+'), ((1.6, -2.4), '−')])
    arrow(ax, [(57.4, y), (62, y)])
    box(ax, 66, y, 8, 6, 'R$_c$\n15 Ω', fs=7.5)
    arrow(ax, [(70, y), (75.6, y)])
    summ(ax, 77, y, [((-2.2, 1.6), '−'), ((1.6, 2.6), '+')])
    arrow(ax, [(78.4, y), (82, y)])
    box(ax, 88, y, 12, 7, '1 − u /\n(V$_{bat}$+V$_F$)', fs=7.5)
    arrow(ax, [(94, y), (98, y)]); txt(ax, 96, y + 1.6, 'D', fs=7.5)
    box(ax, 103, y, 8, 6, 'PWM\n20 kHz', fs=7.5)
    arrow(ax, [(107, y), (110, y)])
    box(ax, 114, y, 8, 11, 'boost\n+\nPV', fc=ACC2, fs=7.5)
    # feedbacks
    arrow(ax, [(118, y + 3), (119.5, y + 3), (119.5, 36), (77, 36), (77, y + 1.4)]); txt(ax, 98, 37.4, 'v$_{pv}$ (feed-forward)', fs=7, c=INK2)
    arrow(ax, [(118, y - 3), (119.5, y - 3), (119.5, 6), (56, 6), (56, y - 1.4)]); txt(ax, 88, 4.4, 'i$_L$', fs=7, c=INK2)
    arrow(ax, [(119.5, 30), (27, 30), (27, y + 1.4)]); txt(ax, 50, 31.4, 'v$_{pv}$', fs=7, c=INK2)
    arrow(ax, [(119.5, 2), (9, 2), (9, y - 4.5)]); txt(ax, 60, 0.4, 'ADC average (last 20 % of T$_s$): v, i  →  P', fs=7, c=INK2)
    txt(ax, 60, -4.5, 'current-loop bandwidth %.0f Hz · voltage-loop crossover ≈ %.0f Hz · PI zero %.0f Hz · L–C$_{in}$ resonance %.0f Hz'
        % (des['current_loop_bw_Hz'], des['voltage_loop_bw_Hz'], des['pi_zero_Hz'], des['res_freq_Hz']), fs=6.8, c=INK2)
    fig.savefig(os.path.join(FIG, 'figS2_control_block.png')); plt.close(fig)


# ---------------------------------------------------------------- Fig: flowchart
def diamond(ax, x, y, w, h, s, fs=7.2):
    ax.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], closed=True, fc='white', ec=INK2, lw=1))
    txt(ax, x, y, s, fs=fs)


def fig_flow():
    fig, ax = new(7.4, 6.4, (0, 106), (0, 92))
    box(ax, 50, 88, 22, 5, 'start / re-trigger', fc=FILL, fs=7.5)
    arrow(ax, [(50, 85.5), (50, 82.5)])
    # two global-stage options
    ax.add_patch(FancyBboxPatch((3, 50), 94, 32, boxstyle='round,pad=0.3,rounding_size=1.2', fc='none', ec=INK2, lw=0.8, ls='--'))
    txt(ax, 50, 79.2, 'Stage 1: global search\n(1 sample / T$_s$)', fs=6.5, c=INK2)
    box(ax, 26, 73, 46, 6, 'ACS: 6 nests at x$_m$ = 1.04·0.8·m/6 (physics init)', fc=ACC, fs=6.6)
    box(ax, 26, 64, 46, 6.5, 'bounded Lévy flight |Δx| ≤ 0.25, α$_t$: 0.9→0.15\nelite-preserving abandonment, p$_a$: 0.35→0.05', fc=ACC, fs=6.8)
    box(ax, 26, 55, 46, 5, 'stop: no gain > 0.2 % or top-3 spread < 0.03', fc=ACC, fs=6.8)
    arrow(ax, [(26, 70), (26, 67.3)]); arrow(ax, [(26, 60.7), (26, 57.5)])
    box(ax, 74, 73, 46, 6, 'same 6-point physics-informed scan', fc=ACC2, fs=7)
    box(ax, 74, 64, 46, 6.5, 'TD3 actor (33-128-128-1): 4 refinement\nsamples from the sorted scan observation', fc=ACC2, fs=6.8)
    box(ax, 74, 55, 46, 5, 'x$_{best}$ = argmax measured P', fc=ACC2, fs=6.8)
    arrow(ax, [(74, 70), (74, 67.3)]); arrow(ax, [(74, 60.7), (74, 57.5)])
    txt(ax, 26, 79.2, 'ACS-IC', fs=7.5, fontweight='bold'); txt(ax, 74, 79.2, 'TD3-IC', fs=7.5, fontweight='bold')
    arrow(ax, [(26, 52.5), (26, 48), (50, 48), (50, 45.5)]); arrow(ax, [(74, 52.5), (74, 48), (50, 48), (50, 45.5)])
    diamond(ax, 50, 40, 34, 10, 'hand-over check at x$_{best}$:\n|P − P$_{best}$| > 10 %?')
    arrow(ax, [(67, 40), (100, 40), (100, 88), (61, 88)]); txt(ax, 79, 41.6, 'yes', fs=7, c=INK2)
    arrow(ax, [(50, 35), (50, 32.2)]); txt(ax, 52, 33.3, 'no', fs=7, c=INK2, ha='left')
    box(ax, 50, 28, 62, 8, 'Stage 2 — reference-based variable-step IncCond\ndP/dV = ΔP/ΔV$_{ref}$,  ΔV = clip(0.15|dP/dV|, 0.15 V, min(1.5 V, 0.05P/|dP/dV|))', fs=6.6)
    arrow(ax, [(50, 23.9), (50, 21)])
    diamond(ax, 50, 15.5, 40, 11, '|P$_k$ − P$_{k-1}$|/P$_{k-1}$ > 10 %\nor 60 s elapsed?')
    arrow(ax, [(70, 15.5), (103, 15.5), (103, 88), (61, 88)]); txt(ax, 82, 17, 'yes', fs=7, c=INK2)
    arrow(ax, [(30, 15.5), (8, 15.5), (8, 28), (18.9, 28)]); txt(ax, 18, 17, 'no', fs=7, c=INK2)
    txt(ax, 50, 4, 'open-circuit guard: i < 0.02 A → V$_{ref}$ ← V$_{ref}$ − ΔV', fs=6.8, c=INK2)
    fig.savefig(os.path.join(FIG, 'figS3_flowchart.png')); plt.close(fig)


# ---------------------------------------------------------------- Fig: TD3 architecture
def fig_td3():
    fig, ax = new(7.4, 3.6, (0, 122), (-2, 52))
    box(ax, 15, 38, 26, 14, 'Environment\nquasi-static PV + converter\n1 500 random shading\npatterns, σ = 0.2 % noise', fc=ACC2, fs=6.8)
    box(ax, 15, 11, 26, 12, 'State s$_t$ (33)\n[t/K, x$_{best}$, P$_{best}$/P$_{STC}$,\nsorted (x$_j$, P$_j$/P$_{best}$, mask)]', fs=6.6)
    arrow(ax, [(15, 31), (15, 17.3)])
    box(ax, 52, 11, 24, 11, 'Actor μ(s)\n33 → 128 → 128 → 1\nReLU, tanh', fc=ACC, fs=6.8)
    arrow(ax, [(28, 11), (40, 11)])
    arrow(ax, [(64, 11), (72, 11), (72, 34), (28.2, 34)])
    txt(ax, 70.5, 24.5, 'a$_t$ → x = 0.08 + 0.92(a+1)/2\nexploration σ: 0.5 → 0.1', fs=6.5, ha='right', c=INK2)
    box(ax, 52, 45, 38, 7, 'r$_t$ = 0.05 P$_t$/P$_G$ + 𝟙[t=K] · 6 H(x$_{best}$)/P$_G$', fs=6.5)
    arrow(ax, [(28.2, 42), (32.6, 44)])
    box(ax, 101, 45, 28, 8, 'Replay buffer (2×10$^5$)\nbatch 128', fs=6.8)
    arrow(ax, [(71.4, 45), (86.6, 45)]); txt(ax, 78, 47, '(s, a, r, s′)', fs=6.3, c=INK2)
    box(ax, 101, 20, 30, 15, 'Twin critics Q$_1$, Q$_2$\n34 → 128 → 128 → 1\ntarget nets, τ = 0.005\nclipped double-Q, γ = 0.9', fc=FILL, fs=6.6)
    arrow(ax, [(101, 40.6), (101, 27.9)])
    arrow(ax, [(85.8, 14), (64.4, 11.5)])
    txt(ax, 101, 4.5, 'delayed actor update (every 2 steps):\n∇$_a$Q$_1$(s, μ(s)) back-propagated', fs=6.3, c=INK2)
    fig.savefig(os.path.join(FIG, 'figS4_td3_architecture.png')); plt.close(fig)


if __name__ == '__main__':
    des = json.load(open(os.path.join(HERE, 'results', 'design.json')))
    fig_schematic(des); fig_control(des); fig_flow(); fig_td3()
    print('drawings done')
