"""Why the net-like dendrite of channel_growth.py is 20 to 25 times slower than in Wang et al. 2021 [W21]: from 20 um pieces to pellets of 0.8 to 2 mm.
1. The 3D runs show that the front speed depends on the driving voltage at the front (results/front_speed_law.txt).
2. In a pellet that voltage grows with depth z: i (RI + z / kappa).  The current that the dendrite takes lowers it again:
     net across the whole pellet     it can take no more than all the current, so v < i V_Li / (F f)
     separate dendrites, radius R    they also draw current from the LLZO around them: voltage lost = I / (4 kappa R)
Nothing is fitted to [W21].  Left out: boundaries that crack, although the pressure deep inside is high enough to expect it.      usage: speed_in_thick_pellet.py      table and results/step5_speed_thick.png"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); R_ = os.path.join(H, '..', 'results'); sys.path.insert(0, os.path.join(H, '..'))
import numpy as np, parameters as P; from scipy.optimize import brentq
KAPPA, RI, FILL = .028, 15e-4, .0077                                   # S/m, ohm m2 of one interface, share of the volume the net fills
LAW = np.loadtxt(R_ + '/front_speed_law.txt'); lp, lv = np.log(LAW.T); PAPER = {.1: 15, .2: 56, .3: 82, .4: 131}
def law(mv): q = np.log(max(mv, 1e-6)); a = (lv[1] - lv[0]) / (lp[1] - lp[0]); b = (lv[-1] - lv[-2]) / (lp[-1] - lp[-2]); return float(np.exp(lv[0] + a * (q - lp[0]) if q < lp[0] else lv[-1] + b * (q - lp[-1]) if q > lp[-1] else np.interp(q, lp, lv)))
def speed(i, z, R=None):
    """nm/s at depth z (m), current i (A/m2); R None: net across the whole pellet"""
    def miss(v): k = v * 1e-9 * FILL * P.F / P.V_LI; u = (i - k) * (RI + z / KAPPA) if R is None else i * (RI + z / KAPPA) - k * np.pi * R / (4 * KAPPA); return law(max(u, 0) * 1e3) - v
    return brentq(miss, 0, 1e6)
def average(i, thick, R=None): z = np.linspace(0, thick, 300); return thick * 1e9 / np.trapezoid(1 / np.array([speed(i, q, R) for q in z]), z * 1e9)
if __name__ == '__main__':
    I = np.array(sorted(PAPER)); E = {}
    for name, R in (('net across the whole pellet', None), ('separate, 20 um wide', 10e-6), ('separate, 200 um wide', 100e-6)):
        for t in (20e-6, .8e-3, 1.4e-3, 2e-3): E[name, t] = [average(10 * i, t, R) for i in I]; print('%-28s %5.2f mm: ' % (name, t * 1e3) + '  '.join('%5.1f' % v for v in E[name, t]) + '   slower than measured by ' + ' '.join('%.1f' % (PAPER[i] / v) for i, v in zip(I, E[name, t])))
    D = np.loadtxt(R_ + '/front_at_depth.txt'); q = D[(D[:, 0] == 300) & (D[:, 2] == .4)]
    for S, R in ((15, None), (45, 7.5e-6)): v = q[q[:, 1] == S, 6]; print('direct 3D runs at 300 um, 0.4 mA/cm2, box %d um: %.0f to %.0f nm/s, estimate %.0f' % (S, v.min(), v.max(), speed(4, 3e-4, R)))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); fig, a = plt.subplots(1, 2, figsize=(11.5, 4.5)); B, O, G = '#1c5cab', '#eda100', '#52514e'
    a[0].loglog(LAW[:, 0], LAW[:, 1], 'o-', color=B, lw=2, ms=7); a[0].axvspan(.9, 6.8, color='#e8e7e3', zorder=0); a[0].text(2.5, 130, 'reached in the\n20 µm piece', ha='center', color=G, fontsize=9.5); a[0].set(xlabel='driving voltage at the lithium front (mV)', ylabel='growth speed (nm/s)', xticks=[1, 3, 10, 30, 100], xticklabels=['1', '3', '10', '30', '100'], yticks=[.1, 1, 10, 100], yticklabels=['0.1', '1', '10', '100']); a[0].set_title('a  The voltage at the front sets the speed', loc='left', fontweight='bold', fontsize=11)
    for name, c, l in (('separate, 20 um wide', O, 'separate dendrites'), ('net across the whole pellet', B, 'net across the whole pellet')): a[1].fill_between(I, E[name, .8e-3], E[name, 2e-3], color=c, alpha=.2, lw=0); a[1].plot(I, E[name, 1.4e-3], '-', color=c, lw=2.2, label=l + ', estimate')
    a[1].plot(I, E['separate, 20 um wide', 20e-6], ':', color=G, lw=2, label='model, 20 µm piece'); a[1].plot(I, [PAPER[i] for i in I], '*', color='k', ms=13, label='measured, Wang et al. 2021'); a[1].legend(frameon=False, fontsize=9.5, loc='upper left'); a[1].set(xlabel='current (mA/cm²)', ylabel='growth speed (nm/s)', ylim=(0, 175), xlim=(.08, .42), xticks=I); a[1].set_title('b  Pellets 0.8 to 2 mm thick', loc='left', fontweight='bold', fontsize=11)
    fig.tight_layout(w_pad=2.5); fig.savefig(R_ + '/step5_speed_thick.png', dpi=130)
