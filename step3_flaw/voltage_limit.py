"""
Step 3b. When does the flaw formula  a_c = 0.94 Gamma / sy  hold?   Table, and results/step3_voltage_limit.png
The formula takes for granted that the voltage can push Li in until it flows back out.  Plating stops at the pressure  p_max = F eta / V_Li  (eta: overvoltage at the flaw itself, not the cell voltage).
  high eta   the flow of Li sets the pressure:   a_c = 0.94 Gamma / sy                          stiffness of LLZO drops out
  low eta    the voltage sets the pressure:      a_c = Gamma E' / (1.1215^2 pi p_max^2)         twice as stiff: twice the flaw depth tolerated
The change comes where p_max equals the pressure at the tip, 0.985 sqrt(sy E'): 43 mV for sy = 0.7 MPa and 141 GPa.  Raised by review section 2.6 (30 Dec 2026).
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np, parameters as P, flaw_pressure as Q
SY, V1 = .7e6, P.F / P.V_LI                                      # Li strength (Pa); pressure per volt of overvoltage (Pa/V)
def depth(eta, Gamma=2.65, E=P.E_LLZO, sy=SY, ops=None):
    """critical flaw depth (m) at overvoltage eta (V)"""
    s = np.sqrt(sy * E / (1 - P.NU_LLZO**2)); return Gamma / (Q.solve(cap=eta * V1 / s, ops=ops)[3]**2 * sy)
def change(E=P.E_LLZO, sy=SY, ops=None): return Q.solve(ops=ops)[1][-1] * np.sqrt(sy * E / (1 - P.NU_LLZO**2)) / V1        # overvoltage above which the formula holds
if __name__ == '__main__':
    o = Q.operators(); eta = np.array([5, 10, 15, 20, 25, 30, 35, 40, 50, 60]) * 1e-3; stiff = {'half as stiff': .5, '141 GPa (used here)': 1, 'twice as stiff': 2}
    print('critical flaw depth (um), boundary 2.65 J/m2, Li 0.7 MPa; it is proportional to the boundary energy\novervoltage at the flaw (mV)' + ''.join('%8g' % (e * 1e3) for e in eta))
    for name, f in stiff.items(): print('%-28s' % name + ''.join('%8.1f' % (depth(e, E=f * P.E_LLZO, ops=o) * 1e6) for e in eta) + '   formula holds above %.0f mV' % (change(f * P.E_LLZO, ops=o) * 1e3))
    print('low-voltage limit           ' + ''.join('%8.1f' % (2.65 * Q.EP / (1.1215**2 * np.pi * (e * V1)**2) * 1e6) for e in eta))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK = '#52514e'; fig, a = plt.subplots(figsize=(7.4, 4.6)); x = np.linspace(6, 80, 60) * 1e-3
    for (name, f), c, xt in zip(stiff.items(), ('#86b6ef', '#2a78d6', '#104281'), (9.6, 13.5, 19)): y = np.array([depth(e, E=f * P.E_LLZO, ops=o) for e in x]) * 1e6; a.plot(x * 1e3, y, color=c, lw=2, label='LLZO ' + name); e = change(f * P.E_LLZO, ops=o); a.plot(e * 1e3, depth(e, E=f * P.E_LLZO, ops=o) * 1e6, 'o', color=c, ms=8, mec='white', mew=1.5)
    y0 = depth(1, ops=o) * 1e6; a.text(80, y0 * .87, 'formula of step 3: %.1f µm, any stiffness' % y0, ha='right', va='top', color=INK); a.set(yscale='log', xlim=(0, 82), ylim=(2.5, 100), xlabel='overvoltage at the flaw (mV)', ylabel='flaw depth that starts a crack (µm)', yticks=[3, 5, 10, 20, 50, 100]); a.set_yticklabels(['3', '5', '10', '20', '50', '100']); a.minorticks_off(); a.grid(axis='y', color='#e8e7e3', lw=.8); a.set_axisbelow(True); a.legend(frameon=False, title='dot: the formula holds to the right of it', alignment='left'); a.set_title('Stiffer LLZO tolerates deeper flaws only at low voltage', loc='left', fontweight='bold', fontsize=11); fig.tight_layout(); fig.savefig(os.path.join(H, '..', 'results', 'step3_voltage_limit.png'), dpi=140)
