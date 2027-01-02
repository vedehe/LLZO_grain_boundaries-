"""Starting voltage against flaw depth (3 to 5 um with 0.35 um patches, 6.5 and 8 um with 0.7 um patches) and against the conductivity of LLZO (the 2020 paper's 1.1e-5 to 0.1 S/m, 0.7 um patches), weak (2.65) and tough (5.3 J/m2) boundaries.
usage:  flaw_and_conductivity.py                             tables and results/step5_flaw_and_conductivity.png from results/starting_voltage_flaw_depth.txt and ..._conductivity.txt
        flaw_and_conductivity.py run 2.65 80 1 4 0.03 0.7    one run: boundary energy, voltage (mV), grain structure, flaw size (um), conductivity (S/m), patch size (um)
A run counts as grown when the crack gets 4 um deeper than the flaw (1.5 um with 0.35 um patches; no run that stopped with 4 um flaws had grown more than 1 um).  Flaw depths are those asked for; the real ones are up to 0.7 um less because the flaw follows the boundaries."""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np; R = os.path.join(H, '..', 'results'); TWO = (2.65, 5.3)
def grow(G, volt, seed, size, kappa=.03, d=.7, wall=2400, far=4e-6):
    import through_grains as T, run_end as E; g = T.Grains(seed, G, L=40e-6); st, _ = T.flaw(g, d * 1e-6, size=size * 1e-6); slow = 1 if kappa >= .03 else 1 + 22e-6 / kappa * T.P.I0_GB / .0257
    o = T.run(g, volt / 1e3, st, d * 1e-6, kappa=kappa, wall=wall, stop=st[0][:, 2].max() + far - 1e-9, slow=slow); end = E.outcome(o['why'], o['hist'], len(o['tb']), o['deep'] - st[0][:, 2].max(), far - 1e-8); print('%.2f J/m2 %g mV structure %d, flaw %g um, %g S/m: %s, crack %.1f um deep, first crack step after %.0f s, highest Li pressure %.0f MPa' % (G, volt, seed, size, kappa, end if end != 'open' else 'open, says nothing (%s)' % o['why'], o['deep'] * 1e6, o['tb'][0] if len(o['tb']) else np.nan, o['hist'][:, 4].max() / 1e6)); return o
def table(name, top=None):
    """mean over the structures that have both energies"""
    B = np.loadtxt(R + '/' + name, ndmin=2); out = {}
    if B.shape[1] == 6: B = B[np.where(B[:, 1] <= 5, B[:, 0] == .35, B[:, 0] == .7), 1:]      # shallow flaws need the fine patches
    for a in np.unique(B[:, 0]):
        m = {(g, s): (lo, hi) for q, g, s, lo, hi in B if q == a}; S = sorted({s for _, s in m if all((g, s) in m for g in TWO)}); v = np.array([[np.mean(m[g, s]) if np.isfinite(m[g, s][1]) else np.nan for g in TWO] for s in S]); low = np.array([[m[g, s][0] for g in TWO] for s in S]); out[a] = v, low
        r = v[:, 1] / v[:, 0]; print('%8g: %d structures, weak %.0f mV (%.0f to %.0f), tough %s' % (a, len(S), v[:, 0].mean(), v[:, 0].min(), v[:, 0].max(), '%.0f mV (%.0f to %.0f), ratio %.2f' % (v[:, 1].mean(), v[:, 1].min(), v[:, 1].max(), np.exp(np.log(r).mean())) if np.isfinite(v[:, 1]).all() else 'above %.0f mV in every structure that did not start' % low[~np.isfinite(v[:, 1]), 1].min()))
    return out
if __name__ == '__main__':
    q = sys.argv[1:]
    if q and q[0] == 'run': grow(float(q[1]), float(q[2]), int(q[3]), float(q[4]), float(q[5]) if len(q) > 5 else .03, float(q[6]) if len(q) > 6 else .7); sys.exit()
    print('flaw depth (um)'); A = table('starting_voltage_flaw_depth.txt'); print('conductivity (S/m)'); K = table('starting_voltage_conductivity.txt')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK, C = '#52514e', ('#1c5cab', '#eda100'); fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for a, D in zip(ax, (A, K)):
        for j, n in enumerate(('weak, 2.65 J/m²', 'tough, 5.3 J/m²')):
            x = [q for q in D if np.isfinite(D[q][0][:, j]).all()]; a.plot(x, [D[q][0][:, j].mean() for q in x], '-o', color=C[j], lw=2.3, ms=7, label=n)
            for q in x: a.plot([q] * len(D[q][0]), D[q][0][:, j], 'o', color=C[j], ms=4, alpha=.4, mew=0)
            for q in D:
                if q not in x: v = D[q][1][:, j].min(); a.plot(q, v, '^', color=C[j], ms=9); a.annotate('above %.0f mV' % v, (q, v), (10, -2), textcoords='offset points', color=INK, va='center')
        a.set_ylabel('growth voltage (mV)'); a.legend(frameon=False)
    ax[0].set(xlabel='flaw depth (µm)', ylim=(0, None)); ax[0].set_title('a  Shallow flaws need far more voltage', loc='left', fontweight='bold', fontsize=11); ax[1].set(xscale='log', yscale='log', xlabel='conductivity of LLZO (S/m)', yticks=[50, 100, 200, 500, 1000], yticklabels=['50', '100', '200', '500', '1000']); ax[1].axvline(1.1e-5, color=INK, lw=1, ls=':'); ax[1].text(1.25e-5, 58, '2020 paper\n(undoped)', color=INK, fontsize=9); ax[1].axvspan(.02, .1, color='#e8e7e3', zorder=0); ax[1].text(.0185, 900, 'doped LLZO', color=INK, fontsize=9, ha='right', va='center'); ax[1].minorticks_off(); ax[1].set_title('b  5 µm flaw: conductivity', loc='left', fontweight='bold', fontsize=11); fig.tight_layout(); fig.savefig(R + '/step5_flaw_and_conductivity.png', dpi=130)
