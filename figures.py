"""Draws the three summary figures from the saved results."""
import os, sys, glob; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, 'step1_structure')]
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, parameters as P, microstructure as M
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}); GREY, BLUE, ORANGE = '#52514e', '#2a78d6', '#eb6834'
def atoms(f, out, ej):
    z = np.load(f); s, b = z['s'], z['box']; x = z['x'] % b; fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    col = dict(Li=('#eda100', 14, 'Li'), La=('#e87ba4', 60, 'La'), Zr=('#4a3aa7', 45, 'Zr'), O=('#e34948', 9, 'O'))
    for a, only in zip(ax, (None, 'Zr')):
        for k in (['La', 'Zr', 'O', 'Li'] if only is None else ['Zr']): q = x[s == k]; q = np.vstack([q, q + [b[0], 0, 0]]); a.scatter(q[:, 0], q[:, 1], s=col[k][1], c=col[k][0], lw=0, label=col[k][2])
        a.set(aspect='equal', xlabel='across the boundary (Å)', xlim=(b[0] / 2, 3 * b[0] / 2), ylim=(0, b[1])); a.axvline(b[0], color=GREY, ls='--', lw=1)
    ax[0].set_ylabel('along the boundary (Å)'); ax[0].legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=4, frameon=False); ax[0].set_title('All atoms', loc='left'); ax[1].set_title('Zr only: the two crystals, 36.9° apart', loc='left')
    fig.suptitle('Σ5(310) boundary in Li7La3Zr2O12 (dashed line), boundary energy %.2f J/m²' % ej, x=.02, ha='left', fontweight='bold'); fig.tight_layout(); fig.savefig(out, dpi=140)
def dendrites(files, out):
    fig, ax = plt.subplots(1, len(files), figsize=(5.6 * len(files), 5.3), squeeze=False)
    for a, f in zip(ax[0], files):
        z = np.load(f); g, s, sy = os.path.basename(f)[:-4].split('_')[1:4]; m = M.build(float(g) * 1e-9, int(s)); c = m['x'][m['e']].mean(1) * 1e9; bk = ~z['alive']; hi = z['hist']
        M.draw(a, m, 'Grains %s nm, Li yield %s MPa\nfirst crack %.2f h, %s %.2f h' % (g, sy, hi[0, 0] / 3600, 'short circuit' if z['short'] else 'stopped at', hi[-1, 0] / 3600)); a.scatter(*c[bk & ~z['li']].T, s=6, c='#0b0b0b', lw=0, label='broken, no Li'); a.scatter(*c[z['li']].T, s=6, c=BLUE, lw=0, label='broken, filled with Li')
    ax[0][0].legend(loc='upper left', frameon=True, fontsize=8, markerscale=2); fig.tight_layout(); fig.savefig(out, dpi=130)
def softness(f, out):
    z = np.load(f); R = z['R']; fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for k, c, n in ((2, BLUE, 'Li yield 100 MPa'), (0, ORANGE, 'Li yield 0.7 MPa')):
        ax[0].loglog(R[k][:, 0], R[k][:, 1], '-o', color=c, lw=2, ms=5); ax[0].axhline(z['paper'][k], color=c, ls=':', lw=1.4); ax[0].text(R[k][0, 0], R[k][0, 1] * 1.12, n, color='#0b0b0b'); y = np.maximum(R[k][:, 2], 0) / 1e6; g = y > .5; ax[1].loglog(R[k][g, 0], y[g], '-o', color=c, lw=2, ms=5); ax[1].text(R[k][1 if k else 0, 0] * (.5 if k else 1), y[1 if k else 0] * (1.7 if k else .6), n)
    ax[0].set(xlabel='extra Li deposited on the boundary (nm)', ylabel='share of it that deforms LLZO', ylim=(1e-3, .2)); ax[0].set_title('The share is not constant for soft Li\n(dotted: single value read from Fig. 5e of the 2020 paper)', loc='left', fontsize=10)
    ax[1].axhline(P.cohesive(np.linspace(0, 1e-9, 4001)).max() / 1e6, color=GREY, lw=1.4); ax[1].text(3e-3, 1.15e4, 'strength of a perfect boundary, 2022 paper (9.4 GPa)', color=GREY); ax[1].set(xlabel='extra Li deposited on the boundary (nm)', ylabel='largest tension in LLZO (MPa)', ylim=(.5, 3e4)); ax[1].set_title('Soft Li stops loading the LLZO', loc='left', fontsize=10); fig.tight_layout(); fig.savefig(out, dpi=140)
if __name__ == '__main__':
    os.chdir(H); os.makedirs('results', exist_ok=True); softness('results/localized_results.npz', 'results/lithium_softness.png'); z = np.load('step1_structure/best_boundary.npz'); atoms('step1_structure/best_boundary.npz', 'results/atomic_boundary.png', float(z['energy'])); dendrites(['results/dendrite_runs/g_88_%s.npz' % k for k in ('0_0.7', '2_0.7')], 'results/dendrites.png')
