"""Crossing voltage of the dendrite in 2D and 3D: table and results/step5_2d_vs_3d.png.  Reads results/growth_wide (2D, step 4), results/match_runs (flat 3D cracks, match_2d.py) and results/through_runs (3D grains, through_grains.py)"""
import os, sys, glob; H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); sys.path.insert(0, os.path.join(H, '..')); import run_end as E
import numpy as np, matplotlib, zipfile; matplotlib.use('Agg'); import matplotlib.pyplot as plt
for z in ('growth_wide', 'growth_wide_more', 'match_runs', 'through_runs'):
    if os.path.exists(R + '/%s.zip' % z): zipfile.ZipFile(R + '/%s.zip' % z).extractall(R)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}); rows = []
for f in sorted(glob.glob(R + '/growth_wide/*.npz')):
    q = os.path.basename(f)[1:-4].split('_'); o = np.load(f, allow_pickle=True); h = o['hist']; v = float(q[1][1:])
    if q[2] in ('s1', 's9'): rows.append(('2D, grains', float(q[0]), v, int(q[2][1:]), None, E.ended(o['why'], h, len(o['order'])), h[-1, 2] * 1e6, h[-1, 0]))
for f in sorted(glob.glob(R + '/match_runs/*.npz')):
    o = np.load(f, allow_pickle=True); h = o['hist']; n = {'strip': '3D, long flat flaw', 'disc': '3D, short flat flaw'}[str(o['kind'])]; rows.append((n, float(o['gamma']), float(o['volt']) * 1e3, int(o['seed']), round(float(o['d']) * 1e6, 2), E.ended(o['why'], h, len(o['tb'])), h[-1, 2] * 1e6, h[-1, 0]))
for f in sorted(glob.glob(R + '/through_runs/*.npz')):
    o = np.load(f, allow_pickle=True); h = o['hist']
    if len(np.atleast_1d(o['size'])) == 1: rows.append(('3D, short flaw in grains', float(o['gamma']), float(o['volt']) * 1e3, int(o['seed']), .7, E.ended(o['why'], h, len(o['tb'])), h[-1, 2] * 1e6, h[-1, 0]))
def result(r): return {'stopped': 'stays', 'none': 'stays', 'crossed': 'crosses', 'side': 'grows', 'cut': 'grows' if r[6] > 6.5 else 'unclear', 'unresolved': 'unclear', 'failed': 'unclear'}[r[5]]      # run_end.py
K = ['2D, grains', '3D, long flat flaw', '3D, short flat flaw', '3D, short flaw in grains']; S = {'stays': ('x', '#8a8880'), 'grows': ('^', '#eda100'), 'crosses': ('o', '#1c5cab'), 'unclear': ('1', '#0b0b0b')}; fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for r in sorted(rows, key=lambda r: (r[1], K.index(r[0]), r[3], r[4] or 0, r[2])): print('%-26s Gamma %.2f structure %d %s %5.0f mV  %-8s depth %4.1f um after %5.0f s (%s)' % (r[0], r[1], r[3], '' if r[4] is None else 'spacing %.2f' % r[4], r[2], result(r), r[6], r[7], r[5]))
for a, g in zip(ax, (2.65, 5.3)):
    for y, k in enumerate(K):
        sets = sorted({(r[3], r[4]) for r in rows if r[0] == k and r[1] == g}, key=str)
        for j, c in enumerate(sets):
            for r in rows:
                if r[0] == k and r[1] == g and (r[3], r[4]) == c and r[2] <= 100: m, col = S[result(r)]; a.plot(r[2], y + (j - (len(sets) - 1) / 2) * .16, m, color=col, ms=7, mew=2 if m == 'x' else 0)
    a.set(xlabel='voltage (mV)', xlim=(5, 105), yticks=range(4), yticklabels=K, ylim=(3.5, -.5)); a.set_title(('a  Boundaries at 2.65 J/m²' if g < 3 else 'b  Boundaries at 5.3 J/m², as tough as grains'), loc='left', fontweight='bold', fontsize=11); a.grid(axis='x', color='#e6e5df', lw=.8); a.set_axisbelow(True)
for n, t in (('stays', 'does not grow'), ('grows', 'grows, calculation ended early'), ('crosses', 'crosses (flat 3D: run ended at 12 µm)')): ax[0].plot([], [], S[n][0], color=S[n][1], ms=7, mew=2 if n == 'stays' else 0, label=t)
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=9); fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(R + '/step5_2d_vs_3d.png', dpi=130)
