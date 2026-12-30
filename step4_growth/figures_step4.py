"""Tables and results/step4_growth.png from the saved runs in results/growth_wide (side walls corrected; the earlier runs with held walls are in results/old_held_walls)"""
import os, sys, glob; H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); sys.path[:0] = [H, os.path.join(H, "..")]
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, parameters as P, dendrite_growth as D
import zipfile
for z in ('/growth_wide.zip', '/growth_wide_more.zip'):
    if os.path.exists(R + z): zipfile.ZipFile(R + z).extractall(R)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}); INK = '#52514e'; rows = []; curves = {}; geo = {}
for f in sorted(glob.glob(R + '/growth_wide/g*.npz')):
    q = os.path.basename(f)[1:-4].split('_'); g, v, s, y = float(q[0]), float(q[1][1:]), int(q[2][1:]), float(q[3][1:]); o = np.load(f, allow_pickle=True); h = o['hist']; m = geo.setdefault(s, D.structure(s, g)); mid = m['x'][m['e']].mean(1) * 1e6; od = o['order'].astype(int); d = D.flaw_path(m, 5e-6)[[0, -1]]; tilt = np.degrees(np.arctan2(abs(d[1, 0] - d[0, 0]), d[1, 1] - d[0, 1])); why = str(o['why']); depth = h[:, 2].max() * 1e6
    res = {'short': 'crossed', 'arrested': 'stopped' if len(od) else 'no growth'}.get(why, 'turned sideways'); front = np.maximum.accumulate(h[:, 1]) * 1e6; curves[g, v, s, y] = (h[:, 0], front); a, b = [h[np.argmax(front >= z), 0] if front.max() >= z else np.nan for z in (6, 13)]
    th = np.asarray(o['snaps'][-1][2], float); rows.append((g, v, s, y, tilt, res, h[-1, 0], depth, 100 * m['egb'][od].mean() if len(od) else np.nan, 7 / (b - a) if b > a else np.nan, 100 * h[-1, 7] / h[-1, 8], th.max() * 1e9, float(o['balance'])))
print('Gamma  mV  struct  Li strength x  tilt  result           time s  depth um  in boundaries %  speed um/s  squeezed back %  thickest Li nm  Li balance')
for r in rows: print('%5.2f %4.0f %5d %9.1f %9.0f   %-15s %7.0f %8.1f %12.0f %14.3f %12.0f %15.0f %14.0e' % r)
if __name__ == '__main__':
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.6)); A = ax.ravel(); base = [r for r in rows if r[3] == 1]; col = {'crossed': '#1c5cab', 'stopped': '#eda100', 'no growth': '#b9b7ae', 'turned sideways': '#e34948'}; mk = {'crossed': 'o', 'stopped': 's', 'no growth': 'x', 'turned sideways': '^'}
    for v, c in ((100, '#0d366b'), (50, '#256abf'), (40, '#5598e7'), (30, '#86b6ef'), (25, '#b9b7ae')):
        if (2.65, v, 1, 1) in curves: t, y = curves[2.65, v, 1, 1]; j = t < 1500; A[0].plot(t[j], y[j], color=c, lw=2); i = j.sum() - 1; A[0].annotate('%g mV' % v, (min(t[i], 1500), y[i]), xytext=(4, 3), textcoords='offset points', fontsize=9, color=INK)
    A[0].axhline(21.9, ls='--', lw=1, color=INK); A[0].set(xlabel='time (s)', ylabel='lithium front (µm)', xlim=(0, 1500), ylim=(0, 23.5)); A[0].set_title('a  Below a threshold voltage nothing grows', loc='left', fontweight='bold', fontsize=11)
    def pts(a, xs, ys, rs):
        for k in col:
            j = [i for i, r in enumerate(rs) if r[5] == k]
            if j: a.scatter(np.array(xs)[j], np.array(ys)[j], c=col[k], marker=mk[k], s=52, label=k, zorder=3)
    rs = [r for r in base if r[2] == 1]; pts(A[1], [r[0] for r in rs], [r[1] for r in rs], rs); A[1].set(xlabel='boundary fracture energy (J/m²)', ylabel='voltage (mV)', ylim=(0, 112), xlim=(2.3, 5.7)); A[1].legend(fontsize=9, loc='lower right'); A[1].set_title('b  Tougher boundaries need more voltage', loc='left', fontweight='bold', fontsize=11)
    rs = [r for r in base if r[1] == 100 and r[4] <= 11]; G = sorted({r[0] for r in rs}); A[2].plot([r[0] for r in rs], [r[8] for r in rs], 'o', color='#86b6ef', ms=6); A[2].plot(G, [np.mean([r[8] for r in rs if r[0] == g]) for g in G], '-o', color='#184f95', lw=2); A[2].set(xlabel='boundary fracture energy (J/m²)', ylabel='crack lying in boundaries (%)', ylim=(0, 102)); A[2].axvline(5.3, ls='--', lw=1, color=INK); A[2].set_title('c  Tougher boundaries lose the dendrite to the grains', loc='left', fontweight='bold', fontsize=11); A[2].text(2.65, 4, 'light: single structures, dark: mean', color=INK, fontsize=9)
    rs = [r for r in base if r[1] == 100]; pts(A[3], [r[4] for r in rs], [r[7] for r in rs], rs); A[3].set(xlabel='tilt of the boundary that holds the flaw (degrees)', ylabel='deepest point of the crack (µm)', ylim=(0, 23.5)); A[3].legend(fontsize=9); A[3].set_title('d  Tilted boundaries turn the crack sideways', loc='left', fontweight='bold', fontsize=11); fig.tight_layout(); fig.savefig(R + '/step4_growth.png', dpi=130)
    for g in G: q = [r for r in rows if r[3] == 1 and r[1] == 100 and r[4] <= 11 and r[0] == g]; print('Gamma %.2f: %d upright structures, crossed %d, share %.0f %%, speed %.3f um/s, time %.0f s, squeezed back %.0f %%' % (g, len(q), sum(r[5] == 'crossed' for r in q), np.mean([r[8] for r in q]), np.nanmean([r[9] for r in q]), np.mean([r[6] for r in q if r[5] == 'crossed']), np.mean([r[10] for r in q])))
