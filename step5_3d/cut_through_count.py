"""How often does the crack cut through grains, counted as in the experiment of Zhang et al., Nature 652, 912 (2026) [Z26]: 20 +- 1 % of about 100 grains on sections through LLZTO.
Sections contain the growth direction (4 directions, one every 2 um).  On each section a grain counts as cut when more than 1 um of crack runs inside it, a boundary counts when more than 1 um of crack runs along it.
usage: cut_through_count.py                     table and results/step5_cut_through.png from results/cut_through_counts.txt
       cut_through_count.py count folder        makes the counts from runs named D_G<energy>_V90_s<structure>.npz (folders: results/own_property_runs, results/middle_energy_runs, after unpacking their zip files)
       cut_through_count.py choices folder      the same runs counted with other sections (direction, distance) and other shortest lengths
The fine patches (0.5 um) are in results/cut_through_counts_fine.txt.  The patch size comes from the run itself."""
import os, sys, glob; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np; R = os.path.join(H, '..', 'results'); GRAIN = 5.3
def count(g, x, face, new, d, longer=1e-6, angles=(0, 45, 90, 135), apart=2e-6):
    """grains cut, boundaries followed (sum over the sections)"""
    cut = along = 0
    for az in np.radians(angles):
        s = x @ np.array([-np.sin(az), np.cos(az), 0])
        for c in np.arange(s.min() + 1.5e-6, s.max() - 1.5e-6, apart):
            k = new & (abs(s - c) < .45 * d); tr = k & (face < 0)
            if k.sum() < 6: continue
            v = g.tree.query(x[tr])[1] if tr.any() else np.zeros(0, int); cut += sum((v == q).sum() * d > longer for q in np.unique(v)); f = face[k & (face >= 0)]; along += sum((f == q).sum() * d > longer for q in np.unique(f))
    return cut, along
def spacing(o):
    """patch size of a saved run (m); the older files do not name it, so it is read off the distance between neighbours"""
    from scipy.spatial import cKDTree
    if 'd' in getattr(o, 'files', o): return float(o['d'])
    q = np.median(cKDTree(o['x']).query(o['x'], k=2)[0][:, 1]); return min((.35e-6, .5e-6, .7e-6), key=lambda d: abs(np.log(q / d)))
CHOICES = {'as in the report': {}, 'sections 1 um apart': dict(apart=1e-6), 'sections 4 um apart': dict(apart=4e-6), 'longer than 0.5 um': dict(longer=.5e-6), 'longer than 2 um': dict(longer=2e-6), 'directions 22, 67, 112, 157 degrees': dict(angles=(22.5, 67.5, 112.5, 157.5)), 'direction 0 only': dict(angles=(0,)), 'direction 90 only': dict(angles=(90,))}
if __name__ == '__main__':
    if len(sys.argv) > 2:
        import through_grains as T; ALL = {}
        for s in range(10):
            g = __import__('thresholds').grains(s, 2.65)      # T.Grains(s, 2.65, L=40e-6)
            for f in sorted(glob.glob(sys.argv[2] + '/**/D_G*_V90_s%d.npz' % s, recursive=True)):
                o = np.load(f, allow_pickle=True)
                if o['hist'][-1, 2] <= 8.5e-6: continue
                d = spacing(o)
                if sys.argv[1] == 'choices':
                    for n, k in CHOICES.items(): ALL.setdefault((d, n), {}).setdefault(float(o['gamma']), []).append(count(g, o['x'], o['face'], np.arange(len(o['x'])) >= int(o['n0']), d, **k))
                else: print('%g %.2f %d %d %d' % (d * 1e6, o['gamma'], s, *count(g, o['x'], o['face'], np.arange(len(o['x'])) >= int(o['n0']), d)), flush=True)
        for (d, n), q in sorted(ALL.items()): G = sorted(q); m = [100 * sum(c[0] for c in q[v]) / max(sum(sum(c) for c in q[v]), 1) for v in G]; print('%g um patches, %-38s' % (d * 1e6, n), '  '.join('%.2f J/m2: %.0f %%' % z for z in zip(G, m)), '  20 %% at %.2f J/m2' % np.interp(20, np.maximum.accumulate(m), G))
        sys.exit()
    B = np.loadtxt(R + '/cut_through_counts.txt'); rng = np.random.default_rng(0); G = np.unique(B[:, 0]); share = lambda b: 100 * b[:, 2].sum() / b[:, 2:].sum(); m, lo, hi = [], [], []
    for g in G: b = B[B[:, 0] == g]; q = [share(b[rng.integers(0, len(b), len(b))]) for _ in range(4000)]; m.append(share(b)); lo.append(np.percentile(q, 2.5)); hi.append(np.percentile(q, 97.5)); print('%.2f J/m2 (%.0f %% of the grain): %.0f %% of the grains cut through (95 %% range %.0f to %.0f), %d structures, %d pieces counted' % (g, 100 * g / GRAIN, m[-1], lo[-1], hi[-1], len(b), b[:, 2:].sum()))
    F = np.loadtxt(R + '/cut_through_counts_fine.txt'); FG = np.unique(F[:, 0]); fm = [share(F[F[:, 0] == g]) for g in FG]
    for g, q in zip(FG, fm): print('0.5 um patches, %.2f J/m2: %.0f %%, %d structures' % (g, q, (F[:, 0] == g).sum()))
    at = np.interp(20, fm, FG); print('0.5 um patches: 20 %% is reached at %.2f J/m2, %.0f %% of the grain' % (at, 100 * at / GRAIN)); at = np.interp(20, m, G); print('20 %% is reached at %.2f J/m2, %.0f %% of the grain' % (at, 100 * at / GRAIN)); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK, C = '#52514e', '#1c5cab'; fig, a = plt.subplots(figsize=(6.6, 4.4)); a.axhspan(19, 21, color='#eda100', alpha=.45, lw=0); a.text(101, 23, 'measured: 20 ± 1 %', color=INK, ha='right'); a.axvspan(20, 33.3, color='#e8e7e3', zorder=0); a.text(26.6, 84, 'boundary energy\nestimated in\nthe experiment', color=INK, ha='center', fontsize=9.5)
    a.errorbar(100 * G / GRAIN, m, [np.subtract(m, lo), np.subtract(hi, m)], fmt='-o', color=C, lw=2.2, ms=7, capsize=0, label='this model, 0.7 µm patches'); a.plot(100 * FG / GRAIN, fm, 'o', mfc='white', mec=C, mew=2, ms=8, zorder=5, label='this model, 0.5 µm patches'); a.legend(frameon=False, loc='upper left', bbox_to_anchor=(.27, .99), fontsize=9.5); a.set(xlabel='boundary fracture energy (% of the grain)', ylabel='grains cut through (%)', xlim=(15, 103), ylim=(0, 100)); fig.tight_layout(); fig.savefig(R + '/step5_cut_through.png', dpi=130)
