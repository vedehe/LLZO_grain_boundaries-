"""Does the starting voltage depend on the patch size?   Weak (2.65) and tough (5.3 J/m2) boundaries, ten grain structures, patches of 0.7, 0.5 and 0.35 um
Two things are kept equal that were not before 31 Dec 2026: every patch size starts from the same flaw, and the crack rule is set for each patch size on a round crack (through_grains.beta0).
usage:  patch_size.py                       table and results/step5_patch_size.png from results/starting_voltages_same_flaw.txt
        patch_size.py run 2.65 75 1 0.5     one run: boundary energy, voltage (mV), grain structure, patch size (um)
        patch_size.py find 1 0.5            starting voltages of one structure, both energies, in 5 mV steps (0.7 um: minutes, 0.35 um: about an hour)
        patch_size.py round                 pressure a growing round crack needs, against theory, by its radius in patches"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np, through_grains as T, run_end as E; from scipy.spatial import cKDTree; import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components
R = os.path.join(H, '..', 'results'); D = (.7, .5, .35); FILE = R + '/starting_voltages_same_flaw.txt'
def common_flaw(g):
    """the flaw of `through_grains.flaw` for all patch sizes: same boundary to start from, and only the part that every patch size covers"""
    ref = T.flaw(g, .7e-6)[0]; same = lambda f: (lambda q: len(q[0]) == len(ref[0]) and np.allclose(q[0], ref[0]))(T.flaw(g, .7e-6, on=int(f))[0]); near = [f for f in np.unique(ref[3]) if g.polys[f][:, 2].min() < 1e-9 and abs(g.nf[f][2]) < .5 and np.ptp(g.polys[f][:, 2]) > 1e-6]; on = next(int(f) for f in near if same(f)); S = {d: T.flaw(g, d * 1e-6, on=on)[0] for d in D}; out = {}
    for d in D:
        k = np.ones(len(S[d][0]), bool)
        for e in D:
            if e != d: k &= cKDTree(S[e][0]).query(S[d][0])[0] < .6 * max(d, e) * 1e-6 * (1.1 if e >= d else 1)
        q = [a[k] for a in S[d]]; e = cKDTree(q[0]).query_pairs(1.35 * d * 1e-6, output_type='ndarray'); _, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(q[0]),) * 2)); big = lab == np.bincount(lab).argmax(); out[d] = [a[big] for a in q]
    return out
def grow(G, volt, seed, d, wall=6000):
    g = T.Grains(seed, G, L=40e-6); st = common_flaw(T.Grains(seed, 2.65, L=40e-6))[d]; o = T.run(g, volt / 1e3, st, d * 1e-6, wall=wall, stop=st[0][:, 2].max() + 4e-6 - 1e-9); top = o['x'][:o['n0'], 2].max(); end = E.outcome(o['why'], o['hist'], len(o['tb']), o['deep'] - top, 4e-6 - 1e-8)
    print('%.2f J/m2 %g mV structure %d, %.2f um: %s, %.1f um deep after %.0f s, %.0f s of computer time' % (G, volt, seed, d, end if end != 'open' else 'open, says nothing (%s)' % o['why'], o['deep'] * 1e6, o['hist'][-1, 0], o['secs']), flush=True); return end
def table():
    from scipy.stats import t; B = np.loadtxt(FILE); mid = lambda d, g, s: B[(B[:, 0] == d) & (B[:, 1] == g) & (B[:, 2] == s), 3:].mean(); has = lambda d, g, s: ((B[:, 0] == d) & (B[:, 1] == g) & (B[:, 2] == s)).any(); S = [s for s in range(10) if all(has(d, g, s) for d in D for g in (2.65, 5.3))]
    def ci(x): x = np.log(x); e = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return tuple(np.exp([x.mean(), x.mean() - e, x.mean() + e]))
    V = {d: np.array([[mid(d, g, s) for g in (2.65, 5.3)] for s in S]) for d in D}; r = {d: V[d][:, 1] / V[d][:, 0] for d in D}; print('%d structures: %s' % (len(S), S))
    for d in D: print('%.2f um: weak %.1f, tough %.1f mV; tough / weak %.2f (95 %% range %.2f to %.2f); tough higher in %d, equal in %d, lower in %d' % (d, *V[d].mean(0), *ci(r[d]), (r[d] > 1).sum(), (r[d] == 1).sum(), (r[d] < 1).sum()))
    for a, b in ((.7, .5), (.5, .35), (.7, .35)): print('ratio at %.2f um relative to %.2f um: %.2f (%.2f to %.2f)' % (b, a, *ci(r[b] / r[a])))
    m = np.exp(np.mean([np.log(r[d]) for d in D], 0)); print('mean over the patch sizes, structure by structure: %.2f (%.2f to %.2f)' % ci(m)); return S, V, r, m, ci
def round_crack(d=.7e-6, most=2100):
    g = T.lattice(3 * d, d); X = np.c_[g[:, 0], 0 * g[:, 0], g[:, 1]]; c = T.Crack(X, np.tile([0., 1, 0], (len(X), 1)), np.tile([1., 0, 0], (len(X), 1)), d); need = []
    while len(c.x) < most: sn = (c.Kc @ (c.G @ np.tile([1., 0, 0], len(c.x)))).reshape(-1, 3); r = c.ratio(sn); k = int(np.argmax(r)); a = np.sqrt(len(c.x) * c.hex / np.pi); need.append((a / d, np.sqrt(1 / r[k]) / np.sqrt(np.pi * T.GRAIN * T.EP / 4 / a))); c.open([k], sn)
    n = np.array(need); [print('radius %d to %d patches: pressure needed / theory %.3f' % (k, k + 1, n[(n[:, 0] >= k) & (n[:, 0] < k + 1), 1].mean())) for k in range(3, int(n[:, 0].max()))]
def figure(S, V, r, m, ci):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK, C = '#52514e', {2.65: '#1c5cab', 5.3: '#eda100'}; fig, ax = plt.subplots(1, 2, figsize=(11, 4.4)); a = ax[0]; x = np.arange(3)
    for j, g in enumerate((2.65, 5.3)):
        y = np.array([V[d][:, j] for d in D]); [a.plot(x, q, '-', color=C[g], lw=1, alpha=.3) for q in y.T]; a.plot(x, y.mean(1), '-o', color=C[g], lw=2.5, ms=8); a.text(2.08, y[-1].mean(), ('weak\n%.2f J/m²' if g < 3 else 'tough\n%.1f J/m²') % g, color=INK, va='center')
    a.set(xticks=x, xticklabels=['%g' % d for d in D], xlim=(-.2, 2.6), ylim=(40, None), xlabel='patch size (µm)', ylabel='starting voltage (mV)'); a.set_title('a  Starting voltage (pale: single structures)', loc='left', fontweight='bold', fontsize=11); a = ax[1]; rng = np.random.default_rng(0)
    for i, q in enumerate([*[r[d] for d in D], m]):
        c, lo, hi = ci(q); a.plot(i + rng.uniform(-.13, .13, len(q)), q, 'o', color=C[2.65], ms=4, alpha=.35, mew=0); a.plot([i, i], [lo, hi], color=C[2.65], lw=2.5); a.plot(i, c, 'o', color=C[2.65], ms=9); a.text(i + .16, c, '%.2f' % c, color=INK, va='center')
    a.axhline(1, color=INK, lw=1, ls='--'); a.axhline(2**.5, color=INK, lw=1, ls=':'); a.text(3.6, 2**.5 - .01, 'flat crack in one boundary: 1.41', color=INK, ha='right', va='top'); a.set(ylim=(.9, 1.46), xticks=range(4), xticklabels=['%g µm' % d for d in D] + ['all three'], xlim=(-.4, 3.65), xlabel='patch size', ylabel='starting voltage, tough / weak'); a.set_title('b  Ratio, with the 95 % range of the mean', loc='left', fontweight='bold', fontsize=11); fig.tight_layout(); fig.savefig(R + '/step5_patch_size.png', dpi=130)
if __name__ == '__main__':
    q = sys.argv[1:]
    if not q: figure(*table())
    elif q[0] == 'round': round_crack()
    elif q[0] == 'run': grow(*map(float, q[1:3]), int(q[3]), float(q[4]))
    else:
        import thresholds; [thresholds.main([R + '/my_searches.jsonl', q[1], str(G), 'patch=' + q[2], 'step=5', 'guess=%g' % v]) for G, v in ((2.65, 65), (5.3, 80))]      # unclear runs set no limit there
