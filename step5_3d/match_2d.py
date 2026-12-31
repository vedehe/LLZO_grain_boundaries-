"""
Do the 2D crossing voltages of step 4 hold in 3D?  The 3D cracking model with the settings of step 4: 25 um wide, 22 um thick, kappa 0.03 S/m, 5 um flaw, boundary strengths +-10 %.
  strip   a flat boundary with a flaw that is endless in one direction: the same geometry as 2D, so it checks one code against the other
  disc    the same flat boundary with a half-disc flaw of the same depth: what a real, short flaw changes
  grains  the half-disc flaw in 3D grains (4.4 um as in 2D), growing along the boundaries only
The electrode face is a mirror plane (a crack of depth a then has K = p sqrt(pi a); with the free surface of 2D it is 1.12 times that).
usage: match_2d.py strip|disc|grains Gamma voltage(mV) seed out.npz [spacing_um]        or: match_2d.py check
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, net_dendrite as N, parameters as P; from scipy.spatial import cKDTree
L, H, FLAW, KAP = 25e-6, 22e-6, 5e-6, .03; Z = (np.array([1, 1, -1.]), np.zeros(3))
def flat(kind, gamma, seed=0, d=.5e-6, stop=12e-6, flaw=FLAW):
    Lx = (round(7.5e-6 / d) * d) if kind == 'strip' else 2 * stop + 1e-6; ny = int(round(Lx / d)); h = d * np.sqrt(3) / 2; nz = int(np.ceil((stop + 3 * d) / h)); j, i = np.divmod(np.arange(ny * nz), ny); x = np.c_[(i + .25 + .5 * (j % 2)) * d, np.full(ny * nz, L / 2 + 1e-9), (j + .5) * h]
    im = [Z]
    if kind == 'strip':
        for k in (-3, -2, -1, 1, 2, 3): t = np.array([k * Lx, 0, 0]); im += [(np.ones(3), t), (Z[0], t)]
    start = x[:, 2] < flaw if kind == 'strip' else np.hypot(x[:, 0] - Lx / 2, x[:, 2]) < flaw; psi = gamma * np.random.default_rng(seed).uniform(.9, 1.1, len(x)); X = x.copy()
    if kind == 'disc': X[:, 0] += (L - Lx) / 2
    pr = cKDTree(X).query_pairs(1.35 * d, output_type='ndarray')
    if kind == 'strip': t = cKDTree(np.vstack([X, X + [Lx, 0, 0]])).query_pairs(1.35 * d, output_type='ndarray'); n = len(X); t = t[(t[:, 0] < n) & (t[:, 1] >= n)]; t[:, 1] -= n; pr = np.vstack([pr, t]); pr = np.unique(np.sort(pr, 1), axis=0)
    return dict(x=X, n=np.tile([0., 1, 0], (len(X), 1)), face=np.zeros(len(X), int), area=np.full(len(X), np.sqrt(3) / 2 * d * d), psi=psi, pairs=pr, L=L, Lx=Lx if kind == 'strip' else L, H=H, d=d, polys=[], seeds=np.zeros((0, 3)), plane=True, gamma=gamma, spread=.1, images=im, start=start, stop=stop, kappa=KAP, beta=N.BETA(d) if kind == 'disc' else np.interp(d, [.35e-6, .5e-6, .7e-6], [3.23, 3.45, 3.82]))   # strip: strength factor from `check`
def grains(gamma, seed, d=.7e-6, grain=4.4e-6):
    """3D grains with the same half-disc flaw, put where the boundaries hold most of it: upright faces that meet the electrode, bends of up to 45 degrees allowed"""
    from scipy.sparse.csgraph import connected_components; import scipy.sparse as sp
    m = N.structure(seed, gamma, .058, L=L, H=H, grain=grain, d=d, corr=.5e-6); m['area'], m['self'] = np.zeros(len(m['x'])), np.zeros(len(m['x']))
    for k, q in enumerate(m['polys']):
        i = np.where(m['face'] == k)[0]
        if len(i): m['area'][i], m['self'][i] = N.tiles(q, m['x'][i], d)
    x, n, pr = m['x'], m['n'], m['pairs']; best = np.zeros(len(x), bool)
    for q in np.where((x[:, 2] < .75 * d) & (abs(n[:, 2]) < .35) & (abs(x[:, :2] / L - .5) < .25).all(1))[0]:
        k = (np.linalg.norm(x - [x[q, 0], x[q, 1], 0], axis=1) < FLAW) & (abs(n @ n[q]) > .7); e = pr[k[pr].all(1)]; lab = connected_components(sp.csr_matrix((np.ones(len(e)), e.T), (len(x), len(x))), False)[1]; k &= lab == lab[q]
        if k.sum() > best.sum(): best = k
    m.update(images=[Z], kappa=KAP, start=best, slide=True); m['flaw_radius'] = np.sqrt(2 * m['area'][best].sum() / np.pi); m['flaw_depth'] = x[best, 2].max(); return m
def check():
    for kind, exact in (('strip', lambda a: 4 * 1e8 * a / N.EP), ('disc', lambda a: 8 * 1e8 * a / np.pi / N.EP)):
        for d in (.7e-6, .5e-6, .35e-6):
            m = flat(kind, 2.65, d=d); q = np.where(m['start'])[0]; x, n = m['x'], m['n']; A = m['area'][0]; h = d * np.sqrt(3) / 2; a = (np.ceil(FLAW / h - .5) * h) if kind == 'strip' else np.sqrt(2 * len(q) * A / np.pi)
            def B(i, j):
                K = N.kernel(x[i], n[i], x[j], n[j], d) * A; K[i[:, None] == j[None]] = N.SELF * N.EP / d
                for sg, sh in m['images']:
                    y = x[j] * sg + sh; K += N.kernel(x[i], n[i], y, n[j] * sg, d) * A
                return K
            w = np.linalg.solve(-B(q, q), np.full(len(q), 1e8)); o = np.setdiff1d(np.unique(m['pairs'][np.isin(m['pairs'], q).any(1)]), q); s = B(o, q) @ w; K2 = 1e16 * np.pi * a if kind == 'strip' else 4e16 * a / np.pi; print('%-5s spacing %.2f um: opening / theory %.3f; K^2/(stress^2 x spacing) of the next patches: from rms %.2f, from the highest %.2f (the model uses %.1f)' % (kind, d * 1e6, w.max() / exact(a), K2 / d / (s**2).mean(), K2 / d / s.max()**2, m['beta']))
if __name__ == '__main__':
    if sys.argv[1] == 'check': check(); sys.exit()
    kind, g, v, s, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; kw = dict(d=float(sys.argv[6]) * 1e-6) if len(sys.argv) > 6 else {}; m = grains(g, s, **kw) if kind == 'grains' else flat(kind, g, s, **kw)
    print(len(m['x']), 'patches; flaw: %d patches, as large as a half disc of radius %.1f um, %.1f um deep' % (m['start'].sum(), m.get('flaw_radius', FLAW) * 1e6, m['x'][m['start'], 2].max() * 1e6), flush=True); o = N.run(m, v / 1e3, flaw=FLAW, nmax=2500, wall=float(os.environ.get('WALL', 2400)), log=print); h = o['hist']; print('RESULT %-6s Gamma %.2f %g mV seed %d spacing %.2f: %s after %.0f s, %d new patches, Li front %.1f um, crack %.1f um, highest pressure %.0f MPa, thickest Li %.0f nm, squeezed back %.0f %%, balance %.0e, %.0f s' % (kind, g, v, s, m['d'] * 1e6, N.run_end.WORDS[N.run_end.ended(o['why'], h, len(o['order']))], h[-1, 0], len(o['order']), h[-1, 1] * 1e6, h[-1, 2] * 1e6, h[:, 4].max() / 1e6, o['snaps'][-1][2].max() * 1e9, 100 * h[-1, 7] / h[-1, 8], o['balance'], o['secs'])); np.savez(out, kind=kind, gamma=g, seed=s, d=m['d'], **o)
