"""Is the crack rule of through_grains.py right?  (review section 2.7)   Three checks:
  1  against a different fracture model (phase_field.py): which boundary energy turns a crack that meets a boundary at 30 to 90 degrees, and the path of the same crack in the same grains
  2  the sliding drag (DRAG = .04): starting voltages with .02 to .16
  3  crack patches that the solver refuses: how many, and where
usage:  crack_rule.py                          table and results/step5_crack_rule.png from results/crack_rule_*.txt
        crack_rule.py turn 60 0.1              phase field: energy ratio below which a boundary at 60 degrees turns a straight crack; broken band 0.1 um wide (0.2: a minute, 0.1: ten minutes)
        crack_rule.py round 60 0.5             the same question for a round crack in through_grains.py, patches of 0.5 um
        crack_rule.py grains 1 2.65 phase      a round flaw in grain structure 1 broken by even pressure: phase field ...
        crack_rule.py grains 1 2.65 patches    ... and through_grains.py
        crack_rule.py refused                  counts refused patches in the runs of results/*.zip
Drag:  DRAG=0.08 python through_grains.py 2.65 65 1 out.npz"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np; R = os.path.join(H, '..', 'results'); EVEN = np.array([1, 1, 1, 0, 0, 0.])
def turn(angle, l):
    """plane strain, crack 2 um long whose front is about .6 um before the boundary; the ratio is found by halving"""
    import phase_field as F, parameters as P; G0, E, nu = P.PSI_T, P.E_LLZO / 1e6, P.NU_LLZO; h = l / 2; n = int(round(9.6 / h)); sh = (2, n, n); x = (np.arange(n) + .5) * h; Y, Z = np.meshgrid(x, x, indexing='ij'); Y = np.broadcast_to(Y, sh) - (n // 2 + .5) * h; Z = np.broadcast_to(Z, sh); zc = .35 * n * h; t = np.radians(angle); s = np.cos(t) * Y - np.sin(t) * (Z - zc - 1.6)
    def goes(r):
        q = F.PhaseField(sh, h, l, E, nu, np.where(abs(s) < l, F.inner(r, 1.) * G0, G0), (abs(Y) < .51 * h) & (abs(Z - zc) < 1.))
        for _ in range(3000):
            q.step(EVEN, .15 * l * G0 * 2 * h, 3e-3); b = q.d > .9; off = b & (abs(Y) > 2.5 * l) & (abs(s) < 1.5 * l); past = b & (s < -2.5 * l) & (abs(Y) < 1.5 * l)
            if off.any(): return True
            if past.any(): return False
        raise RuntimeError('the crack reached neither')
    lo, hi = .1, 1.
    while hi - lo > .03: m = (lo + hi) / 2; lo, hi = (m, hi) if goes(m) else (lo, m)
    print('phase field, %g degrees, broken band %g um: the boundary turns the crack below %.2f to %.2f of the grain energy' % (angle, l, lo, hi)); return lo, hi
def round_(angle, d):
    import through_grains as T; d *= 1e-6; g = T.lattice(2.1e-6, d); th = np.radians(angle); m = np.array([0, np.cos(th), -np.sin(th)]); c0 = np.array([6e-6, 6e-6, 7.2e-6])
    class One:
        def __init__(s, r): s.nf, s.c, s.rad, s.r = m[None], c0[None], np.array([1.]), r
        def inside(s, f, x, tol): return True
        def psi(s, x, f): return np.where(f >= 0, s.r, 1) * T.GRAIN
    last = None
    for r in np.arange(.15, .96, .05):
        c = T.Crack(np.c_[g[:, 0], 0 * g[:, 0], g[:, 1]] + [6e-6, 6e-6, 4e-6], np.tile([0., 1, 0], (len(g), 1)), np.tile([1., 0, 0], (len(g), 1)), d, One(r), box=np.full(3, 12e-6))
        while len(c.x) * c.hex < 55e-12: sn = (c.Kc @ (c.G @ np.tile([1., 0, 0], len(c.x)))).reshape(-1, 3); c.open([int(np.argmax(c.ratio(sn)))], sn)
        on = (c.face >= 0).sum(); past = ((c.x - c0) @ m < 0) & (c.face < 0)
        if on <= past.sum(): break
        last = r
    print('through_grains, %g degrees, patches %g um: the boundary turns the crack below %.2f to %.2f of the grain energy' % (angle, d * 1e6, last, r)); return last, r
def share(X, Y, g, rad):
    """share of the crack places Y that lie in a boundary: closer than .4 um to it and the crack (places X) within 30 degrees of its plane.  The same measure for both models"""
    from scipy.spatial import cKDTree; sd = g.seeds * 1e6; D, I = cKDTree(sd).query(Y, 2); a, b = sd[I[:, 0]], sd[I[:, 1]]; e = np.linalg.norm(a - b, axis=1); n = (a - b) / e[:, None]; m = np.array([np.linalg.svd(X[l] - X[l].mean(0), full_matrices=False)[2][2] for l in cKDTree(X).query_ball_point(Y, rad)]); return (((D[:, 1]**2 - D[:, 0]**2) / 2 / e < .4) & (abs((m * n).sum(1)) > .87)).mean()
def grains(seed, G, who, add=36., n=80, h=.15):
    import through_grains as T; from scipy.spatial import cKDTree; L = 12.; g = T.Grains(seed, G, L=L * 1e-6, H=L * 1e-6, spread=0.); c = g.c * 1e6; f = max((i for i in range(len(c)) if np.linalg.norm(c[i] - L / 2) < 3.), key=lambda i: g.area[i]); m, x0 = g.nf[f], c[f]
    if who == 'phase':
        import phase_field as F, parameters as P; l = 2 * h; x = (np.arange(n) + .5) * h + (L - n * h) / 2; X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1); q = X - x0; s = q @ m; sd = g.seeds * 1e6; D, I = cKDTree(sd).query(X.reshape(-1, 3), 2); dist = ((D[:, 1]**2 - D[:, 0]**2) / 2 / np.linalg.norm(sd[I[:, 0]] - sd[I[:, 1]], axis=1)).reshape((n,) * 3)
        Gc = np.where(dist < l, F.inner(G / P.PSI_T, 1.), 1) * P.PSI_T; k = F.PhaseField((n,) * 3, h, l, P.E_LLZO / 1e6, P.NU_LLZO, Gc, (abs(s) < .6 * h) & (np.linalg.norm(q - s[..., None] * m, axis=-1) < 1.8)); w0 = F.surface(k.d / 1, Gc / Gc, l, h) / 1.1875
        area = lambda: (k.d > .95).any() and F.surface(k.d, np.where(dist < l, Gc / G, Gc / P.PSI_T), l, h) / 1.1875 - w0
        while area() < add: k.step(EVEN, .9 * P.PSI_T)
        X, rad = X[k.d > .95], .8
    else:
        d = .7e-6; u = np.cross(m, [0, 0, 1.]); u /= np.linalg.norm(u); p = T.lattice(1.8e-6, d); k = T.Crack(x0 * 1e-6 + p[:, :1] * u + p[:, 1:] * np.cross(m, u), np.tile(m, (len(p), 1)), np.tile(u, (len(p), 1)), d, g, np.full(len(p), f), box=np.full(3, L * 1e-6))
        while (len(k.x) - len(p)) * k.hex * 1e12 < add: sn = (k.Kc @ (k.G @ np.tile([1., 0, 0], len(k.x)))).reshape(-1, 3); k.open([int(np.argmax(k.ratio(sn)))], sn)
        X, rad = k.x * 1e6, 1.1
    q = X - x0; z = q @ m; new = ~((abs(z) < .35) & (np.linalg.norm(q - z[:, None] * m, axis=1) < 1.9)); print('structure %d, boundaries %g J/m2, %s: %.2f of the new crack lies in boundaries' % (seed, G, who, share(X, X[new], g, rad))); return X
def refused():
    import zipfile, io
    for z in ('own_property_runs', 'same_flaw_runs'):
        Z = zipfile.ZipFile(R + '/%s.zip' % z); o = [np.load(io.BytesIO(Z.read(f)), allow_pickle=True) for f in Z.namelist() if f.endswith('.npz')]; print('%s: %d patches opened, %d refused' % (z, sum(len(q['face']) - int(q['n0']) for q in o), sum(int(q['bad']) for q in o)))
def ci(x):
    from scipy.stats import t; x = np.asarray(x, float); e = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), x.mean() - e, x.mean() + e
def report():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK, B, O = '#52514e', '#2a78d6', '#eb6834'; W = {2.65: '#1c5cab', 5.3: '#eda100'}; fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
    T = np.loadtxt(R + '/crack_rule_turn.txt'); a = ax[0]; th = np.linspace(20, 95, 60); a.plot(th, np.cos(np.radians(th) / 2)**4, '--', color=INK, lw=1.2); a.text(22, .97, 'theory for a small turn', color=INK, va='bottom')
    print('energy ratio below which a boundary turns the crack\nangle  theory  through_grains   phase field, by width of the broken band')
    for g in np.unique(T[:, 1]): q = T[T[:, 1] == g]; p = q[q[:, 0] == 1]; print('%5g  %.2f    %s        %s' % (g, np.cos(np.radians(g) / 2)**4, '%.2f' % q[q[:, 0] == 0][0, 3:].mean(), '  '.join('%g um: %.2f' % (z[2], z[3:].mean()) for z in p[np.argsort(-p[:, 2])])))
    k = T[T[:, 0] == 0]; a.plot(k[:, 1], k[:, 3:].mean(1), '-o', color=B, lw=2, ms=8, label='crack rule of this model'); fine = np.array([min((z for z in T if z[0] == 1 and z[1] == g), key=lambda z: z[2]) for g in np.unique(T[T[:, 0] == 1, 1])]); a.plot(fine[:, 1], fine[:, 3:].mean(1), '-s', color=O, lw=2, ms=8, label='phase field, finest grid'); a.set(xlabel='angle between crack and boundary (degrees)', ylabel='boundary energy / grain energy', ylim=(0, 1.08), xlim=(18, 97), xticks=[30, 45, 60, 90]); a.legend(frameon=False, loc='lower left'); a.set_title('a  Boundary turns the crack below the line', loc='left', fontweight='bold', fontsize=11)
    S = np.loadtxt(R + '/crack_rule_grains.txt'); a = ax[1]; print('\nthe same crack in the same grains: share in boundaries')
    for j, c, m, name in ((2, B, 'o', 'crack rule of this model'), (3, O, 's', 'phase field')): x = np.unique(S[:, 0]); y = np.array([S[S[:, 0] == g, j] for g in x]); a.plot(x, y.mean(1), '-' + m, color=c, lw=2, ms=8, label=name); [a.plot(x + (.04 if j == 3 else -.04), q, m, color=c, ms=3.5, alpha=.35, mew=0) for q in y.T]
    for g in x: q = S[S[:, 0] == g]; print('%.2f J/m2, %d structures: this model %.2f, phase field %.2f, difference %.2f (%.2f to %.2f); %.0f %% of the phase-field crack within 1 um of this model\'s' % (g, len(q), q[:, 2].mean(), q[:, 3].mean(), *ci(q[:, 2] - q[:, 3]), 100 * q[:, 4].mean()))
    a.set(xlabel='boundary fracture energy (J/m²)', ylabel='share of new crack in boundaries', ylim=(0, 1)); a.legend(frameon=False, loc='lower left'); a.set_title('b  The same crack in the same grains', loc='left', fontweight='bold', fontsize=11)
    V = np.loadtxt(R + '/crack_rule_drag.txt'); a = ax[2]; D = np.unique(V[:, 0]); print('\nsliding drag: starting voltage, mean of the structures that have every value')
    M = {(d, g, s): (lo + hi) / 2 for d, g, s, lo, hi in V}; st = [s for s in np.unique(V[:, 2]) if all((d, g, s) in M for d in D for g in W)]
    for g, c in W.items(): y = np.array([[M[d, g, s] for d in D] for s in st]); [a.plot(range(len(D)), q, '-', color=c, lw=1, alpha=.3) for q in y]; a.plot(range(len(D)), y.mean(0), '-o', color=c, lw=2.5, ms=8); a.text(len(D) - .9, y.mean(0)[-1], ('weak\n%.2f J/m²' if g < 3 else 'tough\n%.1f J/m²') % g, color=INK, va='center'); print('%.2f J/m2, %d structures: ' % (g, len(st)) + '  '.join('%g: %.0f mV' % (d, v) for d, v in zip(D, y.mean(0))))
    print('tough / weak: ' + '  '.join('%g: %.2f (%.2f to %.2f)' % (d, *np.exp(ci([np.log(M[d, 5.3, s] / M[d, 2.65, s]) for s in st]))) for d in D)); a.set(xticks=range(len(D)), xticklabels=['%g' % d for d in D], xlim=(-.2, len(D) - .1), xlabel='sliding drag (0.04 is used)', ylabel='starting voltage (mV)', ylim=(40, None)); a.set_title('c  Sliding drag (pale: single structures)', loc='left', fontweight='bold', fontsize=11)
    fig.tight_layout(); fig.savefig(R + '/step5_crack_rule.png', dpi=130)
if __name__ == '__main__':
    q = sys.argv[1:]
    if not q: report()
    elif q[0] == 'turn': turn(float(q[1]), float(q[2]))
    elif q[0] == 'round': round_(float(q[1]), float(q[2]))
    elif q[0] == 'grains': grains(int(q[1]), float(q[2]), q[3])
    elif q[0] == 'refused': refused()
