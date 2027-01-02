"""Where the weak boundaries lie.  Every layout deals out the SAME set of boundary energies (log-normal, `spread` = standard deviation / mean), only to other boundaries.
  same      all boundaries alike (the mean)
  random    no order
  blobN     weak and tough regions of N um in all directions (correlation length of a Gaussian field)
  column    correlated along the growth direction (30 um), 3 um across it: weak and tough columns          layer    the other way round: weak and tough layers across the way of the crack
  upright   the boundaries that lead away from the electrode are the weak ones          flat    those that lie across the way
  path      the weakest lie on one connected chain from the flaw to the far side (shortest way)          wall    the toughest lie on that same chain
Boundaries within `near` of the flaw keep the mean energy in every layout, so that every crack starts in the same way."""
import os, sys, pickle, zlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, '..', 'step5_3d'), os.path.join(H, '..')]
import numpy as np, heapq; from scipy.stats import norm; from scipy.spatial import cKDTree
import through_grains as T
GRAIN = float(os.environ.get('GRAIN', 4.4)); SIZE = dict(L=40e-6, H=40e-6, size=GRAIN * 1e-6); TAG = '' if GRAIN == 4.4 else '_grain%g' % GRAIN; CACHE = os.environ.get('CACHE', '')
def kept(name, make):
    f = os.path.join(CACHE, 'p2_' + name + '.pkl')
    if CACHE and os.path.exists(f): return pickle.load(open(f, 'rb'))
    o = make()
    if CACHE: pickle.dump(o, open(f + str(os.getpid()), 'wb')); os.replace(f + str(os.getpid()), f)
    return o
def links(g):
    """boundaries that share an edge"""
    own = {}
    for i, q in enumerate(g.polys):
        for v in q: own.setdefault(tuple(np.round(v * 1e8).astype(int)), []).append(i)
    com = {}
    for l in own.values():
        for a in l:
            for b in l:
                if a < b: com[a, b] = com.get((a, b), 0) + 1
    nb = [[] for _ in g.polys]; [(nb[a].append(b), nb[b].append(a)) for (a, b), k in com.items() if k >= 2]; return nb
def way(g, nb, start, cost=None, top=None):
    """cheapest chain of boundaries from the flaw to the height `top`; cost per um (default 1: the shortest).  Returns the chain and its mean cost per um"""
    top = g.H - 1e-9 if top is None else top; cost = np.ones(len(nb)) if cost is None else cost; zt = np.array([q[:, 2].max() for q in g.polys]); seen = {int(f): (0., 0.) for f in np.unique(start) if f >= 0}; par = {}; heap = [(0., f) for f in seen]
    while heap:
        c, a = heapq.heappop(heap)
        if c > seen[a][0]: continue
        if zt[a] > top:
            w = [a]
            while w[-1] in par: w.append(par[w[-1]])
            return w, c / seen[a][1] if seen[a][1] else cost[a]
        for b in nb[a]:
            s = np.linalg.norm(g.c[a] - g.c[b]); e = c + s * .5 * (cost[a] + cost[b])
            if e < seen.get(b, (np.inf,))[0]: seen[b] = e, seen[a][1] + s; par[b] = a; heapq.heappush(heap, (e, b))
    return [], np.nan
def base(seed, d=.7e-6):
    """grain structure number `seed`, its links and its flaw"""
    def make(): g = T.Grains(seed, 2.65, **SIZE); return g, links(g)
    g, nb = kept('grains_%d_%g' % (seed, SIZE['H'] * 1e6) + TAG, make)
    return g, nb, kept('flaw_%d_%g_%g' % (seed, SIZE['H'] * 1e6, d * 1e6) + TAG, lambda: T.flaw(g, d, on=None if abs(d - .7e-6) < 1e-9 else int(base(seed)[2][3][0]))[0])
LENGTH = dict(column=(3e-6, 30e-6), layer=(30e-6, 3e-6))
def deal(g, nb, start, layout, spread, draw=0, near=1e-6, seed=0, mean=2.65):
    n = len(g.polys); rng = np.random.default_rng([seed, draw, zlib.crc32(layout.encode())]); g.gamma = mean; g.hold_near = None; g.own = np.ones(n)
    if layout == 'same' or not spread: return g
    sd = np.sqrt(np.log(1 + spread**2)); z = np.exp(sd * norm.ppf((np.arange(n) + .5) / n)); up = abs(g.nf[:, 2])
    if layout == 'random': s = rng.normal(size=n)
    elif layout in LENGTH or layout.startswith('blob'):
        lx, lz = LENGTH.get(layout) or (float(layout[4:]) * 1e-6,) * 2; k = rng.normal(size=(400, 3)) / np.array([lx, lx, lz]); s = np.cos(g.c @ k.T + rng.uniform(0, 2 * np.pi, 400)) @ rng.normal(size=400) + 1e-3 * rng.normal(size=n)
    elif layout == 'upright': s = up
    elif layout == 'flat': s = -up
    elif layout in ('path', 'wall'): w, _ = way(g, nb, start[3]); s = rng.normal(size=n); s[w] += -100 if layout == 'path' else 100
    own = np.empty(n); own[np.argsort(s)] = z; g.own = own / np.average(own, weights=g.area)
    if near: g.fix(start[0], near)
    return g
def measure(g, nb, start, top=None):
    """numbers that describe a layout:  area-weighted correlation of the energies of neighbouring boundaries; correlation with |n_z|; correlation lengths along and across growth; mean energy on the cheapest chain / mean energy"""
    a = g.area; y = np.log(g.own); y = y - np.average(y, weights=a); v = np.average(y**2, weights=a)
    if v < 1e-12: return dict(near=0., tilt=0., lz=0., lx=0., chain=1.)
    i, j = np.array([(p, q) for p in range(len(nb)) for q in nb[p] if p < q]).T; w = np.sqrt(a[i] * a[j]); up = abs(g.nf[:, 2]); up = up - np.average(up, weights=a)
    big = np.where(a > .3e-12)[0]; rng = np.random.default_rng(0); p, q = rng.choice(big, (2, 400000)); k = p != q; p, q = p[k], q[k]; D = abs(g.c[p] - g.c[q]); dx = np.hypot(D[:, 0], D[:, 1]); out = {}
    for name, r, o in (('lz', D[:, 2], dx), ('lx', dx, D[:, 2])):                     # range: twice the area under the correlation, pairs within 2 um of the axis, up to 14 um
        ok = (o < 2e-6) & (r < 14e-6); b = (r[ok] / 2e-6).astype(int); m = a[p[ok]] * a[q[ok]]; c = np.bincount(b, m * y[p[ok]] * y[q[ok]], 7) / np.maximum(np.bincount(b, m, 7), 1e-40) / v; out[name] = float(2 * 2. * np.clip(c, None, 1).sum())
    w_, c_ = way(g, nb, start[3], g.own, top); return dict(near=float((w * y[i] * y[j]).sum() / w.sum() / v), tilt=float(np.average(y * up, weights=a) / np.sqrt(v * np.average(up**2, weights=a))), chain=float(c_), **out)
if __name__ == '__main__':
    import time; t = time.time(); g, nb, st = base(int(sys.argv[1]) if len(sys.argv) > 1 else 1); print(len(g.polys), 'boundaries, flaw %.1f um, %.0f s' % (st[0][:, 2].max() * 1e6, time.time() - t))
    for l in ('random', 'blob4', 'blob8', 'column', 'layer', 'upright', 'flat', 'path', 'wall'): deal(g, nb, st, l, .5, seed=1); m = measure(g, nb, st); print('%-8s' % l, {k: round(v, 2) for k, v in m.items()}, 'sd/mean %.2f  lowest %.2f highest %.2f' % (np.sqrt(np.average((g.own - 1)**2, weights=g.area)), g.own.min(), g.own.max()))
