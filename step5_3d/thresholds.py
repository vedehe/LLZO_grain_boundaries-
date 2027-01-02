"""Voltages at which a crack starts and at which it keeps growing, with the full record of every run (outside review of 1 Jan 2027, points 2.1 to 2.3).

  first break     lowest voltage at which anything breaks at all
  +1, +2, +4 um   lowest voltage at which the crack gets that much deeper than its flaw, whatever the flaw and the patches
Every run is grew, stopped or open (run_end.outcome).  Only a run that stopped physically gives a lower limit and only one that got there gives an upper limit.  A run cut off by the computer time or by a numerical failure sets neither; the bracket then stays wider.  A run that stopped after 1.3 um still counts as growth for +1.
Every run is written to a file, one line each: voltage, how it ended, how far it got, times, pressure, lithium squeezed out, electric balance.

usage:  thresholds.py out.jsonl structure boundary_J_m2 [name=value ...]
  depth=5       flaw depth asked for (um); the real one is recorded          patch=0.7     patch size (um)           step=2.5   width of the final brackets (mV)
  li=bulk       strength of Li: bulk, layers, indent, a number               diff=0        diffusion of Li           kappa=0.03 conductivity (S/m)
  spread=0      variation from boundary to boundary                          order=random  who is weak: random, upright, flat, path (a connected chain of weak boundaries from the flaw downwards)
  near=0        boundaries within this distance (um) of the flaw get the energy hold (J/m2, default the mean), so that only the rest differs
  contrast=0    reaction rate of boundary faces / grain faces (0: 1.34)      guess=70 (mV)   far=4 (um)   wall=900 (s)    at=90,...  extra runs at these voltages
  rct=0         resistance of a Li/grain face (ohm cm2), measured values 0.08 to 15; 0 keeps the slow rate of [B20], 170.  With a fast reaction most of the voltage is lost in the LLZO, so compare the current `mA` (mA/cm2), not the voltage
"""
import os, sys, json, pickle, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ.setdefault(v, '1')
KEYS = dict(depth=5., patch=.7, step=2.5, li='bulk', diff=0., kappa=.03, spread=0., order='random', near=0., hold=0., contrast=0., guess=70., far=4., wall=900., at='', find=1., rct=0.); TARGETS = (1., 2., 4.); CACHE = os.environ.get('CACHE', '')
def grains(seed, gamma, spread=0., order='random'):
    """the grain structure; its geometry is kept in the folder CACHE, if there is one"""
    import through_grains as T; f = CACHE + '/grains_%d_%g_%s.pkl' % (seed, spread, 'x' if order == 'path' else order)
    if CACHE and os.path.exists(f): g = pickle.load(open(f, 'rb'))
    else:
        g = T.Grains(seed, 2.65, L=40e-6, between=spread, order='random' if order == 'path' else order)
        if CACHE: pickle.dump(g, open(f + str(os.getpid()), 'wb')); os.rename(f + str(os.getpid()), f)
    g.gamma = gamma; return g
def flaw(seed, depth, patch):
    """the flaw of this depth.  5 um flaws are those of patch_size.py, the same for every patch size; other depths start from the same boundary"""
    import through_grains as T, patch_size as S; f = CACHE + '/flaw_%d_%g_%g.pkl' % (seed, depth, patch)
    if CACHE and os.path.exists(f): return pickle.load(open(f, 'rb'))
    g = grains(seed, 2.65); c = CACHE + '/common_%d.pkl' % seed
    if CACHE and os.path.exists(c): common = pickle.load(open(c, 'rb'))
    else:
        common = S.common_flaw(g)
        if CACHE: pickle.dump(common, open(c + str(os.getpid()), 'wb')); os.rename(c + str(os.getpid()), c)
    if depth == 5: st = common[patch]
    else: u, n = __import__('numpy').unique(common[.7][3], return_counts=True); up = [i for i in u[__import__('numpy').argsort(-n)] if g.polys[i][:, 2].min() < 1e-9 and abs(g.nf[i][2]) < .5]; st = T.flaw(g, patch * 1e-6, size=depth * 1e-6, on=int(up[0]))[0]
    if CACHE: pickle.dump(st, open(f + str(os.getpid()), 'wb')); os.rename(f + str(os.getpid()), f)
    return st
def chain(g, start):
    """deal the same boundary energies out again so that the weakest lie on one connected chain of boundaries from the flaw to the far side (boundaries that share an edge, the shortest way down)"""
    import numpy as np, heapq; from scipy.spatial import cKDTree; n = len(g.polys); own = {}
    for i, q in enumerate(g.polys):
        for v in q: own.setdefault(tuple(np.round(v * 1e8).astype(int)), []).append(i)
    com = {}
    for l in own.values():
        for a in l:
            for b in l:
                if a < b: com[a, b] = com.get((a, b), 0) + 1
    nb = [[] for _ in range(n)]; [(nb[a].append(b), nb[b].append(a)) for (a, b), k in com.items() if k >= 2]; seen = {int(f): 0. for f in np.unique(start) if f >= 0}; par = {}; heap = [(0., f) for f in seen]; end = None
    while heap:
        c, a = heapq.heappop(heap)
        if c > seen[a]: continue
        if g.polys[a][:, 2].max() > g.H - 1e-9: end = a; break
        for b in nb[a]:
            e = c + np.linalg.norm(g.c[a] - g.c[b])
            if e < seen.get(b, np.inf): seen[b] = e; par[b] = a; heapq.heappush(heap, (e, b))
    way = [end]
    while way[-1] in par: way.append(par[way[-1]])
    rest = [i for i in range(n) if i not in way]; z = np.sort(g.own); new = np.empty(n); new[way] = z[:len(way)]; new[rest] = np.random.default_rng(len(way)).permutation(z[len(way):]); g.own = new / np.average(new, weights=g.area); return len(way)
def main(a):
    k = dict(KEYS); k.update({q.split('=')[0]: (type(KEYS[q.split('=')[0]])(q.split('=')[1])) for q in a[3:]}); out, seed, G = a[0], int(a[1]), float(a[2]); os.environ['LI'], os.environ['DIFF'] = k['li'], str(k['diff'])
    import numpy as np, through_grains as T, run_end as E; d = k['patch'] * 1e-6; g = grains(seed, G, k['spread'], k['order']); st = flaw(seed, k['depth'], k['patch']); top = st[0][:, 2].max(); slow = 1 if k['kappa'] >= .03 else 1 + 22e-6 / k['kappa'] * T.P.I0_GB / .0257; case = dict(structure=seed, gamma=G, **{q: k[q] for q in KEYS if q not in ('guess', 'at', 'find', 'wall')}, set=os.environ.get('SET', ''), wmin=os.environ.get('WMIN', ''), drag=T.DRAG)
    if k['order'] == 'path': case['chain'] = chain(g, st[3])
    if k['near']: g.fix(st[0], k['near'] * 1e-6, k['hold'] or None)
    if k['rct']: q = T.P.R * T.P.T / T.P.F / (k['rct'] * 1e-4); T.P.I0_GB *= q / T.P.I0_BULK; T.P.I0_BULK = q      # measured contact resistance instead of the exchange current of [B20], which equals 170 ohm cm2
    runs = []; case['flaw'] = top * 1e6
    def go(v, first=False, wall=None):
        have = [r for r in runs if r['mV'] == v and (first or not r['first'])]
        if have and wall is None: return have[-1]
        o = T.run(g, v / 1e3, st, d, kappa=k['kappa'], wall=wall or k['wall'], stop=top + k['far'] * 1e-6 - 1e-9, slow=slow, contrast=k['contrast'] or None, first=first); h = o['hist']; new = o['face'][o['n0']:]; z = np.maximum.accumulate(np.r_[top, o['x'][o['n0']:, 2]])[1:] - top; at = lambda e: float(o['tb'][np.argmax(z >= e * 1e-6)]) if len(z) and z.max() >= e * 1e-6 - 2e-9 else None; li = lambda e: float(h[np.argmax(h[:, 1] >= top + e * 1e-6), 0]) if (h[:, 1] >= top + e * 1e-6).any() else None
        r = dict(mV=v, first=first, why=str(o['why']), end='grew' if o['why'] in ('depth', 'crossed', 'first') else E.ended(o['why'], h, len(o['tb'])), deeper=float((o['deep'] - top) * 1e6), breaks=len(o['tb']), t_first=float(o['tb'][0]) if len(o['tb']) else None, t={str(e): at(e) for e in TARGETS}, t_li={str(e): li(e) for e in (1., 2., 3.)}, t_end=float(h[-1, 0]), new=len(new), share=float((new >= 0).mean()) if len(new) else None, pmax=float(h[:, 4].max() / 1e6), mA=float(h[-1, 10] / 10), kept=float(h[-1, 6] * 1e18), back=float(h[-1, 7] / max(h[-1, 8], 1e-300)), lag=float(np.mean((h[:, 2] - h[:, 1])[h[:, 2] > top + 1e-6]) * 1e6) if (h[:, 2] > top + 1e-6).any() else None, width=float(h[-1, 5] * 1e9), broken=float(np.mean(g.gamma * g.own[new[new >= 0]])) if (new >= 0).any() else None, over=[float(q) for q in o['over']], charge=o['charge'], rounds=o['rounds'], refused=o['bad'], fails=o['fails'], balance=float(o['balance']), steady=[float(q) for q in E.steady(h)], secs=round(o['secs'], 1)); runs.append(r); open(out, 'a').write(json.dumps({**case, **r}) + '\n'); return r
    def says(r, e):
        """what one run says about growth by e um (e = 0: the first break): +1 grew, -1 stopped short of it, 0 nothing"""
        if r['breaks'] and (e == 0 or r['deeper'] >= e - .01): return 1
        if r['first'] and e: return 0
        return -1 if r['end'] in ('stopped', 'none') else 0
    def bracket(e): lo = [r['mV'] for r in runs if says(r, e) < 0]; hi = [r['mV'] for r in runs if says(r, e) > 0]; hi = min(hi, default=np.inf); return max([v for v in lo if v < hi], default=0.), hi
    def search(e, v, step=10.):
        first = e == 0; tried = {}
        for _ in range(40):
            lo, hi = bracket(e)
            if lo > 0 and hi < np.inf:
                if hi - lo <= k['step'] + 1e-9: break
                v = round((lo + hi) / 2 / k['step']) * k['step']; v = v if lo < v < hi else (lo + hi) / 2
            elif hi < np.inf: v = hi - step
            elif lo > 0: v = lo + step
            if v <= 2: break
            tried[v] = tried.get(v, 0) + 1
            if tried[v] > 1: break                                    # still open after the longer run: leave the bracket as wide as it is
            r = go(v, first)
            if says(r, e) == 0 and r['end'] == 'cut': r = go(v, first, wall=k['wall'] * 4)
            if says(r, e) == 0:
                tried[v] = 1; w = [q for q in np.arange(v + k['step'], hi if hi < np.inf else v + 4 * step, k['step']) if q not in tried]; u = [q for q in np.arange(v - k['step'], lo, -k['step']) if q not in tried and q > 2]
                for q in (w[:1] + u[:1]): tried[q] = 1; go(q, first)
        return bracket(e)
    res = {}
    if k['find']:
        big = 10. if k['guess'] < 200 else 40.; res[k['far']] = search(k['far'], k['guess'], big); res[0.] = search(0., min(res[k['far']][1], 1e3) if res[k['far']][1] < np.inf else k['guess'], big)
        for e in TARGETS:
            if e < k['far']: res[e] = search(e, res[k['far']][1], big)
    for v in [float(q) for q in k['at'].split(',') if q]: go(v)
    line = dict(START=1, **case, **{'V%g' % e: res[e] for e in sorted(res)}, open=sum(r['end'] in ('failed', 'cut', 'unresolved') for r in runs), runs=len(runs), secs=sum(r['secs'] for r in runs)); open(out, 'a').write(json.dumps(line) + '\n'); print(json.dumps(line), flush=True)
if __name__ == '__main__': main(sys.argv[1:]) if len(sys.argv) > 3 else print(__doc__)
