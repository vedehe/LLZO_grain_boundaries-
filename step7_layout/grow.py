"""One crack in one layout of weak boundaries, with lithium at a fixed cell current, or without lithium (the mechanical control).
usage: grow.py out.jsonl structure layout spread [name=value ...]
  mA=6      current of the cell (mA/cm2), entering evenly at the far side       rct=15  resistance of a Li/grain face (ohm cm2)     kappa=0.03 (S/m)
  li=indent diff=1   strong thin Li that also diffuses; li=bulk diff=0 soft Li      mean=2.65 (J/m2)   patch=0.7 (um)   far=8 (um past the flaw)   draw=0  another dealing-out of the same energies   near=1 (um)
  mech=0    1: no lithium.  One pressure in the whole crack, filled at a constant rate.  The crack opens its weakest spot whenever that is reached.  `V` is the largest volume it needed on the way to each depth: with a constant supply of liquid, the time
  grain=4.4 grain size (um)
  hold=1    after the first break the cell current is changed all the time so that the whole crack keeps the same uptake of lithium per second, however large it gets
  soft=1    lithium inside the crack flows as if it were this many times softer; at the mouth of the flaw it stays as it is, so that nothing leaks out more easily
  hist=0    1 with mech=1: keep volume, depth and area after every break, so that other ways of filling can be worked out afterwards (refill.py)
  fast=1    quicker solution of the electric field, same tolerance     wall=600 (s of computer time)
Depths are counted from the real depth of the flaw.  t: crack front, t_li: lithium front (s), both at 1, 2, 4, 6, 8 um"""
import os, sys, json, time; H = os.path.dirname(os.path.abspath(__file__))
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ.setdefault(v, '1')
KEYS = dict(mA=6., rct=15., kappa=.03, li='indent', diff=1., mean=2.65, patch=.7, far=8., draw=0, near=1., mech=0, wall=600., contrast=0., fast=1, grain=4.4, hold=0, hist=0, soft=1.)
k = dict(KEYS); k.update({q.split('=')[0]: type(KEYS[q.split('=')[0]])(q.split('=')[1]) for q in sys.argv[5:]}); os.environ['LI'], os.environ['DIFF'], os.environ['GRAIN'] = k['li'], str(k['diff']), str(k['grain'])
import numpy as np, layouts as Y, field; from layouts import T; N, P = T.N, T.P; Z = (1, 2, 4, 6, 8, 10, 12)
class FixedCurrent(N.Field):
    """the same field, but the current enters evenly at the far side instead of a fixed voltage there"""
    def __init__(s, m, volt): super().__init__(m, volt); top = s.b0 != 0; gt = s.b0[top] / volt; d = np.zeros(len(s.b0)); d[top] = gt; s.A = s.A - N.sp.diags(d); s.b0 = np.zeros(len(d)); s.b0[top] = 10 * k['mA'] * s.h**2; k['fast'] and field.use(N, s)
    def update(s, act, p, area, i0):
        """hold=1: same field equations, but after the first break the cell current is changed all the time so that the whole crack keeps the uptake it had then (1 %)"""
        up = lambda eta: (2 * N.bv(eta - p * N.VF, i0)[0] * area).sum() * N.VF * 1e18; eta = super().update(act, p, area, i0)
        if not k['hold']: return eta
        if not hasattr(s, 'n0'): s.n0 = len(act)
        if len(act) == s.n0: s.goal = up(eta); return eta
        b, u = s.b0.sum(), up(eta); slope = getattr(s, 'slope', 3 * u / b if u > 0 else 3 * s.goal / b)      # uptake is close to linear in the cell current: secant steps
        for _ in range(12):
            if abs(u / s.goal - 1) < .01: break
            b2 = b * np.clip(1 + (s.goal - u) / slope / b, .5, 2); s.b0 = s.b0 * b2 / b; eta = super().update(act, p, area, i0); u2 = up(eta)
            if abs(b2 - b) > 1e-6 * b and (u2 - u) / (b2 - b) > 0: slope = s.slope = (u2 - u) / (b2 - b)
            b, u = b2, u2
        s.tries = max(getattr(s, 'tries', 0), _); return eta
def deeper(c, n0, top): return np.maximum.accumulate(np.r_[top, c[n0:, 2]])[1:] - top
def reach(z, t): return {str(e): float(t[np.argmax(z >= e * 1e-6 - 2e-9)]) if len(z) and z.max() >= e * 1e-6 - 2e-9 else None for e in Z}
def mech(g, start, d, far, wall):
    """quasi-static: pressure p at which the easiest way breaks, one patch at a time; volume = p x compliance"""
    x, n, u, face = start; c = T.Crack(x, n, u, d, g, face, images=[T.Z], box=np.array([g.L, g.L, g.H])); n0 = len(x); top = x[:, 2].max(); p_, V, W, t0 = [], [], [], time.time()
    while c.x[:, 2].max() < top + far - 1e-9 and time.time() - t0 < wall:
        o = c.G[:, ::3].sum(1); sn = (c.Kc @ o).reshape(-1, 3); r = c.ratio(sn); j = int(np.argmax(r))                   # at unit pressure
        if not r[j] > 0: break
        m = c.open([j], sn)
        if m: p_.append(1 / np.sqrt(r[j])); V.append(p_[-1] * o[::3].sum()); W.append(c.A[:len(o) // 3].sum())
    c.before = np.array(W); return c, n0, np.array(p_), np.array(V), time.time() - t0
if __name__ == '__main__':
    if k['fast']: import fast; fast.faster_open(T)
    out, seed, layout, spread = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]); d = k['patch'] * 1e-6; g, nb, st = Y.base(seed, d); Y.deal(g, nb, st, layout, spread, k['draw'], k['near'] * 1e-6, seed, k['mean']); top = st[0][:, 2].max(); m = Y.measure(g, nb, st, top + k['far'] * 1e-6); case = dict(structure=seed, layout=layout, spread=spread, **k, flaw=top * 1e6, **{'m_' + a: round(b, 4) for a, b in m.items()})
    if k['mech']:
        c, n0, p, V, secs = mech(g, st, d, k['far'] * 1e-6, k['wall']); z = deeper(c.x, n0, top); face, area = c.face, c.A; r = dict(why='depth' if z.max(initial=0) >= k['far'] * 1e-6 - 2e-9 else 'cut', p=reach(z, np.maximum.accumulate(p) / 1e6), V=reach(z, np.maximum.accumulate(V) * 1e18), n={str(e): (int(np.argmax(z >= e * 1e-6 - 2e-9)) + 1 if z.max(initial=0) >= e * 1e-6 - 2e-9 else None) for e in Z})
        if k['hist']: r.update(hV=[round(v * 1e18, 5) for v in V], hA=[round(a * 1e12, 2) for a in c.before], hz=[round(e * 1e6, 3) for e in z], hp=[round(e / 1e6, 1) for e in p])
    else:
        q = P.R * P.T / P.F / (k['rct'] * 1e-4); P.I0_GB *= q / P.I0_BULK; P.I0_BULK = q; N.Field = FixedCurrent
        if k['soft'] != 1:
            law = T.flow; S = k['soft']
            def flow(w, dp, dist, edge, top=None):
                if np.ndim(dist) == 0: return law(w, dp, dist, edge, top)                                      # the mouth
                q, dq = law(w, S * dp, dist, edge, top); return q, S * dq
            T.flow = flow
        o = T.run(g, .1, st, d, kappa=k['kappa'], wall=k['wall'], stop=top + k['far'] * 1e-6 - 1e-9, contrast=k['contrast'] or None); h = o['hist']; n0 = o['n0']; z = deeper(o['x'], n0, top); face, area, secs = o['face'], o['area'], o['secs']; end = 'grew' if o['why'] in ('depth', 'crossed') else T.run_end.ended(o['why'], h, len(o['tb']))
        at = lambda col, e: float(h[np.argmax(h[:, col] >= top + e * 1e-6), 0]) if (h[:, col] >= top + e * 1e-6).any() else None; ib = lambda q: float(h[q, 10] / 10)
        r = dict(why=str(o['why']), end=end, t=reach(z, o['tb']), t_li={str(e): at(1, e) for e in Z}, t_first=float(o['tb'][0]) if len(o['tb']) else None, t_end=float(h[-1, 0]), pmax=float(h[:, 4].max() / 1e6), n={str(e): (int(np.argmax(z >= e * 1e-6 - 2e-9)) + 1 if z.max(initial=0) >= e * 1e-6 - 2e-9 else None) for e in Z}, kept=float(h[-1, 6] * 1e18), back=float(h[-1, 7] / max(h[-1, 8], 1e-300)), width=float(h[-1, 5] * 1e9), current=float(h[-1, 11] / 2 if 0 else h[-1, 11]), balance=float(o['balance']), charge=o['charge'], fails=o['fails'], refused=o['bad'])
    f = face[n0:]; gb = f >= 0; a = area[n0:]; e = g.own[f[gb]] * g.gamma; r.update(deeper=float(z.max(initial=0) * 1e6), new=len(f), area=float(a.sum() * 1e12), share=float(a[gb].sum() / a.sum()) if len(f) else None, broken=float(np.average(e, weights=a[gb])) if gb.any() else None, secs=round(secs, 1)); line = json.dumps({**case, **r}); open(out, 'a').write(line + '\n'); print('RESULT', line, flush=True)
