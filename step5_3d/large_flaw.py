"""At what CURRENT does a flaw of given depth grow?   Fast reaction (measured contact resistance), flaws from 5 to 400 um, thick LLZO.
The equations and the code are those of through_grains.py.  New: everything scales with the flaw (patch = depth / 7, box = 8 x depth), and the LLZO is uniform, because such flaws are much larger than a grain.
With a fast reaction the voltage of the cell says little: most of it is lost in the LLZO.  What loads the flaw is the voltage that the current loses along the depth of the flaw, about i x depth / conductivity, plus i x contact resistance.
usage:  large_flaw.py out.jsonl depth_um [name=value ...]
  G=2.65     fracture energy (J/m2); 2.65 boundaries, 5.3 grains           rct=5    contact resistance (ohm cm2), on the electrode and in the flaw (rin: another value in the flaw)
  kappa=.03  conductivity (S/m)                                            li=bulk  strength of Li: bulk, layers, indent;  diff=0
  step=1.12  final bracket of the current (ratio)                          at=      currents (mA/cm2) for single runs      far=.5  growth that counts, in flaw depths
  n=7        patches per flaw depth     cells=32  grid cells across the box     box=8  size of the box in flaw depths     hours=10  how long a current may take
"""
import os, sys, json, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
KEYS = dict(G=2.65, rct=5., rin=0., kappa=.03, li='bulk', diff=0., step=1.12, at='', far=.5, n=7., cells=32, box=8., hours=10., guess=0., wall=400.)
def main(a):
    k = dict(KEYS); k.update({q.split('=')[0]: type(KEYS[q.split('=')[0]])(q.split('=')[1]) for q in a[2:]}); out, depth = a[0], float(a[1]) * 1e-6; os.environ['LI'], os.environ['DIFF'] = k['li'], str(k['diff'])
    import numpy as np, through_grains as T, net_dendrite as N, run_end as E; P = T.P; RT = P.R * P.T / P.F; P.I0_BULK = RT / (k['rct'] * 1e-4); P.I0_GB = RT / ((k['rin'] or k['rct']) * 1e-4); T.BETA0 = 3.4; T.GRAIN = k['G']
    class Solid:                                                      # LLZO without grains
        L = H = k['box'] * depth; polys = []; c = nf = np.zeros((0, 3)); rad = np.zeros(0); gamma = k['G']; own = np.ones(0); noise = np.random.default_rng(1).uniform(.9, 1.1, (64, 64, 64))
        def psi(s, x, f): j = (x / depth * 8).astype(int) % 64; return k['G'] * s.noise[j[:, 0], j[:, 1], j[:, 2]]
    g = Solid(); T.SET['grid'] = g.L / int(k['cells']) * 1e6; d = depth / k['n']; q = T.lattice(depth * 1.3, d); q[:, 1] += .433 * d - q[q[:, 1] > -.1 * d, 1].min(); q = q[(q[:, 1] > 0) & (np.hypot(*q.T) < depth)]; n = len(q); st = [np.c_[q[:, 0] + g.L / 2, np.full(n, g.L / 2), q[:, 1]], np.tile([0., 1, 0], (n, 1)), np.tile([1., 0, 0], (n, 1)), -np.ones(n, int)]; top = st[0][:, 2].max(); runs = []
    def go(i):
        """one current i (mA/cm2)"""
        area = k['rct'] * 1e-4 + (g.H - .5 * g.L / int(k['cells'])) / k['kappa']; o = T.run(g, 10 * i * area, st, d, kappa=k['kappa'], wall=k['wall'], stop=top + k['far'] * depth - 1e-9, reaction='same', conduct='same', tmax=k['hours'] * 3600, slow=1.); h = o['hist']
        if not len(h): raise SystemExit('no first step at %g mA/cm2 (%s): the voltage over such a thick piece is too high for the solver' % (i, o['why']))
        z = h[:, 2] - top; at = lambda e: float(h[np.argmax(z >= e * depth - 1e-9), 0]) if (z >= e * depth - 1e-9).any() else None; il = h[:, 1] - top; lt = lambda e: float(h[np.argmax(il >= e * depth - 1e-9), 0]) if (il >= e * depth - 1e-9).any() else None
        r = dict(mA=i, drawn=float(h[-1, 10] / 10), why=str(o['why']), end='grew' if o['why'] in ('depth', 'crossed') else E.ended(o['why'], h, len(o['tb'])), deeper=float((o['deep'] - top) / depth), breaks=len(o['tb']), t_first=float(o['tb'][0]) if len(o['tb']) else None, t25=at(.25), t50=at(.5), t100=at(1.), li25=lt(.25), li50=lt(.5), t_end=float(h[-1, 0]), ratio=float(h[-1, 12]), pmax=float(h[:, 4].max() / 1e6), width=float(h[-1, 5] * 1e9), back=float(h[-1, 7] / max(h[-1, 8], 1e-300)), charge=o['charge'], fails=o['fails'], secs=round(o['secs'], 1)); runs.append(r); open(out, 'a').write(json.dumps({'depth': depth * 1e6, 'flaw': top * 1e6, **{q: k[q] for q in KEYS}, **r}) + '\n'); return r
    if k['at']:
        for v in k['at'].split(','): print(json.dumps(go(float(v))), flush=True)
        return
    K = np.sqrt(k['G'] * N.EP); eta = .46 * K / np.sqrt(depth) * N.VF; v = k['guess'] or eta / ((k['rin'] or k['rct']) * 1e-4 + depth / k['kappa']) / 10; lo, hi, odd = 0., np.inf, 0       # first guess: pressure a half disc needs, K = 2.2 p sqrt(a/pi) at most
    for _ in range(24):
        r = go(v)
        if r['end'] == 'grew': hi = min(hi, v)
        elif r['end'] in ('stopped', 'none'): lo = max(lo, v)
        else:
            odd += 1
            if odd > 3: break
            v *= 1.06; continue
        if lo and hi < np.inf and hi / lo <= k['step']: break
        v = np.sqrt(lo * hi) if lo and hi < np.inf else v * 1.35 if lo else v / 1.35
    line = dict(FOUND=1, depth=depth * 1e6, **{q: k[q] for q in KEYS}, lo=lo, hi=hi if hi < np.inf else None, odd=odd, runs=len(runs), secs=sum(r['secs'] for r in runs)); open(out, 'a').write(json.dumps(line) + '\n'); print(json.dumps(line), flush=True)
if __name__ == '__main__': main(sys.argv[1:]) if len(sys.argv) > 2 else print(__doc__)
