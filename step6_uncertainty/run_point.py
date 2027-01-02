"""One setting of the uncertain inputs -> starting voltage (bracket) and one full growth run above it, with through_grains.py unchanged.
Nothing in the model files is edited: the constants are set from outside, in this process only.
usage: run_point.py design.jsonl out.jsonl [workers]      every line of design.jsonl: the inputs of NAMES, `seed`, `guess` (mV), `over` (voltage of the full run / starting voltage)"""
import os, sys, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('MODEL', os.path.join(H, '..')); sys.path[:0] = [os.path.join(ROOT, 'step5_3d'), ROOT]
import numpy as np
#        low, high, scale, meaning
SPACE = dict(chi=(.2, 1.2, 'lin', 'boundary / grain fracture energy'), Gg=(2.3, 8., 'log', 'grain fracture energy (J/m2)'), a0=(4.5, 8., 'lin', 'flaw depth (um)'), li=(1., 100., 'log', 'strength of thin Li / bulk Li'), diff=(0., 4.5, 'lin', 'diffusion of Li along the crack / 1e-14 m2/s'),
             kap=(.01, .1, 'log', 'conductivity of LLZO (S/m)'), i0=(.1, 10., 'log', 'exchange current / value of [B20]'), size=(3., 7., 'lin', 'grain size (um)'), drag=(.02, .16, 'log', 'sliding drag (numerical)'), spread=(0., .5, 'lin', 'spread of energy between boundaries'), wet=(1e-5, .1, 'log', 'wetted share of an empty patch next to Li (numerical)'))
NAMES = list(SPACE)
def one(q):
    from solver import T, N, P, FIELD; import run_end as E, cut_through_count as CT; d = .7e-6; t0 = time.time()
    if not hasattr(P, 'I0_REF'): P.I0_REF = P.I0_BULK, P.I0_GB
    P.I0_BULK, P.I0_GB = P.I0_REF[0] * q['i0'], P.I0_REF[1] * q['i0']; T.GRAIN = q['Gg']; N.LI = str(q['li']) if q['li'] != 1 else 'bulk'; N.DIFF = q['diff']; T.SLIP[1:] = [1 - T.NU / 2 + q['drag']] * 2; T.SET['wet'] = q['wet']
    g = T.Grains(q['seed'], q['chi'] * q['Gg'], L=40e-6, size=q['size'] * 1e-6, between=q['spread']); st, _ = T.flaw(g, d, size=q['a0'] * 1e-6); top = st[0][:, 2].max(); slow = 1 + 22e-6 / q['kap'] * P.I0_GB / .0257; rec = []
    def go(volt, far, wall):
        FIELD.update(worst=0., failed=0); o = T.run(g, volt / 1e3, st, d, kappa=q['kap'], wall=wall, stop=top + far, slow=slow); h = o['hist']; end = 'grew' if o['why'] == 'depth' else E.ended(o['why'], h, len(o['tb'])); at = lambda z, c=2: float(h[np.argmax(h[:, c] >= top + z), 0]) if (h[:, c] >= top + z).any() else None; k = o['face'][o['n0']:]
        r = dict(mV=volt, end=end, deep=float(h[-1, 2] - top) * 1e6, first=float(o['tb'][0]) if len(o['tb']) else None, c1=at(1e-6), c4=at(4e-6), l1=at(1e-6, 1), l3=at(3e-6, 1), share=float((k >= 0).mean()) if len(k) else None, new=len(k), pmax=float(h[:, 4].max() / 1e6), back=float(h[-1, 7] / h[-1, 8]), secs=round(o['secs'], 1), fails=int(o['fails']), mismatch=float(FIELD['worst']), field_failed=FIELD['failed'])
        if far > 3e-6 and len(k) > 20:                                       # what broke: grains cut and boundaries followed (as in [Z26]), energy spent, and the area seen along the mean normal of the new crack
            new = np.arange(len(o['x'])) >= o['n0']; x, nn, a = o['x'][new], o['n'][new], o['area'][new]; r['cut'], r['along'] = map(int, CT.count(g, o['x'], o['face'], new, d)); e = (g.psi(x, o['face'][new]) * a).sum(); m = np.linalg.eigh((nn * a[:, None]).T @ nn)[1][:, 2]; r['energy'], r['rough'] = float(e / a.sum()), float(a.sum() / (a * abs(nn @ m)).sum())
        rec.append(r); return r
    grew = lambda r: r['end'] == 'grew' or r['deep'] > 1.6
    lo, hi, v, n, open_ = 0., np.inf, q['guess'], 0, []                 # lo: highest voltage with a physical stop;  hi: lowest that grows
    while (hi / max(lo, 1e-9) > 1.13) and n < 8 and 8 < v < 900 and len(open_) < 3:
        r = go(v, 1.9e-6, 60); n += 1
        if grew(r): hi = min(hi, v)
        elif r['end'] in ('stopped', 'none'): lo = max(lo, v)
        else: open_.append(v)                                              # time ran out or no solution: not a stop and not growth, the bracket stays as it is
        v = max([lo, *open_, v]) * (1.25 if n < 3 else 1.5) if hi == np.inf else hi / 1.25 if lo == 0 and not open_ else np.sqrt(lo * hi) if lo else min(open_) / 1.25
        if any(abs(v / w - 1) < .02 for w in open_): break
    full = go(hi * q['over'], 3.7e-6, 120) if np.isfinite(hi) else None
    return dict(q, depth=top * 1e6, lo=lo, hi=hi if np.isfinite(hi) else None, full=full, tries=rec, secs=time.time() - t0)
def safe(q):
    try: return one(q)
    except Exception as e: return dict(q, error=repr(e))
if __name__ == '__main__':
    from multiprocessing import Pool; D = [json.loads(l) for l in open(sys.argv[1])]; out = sys.argv[2]; done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set(); D = [q for q in D if q['id'] not in done]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count(), maxtasksperchild=4) as p:
        for r in p.imap_unordered(safe, D): open(out, 'a').write(json.dumps(r) + '\n'); print(r['id'], r.get('error') or ('%.0f-%s mV  %s  %.0f s' % (r['lo'], r['hi'] and round(r['hi']), r['full'] and (r['full']['end'], round(r['full']['mV']), r['full']['share']), r['secs'])), flush=True)
