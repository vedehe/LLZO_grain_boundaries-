"""The control without lithium, filled in other ways.  The crack opens its weakest spot whenever the volume it needs is reached.  Filling rate = (crack area / area at the start)^m: m = 0 is a constant supply, m > 0 a crack that takes up more the larger it is, as it does with lithium.
usage: refill.py folder   needs hist.jsonl (grow.py mech=1 hist=1) and main.jsonl.  Slope: ln(ratio) with lithium against without, over the nine layout means, as in robust.py"""
import sys, json, numpy as np, vary as V; V.H = sys.argv[1] + '/'; LAY = ['path', 'column', 'upright', 'blob8', 'blob4', 'random', 'wall', 'layer', 'flat']; rng = np.random.default_rng(1); D = V.get('main'); H = V.get('hist')
def clock(d, m, e):
    v, a, z = (np.array(d[q]) for q in ('hV', 'hA', 'hz'))
    if not len(z) or z.max() < e - .002: return None
    i = int(np.argmax(z >= e - .002)) + 1; w = np.maximum.accumulate(v[:i]); return float((np.diff(np.r_[0, w]) / (a[:i] / a[0]) ** m).sum())
def table(f, D_):
    ref = {d['structure']: f(d) for d in D_ if d['layout'] == 'same'}; T = np.full((9, 16), np.nan); n = np.zeros((9, 16))
    for d in D_:
        if d['layout'] in LAY and ref.get(d['structure']) and f(d):
            i = LAY.index(d['layout']), d['structure']; x = np.log(f(d) / ref[d['structure']]); T[i] = x if np.isnan(T[i]) else (T[i] * n[i] + x) / (n[i] + 1); n[i] += 1
    return T
def up(D_):
    """exponent of uptake against whole crack area (flaw included), runs of one structure against `same`"""
    flaw = {d['structure']: d['hA'][0] for d in H if d['hA']}; ref = {d['structure']: d for d in D_ if d['layout'] == 'same' and d['t']['6']}; q = [d for d in D_ if d['layout'] != 'same' and d['t']['6'] and d['structure'] in ref and d['structure'] in flaw]; r = lambda d: d['kept'] / d['t_end']; A = lambda d: d['area'] + flaw[d['structure']]; x = np.array([np.log(A(d) / A(ref[d['structure']])) for d in q]); y = np.array([np.log(r(d) / r(ref[d['structure']])) for d in q]); return x @ y / (x @ x)
if __name__ == '__main__':
    print('uptake with lithium grows as (crack area)^%.2f' % up(D))
    for e in (4, 6):
        A = table(lambda d: d['t'][str(e)], D)
        for m in (0, .25, .5, .75, 1.):
            B = table(lambda d: clock(d, m, e), H); ok = np.isfinite(A) & np.isfinite(B); a, b = np.where(ok, A, np.nan), np.where(ok, B, np.nan); k = lambda i: (lambda x, y: x @ y / (x @ x))(np.nanmean(b[:, i], 1), np.nanmean(a[:, i], 1)); s = np.where(ok.any(0))[0]; q = [k(rng.choice(s, len(s))) for _ in range(1000)]
            print('to %d um, filling ~ area^%-4g: lithium/control %.2f (%.2f to %.2f)   control: path %.2f column %.2f random %.2f flat %.2f   scatter %.2f' % (e, m, k(s), *np.nanpercentile(q, [2.5, 97.5]), *[np.exp(np.nanmean(b[LAY.index(l)])) for l in ('path', 'column', 'random', 'flat')], np.nanmean(np.nanstd(b, 1))))
