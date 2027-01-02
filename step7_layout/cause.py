"""Why is the layout effect smaller with lithium?  The lithium model is taken apart on the same structures: flow inside the crack as measured or 10,000 times softer lithium (soft=10000: one pressure in the whole crack), and uptake as the electric field gives it or kept at its value of the first break (hold=1).  With both changed the model has to turn into the control without lithium.
usage: cause.py folder    ln(ratio) to all boundaries alike, layouts path and column; ranges: structures drawn again 2000 times"""
import sys, numpy as np, vary as V, refill as R; V.H = sys.argv[1] + '/'; R.H = V.get('hist'); LAY = ['path', 'column']; rows = [R.LAY.index(l) for l in LAY]; rng = np.random.default_rng(1)
SETS = (('lithium as it is', 'main'), ('uptake held', 'hold'), ('easy flow', 'limit_flow_free'), ('easy flow, uptake held', 'limit_flow'))
if __name__ == '__main__':
    for e in (4, 6):
        sets = [(n, V.get(f)) for n, f in SETS]; T = {n: R.table(lambda d: d['t'][str(e)], D)[rows] for n, D in sets if D}; T['control without lithium'] = R.table(lambda d: R.clock(d, 0, e), R.H)[rows]; T['control, filled ~ area^0.53'] = R.table(lambda d: R.clock(d, .53, e), R.H)[rows]
        full = [n for n in T if np.isfinite(T[n]).sum() > 11]; ok = np.all([np.isfinite(T[n]) for n in full], 0); s = np.where(ok.any(0))[0]; draws = [rng.choice(s, len(s)) for _ in range(2000)]; print('\nto %d um, %s structures' % (e, ok.sum(1)))
        m = {n: np.where(ok, T[n], np.nan) for n in full}; size = lambda a, i: np.nanmean(np.nanmean(a[:, i], 1)); ref = m['control without lithium']
        for n in full: q = [size(m[n], i) / size(ref, i) for i in draws]; print('  %-28s' % n + '  '.join('%s %.2f' % (l, np.exp(np.nanmean(m[n][j]))) for j, l in enumerate(LAY)) + '   effect against the control %.2f (%.2f to %.2f)' % (size(m[n], s) / size(ref, s), *np.percentile(q, [2.5, 97.5])))
        if 'easy flow, uptake held' in m:
            a, b = m['easy flow, uptake held'], m['uptake held']; q = [(size(a, i) - size(b, i)) / size(ref, i) for i in draws]; print('  easy flow gives back %.2f (%.2f to %.2f) of the mechanical effect' % ((size(a, s) - size(b, s)) / size(ref, s), *np.percentile(q, [2.5, 97.5])))
