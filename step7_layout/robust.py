"""How sure is 'lithium makes the layout effect smaller'?  Slope of ln(ratio) with lithium against without, over layout means: structures drawn again 4000 times, and each layout left out once.  usage: robust.py folder"""
import sys, numpy as np, vary as V; V.H = sys.argv[1] + '/'; D, M = V.get('main'), V.get('mech'); LAY = ['path', 'column', 'upright', 'blob8', 'blob4', 'random', 'wall', 'layer', 'flat']; rng = np.random.default_rng(1)
for e in ('4', '6'):
    A = np.array([[V.ratio(D, D, e, l)[0].get(s, np.nan) for s in range(16)] for l in LAY]); B = np.array([[V.ratio(M, M, e, l, None, 1)[0].get(s, np.nan) for s in range(16)] for l in LAY]); k = lambda x, z: x @ z / (x @ x)
    def both(i, keep=slice(None)): return k(np.nanmean(B[keep][:, i], 1), np.nanmean(A[keep][:, i], 1))
    a = np.arange(16); q = np.array([both(rng.integers(0, 16, 16)) for _ in range(4000)]); print('to %s um: slope %.2f, 95 %% range %.2f to %.2f, above 1 in %.1f %%' % (e, both(a), *np.percentile(q, [2.5, 97.5]), 100 * (q >= 1).mean()))
    print('   left out once:', {l: round(both(a, [j for j in range(9) if j != i]), 2) for i, l in enumerate(LAY)})
    for i, l in enumerate(LAY): d = np.abs(A[i]) - 0; w = A[i] - B[i]; w = w[np.isfinite(w)]; h = 2.13 * w.std(ddof=1) / len(w)**.5; print('   %-8s ln with %.2f, without %.2f, difference %.2f +- %.2f' % (l, np.nanmean(A[i]), np.nanmean(B[i]), w.mean(), h))
