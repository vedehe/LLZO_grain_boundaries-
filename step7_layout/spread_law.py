"""How the effect grows with the spread of the boundary energy: exponent n of |ln(ratio)| = a spread^n, same structures at 25, 50 and 100 %.  usage: spread_law.py folder"""
import sys, numpy as np, vary as V; V.H = sys.argv[1] + '/'; M, S = V.get('main'), V.get('spread'); rng = np.random.default_rng(0); x = np.array([.25, .5, 1.]); N = np.linspace(.3, 4, 75); W = x[None] ** N[:, None]
def f(y): a = (W @ y) / (W**2).sum(1); return N[np.argmin(((y - a[:, None] * W)**2).sum(1))]
for l in ('random', 'path'):
    for e in ('4', '6'):
        q = [V.ratio(D, M, e, l, sp)[0] for sp, D in ((.25, S), (.5, M), (1., S))]; s = sorted(set.intersection(*[set(v) for v in q])); Y = np.array([[v[i] for i in s] for v in q]); b = [f(Y[:, rng.integers(0, len(s), len(s))].mean(1)) for _ in range(2000)]; print('%-7s %s um, %d structures: ln(ratio) %s, exponent %.2f (%.2f to %.2f)' % (l, e, len(s), np.round(Y.mean(1), 3), f(Y.mean(1)), *np.percentile(b, [2.5, 97.5])))
