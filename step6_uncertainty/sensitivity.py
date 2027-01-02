"""Which inputs matter?  Sobol indices from the surrogates, with the uncertainty of the surrogates themselves (draws from their posterior).
S1: share of the variance an input explains alone;  ST: with all its interactions.  `grains`: share that comes from the random grain structure and that no input explains"""
import numpy as np; from scipy.linalg import cho_solve; from scipy.stats import qmc; import data as D; from run_point import NAMES
def draw(g, rng, feats=1500):
    """one function from the posterior of g (random Fourier features for the prior, exact update on the data)"""
    h, k = g.h, g.k; W = rng.normal(size=(feats, k)) * np.exp(-h[:k]); b = rng.uniform(0, 2 * np.pi, feats); a = rng.normal(size=feats) * np.exp(h[k]) * np.sqrt(2 / feats); l = rng.normal(size=k) * np.exp(h[k + 1]); c = 2 * rng.normal(); f = lambda X: np.cos(X @ W.T + b) @ a + (X - .5) @ l + c
    y = g.c[0]; w = cho_solve(g.c, np.eye(g.n)); obs = f(g.X); K = g.K - g.kern(h, g.D, g.X, g.X); e = np.linalg.cholesky(K + np.diag(1 / g.W) + 1e-9 * np.eye(g.n)) @ rng.normal(size=g.n); al = g.al - w @ (obs + e); return lambda X: g.m + g.s * (f(X) + g.cross(X) @ al)
def sobol(f, k, n=1024, seed=0):
    U = qmc.Sobol(2 * k, seed=seed).random(n); A, B = U[:, :k], U[:, k:]; ya, yb = f(A), f(B); V = np.r_[ya, yb].var(); s1, st = [], []
    for i in range(k): C = A.copy(); C[:, i] = B[:, i]; y = f(C); s1.append((yb * (y - ya)).mean() / V); st.append(((ya - y)**2).mean() / 2 / V)
    return np.array(s1), np.array(st), V
def table(M, over=1.4, draws=30):
    rng = np.random.default_rng(0); o = np.log(over) / np.log(D.OVER); out = {}
    for n, g in M.items():
        S = []
        for d in range(draws): f = draw(g, rng); k = len(NAMES); q = f if n == 'start' else (lambda X, f=f: f(np.c_[X, np.full(len(X), o)])); s1, st, V = sobol(q, k, 512, d); S.append(np.r_[s1, st, g.scatter**2 / (V + g.scatter**2), np.sqrt(V)])
        S = np.array(S); out[n] = S; k = len(NAMES); m, lo, hi = S.mean(0), *np.percentile(S, [5, 95], 0); print('\n%s: spread over the whole input range x/: %.2f (sd of ln), scatter between grain structures %.2f, %.0f %% of the variance' % (n, np.exp(m[-1]) if n != 'cut' else m[-1], g.scatter, 100 * m[-2]))
        for i in np.argsort(-m[k:2 * k]): print('  %-7s S1 %5.2f (%.2f to %.2f)   ST %.2f (%.2f to %.2f)' % (NAMES[i], m[i], lo[i], hi[i], m[k + i], lo[k + i], hi[k + i]))
    return out
