"""Gaussian process with a linear trend, one length scale per input, a scatter from grain structure to grain structure, and data that are only known to lie between two values.
Hyperparameters: maximum of the marginal likelihood times weak priors.  Intervals are handled with the Laplace approximation."""
import numpy as np; from scipy.linalg import cho_factor, cho_solve; from scipy.optimize import minimize; from scipy.stats import norm
class GP:
    def __init__(s, X, lo, hi, sd=None, group=None, restarts=2, seed=0):
        """X in 0..1;  lo, hi: bounds of each value (equal: known value; -inf / inf: one-sided);  sd: extra known error of each value;  group: runs in the same grain structure share part of their scatter"""
        s.X = np.asarray(X, float); s.n, s.k = s.X.shape; s.lo, s.hi = np.asarray(lo, float), np.asarray(hi, float); f = np.isfinite(s.lo) & np.isfinite(s.hi); mid = np.where(f, (np.where(f, s.lo, 0) + np.where(f, s.hi, 0)) / 2, np.where(np.isfinite(s.lo), s.lo, s.hi)); s.m, s.s = mid[f].mean(), mid[f].std(); s.lo, s.hi = (s.lo - s.m) / s.s, (s.hi - s.m) / s.s; s.z = (mid - s.m) / s.s; s.sd2 = (np.zeros(s.n) if sd is None else np.asarray(sd) / s.s)**2; s.exact = s.hi - s.lo < 1e-9
        g = np.arange(s.n) if group is None else np.asarray(group); s.same = (g[:, None] == g[None]) & ~np.eye(s.n, dtype=bool); s.D = (s.X[:, None] - s.X[None])**2
        rng = np.random.default_rng(seed); best = None
        for r in range(restarts):
            h = np.r_[np.log(1 + rng.uniform(0, 2, s.k)), -1., 0., -1.5] if r else np.r_[np.full(s.k, .7), -.7, 0., -1.5]; o = minimize(s.loss, h, method='L-BFGS-B', bounds=[(-1.5, 3.5)] * s.k + [(-4, 2), (-4, 2), (-4, 1)], options=dict(maxiter=60))
            if best is None or o.fun < best.fun: best = o
        s.h = best.x; s.fit(s.h)
    def kern(s, h, D, A, B): return np.exp(2 * h[s.k]) * np.exp(-.5 * D @ np.exp(-2 * h[:s.k])) + np.exp(2 * h[s.k + 1]) * (.25 * (A - .5) @ (B - .5).T * 4) + 4.
    def fit(s, h):
        v = np.exp(2 * h[s.k + 2]); part = .5 if s.same.any() else 0.; s.K = s.kern(h, s.D, s.X, s.X) + part * v * (s.same | np.eye(s.n, dtype=bool)); nv = (1 - part) * v + s.sd2; f = s.z.copy(); ns = np.sqrt(nv)
        for it in range(30):                                          # Newton for the mode; W: curvature, b: slope of the log likelihood
            a, c = (s.lo - f) / ns, (s.hi - f) / ns; pa, pc = np.where(np.isfinite(a), norm.pdf(a), 0), np.where(np.isfinite(c), norm.pdf(c), 0); Z = np.maximum(norm.cdf(c) - norm.cdf(a), 1e-12); g = (pa - pc) / Z / ns; W = (g * ns)**2 + (np.where(np.isfinite(c), c, 0) * pc - np.where(np.isfinite(a), a, 0) * pa) / Z; W = np.clip(W, 1e-6, 1) / nv; g = np.where(s.exact, (s.z - f) / nv, g); W = np.where(s.exact, 1 / nv, W); y = f + g / W; s.c = cho_factor(s.K + np.diag(1 / W), lower=True); s.al = cho_solve(s.c, y); fn = s.K @ s.al
            if abs(fn - f).max() < 1e-6: f = fn; break
            f = fn
        a, c = (s.lo - f) / ns, (s.hi - f) / ns; ll = np.where(s.exact, norm.logpdf(s.z, f, ns), np.log(np.maximum(norm.cdf(c) - norm.cdf(a), 1e-12))).sum(); s.W, s.v, s.part, s.f = W, v, part, f; return -(ll - .5 * f @ s.al - np.log(np.diag(s.c[0])).sum() - .5 * np.log(W).sum())
    def loss(s, h): return s.fit(h) + .5 * (((h[:s.k] - .9) / .9)**2).sum() + .5 * ((h[s.k] + .7) / 1.)**2 + .5 * ((h[s.k + 1]) / 1.)**2 + .5 * ((h[s.k + 2] + 1.) / 1.)**2
    def cross(s, X): X = np.atleast_2d(X); return s.kern(s.h, (X[:, None] - s.X[None])**2, X, s.X)
    def prior(s, A, B): return s.kern(s.h, (A[:, None] - B[None])**2, A, B)
    def predict(s, X, noise=False):
        """mean and standard deviation; noise=True: for one new grain structure instead of the average over structures"""
        X = np.atleast_2d(X); k = s.cross(X); v = np.exp(2 * s.h[s.k]) + np.exp(2 * s.h[s.k + 1]) * ((X - .5)**2).sum(1) + 4. - (k * cho_solve(s.c, k.T).T).sum(1); return s.m + s.s * (k @ s.al), s.s * np.sqrt(np.maximum(v, 1e-12) + (s.v if noise else 0))
    def cov(s, A, B): return s.prior(A, B) - s.cross(A) @ cho_solve(s.c, s.cross(B).T)      # posterior covariance, standardised
    @property
    def scatter(s): return s.s * np.sqrt(s.v)
