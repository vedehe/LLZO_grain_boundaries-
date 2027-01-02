"""Bayesian inference with independent measurements on LLZTO, on draws from the prior (importance weights; everything through the surrogates).  usage: infer.py runs1 [runs2 ...]
Measurements used, none of them from this model:
  cut     20 % of about 100 grains cut through, Li6.6La3Zr1.6Ta0.4O12 (Zhang et al., Nature 652, 912, 2026)
  grew    that dendrite was grown at about 50 mV, so its starting voltage was not above about 50 mV
  kappa   0.103 S/m for this composition (quoted by Fincher et al., Joule 6, 2794, 2022)
  tough   fracture toughness 0.6 MPa m^.5, single crystal, indentation (Swamy et al., J. Electrochem. Soc. 165, A3648, 2018), taken as the energy of the grain, +-25 %;
          for comparison 1.0 MPa m^.5, polycrystal (used by Athanasiou et al., Matter 7, 95, 2024), taken as the energy of the grain
Allowed for: scatter between grain structures, error of the surrogate, and a model error of 0.5 (logit) on the share cut through, from the comparison of the crack rule with the phase-field model"""
import sys, json, numpy as np, data as D; from scipy.stats import norm, qmc; from design import scale; from run_point import NAMES
J = {n: i for i, n in enumerate(NAMES)}; EP = 150e9 / (1 - .25**2); G_of = lambda K: (K * 1e6)**2 / EP; logit = lambda p: np.log(p / (1 - p)); expit = lambda x: 1 / (1 + np.exp(-x)); LO = np.log(D.OVER)
def wq(x, w, q=(.5, .025, .975)): i = np.argsort(x); c = np.cumsum(w[i]) - w[i] / 2; return np.interp(q, c / w.sum(), x[i])
class Prior:
    def __init__(s, M, n, seed=5):
        s.M, s.n = M, n; s.U = qmc.Sobol(len(NAMES), seed=seed).random(n); s.X = scale(s.U); s.vs, s.ve = M['start'].predict(s.U); s.lg = np.log(s.X[:, J['chi']] * s.X[:, J['Gg']]); s.v = M['start'].scatter
        s.par = {'boundary energy (J/m2)': (s.lg, np.exp), 'grain energy (J/m2)': (np.log(s.X[:, J['Gg']]), np.exp), 'boundary / grain': (s.X[:, J['chi']], lambda x: x), 'flaw depth (um)': (s.X[:, J['a0']], lambda x: x), 'Li strength / bulk': (np.log(s.X[:, J['li']]), np.exp), 'exchange current / [B20]': (np.log(s.X[:, J['i0']]), np.exp), 'wetted share': (np.log(s.X[:, J['wet']]), np.exp), 'starting voltage (mV)': (s.vs, np.exp)}
    def out(s, name, mV, k=slice(None)): return s.M[name].predict(np.c_[s.U[k], np.clip((np.log(mV) - s.vs[k]) / LO, 0, 1.5)])
def real(P):
    pg = norm.cdf((np.log(50) - P.vs) / np.sqrt(P.ve**2 + P.v**2 + .1**2)); m, e = P.out('cut', 50); sc = P.M['cut'].scatter; obs = logit(.2); lc = lambda se: norm.pdf(obs, m, np.sqrt(e**2 + sc**2 + 1 / 20 + 1 / 80 + .5**2)); lk = norm.pdf(np.log(P.X[:, J['kap']]), np.log(.103), .3); g = np.log(P.X[:, J['Gg']]); lt = lambda K, r: norm.pdf(g, np.log(G_of(K)), 2 * r)
    C = {'before': np.ones(P.n), 'share cut through': lc(0), 'grew at 50 mV + conductivity': pg * lk, 'both': lc(0) * pg * lk, 'both + single-crystal toughness 0.6': lc(0) * pg * lk * lt(.6, .25), 'both + polycrystal toughness 1.0': lc(0) * pg * lk * lt(1., .15)}; T = {}
    print('single crystal 0.6 MPa m^.5 = %.1f J/m2, 1.0 = %.1f, operando 1.5 to 1.8 = %.0f to %.0f J/m2' % (G_of(.6), G_of(1.), G_of(1.5), G_of(1.8)))
    for c, w in C.items():
        w = w / w.sum(); T[c] = {k: [float(q) for q in f(wq(x, w))] for k, (x, f) in P.par.items()}; r = np.corrcoef(np.c_[P.lg, P.X[:, J['a0']]].T, aweights=w)[0, 1] if 0 else np.cov(np.c_[P.lg, P.X[:, J['a0']]].T, aweights=w); r = r[0, 1] / np.sqrt(r[0, 0] * r[1, 1]); print('\n%s (effective draws %.0f, correlation of boundary energy and flaw depth %.2f)' % (c, 1 / (w**2).sum(), r))
        for k, q in T[c].items(): print('   %-26s %.3g (%.3g to %.3g)' % (k, *q))
    return T, C
def voltage(P, C):
    """where the uncertainty of a predicted starting voltage comes from (sd of ln)"""
    T = {}
    for c, w in C.items(): w = w / w.sum(); a = np.sqrt((w * (P.vs - (w * P.vs).sum())**2).sum()); b = np.sqrt((w * P.ve**2).sum()); T[c] = (a, b, P.v); print('%-40s inputs %.2f, surrogate %.2f, grain structure %.2f, all %.2f' % (c, a, b, P.v, np.sqrt(a * a + b * b + P.v**2)))
    return T
def learn(P, truths=120, cells=5, w0=None, seed=3):
    """what would a measurement teach?  Invented cells drawn from the prior, `cells` of them averaged; share of the variance of each unknown that the measurement removes"""
    rng = np.random.default_rng(seed); w0 = np.ones(P.n) if w0 is None else w0; w0 = w0 / w0.sum(); I = rng.choice(P.n, truths, p=w0); names = ['speed', 'delay', 'start', 'cut', 'speed + start', 'cut + start', 'cut + start + tough', 'all']; keys = list(P.par)[:5]; R = {n: np.zeros((truths, len(keys))) for n in names}; V0 = np.array([np.cov(P.par[k][0], aweights=w0) for k in keys]); ess = {n: [] for n in names}
    for t, i in enumerate(I):
        vt = P.vs[i] + P.ve[i] * rng.normal(); mV = np.exp(vt) * 1.4; L = {}; s = np.sqrt(P.v**2 / cells + .05**2); y = vt + s * rng.normal(); L['start'] = norm.logpdf(y, P.vs, np.hypot(s, P.ve)); grow = norm.logcdf((np.log(mV) - P.vs) / np.hypot(P.v, P.ve))
        for n, me in (('speed', .1), ('delay', .1), ('cut', np.sqrt(1 / 20 + 1 / 80 + .5**2))): m, e = P.out(n, mV); s = np.sqrt(P.M[n].scatter**2 / cells + me**2); y = m[i] + e[i] * rng.normal() + s * rng.normal(); L[n] = norm.logpdf(y, m, np.hypot(s, e)) + (grow if n != 'cut' else 0)
        g = np.log(P.X[:, J['Gg']]); L['tough'] = norm.logpdf(g[i] + .3 * rng.normal(), g, .3); L['all'] = L['speed'] + L['delay'] + L['start'] + L['cut'] + L['tough'] - grow
        for n in names:
            l = sum(L[q] for q in n.split(' + ')); w = np.exp(l - l.max()) * w0; w /= w.sum(); ess[n].append(1 / (w**2).sum())
            for j, k in enumerate(keys): x = P.par[k][0]; R[n][t, j] = (w * (x - (w * x).sum())**2).sum()
    print('\nshare of the variance removed (%d invented experiments, %d cells each)\n%-24s' % (truths, cells, 'measured') + '  '.join('%-24s' % k for k in keys)); T = {}
    for n in names: T[n] = [float(q) for q in 1 - R[n].mean(0) / V0]; print('%-24s' % n + '  '.join('%-24s' % ('%.0f %%' % (100 * q)) for q in T[n]) + '  effective draws, median %.0f' % np.median(ess[n]))
    return keys, T
if __name__ == '__main__':
    M = D.models(D.read(*sys.argv[1:])); P = Prior(M, 32768); T, C = real(P); print(); V = voltage(P, C); k, L = learn(Prior(M, 8192)); json.dump(dict(posterior=T, voltage=V, learn=dict(keys=k, table=L)), open('inference.json', 'w'))
