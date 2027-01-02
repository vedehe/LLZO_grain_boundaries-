"""S_G = d ln(speed) / d ln(boundary energy) from the surrogates, two ways: at the same voltage relative to the starting voltage, and at the same cell voltage (then a tougher boundary also takes away overdrive).
Also: the Sobol indices of the speed when the exchange current is known to a factor of 2.   usage: slopes.py runs1 [runs2 ...]"""
import sys, json, numpy as np, data as D, sensitivity as S; from scipy.stats import qmc; from run_point import NAMES, SPACE; from design import scale, unit
J = {n: i for i, n in enumerate(NAMES)}; LO = np.log(D.OVER)
def main(L, draws=40, n=512):
    M = D.models(L); rng = np.random.default_rng(0); out = {}; U = qmc.Sobol(len(NAMES), seed=1).random(n); U[:, J['i0']] = .5 + (U[:, J['i0']] - .5) * np.log(4) / np.log(100)       # exchange current within a factor of 2 of [B20]
    f = {k: [S.draw(M[k], rng) for _ in range(draws)] for k in ('start', 'speed', 'delay')}
    def at(X0, chi): X = X0.copy(); X[:, J['chi']] = chi; return unit(X)
    X0 = scale(U)
    for name, a, b in (('weak, 0.25 to 0.5 of the grain', .25, .5), ('middle, 0.5 to 0.75', .5, .75), ('tough, 0.75 to 1.1', .75, 1.1)):
        A, B = at(X0, a), at(X0, b); lg = np.log(b / a)
        for over in (1.4, 1.6):
            q = []
            for d in range(draws):
                va, vb = f['start'][d](A), f['start'][d](B); o = np.log(over) / LO; volt = va * 0 + (va + np.log(over)); ob = (volt - vb) / LO; ok = ob > .1; same = [(f[k][d](np.c_[B, np.full(n, o)]) - f[k][d](np.c_[A, np.full(n, o)])).mean() / lg for k in ('speed', 'delay')]; cell = [(f[k][d](np.c_[B, ob])[ok] - f[k][d](np.c_[A, np.full(n, o)])[ok]).mean() / lg for k in ('speed', 'delay')]; q.append([*same, *cell, (vb - va).mean() / lg])
            q = np.array(q); m, lo, hi = np.nanmean(q, 0), *np.nanpercentile(q, [2.5, 97.5], 0); out['%s @%.1f' % (name, over)] = [m.tolist(), lo.tolist(), hi.tolist()]; print('%-32s %.1f x start:  same overdrive: speed %.2f (%.2f to %.2f), first um %.2f (%.2f to %.2f) | same cell voltage: speed %.2f (%.2f to %.2f), first um %.2f (%.2f to %.2f) | starting voltage %.2f (%.2f to %.2f)' % (name, over, *[v for j in range(5) for v in (m[j], lo[j], hi[j])]))
    k = len(NAMES); T = []; w = np.log(4) / np.log(100)
    for d in range(30): g = f['speed'][d]; sq = lambda X: g(np.c_[np.where(np.arange(k) == J['i0'], .5 + (X - .5) * w, X), np.full(len(X), np.log(1.4) / LO)]); s1, st, V = S.sobol(sq, k, 512, d); T.append(np.r_[st, V])
    T = np.array(T); m = T.mean(0); print('\nspeed, exchange current known to a factor of 2: sd of ln from the inputs %.2f, from the grain structure %.2f' % (np.sqrt(m[-1]), M['speed'].scatter)); [print('  %-7s ST %.2f (%.2f to %.2f)' % (NAMES[i], m[i], *np.percentile(T[:, i], [5, 95]))) for i in np.argsort(-m[:k])]; out['narrow'] = dict(ST=m[:k].tolist(), sd=float(np.sqrt(m[-1]))); json.dump(out, open('slopes.json', 'w'))
if __name__ == '__main__': main(D.read(*sys.argv[1:]))
