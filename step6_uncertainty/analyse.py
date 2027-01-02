"""All results of the study from the saved runs (some minutes):  test on unseen runs, active against random choice, Sobol indices.   writes analysis.json
usage: analyse.py        files next to it: past, i_out, a_out, r_out, t_out (.jsonl)"""
import json, numpy as np, data as D, sensitivity as S; from run_point import NAMES; from concurrent.futures import ProcessPoolExecutor
KEYS = ('start', 'speed', 'delay', 'cut')
def resid(M, T):
    """for every output: prediction, its sd for one new grain structure, computed value, sd of the computed value"""
    X, lo, hi, _ = D.start(T); k = np.isfinite(lo) & np.isfinite(hi); m, s = M['start'].predict(X[k], True); out = dict(start=(m, s, (lo[k] + hi[k]) / 2, (hi[k] - lo[k]) / 12**.5)); Xf, Y, _ = D.full(T)
    for n, j in (('speed', 0), ('delay', 1), ('cut', 2)): ok = np.isfinite(Y[:, j]); m, s = M[n].predict(Xf[ok], True); out[n] = m, s, Y[ok, j], Y[ok, 4] if j == 2 else np.zeros(ok.sum())
    return out
def step(q):
    tag, b = q; base = D.read('past', 'i_out'); L = base + D.read(tag + '_out')[:0] + sorted(D.read(tag + '_out'), key=lambda r: r['id'])[:12 * b]; M = D.models(L); R = resid(M, D.read('t_out')); return tag, b, {n: [np.asarray(v).tolist() for v in r] for n, r in R.items()}
def last(_=0):
    A = D.read('past', 'i_out', 'a_out', 'r_out'); M = D.models(A); R = resid(M, D.read('t_out')); mean = {n: float(g.m) for n, g in M.items()}; allM = D.models(A + D.read('t_out')); return {n: [np.asarray(v).tolist() for v in r] for n, r in R.items()}, mean, {n: v.tolist() for n, v in S.table(allM).items()}, {n: float(g.scatter) for n, g in allM.items()}, len(A)
if __name__ == '__main__':
    rms = lambda r: float(np.sqrt(np.mean((np.array(r[0]) - np.array(r[2]))**2))); last_b = min(len(D.read(t + '_out')) for t in 'ar') // 12; jobs = [('a', 0)] + [(t, b) for t in 'ar' for b in range(1, last_b + 1)]
    with ProcessPoolExecutor(4) as p: f = p.submit(last); C = list(p.map(step, jobs)); test, mean, sob, scat, n = f.result()
    print('\ntest on %d runs that were not used, surrogate from %d' % (len(test['start'][0]), n))
    for k in KEYS: m, s, y, e = map(np.array, test[k]); z = abs(m - y) / np.hypot(s, e); print('  %-6s error %.2f, without a surrogate %.2f, scatter between grain structures alone %.2f; inside the 95 %% range %.0f %%, inside 68 %%: %.0f %% (%d runs)' % (k, rms(test[k]), np.sqrt(((mean[k] - y)**2).mean()), scat[k], 100 * (z < 1.96).mean(), 100 * (z < 1).mean(), len(y)))
    print('\nerror on the test runs after adding runs (a: picked, r: random)'); [print('  %s +%2d  ' % (t, 12 * b) + '  '.join('%s %.3f' % (k, rms(R[k])) for k in KEYS)) for t, b, R in C]
    A = next(R for t, b, R in C if (t, b) == ('a', last_b)); B = next(R for t, b, R in C if (t, b) == ('r', last_b)); rng = np.random.default_rng(0)
    for k in KEYS: ea, eb = [(np.array(q[k][0]) - np.array(q[k][2]))**2 for q in (A, B)]; I = rng.integers(0, len(ea), (4000, len(ea))); r = np.sqrt(ea[I].mean(1) / eb[I].mean(1)); print('  %-6s error picked / random after %d runs: %.2f (95 %% range %.2f to %.2f)' % (k, 12 * last_b, np.sqrt(ea.mean() / eb.mean()), *np.percentile(r, [2.5, 97.5])))
    json.dump(dict(names=NAMES, test=test, mean=mean, sobol=sob, scatter=scat, n=n, curve=[(t, b, {k: rms(R[k]) for k in KEYS}) for t, b, R in C]), open('analysis.json', 'w'))
