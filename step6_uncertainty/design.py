import numpy as np, json, sys; from scipy.stats import qmc; from run_point import SPACE, NAMES
def scale(U):
    out = np.empty_like(U)
    for k, n in enumerate(NAMES): a, b, s, _ = SPACE[n]; out[:, k] = a + U[:, k] * (b - a) if s == 'lin' else a * (b / a)**U[:, k]
    return out
def unit(X):
    out = np.empty_like(X, float)
    for k, n in enumerate(NAMES): a, b, s, _ = SPACE[n]; out[:, k] = (X[:, k] - a) / (b - a) if s == 'lin' else np.log(X[:, k] / a) / np.log(b / a)
    return out
def rough(X): d = dict(zip(NAMES, X.T)); return 75 * (d['Gg'] * np.minimum(d['chi'], .8) / 4)**.4 * (5 / d['a0'])**.7 * (.03 / d['kap'])**.1
def lines(X, tag, seed0, guess, rng): return [dict(id='%s%03d' % (tag, i), seed=seed0 + i, guess=float(np.round(guess[i], 1)), over=float(np.round(rng.uniform(1.1, 1.8), 2)), **{n: float("%.4g" % v) for n, v in zip(NAMES, X[i])}) for i in range(len(X))]
if __name__ == '__main__':
    rng = np.random.default_rng(1)
    for tag, n, s, s0 in (('i', 40, 11, 1000), ('t', 30, 22, 2000), ('r', 36, 33, 3000)):       # first set, test set, random set for comparison
        X = scale(qmc.LatinHypercube(len(NAMES), seed=s).random(n)); open(tag + '.jsonl', 'w').write(''.join(json.dumps(q) + '\n' for q in lines(X, tag, s0, rough(X), rng)))
