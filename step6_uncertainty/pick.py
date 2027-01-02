"""Active learning: picks the next settings that most reduce the remaining uncertainty of all surrogates, averaged over the whole input space (one after the other, so a batch does not repeat itself).
usage: pick.py n tag seed0 out.jsonl runs1 [runs2 ...]"""
import sys, json, numpy as np; from scipy.stats import qmc; import data as D; from design import scale, lines; from run_point import NAMES
def pick(M, n, seed):
    k = len(NAMES); C = qmc.Sobol(k + 1, seed=seed).random(1024); R = qmc.Sobol(k + 1, seed=seed + 1).random(512); C[:, -1] = .15 + .85 * C[:, -1]; R[:, -1] = .15 + .85 * R[:, -1]; got = []; S = {}
    for m, w in (('start', 1.), ('speed', 1.), ('cut', 1.)):
        g = M[m]; q = slice(None) if m != 'start' else slice(0, k); A, B = C[:, q], R[:, q]; S[m] = [g.cov(A, A), g.cov(B, A), g.v + (.25 / g.s**2 if m == 'cut' else 0), np.diag(g.cov(B, B)).mean(), w]
    for _ in range(n):
        gain = sum(w * (rc**2).mean(0) / (np.diag(cc) + v) / tot for cc, rc, v, tot, w in S.values()); gain[got] = -1; j = int(np.argmax(gain)); got.append(j)
        for q in S.values(): cc, rc, v = q[:3]; d = cc[j, j] + v; q[1] = rc - np.outer(rc[:, j], cc[j]) / d; q[0] = cc - np.outer(cc[:, j], cc[j]) / d
    return C[got]
if __name__ == '__main__':
    n, tag, s0, out = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]; M = D.models(D.read(*sys.argv[5:])); U = pick(M, n, s0); X = scale(U[:, :-1]); L = lines(X, tag, s0, np.exp(M['start'].predict(U[:, :-1])[0]) * .97, np.random.default_rng(s0))
    for q, u in zip(L, U): q['over'] = round(float(D.OVER**u[-1]), 3)
    open(out, 'w').write(''.join(json.dumps(q) + '\n' for q in L)); print({k: [round(L[i][k], 2) for i in range(min(n, 6))] for k in NAMES})
