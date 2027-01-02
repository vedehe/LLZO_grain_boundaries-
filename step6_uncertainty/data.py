"""Reads runs into arrays for the surrogates.  Outputs: start (starting voltage, ln mV), speed (lithium front from 1 to 3 um past the flaw, ln nm/s), delay (time to the first um, ln s), cut (share of grains cut through, logit)"""
import json, os, numpy as np; from run_point import NAMES; from design import unit; from gp import GP; H = os.path.dirname(os.path.abspath(__file__))
def read(*names, folder=None): return [q for n in names for l in open(os.path.join(folder or H, n + '.jsonl')) for q in [json.loads(l)] if 'error' not in q]
def X_of(L): X = np.array([[q[n] for n in NAMES] for q in L], float); X[:, NAMES.index('a0')] = [q['depth'] for q in L]; return unit(X)
def start(L):
    L = [q for q in L if (q['lo'] > 0 or q['hi']) and not q.get('more')]; return X_of(L), np.array([np.log(q['lo']) if q['lo'] > 0 else -np.inf for q in L]), np.array([np.log(q['hi']) if q['hi'] else np.inf for q in L]), np.array([q['seed'] for q in L])
OVER = 1.8                                                                # full runs: ln(voltage / starting voltage) is scaled by ln(OVER)
def full(L, gs=None):
    """runs above the starting voltage: inputs with the overdrive added, and the three outputs with their known errors (nan: not reached)"""
    out = []; xs = []; S = []
    for q in L:
        f = q.get('full')
        if not f: continue
        v0 = np.sqrt(q['lo'] * q['hi']) if q.get('lo') and q.get('hi') else np.exp(gs.predict(X_of([q]))[0][0]) if gs else None
        if v0 is None: continue
        n = f.get('cut', 0) + f.get('along', 0); xs.append(np.r_[X_of([q])[0], np.log(f['mV'] / v0) / np.log(OVER)]); S.append(q['seed'])
        out.append([np.log(2e3 / (f['l3'] - f['l1'])) if f.get('l3') and f.get('l1') and f['l3'] > f['l1'] else np.nan, np.log(f['c1']) if f.get('c1') else np.nan, np.log((f['cut'] + .5) / (f['along'] + .5)) if n > 14 else np.nan, np.log(3e3 / (f['c4'] - f['c1'])) if f.get('c4') and f.get('c1') else np.nan, np.sqrt(1 / (f.get('cut', 0) + .5) + 1 / (f.get('along', 0) + .5)) if n > 14 else np.nan])
    return np.array(xs), np.array(out), np.array(S)
def models(L):
    X, lo, hi, g = start(L); gs = GP(X, lo, hi, group=g); Xf, Y, gf = full(L, gs); M = dict(start=gs)
    for k, j in (('speed', 0), ('delay', 1), ('cut', 2)): ok = np.isfinite(Y[:, j]); M[k] = GP(Xf[ok], Y[ok, j], Y[ok, j], sd=Y[ok, 4] if j == 2 else None, group=gf[ok])
    return M
def test(M, T):
    """prediction error on runs the surrogates have not seen: rmse, the same if the mean of the training set is used, and how often the 95 % range holds"""
    out = {}; X, lo, hi, _ = start(T); k = np.isfinite(lo) & np.isfinite(hi); y = (lo[k] + hi[k]) / 2; X = X[k]; m, s = M['start'].predict(X, True); out['start'] = np.sqrt(((m - y)**2).mean()), np.sqrt(((M['start'].m - y)**2).mean()), (abs(m - y) < 1.96 * np.hypot(s, .035)).mean(), k.sum()
    Xf, Y, _ = full(T)
    for n, j in (('speed', 0), ('delay', 1), ('cut', 2)): ok = np.isfinite(Y[:, j]); m, s = M[n].predict(Xf[ok], True); y = Y[ok, j]; s = np.hypot(s, Y[ok, 4]) if j == 2 else s; out[n] = np.sqrt(((m - y)**2).mean()), np.sqrt(((M[n].m - y)**2).mean()), (abs(m - y) < 1.96 * s).mean(), ok.sum()
    return out
