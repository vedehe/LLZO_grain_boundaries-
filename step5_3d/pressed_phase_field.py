"""The other fracture model under the real lithium pressure  (outside review of 1 Jan 2027: phase field with pressures exported from the coupled model)
crack_rule.py compares both models on a round flaw under even pressure.  Here a crack and its lithium pressure are taken from a run of through_grains.py, about 1.5 um after it left the flaw.
The pressure is frozen, new crack holds no lithium yet, and each model breaks the same new area on its own.  Whether the new crack stays in boundaries is measured in the same way for both.
The electrode is a mirror plane in through_grains.py, so the phase field gets crack and grains together with their mirror images.
Neither model is the truth: this only shows whether the path depends on the rule.
usage:  pressed_phase_field.py check                 even pressure inside the crack against even tension from outside: must be the same
        pressed_phase_field.py run.npz [G] [area] [grid]   one state: both models, boundaries of G J/m2 (default: as in the run), um2 of new crack (default 25), grid 0.25 um;  prints one line (results so far: results/pressed_phase_field.txt).  On this coarse grid the direction of the new crack cannot be read reliably, so the distance to the nearest boundary (last two numbers) is the measure to use"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np, numba as nb, phase_field as F, parameters as P; from scipy.spatial import cKDTree
@nb.njit(fastmath=True, cache=True)
def swelling(u, E, h):
    """volume strain in every cell"""
    nx, ny, nz = u.shape[1:]; t = np.empty((nx, ny, nz)); q = .25 / h
    for i in range(nx):
        i1 = (i + 1) % nx
        for j in range(ny):
            j1 = (j + 1) % ny
            for k in range(nz):
                k1 = (k + 1) % nz; a = b = c = 0.
                for y in (j, j1):
                    for z in (k, k1): a += u[0, i1, y, z] - u[0, i, y, z]
                for x in (i, i1):
                    for z in (k, k1): b += u[1, x, j1, z] - u[1, x, j, z]
                    for y in (j, j1): c += u[2, x, y, k1] - u[2, x, y, k]
                t[i, j, k] = q * (a + b + c) + E[0] + E[1] + E[2]
    return t
class Pressed(F.PhaseField):
    """crack faces pushed apart by a pressure p (MPa, one value per cell).  Energy: g x elastic - (1 - g) p x volume strain + fracture;  no load from outside"""
    def solve(s, p, tol=1e-3, most=600):
        g = (1 - s.d)**2 + F.KR; f = np.empty_like(s.u); S = np.empty(6); one = np.array([1, 1, 1, 0, 0, 0.]) / (3 * s.lam + 2 * s.mu)
        def A(u, E): F.stress(u, E, g, s.lam, s.mu, s.h, f, S, False); return f.copy(), S.copy()
        F.stress(0 * s.u, one, -p * (1 - g), s.lam, s.mu, s.h, f, S, False); f0, S0 = f.copy(), S.copy(); z0, e0 = s.green(-f0), -(s.Ci @ S0) / s.V; ref = -(f0 * z0).sum() - S0 @ e0
        fu, fE = A(s.u, s.E); r, rE = -fu - f0, -fE - S0; z, zE = s.green(r), s.Ci @ rE / s.V; q, qE = z.copy(), zE.copy(); rz = (r * z).sum() + rE @ zE
        for it in range(most):
            if rz < tol**2 * ref: break
            Au, AE = A(q, qE); a = rz / ((q * Au).sum() + qE @ AE); s.u += a * q; s.E += a * qE; r -= a * Au; rE -= a * AE; z, zE = s.green(r), s.Ci @ rE / s.V; rn = (r * z).sum() + rE @ zE; q = z + rn / rz * q; qE = zE + rn / rz * qE; rz = rn
        s.its += it; s.psi = F.stress(s.u, s.E, g, s.lam, s.mu, s.h, f, S, True) + p * swelling(s.u, s.E, s.h) + p**2 / (2 * s.lam + 4 / 3 * s.mu)      # the last term (compression of what fills the crack) makes an even pressure exactly equal to an even tension from outside; return it
def cells(shape, h, lo): return np.stack(np.meshgrid(*[(np.arange(n) + .5) * h + a for n, a in zip(shape, lo)], indexing='ij'), -1)
def toughness(g, X, G, l):
    sd = g.seeds * 1e6; D, I = cKDTree(sd).query(X.reshape(-1, 3), 2); d = ((D[:, 1]**2 - D[:, 0]**2) / 2 / np.linalg.norm(sd[I[:, 0]] - sd[I[:, 1]], axis=1)).reshape(X.shape[:3]); return np.where(d < l, F.inner(G / P.PSI_T, 1.), 1) * P.PSI_T, d < l
def near_boundary(g, y):
    """share of the points y (um) that lie within .4 um of a grain boundary"""
    sd = g.seeds * 1e6; D, I = cKDTree(sd).query(y, 2); return ((D[:, 1]**2 - D[:, 0]**2) / 2 / np.linalg.norm(sd[I[:, 0]] - sd[I[:, 1]], axis=1) < .4).mean()
def compare(name, G=None, add=25., h=.25, beyond=1.5, threads=1):
    import through_grains as T, crack_rule as R, thresholds as W; o = np.load(name, allow_pickle=True); G = G or float(o['gamma']); seed = int(o['seed']); g = W.grains(seed, G); d = float(o['d']); n0 = int(o['n0']); top = o['x'][:n0, 2].max(); sn_ = o['snaps']; k = next(i for i, q in enumerate(sn_) if o['x'][:q[1], 2].max() > top + beyond * 1e-6); M = sn_[k][1]; p = np.asarray(sn_[k][3], float); x, n, u, face = (o[a][:M] for a in ('x', 'n', 'u', 'face')); t0 = time.time()
    c = T.Crack(x, n, u, d, g, face, images=[T.Z], box=np.array([g.L, g.L, g.H])); q = p.copy(); load = []
    while (len(c.x) - M) * c.hex * 1e12 < add: sn = (c.Kc @ (c.G[:, ::3] @ q)).reshape(-1, 3); r = c.ratio(sn); i = int(np.argmax(r)); load.append(r[i]**-.5); c.open([i], sn); q = np.r_[q, np.zeros(len(c.x) - len(q))]
    a = c.x[M:] * 1e6; ours = R.share(c.x * 1e6, a, g, 1.1); t1 = time.time(); y = x * 1e6; lo = np.floor(np.minimum(y.min(0), a.min(0)) - 4.5); hi = np.maximum(y.max(0), a.max(0)) + 4.5; lo[2] = -hi[2]; sh = [__import__('scipy.fft').fft.next_fast_len(int(np.ceil((b - a_) / h / 2)) * 2) for a_, b in zip(lo, hi)]; sh[2] += sh[2] % 2; lo[2] = -sh[2] * h / 2
    X = cells(sh, h, lo); Xm = X.copy(); Xm[..., 2] = abs(Xm[..., 2]); l = 2 * h; Gc, inside = toughness(g, Xm, G, l); D, I = cKDTree(y).query(Xm.reshape(-1, 3)); v = Xm.reshape(-1, 3) - y[I]; s = (v * n[I]).sum(1); flat = np.sqrt(np.maximum(D**2 - s**2, 0)); crack = ((abs(s) < .6 * h) & (flat < .62 * d * 1e6)).reshape(sh); pc = np.where((abs(s) < 2.5 * l) & (flat < .62 * d * 1e6), p[I], 0.).reshape(sh) / 1e6
    f = Pressed(tuple(sh), h, l, P.E_LLZO / 1e6, P.NU_LLZO, Gc, crack, threads); plain = np.where(inside, Gc / G, Gc / P.PSI_T); area = lambda: F.surface(f.d, plain, l, h) / 1.1875 / 2; w0 = area(); need = []; print('grid', sh, 'crack cells', crack.sum(), file=sys.stderr, flush=True); old = f.d > .95
    while area() - w0 < add: need.append(f.step(pc, 4 * P.PSI_T)[0]); print('%.1f um2, load %.2f, %d iterations, %.0f s' % (area() - w0, need[-1], f.its, time.time() - t1), file=sys.stderr, flush=True)
    b = (f.d > .95) & (X[..., 2] > 0); Y = X[b]; new = ~((abs(s) < 2.5 * l) & (flat < .62 * d * 1e6)).reshape(sh)[b]; theirs = R.share(Y, Y[new], g, .8); out = cKDTree(y).query(Y[new])[0] > .6; dist = near_boundary(g, a), near_boundary(g, Y[new][out]); near = (cKDTree(c.x * 1e6).query(Y[new])[0] < 1).mean()
    os.environ.get('SAVE') and np.savez(os.environ['SAVE'], Y=Y, new=new, x=c.x, n0=M); print('%s %.2f %d %.3f %.3f %.3f  %.2f %.2f  %d %s %.0f %.0f' % (os.path.basename(name), G, seed, ours, theirs, near, load[0], need[0], M, 'x'.join(map(str, sh)), t1 - t0, time.time() - t1), new.sum(), len(a), ' within .4 um of a boundary: patches %.2f, phase field beyond the old edge %.2f' % dist, flush=True); return ours, theirs, near
def check(h=.15, n=64):
    """a round flaw in grains: pressure 1 in all cells against tension 1 from outside"""
    import through_grains as T; L = n * h; g = T.Grains(1, 2.65, L=12e-6, H=12e-6, spread=0.); X = cells((n,) * 3, h, [6 - L / 2] * 3); Gc, _ = toughness(g, X, 2.65, 2 * h); q = X - 6; crack = (abs(q[..., 1]) < .6 * h) & (np.hypot(q[..., 0], q[..., 2]) < 1.5); a, b = F.PhaseField((n,) * 3, h, 2 * h, P.E_LLZO / 1e6, P.NU_LLZO, Gc, crack), Pressed((n,) * 3, h, 2 * h, P.E_LLZO / 1e6, P.NU_LLZO, Gc, crack)
    for i in range(6): x, y = a.step(np.array([1, 1, 1, 0, 0, 0.]), P.PSI_T)[0], b.step(np.ones((n,) * 3), P.PSI_T)[0]; print('step %d: load outside %.1f MPa, pressure inside %.1f MPa; broken cells %d and %d, in both %d' % (i, x, y, (a.d > .9).sum(), (b.d > .9).sum(), ((a.d > .9) & (b.d > .9)).sum()), flush=True)
if __name__ == '__main__':
    q = sys.argv[1:]
    if not q: print(__doc__)
    elif q[0] == 'check': check()
    else: compare(q[0], float(q[1]) if len(q) > 1 else None, float(q[2]) if len(q) > 2 else 25., float(q[3]) if len(q) > 3 else .25)
