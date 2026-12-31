"""
Step 5: a phase-field fracture model, used by crack_rule.py as an independent check of the crack rule of through_grains.py.  Needs numba (pip install numba).
Nothing is shared with through_grains.py except the grain structure.  The crack is a narrow band of broken material on a grid; elasticity is solved on the whole grid (Fourier preconditioned conjugate gradients),
and the crack goes where (elastic + fracture) energy falls most.  No list of directions, no factor beta, no sliding drag, no refused patches.

  energy     sum of  g(d) x elastic energy  +  3 Gc / 8 (d / l + l |grad d|^2),    g = (1 - d)^2 + 1e-4,   d may only grow       ("AT1" model: Pham, Amor, Marigo, Maurini 2011)
  boundary   band of half width b with a lower Gc, chosen (`inner`) so that a crack along it costs exactly Gamma although the broken band also reaches into the grain
  load       even tension from all sides.  By superposition this breaks a crack exactly as an even pressure inside it does, which is the load of `through_grains.py check`
  steps      each step breaks a set amount of new area and finds the load that does it
Units: um, MPa, so that 1 J/m2 = 1 MPa um.
"""
import numpy as np, numba as nb, scipy.fft as sf
from functools import lru_cache
KR = 1e-4
@nb.njit(fastmath=True, cache=True)
def stress(u, E, g, lam, mu, h, f, S, want):
    """nodal forces f and mean stress S from displacements u (3, nx, ny, nz) and mean strain E; strain at the middle of each cell.  want: also returns the elastic energy density for g = 1"""
    nx, ny, nz = g.shape; f[:] = 0; S[:] = 0; psi = np.zeros(g.shape) if want else np.zeros((1, 1, 1)); q = .25 / h; s = np.empty((3, 3)); D = np.empty((3, 3))
    for i in range(nx):
        i1 = (i + 1) % nx
        for j in range(ny):
            j1 = (j + 1) % ny
            for k in range(nz):
                k1 = (k + 1) % nz
                for c in range(3):
                    a0, a1, a2, a3 = u[c, i, j, k], u[c, i, j, k1], u[c, i, j1, k], u[c, i, j1, k1]; b0, b1, b2, b3 = u[c, i1, j, k], u[c, i1, j, k1], u[c, i1, j1, k], u[c, i1, j1, k1]
                    D[c, 0] = q * (b0 + b1 + b2 + b3 - a0 - a1 - a2 - a3); D[c, 1] = q * (a2 + a3 + b2 + b3 - a0 - a1 - b0 - b1); D[c, 2] = q * (a1 + a3 + b1 + b3 - a0 - a2 - b0 - b2)
                e0, e1, e2 = D[0, 0] + E[0], D[1, 1] + E[1], D[2, 2] + E[2]; e3, e4, e5 = .5 * (D[1, 2] + D[2, 1]) + E[3], .5 * (D[0, 2] + D[2, 0]) + E[4], .5 * (D[0, 1] + D[1, 0]) + E[5]; tr = lam * (e0 + e1 + e2); G = g[i, j, k]
                if want: psi[i, j, k] = .5 * tr * (e0 + e1 + e2) + mu * (e0 * e0 + e1 * e1 + e2 * e2 + 2 * (e3 * e3 + e4 * e4 + e5 * e5))
                s[0, 0] = G * (tr + 2 * mu * e0); s[1, 1] = G * (tr + 2 * mu * e1); s[2, 2] = G * (tr + 2 * mu * e2); s[1, 2] = s[2, 1] = 2 * G * mu * e3; s[0, 2] = s[2, 0] = 2 * G * mu * e4; s[0, 1] = s[1, 0] = 2 * G * mu * e5
                S[0] += s[0, 0]; S[1] += s[1, 1]; S[2] += s[2, 2]; S[3] += 2 * s[1, 2]; S[4] += 2 * s[0, 2]; S[5] += 2 * s[0, 1]
                for c in range(3):
                    x, y, z = q * s[c, 0], q * s[c, 1], q * s[c, 2]; f[c, i, j, k] += -x - y - z; f[c, i, j, k1] += -x - y + z; f[c, i, j1, k] += -x + y - z; f[c, i, j1, k1] += -x + y + z; f[c, i1, j, k] += x - y - z; f[c, i1, j, k1] += x - y + z; f[c, i1, j1, k] += x + y - z; f[c, i1, j1, k1] += x + y + z
    return psi
@nb.njit(fastmath=True, cache=True)
def damage(d, old, H, Gc, l, h, sweeps, tol):
    """smallest energy over d >= old for elastic energy density H: over-relaxed point by point"""
    nx, ny, nz = d.shape; a = 3 * l / 8 / h**2
    for it in range(sweeps):
        m = 0.
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    c = Gc[i, j, k]; A = 2 * H[i, j, k]; b = 2 * H[i, j, k] - 3 * c / (8 * l)
                    for ii, jj, kk in (((i + 1) % nx, j, k), (i - 1, j, k), (i, (j + 1) % ny, k), (i, j - 1, k), (i, j, (k + 1) % nz), (i, j, k - 1)): w = a * (c + Gc[ii, jj, kk]); A += w; b += w * d[ii, jj, kk]
                    n = d[i, j, k] + 1.5 * (b / A - d[i, j, k]); n = min(max(n, old[i, j, k]), 1.); m = max(m, abs(n - d[i, j, k])); d[i, j, k] = n
        if m < tol: break
    return it
def surface(d, Gc, l, h):
    """fracture energy spent"""
    s = (Gc * d).sum() / l
    for ax in range(3): q = np.roll(d, -1, ax); s += l * ((Gc + np.roll(Gc, -1, ax)) / 2 * (q - d)**2).sum() / h**2
    return 3 / 8 * s * h**3
@lru_cache(None)
def inner(ratio, b_l, n=40):
    """fracture energy inside the band / that of the grain, so that a crack in the middle of the band costs `ratio` times that of the grain.  Band half width b_l in units of l"""
    def cost(r):
        x = (np.arange(4 * n) + .5) / n; c = np.where(x < b_l, r, 1.); w = (c[1:] + c[:-1]) / 2; d = np.maximum(1 - x / 2, 0)**2; h = 1 / n
        for _ in range(6000):
            for s in (0, 1):
                k = np.arange(s, len(x), 2); lo = np.where(k > 0, d[k - 1], 1.); wl = np.where(k > 0, w[k - 1], 2 * c[0]); hi = np.where(k < len(x) - 1, d[np.minimum(k + 1, len(x) - 1)], 0); wh = np.where(k < len(x) - 1, w[np.minimum(k, len(w) - 1)], 0); d[k] = np.maximum(d[k] + 1.9 * ((wl * lo + wh * hi - c[k] * h * h / 2) / (wl + wh) - d[k]), 0)
        return 2 * 3 / 8 * ((c * d).sum() * h + (w * np.diff(d)**2).sum() / h + 2 * c[0] * (1 - d[0])**2 / h)
    if ratio >= 1: return 1.
    lo, hi = 0., 1.; top = cost(1.)
    for _ in range(18):
        m = (lo + hi) / 2
        if cost(m) / top < ratio: lo = m
        else: hi = m
    return (lo + hi) / 2
class PhaseField:
    def __init__(s, shape, h, l, E, nu, Gc, crack, threads=1):
        """Gc: fracture energy of every cell;  crack: cells broken at the start"""
        s.sh, s.h, s.l, s.Gc = shape, h, l, Gc.astype(float); s.lam, s.mu = E * nu / (1 + nu) / (1 - 2 * nu), E / 2 / (1 + nu); s.th = threads; s.d = np.where(crack, 1., 0.); s.u = np.zeros((3, *shape)); s.V = np.prod(shape); damage(s.d, np.where(crack, 1., 0.), np.zeros(shape), s.Gc, l, h, 4000, 1e-5); s.E = np.zeros(6); s.Cm = s.lam * np.pad(np.ones((3, 3)), (0, 3)) + 2 * s.mu * np.diag([1, 1, 1, 2, 2, 2.]); s.Ci = np.linalg.inv(s.Cm); s.psi = None; s.its = 0
        k = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n) for n in shape[:2]], 2 * np.pi * np.fft.rfftfreq(shape[2]), indexing='ij'); c = [np.cos(q / 2) for q in k]; t = [np.sin(q / 2) for q in k]; K = np.stack([2 / h * t[0] * c[1] * c[2], 2 / h * c[0] * t[1] * c[2], 2 / h * c[0] * c[1] * t[2]]); K2 = (K**2).sum(0); ok = K2 > 1e-9 / h**2; K2[~ok] = 1
        s.K, s.K2, s.ok = K, K2, ok; s.r2 = (s.lam + s.mu) / (s.lam + 2 * s.mu)
    def green(s, f):
        F = sf.rfftn(f, axes=(1, 2, 3), workers=s.th); q = (s.K * F).sum(0) / s.K2 * s.r2; F = (F - s.K * q) * (s.ok / (s.mu * s.K2)); return sf.irfftn(F, s.sh, axes=(1, 2, 3), workers=s.th)
    def solve(s, load, tol=1e-3, most=600):
        """displacements for a mean stress `load` (6)"""
        g = (1 - s.d)**2 + KR; f = np.empty_like(s.u); S = np.empty(6)
        def A(u, E): stress(u, E, g, s.lam, s.mu, s.h, f, S, False); return f.copy(), S.copy()
        fu, fE = A(s.u, s.E); r, rE = -fu, load * s.V - fE; z, zE = s.green(r), s.Ci @ rE / s.V; p, pE = z.copy(), zE.copy(); rz = (r * z).sum() + rE @ zE; ref = load @ s.Ci @ load * s.V
        for it in range(most):
            if rz < tol**2 * ref: break
            Au, AE = A(p, pE); a = rz / ((p * Au).sum() + pE @ AE); s.u += a * p; s.E += a * pE; r -= a * Au; rE -= a * AE; z, zE = s.green(r), s.Ci @ rE / s.V; rn = (r * z).sum() + rE @ zE; p = z + rn / rz * p; pE = zE + rn / rz * pE; rz = rn
        s.its += it; s.psi = stress(s.u, s.E, g, s.lam, s.mu, s.h, f, S, True); return it
    def step(s, load, dW, tol=1e-3):
        """breaks dW more fracture energy; returns the load factor needed"""
        it = s.solve(load, tol); W0 = surface(s.d, s.Gc, s.l, s.h); lo, hi = 0., None; x = getattr(s, 'last', None) or .9 * (3 * s.Gc / (16 * s.l) / np.maximum(s.psi, 1e-30))[s.d < .5].min()
        for _ in range(30):
            d = s.d.copy(); damage(d, s.d, x * s.psi, s.Gc, s.l, s.h, 400, 1e-4); W = surface(d, s.Gc, s.l, s.h) - W0
            if abs(W - dW) < .15 * dW: break
            if W > dW: hi = x; x = (lo + hi) / 2 if lo else x * .9
            else: lo = x; x = (lo + hi) / 2 if hi else x * 1.06
            if hi and lo and hi / lo < 1.0005: break
        s.d = d; s.last = x; return np.sqrt(x), W, it
