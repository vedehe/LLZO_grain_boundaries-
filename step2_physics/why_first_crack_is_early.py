"""
Why does the first crack come at 1.1 h in step 2b, and at 3.7 to 4.8 h in Barai et al. 2020 [B20]?
Step 2b pushes the LLZO up as a sharp step at the edge of every boundary: one lattice element takes the whole step, so the time depends on the mesh.
Step 2a (Localized Model) shows that the LLZO surface under the extra Li is a smooth bump.  Here the push has that shape, with the same height (share F_V).
usage: python why_first_crack_is_early.py      (about 2 minutes)
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..'), os.path.join(H, '..', 'step1_structure')]
import numpy as np, parameters as P, microstructure as M, localized_model as L; from scipy.special import erf; from scipy.optimize import least_squares
SRC = open(os.path.join(H, 'generalized_model.py')).read().split("if __name__ == '__main__'")[0]
for q in ('h', 'hr'): old = 'fv * (%s - (%s * ab)' % (q, q); assert old in SRC; SRC = SRC.replace(old, 'fv * (PUSH(%s) - (%s * ab)' % (q, q))
def bump(sy, extra=.03):
    """shape of the LLZO surface over a 10 nm boundary with `extra` nm more Li: width s (nm) of a 10 nm step smeared by a Gaussian"""
    m = L.Mech(sy, P.E_RATIO); eig = np.zeros((len(m.el), 4)); eig[m.li & (m.c[:, 1] > L.HLI - L.h) & (abs(m.c[:, 0] - L.W / 2) < 5), 1] = extra; m.solve(eig, 6); y = m.u[2 * m.g[L.HLI] + 1]; x = np.arange(len(y)) * L.h - L.W / 2; y = (y - y[0]) / (y[len(y) // 2] - y[0])
    f = lambda s: (erf((x + 5) / s / 2**.5) - erf((x - 5) / s / 2**.5)); return least_squares(lambda s: (f(s[0]) - f(s[0])[0]) / (f(s[0]).max() - f(s[0])[0]) - y, [4.], bounds=(.5, 15)).x[0], np.interp([5, 10, 15], x, y)
def first(width, a=5e-9, grain=197e-9, seed=0, sy=.7e6):
    """time of the first crack (h).  width 0: sharp step as in step 2b.  Otherwise the bump, scaled so that its height over a single boundary is still the share F_V"""
    k = a / 5e-9; keep = M.A, M.NX, M.NY; M.A, M.NX, M.NY = a, int(100 / k) + 1, int(round(101 / k)) + 1; ns = dict(__name__='v', __file__=os.path.join(H, 'generalized_model.py')); exec(compile(SRC, 'v', 'exec'), ns)
    try:
        m = M.build(grain, seed); bx = m['x'][m['x'][:, 1] < 1e-12, 0]
        if width: K = np.exp(-((bx[:, None] - bx[None]) / width / 1e-9)**2 / 2); K /= K.sum(1)[:, None]; peak = erf(5 / width / 2**.5)
        ns['PUSH'] = (lambda h: h) if not width else (lambda h: h.min() + K @ (h - h.min()) / peak); o = ns['run'](m, sy, max_events=1); return o['hist'][0][0] / 3600
    finally: M.A, M.NX, M.NY = keep
if __name__ == '__main__':
    W = {}
    for sy in (.7e6, 100e6): W[sy], v = bump(sy); print('Li yield %5.1f MPa: bump smeared by %.1f nm; height 5, 10, 15 nm from the middle: %s of the peak' % (sy / 1e6, W[sy], np.round(v, 2)), flush=True)
    rows = []
    for sy, paper in ((.7e6, '3.7 to 4.8'), (100e6, '0.4 (Fig. 8), 1.6 (Fig. 6b)')):
        for a in (10e-9, 5e-9, 2.5e-9): r = (first(0, a, sy=sy), first(W[sy], a, sy=sy)); rows.append((sy, a) + r); print('Li yield %5.1f MPa, mesh %4.1f nm: sharp step %.2f h, smooth bump %.2f h, paper %s h' % (sy / 1e6, a * 1e9, *r, paper), flush=True)
    more = [(g, s, first(0, 5e-9, g, s), first(W[.7e6], 5e-9, g, s)) for g in (50e-9, 88e-9, 120e-9, 197e-9) for s in range(4)]
    for g in (50e-9, 88e-9, 120e-9, 197e-9): q = np.array([r[2:] for r in more if r[0] == g]); print('grains %3.0f nm, 4 structures: sharp step %.2f h, smooth bump %.2f h (%.2f to %.2f)' % (g * 1e9, *q.mean(0), q[:, 1].min(), q[:, 1].max()), flush=True)
    np.savez(os.path.join(H, '..', 'results', 'first_crack_time.npz'), rows=np.array(rows), more=np.array(more), widths=np.array([W[.7e6], W[100e6]]))
