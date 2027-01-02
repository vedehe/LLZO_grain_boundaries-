"""Would lithium in the open channels crack the closed boundary between them?   A one-way check: the pressure comes from channel_growth.py (local model of a front deep in a pellet), the channels do not change.
Each open channel is a crack held open by its lithium (empty channels carry no pressure).  The energy released by breaking the next piece of closed boundary, or of grain, beside any channel is compared with what it costs.
The channels near the highest pressure are drawn again with patches of 0.1 um.  They are only a few patches wide, which the crack rule of through_grains.py was not set for, so it is set again on a long straight channel, where the answer is known: pi p^2 a / E'.
Left out: channels that widen as the boundary opens (a coupled model), faults larger than a channel, and residual stress.
usage:  channels_crack.py depth(um) current(mA/cm2) structure seconds      LI=indent DIFF=1 for strong Li;  prints one line for results/channels_crack.txt"""
import os, sys; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, os.path.join(H_, '..')]
import numpy as np, channel_growth as C, through_grains as T, net_dendrite as N; from scipy.spatial import cKDTree
def calibrate(d, a, length=2.4e-6):
    """energy that the patch model gives for a long straight channel of half width a / exact value"""
    q = T.lattice(length, d); q = q[(abs(q[:, 1]) < a) & (abs(q[:, 0]) < length / 2)]; n = len(q); x = np.c_[q[:, 0], 0 * q[:, 0], q[:, 1]]; half = n * np.sqrt(3) / 2 * d * d / (np.ptp(q[:, 0]) + d) / 2; c = T.Crack(x, np.tile([0., 1, 0], (n, 1)), np.tile([1., 0, 0], (n, 1)), d); sn = (c.Kc @ (c.G @ np.tile([1e8, 0, 0], n))).reshape(-1, 3); r = c.ratio(sn) * c.cp; side = (abs(c.cx[:, 0]) < .2 * length) & (abs(c.cdir[:, 2]) > .4) & (abs(c.cx[:, 2]) > a) & (abs(c.cn[:, 1]) > .9); return np.median(r[side]) / (np.pi * 1e16 * half / T.EP)
def fine(m, k, radius, d, a):
    """the channels around patch k, drawn again with patches of size d and channels 2a wide; also the coarse patch each one belongs to"""
    X, Nn, F, W = [], [], [], []; near = np.where(np.linalg.norm(m['x'] - m['x'][k], axis=1) < radius)[0]
    for f in np.unique(m['face'][near]):
        i = near[m['face'][near] == f]; n = m['n'][i[0]]; u = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0]); u /= np.linalg.norm(u); v = np.cross(n, u); o = m['x'][i[0]]; g = T.lattice(2 * radius + 1e-6, d); y = o + g[:, :1] * u + g[:, 1:] * v; D, j = cKDTree(m['x'][i]).query(y); q = D < a; y, j = y[q], j[q]
        if X: q = cKDTree(np.concatenate(X)).query(y)[0] > .8 * d; y, j = y[q], j[q]
        X.append(y); Nn.append(np.tile(n, (len(y), 1))); F.append(np.full(len(y), f)); W.append(i[j])
    return map(np.concatenate, (X, Nn, F, W))
def main(z0, i, s, wall):
    S = 45e-6; B, D = 12e-6, 20e-6; m = C.structure(s, L=15e-6, H=D); d, A = m['d'], m['area']; o = C.run(m, i * 10, wall=wall, pellet=dict(width=S, thick=B + D + 18e-6, below=B, R=15e-4 + max(z0 * 1e-6 - B, 0) / C.KAPPA)); t, act, th, p_, _ = o['snaps'][-1]; p = np.zeros(len(m['x'])); p[act] = p_; old = N.structure; N.structure = lambda *a, **k: dict(polys=m['polys'], seeds=np.zeros((1, 3)))
    try: g = T.Grains(s, 2.65, L=15e-6, H=D)
    finally: N.structure = old
    e, a = .1e-6, .17e-6; fac = calibrate(e, a); k = int(np.argmax(p)); x, n, face, own = fine(m, k, 1.9e-6, e, a); q = p[own]; u = np.cross(n, [0, 0, 1.]); u = np.where(np.linalg.norm(u, axis=1)[:, None] < .1, np.cross(n, [1., 0, 0]), u); u /= np.linalg.norm(u, axis=1)[:, None]; c = T.Crack(x, n, u, e, g, face, box=np.array([15e-6, 15e-6, D])); w = np.zeros(3 * len(x)); w[::3] = q; sn = (c.Kc @ (c.G @ w)).reshape(-1, 3); r = c.ratio(sn) / fac; core = np.linalg.norm(c.cx - m['x'][k], axis=1) < 1.3e-6; v = r[core & (c.cf >= 0)]; best = [v.max(), r[core & (c.cf < 0)].max(), len(x), int((q > 0).sum()), np.quantile(v[v > 0], .9)]
    h = o['hist']; print('%g %g %d %s  front %.1f um, pressure %.0f MPa (highest so far %.0f);  released / needed: closed boundary of 2.65 J/m2 %.2f (upper tenth of places %.2f), grain %.2f;  cracks at %.0f MPa;  %d patches, %d with Li; strip factor %.2f; %s' % (z0, i, s, N.LI + '+D%g' % N.DIFF, h[-1, 1] * 1e6, p.max() / 1e6, h[:, 3].max() / 1e6, best[0], best[4], best[1], p.max() / 1e6 / np.sqrt(max(best[:2])), best[2], best[3], fac, o['why']), flush=True)
if __name__ == '__main__': main(float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else print(__doc__)
