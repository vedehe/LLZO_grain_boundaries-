"""
Step 3b. A 50 nm Li-filled flaw on a grain boundary, in the grain structure of step 1b, for a chosen boundary fracture energy.
Differences from the step 2 dendrite model: no fixed "share"; the Li pressure at every point of the crack comes from the squeeze-out balance of flaw_pressure.py
(w dp/ds = 2 sy/sqrt(3) along the crack from its mouth), solved together with the opening w of the lattice; the electrode side is a free surface.
Pressure and opening both scale with sqrt(sy), so one solution gives the Li yield strength needed to break the next element.
usage: crack_from_flaw.py grain_nm structure Gamma_boundary(J/m2) out.npz        ('uniform' as structure = no boundaries, straight flaw: check against theory)
"""
import os, sys, time; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, os.path.join(H_, '..'), os.path.join(H_, '..', 'step1_structure'), os.path.join(H_, '..', 'step2_physics')]
import numpy as np, parameters as P, microstructure as M, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from generalized_model import splu, springs
a = M.A; SREF = 1e6; WMIN = 1e-12
LATTICE = float(os.environ.get('LATTICE', 7.5))     # a coarse lattice is tougher than its elements; found with the 'uniform' test run at LATTICE=1, then divided out
ROT = os.environ.get('ROTATED') == '1'; YB = 1e-12 if not ROT else .51 * a
def rotated(m, seed, psi_ratio):
    """same grains on a lattice turned by 90 degrees (30 for its symmetry): shows how much the lattice itself steers the crack"""
    from scipy.spatial import cKDTree
    c = a * np.sqrt(3) / 2; j, i = np.divmod(np.arange(int(m['W'] / c + 1) * int(m['H'] / a + 1)), int(m['H'] / a + 1)); x = np.c_[j * c, (i + .5 * (j % 2)) * a]; x = x[x[:, 1] <= m['H']]; e = cKDTree(x).query_pairs(1.01 * a, output_type='ndarray'); egb = M.segment_min(x[e].mean(1), m['edges']) <= P.GB_THICK / 2; f = lambda q: np.where(egb, q, 1.); rng = np.random.default_rng(seed + 100)
    return {**m, 'x': x, 'e': e, 'egb': egb, 'gb': M.segment_min(x, m['edges']) <= P.GB_THICK / 2, 'stiff': f(P.E_RATIO), 'psi': P.PSI_T * f(psi_ratio) * rng.uniform(1 - P.PSI_SPREAD, 1 + P.PSI_SPREAD, len(e)), 'H': m['H'], 'top': x[:, 1].max() - .51 * a}
def crosses(p, q, r, s): c = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]; return (c(q - p, r - p) * c(q - p, s - p) < 0) & (c(s - r, p - r) * c(s - r, q - r) < 0)
def flaw_path(m, length):
    """walk up the boundary that meets the Li nearest the middle"""
    E = m['edges']; lo = np.array([e[np.argsort(e[:, 1])] for e in E]); c = [k for k in range(len(E)) if lo[k][0, 1] < 1e-12]; k = min(c, key=lambda k: abs(lo[k][0, 0] - m['W'] / 2)); path = [lo[k][0]]; L = 0
    while L < length:
        s, t = path[-1], lo[k][1]; d = np.hypot(*(t - s)); u = min(1, (length - L) / d); path.append(s + u * (t - s)); L += u * d
        if L < length * (1 - 1e-9): k = max((j for j in range(len(E)) if j != k and np.hypot(*(lo[j][0] - t)) < 1e-12), key=lambda j: (lo[j][1] - lo[j][0])[1] / np.hypot(*(lo[j][1] - lo[j][0])))
    path[0] = path[0] - [0, 1e-10]; return np.array(path)
def run(m, path, stop=250e-9, nmax=200, log=None):
    x, e, n = m['x'], m['e'], len(m['x']); ne = len(e); nv = (x[e[:, 1]] - x[e[:, 0]]) / a; tv = np.c_[-nv[:, 1], nv[:, 0]]; kn, ks = springs(); KN, KS = kn * m['stiff'], ks * m['stiff']; ids = np.tile(np.arange(ne), 4); col = np.r_[2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1]
    G = sp.csr_matrix((np.r_[-nv[:, 0], -nv[:, 1], nv[:, 0], nv[:, 1]], (ids, col)), (ne, 2 * n)); S = sp.csr_matrix((np.r_[-tv[:, 0], -tv[:, 1], tv[:, 0], tv[:, 1]], (ids, col)), (ne, 2 * n)); mid = x[e].mean(1); alive = np.ones(ne, bool)
    for k in range(len(path) - 1): alive &= ~crosses(path[k], path[k + 1], x[e[:, 0]], x[e[:, 1]])
    top = np.where(x[:, 1] > m.get('top', m['H'] - 1e-12))[0]; fix = np.r_[2 * top + 1, 2 * top[len(top) // 2]]; free = np.setdiff1d(np.arange(2 * n), fix); face = a / np.sqrt(3); n0 = (~alive).sum(); order, need, front, pt = [], [], [], []; p = np.full(ne, 1e8); t0 = time.time(); why = 'limit'
    for step in range(nmax):
        bk = np.where(~alive)[0]; own = sp.csr_matrix((np.ones(2 * len(bk)), (np.tile(np.arange(len(bk)), 2), e[bk].T.ravel())), (len(bk), n)); I, J = (own @ own.T).nonzero(); q = I != J; I, J = I[q], J[q]
        # local crack direction from the broken elements around; opening and pressure act normal to it, so the zigzag of the lattice does not matter
        c = mid[bk]; D = c[None] - c[:, None]; W2 = np.hypot(D[..., 0], D[..., 1]) < 2.1 * a; T2 = np.einsum('ij,ijk,ijl->ikl', W2, D, D); tg = np.linalg.eigh(T2)[1][:, :, 1]; nl = np.c_[-tg[:, 1], tg[:, 0]]; cs = (nl * nv[bk]).sum(1); nl *= np.where(cs < 0, -1, 1)[:, None]; cs = abs(cs); r_ = np.arange(len(bk)); B = sp.csr_matrix((np.r_[-nl[:, 0], -nl[:, 1], nl[:, 0], nl[:, 1]], (np.tile(r_, 4), np.r_[2 * e[bk, 0], 2 * e[bk, 0] + 1, 2 * e[bk, 1], 2 * e[bk, 1] + 1])), (len(bk), 2 * n))
        dist = np.maximum(abs(((c[I] - c[J]) * (tg[I] + tg[J] * np.sign((tg[I] * tg[J]).sum(1))[:, None]) / 2).sum(1)), .2 * a); mouth0 = x[e[bk]][:, :, 1].min(1) < YB; shut = np.zeros(len(bk), bool); u = np.zeros(2 * n)
        for outer in range(12):               # faces pressed together carry contact force and block Li
            kn_ = np.where(alive, KN, KN * 1e-7); kn_[bk[shut]] = KN[bk[shut]]; K = (G.T @ sp.diags(kn_) @ G + S.T @ sp.diags(np.where(alive, KS, KS * 1e-7)) @ S).tocsc()[free][:, free]; lu = splu(K.tocsc()); ok = ~shut[I] & ~shut[J]; mouth = np.where(mouth0 & ~shut)[0]
            if not len(mouth): break
            for it in range(200):
                f = B.T @ (p[bk] * face * cs * ~shut); u[free] = lu.solve(f[free]); gap = B @ u; w = np.maximum(gap, WMIN)
                g = sp.csr_matrix(((2 / np.sqrt(3) * SREF * dist * (1 / w[I] + 1 / w[J]) / 2)[ok], (I[ok], J[ok])), (len(bk),) * 2); new = dijkstra(g, indices=mouth, min_only=True); wet = np.isfinite(new); new[~wet] = 0; err = abs(new - p[bk]).max() / new.max(); p[bk] += .4 * (new - p[bk])
                if err < 2e-3: break
            closing = ~shut & (gap < WMIN)
            if not closing.any(): break
            shut |= closing
        if not len(mouth) or (front and x[e[bk[wet]]][:, :, 1].max() < .8 * max(front)): why = 'pinched shut'; break      # Li can no longer flow from the electrode to the crack front
        gn, gs = G @ u, S @ u; r = np.where(alive & (gn > 0), .5 * (KN * gn**2 + KS * gs**2) / (m['psi'] * a / LATTICE), 0); k = int(np.argmax(r)); need.append(SREF / r[k]); order.append(k); fr = x[e[bk[wet]]][:, :, 1].max(); front.append(fr); pt.append(p[bk].max() / np.sqrt(r[k])); alive[k] = False; p[k] = p[bk].max()
        if log and step % 40 == 0: log('%3d: front %.0f nm, Li yield needed %.0f MPa, tip pressure %.0f MPa, %d it, %.0f s' % (step, fr * 1e9, need[-1] / 1e6, pt[-1] / 1e6, it + 1, time.time() - t0))
        if fr > stop: why = 'front'; break
        if (np.minimum(mid[k, 0], m['W'] - mid[k, 0]) < 1.5 * a): why = 'side'; break
    return dict(order=np.array(order), need=np.array(need), front=np.array(front), ptip=np.array(pt), alive=alive, n0=n0, why=why, path=path, secs=time.time() - t0)
if __name__ == '__main__':
    g, s, gam, out = float(sys.argv[1]) * 1e-9, sys.argv[2], float(sys.argv[3]), sys.argv[4]
    if s == 'uniform':
        from flaw_pressure import solve; cK = solve()[3]; L = float(sys.argv[5]) * 1e-9 if len(sys.argv) > 5 else 50e-9; m = M.build(g, 0, 1., 1., 1.); m['psi'][:] = gam; path = np.array([[250.1e-9, -1e-10], [250.1e-9, L]]); o = run(m, path, nmax=14); print('during growth, needed yield x cK^2 x length / Gamma:', np.round(o['need'] * cK**2 * o['front'] / gam, 2)); print('flaw %.0f nm: Li yield needed %.0f MPa; theory Gamma/(cK^2 a) = %.0f MPa; ratio %.2f' % (L * 1e9, o['need'][0] / 1e6, gam / cK**2 / L / 1e6, o['need'][0] * cK**2 * L / gam))
    else:
        m = M.build(g, int(s), psi_ratio=gam / P.PSI_T); m = rotated(m, int(s), gam / P.PSI_T) if ROT else m; o = run(m, flaw_path(m, 50e-9), log=print); print('structure', s, 'rotated lattice' if ROT else '', 'Gamma %.2f: %d broken, stopped by %s, share in boundaries %.2f, first Li yield %.0f MPa, highest %.0f MPa, %.0f s' % (gam, len(o['order']), o['why'], m['egb'][o['order']].mean(), o['need'][0] / 1e6, o['need'].max() / 1e6, o['secs'])); np.savez(out, gamma=gam, **o)
