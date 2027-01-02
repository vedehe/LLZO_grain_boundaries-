"""
Step 2b. Generalized Model of Barai et al. 2020: Li deposition, cracking and dendrite growth through the 500 nm grain structure of step 1b.
Each event loop:
  Eq. 1, 2, 3   ion potential in the lattice; Butler-Volmer current on the Li electrode and on every Li-filled crack face; total current held at I_APP
  Faraday       deposit height h = V_Li/F * integral(i dt) at the electrode, and thickness inside cracks
  distortion    the part that deforms LLZO after Li has flowed: f_v * h at the interface, f_h * thickness in cracks (Localized Model)
  Eq. 5         force balance of the spring network, plane-strain stiffness of LLZO, softer in boundaries
  Eq. 6         energy psi = f.du/2 of each element per lattice spacing; above its own threshold and in tension it breaks for good
  growth        broken elements joined to the electrode fill with Li and start to plate
Do not use the crack TIME of this model: without a flaw the pull on the LLZO is thousands of times too small (crack_without_flaw.py), and the time follows from the share F_V picked below.  Times that start from a flaw: step5_3d/large_flaw.py.
Time to the next break is solved exactly (fields are linear in time between breaks), so there is no time-step error.
"""
import os, sys, time; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H_, '..'), os.path.join(H_, '..', 'step1_structure')]
import numpy as np, parameters as P, microstructure as M, scipy.sparse as sp
from scipy.sparse.linalg import splu as _splu
from scipy.sparse.csgraph import connected_components
f = P.F / (P.R * P.T); a = M.A
F_V = {.7e6: .0094, 100e6: .084}                                                    # vertical fraction at boundary stiffness 0.85: localized_model.py (paper Fig. 5e: about 0.009 and 0.077)
F_H = {.7e6: .25, 100e6: .41}                                                       # horizontal fraction: read from Fig. 9e of the paper
def splu(A): return _splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
def springs():
    """normal and shear stiffness of a triangular lattice with the plane-strain moduli of LLZO"""
    mu = P.E_LLZO / 2 / (1 + P.NU_LLZO); lam = 2 * mu * P.NU_LLZO / (1 - 2 * P.NU_LLZO); return 2 * (mu + lam) / np.sqrt(3), 2 * (mu - lam) / np.sqrt(3)
def run(m, sy=.7e6, dmu_gb=0., i_app=P.I_APP, fv=None, fh=None, max_events=4000, log=None, tmax=1e7):
    fv = F_V[sy] if fv is None else fv; fh = F_H[sy] if fh is None else fh; x, e, n = m['x'], m['e'], len(m['x']); d = x[e[:, 1]] - x[e[:, 0]]; nv = d / a; tv = np.c_[-nv[:, 1], nv[:, 0]]; kn, ks = springs(); KN, KS = kn * m['stiff'], ks * m['stiff']
    bot, top = np.where(x[:, 1] < 1e-12)[0], np.where(x[:, 1] > m['H'] - 1e-12)[0]; ab = np.full(len(bot), a); ab[[np.argmin(x[bot, 0]), np.argmax(x[bot, 0])]] = a / 2; g = m['kappa'] / np.sqrt(3); face = a / np.sqrt(3)
    i0n = np.where(m['gb'], P.I0_GB, P.I0_BULK); dmu = np.where(m['gb'], dmu_gb, 0.); alive = np.ones(len(e), bool); li = np.zeros(len(e), bool); theta = np.zeros(len(e)); h = np.zeros(len(bot)); t = 0.; phi = np.zeros(n); V = .04
    G = sp.csr_matrix((np.r_[-nv[:, 0], -nv[:, 1], nv[:, 0], nv[:, 1]], (np.tile(np.arange(len(e)), 4), np.r_[2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1])), (len(e), 2 * n)); S = sp.csr_matrix((np.r_[-tv[:, 0], -tv[:, 1], tv[:, 0], tv[:, 1]], (np.tile(np.arange(len(e)), 4), np.r_[2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1])), (len(e), 2 * n))
    D = sp.csr_matrix((np.r_[-np.ones(len(e)), np.ones(len(e))], (np.tile(np.arange(len(e)), 2), np.r_[e[:, 0], e[:, 1]])), (len(e), n)); side = x[bot, 0].argsort(); fix = np.r_[2 * bot + 1, 2 * bot[side[len(side) // 2]]]; free = np.setdiff1d(np.arange(2 * n), fix); hist = []; order = []; short = False
    def ions():
        """galvanostatic Newton solve; returns the deposition current of the electrode nodes and of each Li-filled element"""
        nonlocal phi, V
        ge = np.where(alive, g, g * 1e-7); L = (D.T @ sp.diags(ge) @ D).tocsr(); area = np.zeros(n); area[bot] += ab; np.add.at(area, e[li].ravel(), face); s0 = i0n * np.exp(.5 * dmu / (P.R * P.T)); q = np.zeros(n); wt = np.zeros(len(top)); wt[:] = a; wt[[np.argmin(x[top, 0]), np.argmax(x[top, 0])]] = a / 2; q[top] = i_app * wt * m['W'] / wt.sum()
        for _ in range(50):
            E = -phi + dmu / P.F; dep = -s0 * (np.exp(.5 * f * E) - np.exp(-.5 * f * E)); dd = s0 * .5 * f * (np.exp(.5 * f * E) + np.exp(-.5 * f * E)); r = L @ phi + area * dep - q; dphi = splu((L + sp.diags(area * dd)).tocsc()).solve(-r); phi = phi + np.clip(dphi, -.2, .2)
            if abs(dphi).max() < 1e-9: break
        E = -phi + dmu / P.F; dep = -s0 * (np.exp(.5 * f * E) - np.exp(-.5 * f * E)); return dep[bot], dep[e].sum(1), (dep * area).sum() / m['W'], phi[top].mean()
    contact = np.zeros(len(e), bool); lu = None; rate = P.V_LI / P.F; t0 = time.time(); new = True; ustar = None
    def solve(bc, th):
        rhs = G.T @ (KN * np.where(contact, th, 0.)); u = np.zeros(2 * n); u[2 * bot + 1] = bc; u[free] = lu.solve(rhs[free] - Kfc @ u[fix]); return u
    for ev in range(max_events):
        ib, ic, tot, V = ions(); hr = rate * ib; tr = rate * np.where(li, ic, 0.)
        # thickness needed before the Li inside a new crack touches both faces is included through `contact`
        for _ in range(25):
            K = (G.T @ sp.diags(np.where(alive | contact, KN, KN * 1e-7)) @ G + S.T @ sp.diags(np.where(alive, KS, KS * 1e-7)) @ S).tocsr(); lu = splu(K[free][:, free].tocsc()); Kfc = K[free][:, fix]
            u = solve(fv * (h - (h * ab).sum() / ab.sum()), fh * theta); v = solve(fv * (hr - (hr * ab).sum() / ab.sum()), fh * tr); gap = G @ u; ok = np.where(contact, gap - fh * theta <= 1e-16, gap < fh * theta - 1e-16) & li & ~alive
            if (ok == contact).all(): break
            contact = ok
        g0, g1, s0_, s1_ = G @ u, G @ v, S @ u, S @ v; A2 = KN * g1**2 + KS * s1_**2; B = KN * g0 * g1 + KS * s0_ * s1_; C = KN * g0**2 + KS * s0_**2 - 2 * m['psi'] * a
        disc = np.sqrt(np.maximum(B * B - A2 * C, 0)); dt = np.where(C >= 0, 0., (-B + disc) / np.maximum(A2, 1e-300)); dt = np.maximum(dt, np.where(g1 > 0, -g0 / np.where(g1 > 0, g1, 1), np.where(g0 > 0, 0, np.inf))); dt[(g1 <= 0) & (g0 + g1 * np.where(np.isfinite(dt), dt, 0) <= 0)] = np.inf; dt[~alive] = np.inf
        dg = np.where(li & ~contact & ~alive & (fh * tr - g1 > 0), (g0 - fh * theta) / np.where(fh * tr - g1 > 0, fh * tr - g1, 1), np.inf); dg = np.maximum(dg, 0); k = int(np.argmin(dt)); step = dt[k]; touch = dg.min() < step
        if touch: step = dg.min() + 1e-6
        if not np.isfinite(step) or t + step > tmax: break
        t += step; h += hr * step; theta += tr * step; tip = x[e[li]][:, :, 1].max() if li.any() else 0.
        hist.append((t, tip, len(order), m['egb'][order].mean() if order else np.nan, V, li.sum(), ib.max(), (h * ab).sum() / ab.sum()))
        if touch: contact = contact | (dg <= dg.min() * (1 + 1e-9)); continue
        alive[k] = False; order.append(k)
        # Li reaches every broken element joined to the electrode: neighbouring broken elements share a node
        bk = np.where(~alive)[0]; lab = connected_components(sp.csr_matrix((np.ones(len(bk)), (e[bk, 0], e[bk, 1])), (n, n)), directed=False)[1]; li = np.zeros(len(e), bool); li[bk] = np.isin(lab[e[bk, 0]], lab[bot]) if len(bk) else False
        if log and len(order) % 40 == 0: log('%4d broken, %.2f h, Li front %.0f nm, %.0f %% in boundaries, %.0f s' % (len(order), t / 3600, tip * 1e9, 100 * m['egb'][order].mean(), time.time() - t0))
        if li.any() and np.isin(e[li].ravel(), top).any(): short = True; hist.append((t, m['H'], len(order), m['egb'][order].mean(), V, li.sum(), ib.max(), (h * ab).sum() / ab.sum())); break
    return dict(hist=np.array(hist), order=np.array(order), li=li, alive=alive, u=u, psi=(.5 * (KN * (G @ u)**2 + KS * (S @ u)**2) / a / P.PSI_T), short=short, t_first=hist[[q[2] for q in hist].index(0)][0] if hist else np.nan, focus=ib.max(), secs=time.time() - t0)
def patch_test():
    """stretch the lattice by hand and compare its energy with LLZO"""
    m = M.build(197e-9, 0, 1., 1., 1.); x, e = m['x'], m['e']; mu = P.E_LLZO / 2 / (1 + P.NU_LLZO); lam = 2 * mu * P.NU_LLZO / (1 - 2 * P.NU_LLZO); nv = (x[e[:, 1]] - x[e[:, 0]]) / a; kn, ks = springs(); r = []
    for ex, ey in ((1e-3, 0), (0, 1e-3), (1e-3, -1e-3)): du = nv * [ex, ey] * a; dn = (du * nv).sum(1); ds = du[:, 1] * nv[:, 0] - du[:, 0] * nv[:, 1]; r.append(.5 * (kn * dn**2 + ks * ds**2).mean() * 3 / (a * a * np.sqrt(3) / 2) / (lam / 2 * (ex + ey)**2 + mu * (ex**2 + ey**2)))
    return r
if __name__ == '__main__':
    print('lattice/LLZO elastic energy (should be 1):', np.round(patch_test(), 3)); m = M.build(float(sys.argv[1]) * 1e-9 if len(sys.argv) > 1 else 88e-9, int(sys.argv[2]) if len(sys.argv) > 2 else 0); sy = float(sys.argv[3]) * 1e6 if len(sys.argv) > 3 else .7e6; o = run(m, sy, log=print)
    print('first element breaks at %.2f h; short circuit %s at %.2f h; %.0f %% of broken elements in boundaries; first focusing %.2f; %.0f s' % (o['hist'][0, 0] / 3600, o['short'], o['hist'][-1, 0] / 3600, 100 * m['egb'][o['order']].mean(), o['hist'][0, 6], o['secs']))
    np.savez(sys.argv[4] if len(sys.argv) > 4 else 'run.npz', **o)
