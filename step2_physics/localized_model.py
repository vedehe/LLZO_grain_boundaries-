"""
Step 2a. Localized Model of Barai et al. 2020: 50 nm of Li metal under 50 nm of LLZO with one 10 nm grain boundary (Fig. 4b, Fig. 5a).
Equations   [1] div(kappa grad phi) = 0 in LLZO      [2] Butler-Volmer with stress      [3] i0 ~ (Li concentration)^0.5
            [4] stress-induced electrochemical potential      [5] div(stress) = 0, Li elastic-plastic: yield = s0 + H ep^m
Finite elements: bilinear squares of 1 nm with B-bar, plane strain, own numpy code (no FEniCSx needed).
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, parameters as P, scipy.sparse as sp
from scipy.sparse.linalg import splu, spsolve
W, HLI, HSE, h = 50, 50, 50, 1.                     # nm
class Mech:
    def __init__(s, sy=P.YIELD_LI, e_ratio=P.E_RATIO, w=W):
        nx, ny = int(w / h), int((HLI + HSE) / h); s.nx, s.ny = nx, ny; g = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1); s.g = g; s.X = np.stack(np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h), -1).reshape(-1, 2)
        s.el = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4); c = s.X[s.el].mean(1); s.c = c; s.li = c[:, 1] < HLI; s.gb = ~s.li & (abs(c[:, 0] - w / 2) < 5)
        E = np.where(s.li, P.E_LI, P.E_LLZO * np.where(s.gb, e_ratio, 1)); nu = np.where(s.li, P.NU_LI, P.NU_LLZO); s.G = E / (2 * (1 + nu)); s.K = E / (3 * (1 - 2 * nu)); s.sy = sy
        q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]); B = []
        for a, b in q / np.sqrt(3):
            dN = np.array([[qx * (1 + qy * b), qy * (1 + qx * a)] for qx, qy in q]) / 4 * 2 / h; M = np.zeros((4, 8)); M[0, ::2] = dN[:, 0]; M[1, 1::2] = dN[:, 1]; M[3, ::2] = dN[:, 1]; M[3, 1::2] = dN[:, 0]; B.append(M)      # xx yy zz xy(gamma)
        B = np.array(B); vol = B[:, :3].sum(1); B[:, :3] += ((vol.mean(0) - vol) / 3)[:, None]; s.B = B; s.dof = np.stack([2 * s.el, 2 * s.el + 1], -1).reshape(-1, 8); n = len(s.X) * 2; s.n = n
        s.I = np.repeat(s.dof, 8, 1).ravel(); s.J = np.tile(s.dof, (1, 8)).ravel(); fix = np.r_[2 * g[:, 0], 2 * g[:, -1], 2 * g[0] + 1, 2 * g[-1] + 1]; s.free = np.setdiff1d(np.arange(n), fix); m = len(s.el); s.ep = np.zeros((m, 4)); s.epl = np.zeros((m, 4, 4)); s.u = np.zeros(n); s.eig = np.zeros((m, 4))
    def stress(s, u):
        """radial return; strain (xx yy zz gxy); eig = growth strain of newly deposited Li"""
        e = np.einsum('qij,ej->eqi', s.B, u[s.dof]) - s.eig[:, None] - s.epl; tr = e[..., :3].sum(-1); dev = e * [1, 1, 1, .5]; dev[..., :3] -= tr[..., None] / 3; G = s.G[:, None]; sd = 2 * G[..., None] * dev
        nrm = np.sqrt((sd[..., :3]**2).sum(-1) + 2 * sd[..., 3]**2) + 1e-30; seq = np.sqrt(1.5) * nrm; Y = lambda p: s.sy + P.H_LI * np.maximum(p, 0)**P.M_LI; f = seq - Y(s.ep); pl = (f > 0) & s.li[:, None]
        lo, hi = np.zeros_like(seq), np.where(pl, seq / (3 * G), 0)
        for _ in range(45): md = (lo + hi) / 2; r = seq - 3 * G * md - Y(s.ep + md); lo = np.where(r > 0, md, lo); hi = np.where(r > 0, hi, md)
        dp = np.where(pl, (lo + hi) / 2, 0); nn = sd / nrm[..., None]; fac = 1 - 3 * G * dp / seq; S = sd * fac[..., None]; p = s.K[:, None] * tr; sig = S.copy(); sig[..., :3] += p[..., None]
        Hp = np.where(pl, P.H_LI * P.M_LI * np.maximum(s.ep + dp, 1e-12)**(P.M_LI - 1), 0); a = 2 * G * fac; b = np.where(pl, 2 * G * (1 / (1 + Hp / (3 * G)) - (1 - fac)), 0); D = np.zeros(seq.shape + (4, 4)); one = np.array([1, 1, 1, 0.]); I = np.diag([1, 1, 1, .5]) - np.outer(one, one) / 3
        D = s.K[:, None, None, None] * np.outer(one, one) + a[..., None, None] * I - b[..., None, None] * nn[..., :, None] * nn[..., None, :]
        return sig, D, dp, nn
    def solve(s, eig, steps=6):
        """add growth strain eig (element, 4) in small steps and find equilibrium"""
        w = h * h / 4
        for _ in range(steps):
            s.eig = s.eig + eig / steps
            force = lambda u: (lambda q: (np.bincount(s.dof.ravel(), (np.einsum('qij,eqi->ej', s.B, q[0], optimize=True) * w).ravel(), s.n)[s.free], q))(s.stress(u)); r, (sig, D, dp, nn) = force(s.u)
            for it in range(60):
                ref = abs(sig).max() * h + 1e-30
                if abs(r).max() < 1e-6 * ref: break
                K = sp.csr_matrix((np.einsum('qij,eqik,qkl->ejl', s.B, D, s.B, optimize=True).ravel() * w, (s.I, s.J)), (s.n, s.n))[s.free][:, s.free]; du = spsolve(K.tocsc(), -r); u0, r0, t = s.u.copy(), np.linalg.norm(r), 1.
                for _ in range(8):                                                 # line search
                    s.u = u0.copy(); s.u[s.free] += t * du; r, (sig, D, dp, nn) = force(s.u)
                    if np.linalg.norm(r) < (1 - 1e-4 * t) * r0: break
                    t /= 2
            s.ep = s.ep + dp; s.epl = s.epl + np.sqrt(1.5) * dp[..., None] * nn * [1, 1, 1, 2]; s.sig = s.stress(s.u)[0]; s.res = abs(r).max() / ref
        return s
    def interface(s):
        """element-averaged stresses (Pa, tension positive) in the Li row below and the LLZO row above the interface"""
        k = int(HLI / h); g = s.sig.mean(1).reshape(s.ny, s.nx, 4); return g[k - 1], g[k]
def delta_mu(li, se):
    """Eq. 4 with n = y.  p is positive in compression.  Read with the deviatoric stress also positive in compression it reduces to V_Li * p_Li;
    read with tension positive it reduces to V_Li * p_LLZO.  Both are returned."""
    p = lambda s: -s[:, :3].sum(1) / 3; dev = lambda s: s[:, 1] + p(s); a, b = p(li), p(se); return P.V_LI / 2 * ((dev(li) - dev(se)) + a + b), P.V_LI / 2 * (-(dev(li) - dev(se)) + a + b)
def current(dmu=None, conc=True, k_ratio=P.K_RATIO, app=P.I_APP, w=W, gbw=10):
    """Eqs. 1 to 3: ion current into the Li along the interface (A/m2) at a given mean current.  LLZO only; Li metal is an equipotential"""
    nx, ny = int(w / h), int(HSE / h); x = (np.arange(nx) + .5) * h; gb = abs(x - w / 2) < gbw / 2; k = P.K_BULK * np.where(gb, k_ratio, 1); i0 = np.where(gb & conc, P.I0_GB, P.I0_BULK); dmu = np.zeros(nx) if dmu is None else dmu; f = P.F / (P.R * P.T)
    g = np.arange(nx * ny).reshape(ny, nx); kx = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1]); I, J, V = [], [], []                  # finite volumes: cell centres, conductances per depth (S/m)
    for a, b, c in ((g[:, :-1], g[:, 1:], np.tile(kx, (ny, 1))), (g[:-1], g[1:], np.tile(k, (ny - 1, 1)))): a, b, c = a.ravel(), b.ravel(), c.ravel(); I += [a, b, a, b]; J += [a, b, b, a]; V += [c, c, -c, -c]
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (nx * ny,) * 2).tolil(); L = sp.csr_matrix(A); hm = h * 1e-9; phi = np.zeros(nx * ny); q = np.zeros(nx * ny); q[g[-1]] = app * hm * k / k.mean()      # current enters at the top; phi_Li = 0
    dep = lambda pe: -i0 * np.exp(.5 * dmu / (P.R * P.T)) * (np.exp(P.ALPHA_A * f * (-pe + dmu / P.F)) - np.exp(-P.ALPHA_C * f * (-pe + dmu / P.F)))       # deposition current, Eq. 2
    rs = hm / 2 / k                                                                                                               # half cell between centre and interface
    ps = np.zeros(nx)
    for _ in range(60):
        i = dep(ps); d = (dep(ps + 1e-7) - i) / 1e-7; F1 = (phi[g[0]] - ps) / rs - i; Jp = -1 / rs - d                            # eliminate the surface potential
        R = L @ phi - q; R[g[0]] += hm * (phi[g[0]] - ps) / rs; geff = hm / rs * (1 + 1 / rs / Jp); M = L + sp.csr_matrix((geff, (g[0], g[0])), L.shape); rhs = -R; rhs[g[0]] += -hm / rs * F1 / Jp * 1.; dphi = spsolve(M.tocsc(), rhs); dps = -(F1 + dphi[g[0]] / rs) / Jp; phi += dphi; ps += dps
        if abs(dps).max() < 1e-12: break
    return x, dep(ps), ps
def protrusion(sy, e_ratio, heights=(.003, .01, .03, .06, .1, .2, .4)):
    """extra Li of height h (nm) on the boundary only (Fig. 5): share of it that LLZO takes up, and the largest tension along x in LLZO (Pa)"""
    m = Mech(sy, e_ratio); eig = np.zeros((len(m.el), 4)); row = m.li & (m.c[:, 1] > HLI - h) & (abs(m.c[:, 0] - W / 2) < 5); last = 0; out = []
    for hd in heights: eig[row, 1] = (hd - last) / h; last = hd; m.solve(eig, 4); uy = m.u[2 * m.g[HLI] + 1]; out.append((hd, (uy[W // 2] - uy[0]) / hd, m.sig[~m.li][:, :, 0].max(), m.res))
    return np.array(out)
def uniform_deposit(sy, hd=.5):
    """the same Li height everywhere: stress potential of Eq. 4 in both sign readings (J/mol)"""
    m = Mech(sy); eig = np.zeros((len(m.el), 4)); eig[m.li & (m.c[:, 1] > HLI - h), 1] = hd; m.solve(eig); return delta_mu(*m.interface())
if __name__ == '__main__':
    import multiprocessing as mp, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    x, i, _ = current(); print('boundary current / mean current from Li concentration: %.3f (paper Fig. 4c: about 1.24); mean %.6f' % (i.max(), i.mean()))
    for d, n in zip(uniform_deposit(.7e6), ('V p_Li', 'V p_LLZO')): print('stress effect alone, Eq. 4 read as %s: %.3f (paper about 1.38)' % (n, current(d, False)[1].max()))
    cases = [(.7e6, .85), (.7e6, .1), (100e6, .85), (100e6, .1)]; R = mp.Pool(2).starmap(protrusion, cases); paper = [.009, .03, .077, .28]
    for c, r, p in zip(cases, R, paper): print('yield %.1f MPa, boundary stiffness %.2f: share %s  paper about %.3f; LLZO tension %s MPa' % (c[0] / 1e6, c[1], np.round(r[:, 1], 4), p, np.round(r[:, 2] / 1e6, 1)))
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'localized_results.npz'), x=x, i=i, R=np.array(R), cases=np.array(cases), paper=paper)
