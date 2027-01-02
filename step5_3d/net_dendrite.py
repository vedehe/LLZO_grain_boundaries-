"""
Step 5. Li spreading through the grain boundaries of a three-dimensional LLZO: branching and net-like, as seen by Wang et al., J. Power Sources 487, 229421 (2021) [W21].
Same physics as step 4 (plating slowed by pressure, creeping Li, Li conserved, cracks that open elastically and break), now on real boundary PLANES in 3D.

  grains        3D Voronoi grains, about 6 um ([W21]: 5 to 10 um); every flat boundary is covered with small patches that can crack
  elasticity    each open patch is an opened crack element in elastic LLZO; its stress field is the exact 3D solution (displacement discontinuity method)
  fracture      a patch next to the Li-filled crack opens when the tension on it reaches K^2 = Gamma E', with its own Gamma
  Gamma         mean value, with a spread from boundary to boundary and from place to place inside a boundary.  This spread is an ASSUMPTION: nobody has measured it
  Li            sticks and creeps between the faces (LePage 2019), fills new patches from its neighbours, flows back to the electrode
  current       potential solved on a 3D grid; conductivity 0.028 S/m [W21]; plating law and exchange current of [B20]
Not included: cracks through grains (Li stays in boundaries), the free surface at the electrode, pores.
usage: net_dendrite.py Gamma spread voltage(mV) seed out.npz [plane]        plane: one single flat boundary, finely resolved
"""
import os, sys, time; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H_, d) for d in ('..', '../step1_structure', '../step2_physics', '../step3_flaw', '../step4_growth')]
import numpy as np, parameters as P, run_end, scipy.sparse as sp; from scipy.spatial import Voronoi, cKDTree; from scipy.sparse.linalg import cg
EP = P.E_LLZO / (1 - P.NU_LLZO**2); MU = P.E_LLZO / 2 / (1 + P.NU_LLZO); LAM = 2 * MU * P.NU_LLZO / (1 - 2 * P.NU_LLZO); VF = P.V_LI / P.F; fRT = P.F / (P.R * P.T); KAPPA = .028; M_CREEP = 6.6; A_CREEP = .01; WMIN = float(os.environ.get('WMIN', .3)) * 1e-9; BETA = lambda d: np.interp(d, [.35e-6, .5e-6, .7e-6], [2.41, 2.67, 3.08])   # K^2 = BETA (stress of the next patch)^2 d, so that a growing half disc needs the pressure of theory (was 5.0 until 29 Dec 2026: cracks broke at 0.72 of it)
def kernel(x, m, y, n, d):
    """normal stress on planes m at x, from unit opening volume (opening x area) on planes n at y"""
    nu = P.NU_LLZO; r = x[:, None] - y[None]; R2 = np.maximum((r**2).sum(-1), (.9 * d)**2); R3 = R2**-1.5; R5 = R3 / R2; R7 = R5 / R2; s = np.einsum('ijk,jk->ij', r, n); q = np.einsum('ijk,ik->ij', r, m); g = m @ n.T; al = 1 / (16 * np.pi * MU * (1 - nu)); c = 2 - 4 * nu
    dm = -al * (-LAM * c * (R3 - 3 * q * q * R5) + 2 * MU * (-c * (g * g * R3 - 3 * g * s * q * R5) + R3 - 3 * q * q * R5 - 3 * (s * s * R5 + 2 * q * s * g * R5 - 5 * q * q * s * s * R7))); dv = -al * 2 * MU * (-c * (R3 - 3 * s * s * R5)); return LAM * dv + 2 * MU * dm
def axes(n):
    """normal and two in-plane directions of every patch: (N, 3, 3)"""
    a = np.where(abs(n[:, 2:3]) < .9, [[0, 0, 1.]], [[1., 0, 0]]); t = np.cross(n, a); t /= np.linalg.norm(t, axis=1)[:, None]; return np.stack([n, t, np.cross(n, t)], 1)
def kernel3(x, m, y, n, d):
    """tractions (normal, two shears) at x on planes m, from unit opening and unit sliding volumes at y on planes n: matrix (3 len(x), 3 len(y)), exact 3D solution"""
    nu = P.NU_LLZO; al = 1 / (16 * np.pi * MU * (1 - nu)); E, F = axes(m), axes(n); out = np.empty((len(x), 3, len(y), 3)); r = x[:, None] - y[None]; R2 = np.maximum((r**2).sum(-1), (.9 * d)**2); R3 = R2**-1.5; R5 = R3 / R2; R7 = R5 / R2; I3 = np.eye(3)
    for c in range(3):
        b = F[:, c]; M = LAM * (c == 0) * I3 + MU * (b[:, :, None] * n[:, None] + n[:, :, None] * b[:, None]); q = np.einsum('jab,ijb->ija', M, r); s = np.einsum('ija,ija->ij', q, r); tr = np.einsum('jaa->j', M); A = 3 - 4 * nu
        # gradient of the displacement, contracted below with the plane normal and the measuring direction
        rm = np.einsum('ijk,ik->ij', r, m); qm = np.einsum('ijk,ik->ij', q, m); div = A * (3 * s * R5 - tr * R3) + (tr * R3 - 3 * s * R5) + tr * (3 * R3 - 3 * R2 * R5) - 3 * (3 * s * R5 + 2 * s * R5 - 5 * R2 * s * R7)
        for k in range(3):
            e = E[:, k]; re = np.einsum('ijk,ik->ij', r, e); qe = np.einsum('ijk,ik->ij', q, e); Mm = np.einsum('ia,jab,ib->ij', e, M, m); em = (k == 0) * 1.
            g1 = A * (3 * qe * rm * R5 - Mm * R3) + Mm * R3 - 3 * qe * rm * R5 + tr * (em * R3 - 3 * re * rm * R5) - 3 * (em * s * R5 + 2 * re * qm * R5 - 5 * re * rm * s * R7)
            g2 = A * (3 * qm * re * R5 - Mm * R3) + Mm * R3 - 3 * qm * re * R5 + tr * (em * R3 - 3 * re * rm * R5) - 3 * (em * s * R5 + 2 * rm * qe * R5 - 5 * re * rm * s * R7); out[:, k, :, c] = -al * (LAM * em * div + MU * (g1 + g2))
    return out.reshape(3 * len(x), 3 * len(y))
SELF = -np.sqrt(3) / 2 * 11.034 / (8 * np.pi)        # stress on a patch from its own opening, in E' x opening / spacing: a uniformly opened plane carries no stress
def tiles(poly, x, d):
    """true area of every patch on a facet, and its self stress / E', set so that a plane made of many evenly opened facets carries no stress.  Without this the seams between facets held cracks together"""
    c = poly.mean(0); vt = np.linalg.svd(poly - c)[2]; q = (poly - c) @ vt[:2].T; q = q[np.argsort(np.arctan2(q[:, 1], q[:, 0]))]; g = (x - c) @ vt[:2].T; h = d / 8; lo, hi = q.min(0), q.max(0); G = np.stack(np.meshgrid(np.arange(lo[0] + h / 2, hi[0], h), np.arange(lo[1] + h / 2, hi[1], h), indexing='ij'), -1).reshape(-1, 2); ins = np.ones(len(G), bool); A = .5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])); th = np.linspace(0, 2 * np.pi, 96, endpoint=False); D = np.c_[np.cos(th), np.sin(th)]; rho = np.full((len(g), 96), np.inf)
    for v, w in zip(q, np.roll(q, -1, 0)):
        t = w - v
        if np.hypot(*t) < 1e-12: continue
        ins &= t[0] * (G[:, 1] - v[1]) - t[1] * (G[:, 0] - v[0]) >= 0; nn = np.array([t[1], -t[0]]) / np.hypot(*t); cs = D @ nn; rho = np.minimum(rho, np.where(cs > 1e-9, ((v - g) @ nn)[:, None] / np.maximum(cs, 1e-9), np.inf))
    ar = np.bincount(cKDTree(g).query(G[ins])[1], minlength=len(g)) * 1. if ins.any() else np.ones(len(g)); ar = np.maximum(ar, .05 * ar.mean()); ar *= A / ar.sum(); K = ar[None] / np.maximum(np.linalg.norm(g[:, None] - g[None], axis=-1), .9 * d)**3; np.fill_diagonal(K, 0); return ar, -(K.sum(1) + (2 * np.pi / 96) * (1 / np.maximum(rho, .7 * d)).sum(1)) / (8 * np.pi)
def plane_points(poly, d, rng):
    """triangular lattice of patch centres on a flat polygon"""
    c = poly.mean(0); u, s, vt = np.linalg.svd(poly - c); a, b, n = vt; q = (poly - c) @ np.c_[a, b]; o = np.argsort(np.arctan2(q[:, 1], q[:, 0])); q = q[o]; A = .5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])); L = abs(q).max() + d; k = int(2 * L / d) + 2; j, i = np.divmod(np.arange(k * k), k); g = np.c_[(i + .5 * (j % 2)) * d, j * d * np.sqrt(3) / 2] - L + rng.uniform(0, d, 2); ins = np.ones(len(g), bool)
    for v, w in zip(q, np.roll(q, -1, 0)): t = w - v; ins &= t[0] * (g[:, 1] - v[1]) - t[1] * (g[:, 0] - v[0]) >= .12 * d * np.hypot(*t)
    g = g[ins]
    if not len(g): g = np.zeros((1, 2)) if A > .25 * d * d else g
    return c + g @ np.array([a, b]), n, A
def structure(seed=0, gamma=2.65, spread=.4, L=26e-6, H=26e-6, grain=6.5e-6, d=.85e-6, corr=1.2e-6, plane=False):
    rng = np.random.default_rng(seed); faces = []
    if plane: L, H, d = 12e-6, 12e-6, .3e-6; polys = [np.array([[0, L / 2, 0], [L, L / 2, 0], [L, L / 2, H], [0, L / 2, H]])]; seeds = np.zeros((0, 3))
    else:
        B = np.array([L, L, H]); n = int(round(L * L * H / (np.pi / 6 * grain**3))); s = []; r = .72 * grain; bad = 0
        while len(s) < n:
            q = rng.uniform(0, B)
            if all(np.linalg.norm(q - t) > r for t in s): s.append(q); bad = 0
            else:
                bad += 1
                if bad > 800: r *= .93; bad = 0
        seeds = np.array(s); al = [seeds]
        for k in range(3):
            for v in (0, 2 * B[k]): t = seeds.copy(); t[:, k] = v - t[:, k]; al.append(t)
        V = Voronoi(np.vstack(al)); polys = [V.vertices[r] for p, r in zip(V.ridge_points, V.ridge_vertices) if max(p) < n and -1 not in r]
    X, N, F, A, gb = [], [], [], [], np.exp(rng.normal(0, 1, len(polys)))
    for k, q in enumerate(polys):
        x, nn, a = plane_points(q, d, rng)
        if len(x): X.append(x); N.append(np.tile(nn, (len(x), 1))); F.append(np.full(len(x), k)); A.append(np.full(len(x), np.sqrt(3) / 2 * d * d))
    X, N, F, A = np.vstack(X), np.vstack(N), np.concatenate(F), np.concatenate(A)
    # strength: half of the variation from boundary to boundary, half from place to place (correlation length corr)
    pf = rng.normal(0, 1, len(polys)); G = cKDTree(X).sparse_distance_matrix(cKDTree(X), 2.5 * corr, output_type='coo_matrix'); w = sp.csr_matrix((np.exp(-(G.data / corr)**2), (G.row, G.col)), G.shape); lo = w @ rng.normal(0, 1, len(X)) + rng.normal(0, 1, len(X)); lo = lo / np.sqrt(np.asarray(w.power(2).sum(1)).ravel() + 1 + 2 * w.diagonal()); z = lo if plane else (pf[F] + lo) / np.sqrt(2); sig = np.sqrt(np.log(1 + spread**2)); psi = gamma * np.exp(sig * z - sig**2 / 2)
    pr = cKDTree(X).query_pairs(1.35 * d, output_type='ndarray'); return dict(x=X, n=N, face=F, area=A, psi=psi, pairs=pr, L=L, H=H, d=d, polys=polys, seeds=seeds, plane=plane, gamma=gamma, spread=spread)
LI = os.environ.get('LI', 'bulk')                                   # strength of Li in the crack: 'bulk', 'layers', 'indent', or a number (times stronger than bulk at the same flow rate), e.g. LI=10   (`lithium_strength.py` compares them)
SIZE = dict(layers=(2 / .72, 15e-6, np.log(2) / np.log(40)), indent=(14.8, .25e-6, .47))   # times bulk strength at a thickness (m), and the exponent.  layers: Li squeezed between plates it sticks to, 0.72 MPa in bulk, 1 at 600 um, 2 at 15 um (Stallard et al.);  indent: hardness 43 MPa at 0.25 um and 7.5 at 10 um, a third of it is strength, bulk 0.97 MPa at that rate (Fincher et al. 2020).  Both are carried on to the 10 to 100 nm of a crack
DIFF, D_LI = float(os.environ.get('DIFF', 0)), 1e-14               # Li atoms also diffuse along the crack, away from high pressure: 0 leaves this out, 1 uses the self-diffusion of solid Li (m2/s, room temperature, value used by Duan et al. 2025), 4.5 adds the creep by diffusion of Li whose grains are as small as the gap
def strong(w):
    """how many times stronger than bulk Li a layer of thickness w (m) is"""
    if LI == 'bulk': return 1.
    if LI in SIZE: s, w0, e = SIZE[LI]; return np.maximum(s * (w0 / w)**e, 1)
    return float(LI)
def extra_flow(w, dist, edge): return DIFF * edge * w * D_LI * P.V_LI / (P.R * P.T) / dist      # by diffusion, per Pa
def flow(w, dp, dist, edge, size=1.):
    n = 1 / M_CREEP; g0 = np.sqrt(3) * A_CREEP; k = size * strong(w) * 1e6 / np.sqrt(3); s = np.minimum(w * abs(dp) / (2 * k * dist), 1e6); c = edge * w**2 / 2 * n / (2 * n + 1) * g0; z = extra_flow(w, dist, edge); return c * s**M_CREEP * np.sign(dp) + z * dp, c * M_CREEP * s**(M_CREEP - 1) * w / (2 * k * dist) + z
def bv(eta, i0): s = np.clip(.5 * fRT * eta, -30, 30); return 2 * i0 * np.sinh(s), i0 * fRT * np.cosh(s)
TOL = 1e-4
class NoField(Exception): pass
def linear(A, r):
    """A x = r by conjugate gradients; a failure is an error, never passed on in silence"""
    x, info = cg(A, r, rtol=1e-2, maxiter=20000, M=sp.diags(1 / A.diagonal()))
    if info: raise NoField('linear solver: %d' % info)
    return x
class Field:
    """ion potential in the LLZO on a grid; Li at 0 V, counter side at `volt`"""
    def __init__(self, m, volt):
        self.ny = ny = m.get('ny', 20); self.h = h = m['L'] / ny; self.nx = nx = int(round(m.get('Lx', m['L']) / h)); kap = m.get('kappa', KAPPA); self.nz = nz = int(round(m['H'] / h)); self.volt = volt; N = nx * ny * nz; id_ = np.arange(N).reshape(nx, ny, nz); r, c = [], []
        for a, b in ((id_[1:], id_[:-1]), (id_[:, 1:], id_[:, :-1]), (id_[:, :, 1:], id_[:, :, :-1])): r.append(a.ravel()); c.append(b.ravel())
        r, c = np.concatenate(r), np.concatenate(c); g = kap * h; R = m.get('sheets'); ax = np.repeat([0, 1, 2], [(nx - 1) * ny * nz, nx * (ny - 1) * nz, nx * ny * (nz - 1)]); R = np.zeros((N, 3)) if R is None else self.sheets(*R)      # resistance that grain boundaries add in every cell, as a share of the grain's own
        W = sp.csr_matrix((g / (1 + (R[r, ax] + R[c, ax]) / 2), (r, c)), (N, N)); W = W + W.T; top = id_[:, :, -1].ravel(); self.bot = id_[:, :, 0].ravel(); D = np.asarray(W.sum(1)).ravel(); gt = 2 * g / (1 + R[top, 2]); D[top] += gt; self.b0 = np.zeros(N); self.b0[top] = gt * volt; self.A = sp.diags(D) - W; self.phi = np.full(N, volt); self.rounds, self.worst = 0, 0.; j = np.minimum((m['x'] / h).astype(int), [nx - 1, ny - 1, nz - 1]); self.cell = id_[j[:, 0], j[:, 1], j[:, 2]]
    def sheets(self, x, n, area, res):
        """thin resistive boundaries spread over the cells they lie in: points x with normals n and areas, res = extra resistance of the boundary (ohm m2) times the conductivity of the grain (S/m).  Current across the boundary feels it, current along the boundary does not"""
        j = np.minimum((x / self.h).astype(int), [self.nx - 1, self.ny - 1, self.nz - 1]); c = (j[:, 0] * self.ny + j[:, 1]) * self.nz + j[:, 2]; return np.stack([np.bincount(c, res * area * n[:, k]**2, self.nx * self.ny * self.nz) for k in range(3)], 1) / self.h**3
    def update(self, act, p, area, i0):
        """potential for which the current that enters the LLZO equals the current that reacts, in every cell: Newton steps until the sum of all mismatches is below TOL of the current.  Until 1 Jan 2027 there were always two rounds, which was not enough at low conductivity"""
        for k in range(200):
            ph = self.phi; ib, gb = bv(ph[self.bot], P.I0_BULK); ic, gc = bv(ph[self.cell[act]] - p * VF, i0); J = np.zeros(len(ph)); S = J.copy(); np.add.at(S, self.bot, ib * self.h**2); np.add.at(J, self.bot, gb * self.h**2); np.add.at(S, self.cell[act], 2 * ic * area); np.add.at(J, self.cell[act], 2 * gc * area); r = self.b0 - self.A @ ph - S; e = abs(r).sum() / max(abs(S).sum(), 1e-30)
            if e < TOL: self.rounds = max(self.rounds, k); self.worst = max(self.worst, e); return ph[self.cell[act]]
            A = self.A + sp.diags(J); self.phi = ph + np.clip(linear(A, r), -.1, .1)
        raise NoField('the electric field does not converge: mismatch %.1e' % e)
def run(m, volt=.1, flaw=6e-6, roots=1, size=1., nmax=1500, tmax=2e4, log=None, seed=0, stop_top=True, wall=None):
    x, nr, d, AA = m['x'], m['n'], m['d'], m['area']; N = len(x); SF = m.get('self', np.full(N, SELF / d)); nb = sp.csr_matrix((np.ones(2 * len(m['pairs'])), (m['pairs'].T.ravel(), m['pairs'][:, ::-1].T.ravel())), (N, N)); edge = d / np.sqrt(3); mouthz = .75 * d; rng = np.random.default_rng(seed); f = Field(m, volt)
    # starting flaws: Li-filled half discs in the boundaries that meet the electrode
    # the flaw sits on boundaries that run into the LLZO
    ok = np.where((x[:, 2] < mouthz) & (abs(nr[:, 2]) < .5) & (abs(x[:, 0] / m['L'] - .5) < .35) & (abs(x[:, 1] / m['L'] - .5) < .35))[0]; c0 = []; start = np.zeros(N, bool)
    for q in () if 'start' in m else (ok[np.argsort(np.hypot(*(x[ok, :2] / m['L'] - .5).T))] if roots == 1 else rng.permutation(ok)):
        if len(c0) < roots and all(np.linalg.norm(x[q] - x[k]) > 7e-6 for k in c0): c0.append(q); start |= (np.linalg.norm(x - [x[q, 0], x[q, 1], 0], axis=1) < flaw) & (abs(nr @ nr[q]) > .6)
    if 'start' in m: start = m['start']
    act = np.where(start)[0]; pos = -np.ones(N, int); pos[act] = np.arange(len(act)); n0 = len(act)
    images = m.get('images', [])                                       # mirror images (sign, shift): the electrode face, and the side walls for a crack that is long in one direction
    def block(i, j):
        if slide:
            K = kernel3(x[i], nr[i], x[j], nr[j], d) * np.repeat(AA[j], 3); a, b = np.where(i[:, None] == j[None])
            for c in range(3):
                for e in range(3): K[3 * a + c, 3 * b + e] = (c == e) * SF[j[b]] * EP * (1. if c == 0 else 1 - P.NU_LLZO / 2)
            for sg, sh in images:                                      # mirrored patch: position and both directions are mirrored
                Kq = kernel3(x[i], nr[i], x[j] * sg + sh, nr[j] * sg, d) * np.repeat(AA[j], 3); F0 = axes(nr[j]) * sg; F1 = axes(nr[j] * sg); T = np.einsum('jab,jcb->jac', F1, F0); Kq = Kq.reshape(3 * len(i), len(j), 3); K += np.einsum('ija,jac->ijc', Kq, T).reshape(3 * len(i), 3 * len(j))
            return K
        K = kernel(x[i], nr[i], x[j], nr[j], d) * AA[j]; a, b = np.where(i[:, None] == j[None]); K[a, b] = SF[j[b]] * EP
        for sg, sh in images: K += kernel(x[i], nr[i], x[j] * sg + sh, nr[j] * sg, d) * AA[j]
        return K
    slide = bool(m.get('slide')); nd = 3 if slide else 1;       # slide: faces may also slide freely (Li carries no lasting shear); needed on bent boundaries
    Cf = np.linalg.inv(-block(act, act)); C = Cf[::nd, ::nd]; A0 = AA[act]; vol = np.zeros(len(act)); p = np.zeros(len(act)); cand = np.zeros(0, int); Kc = np.zeros((0, nd * len(act)))
    def refresh(new):
        """edges between open patches and the list of patches that could open next"""
        nonlocal cand, Kc
        s = nb[act][:, act].tocoo(); k = s.row < s.col; I, J = s.row[k], s.col[k]; keep = pos[cand] < 0; cand = cand[keep]; Kc = Kc[np.repeat(keep, nd)]
        if len(new) and Kc.shape[1] < nd * len(act): Kc = np.c_[Kc, block(cand, new)] if len(cand) else np.zeros((0, nd * len(act)))
        c = np.setdiff1d(np.where((np.asarray(nb[:, new].sum(1)).ravel() > 0) & (pos < 0))[0], cand); cand = np.r_[cand, c]; Kc = np.r_[Kc, block(c, act)]; return I, J, np.linalg.norm(x[act[I]] - x[act[J]], axis=1), x[act, 2] < mouthz
    I, J, dist, mouth = refresh(act); hist, order, tb, snaps = [], [], [], []; t = ext = plated = 0.; dt = 1e-2; why = 'limit'; t0 = time.time(); i0 = P.I0_GB; steps = 0; PS = 1e8
    def implicit(dt, p, vol, eta, wl):
        M = len(p); V0 = C.diagonal().mean() * A0 * PS; r_ = np.arange(M)
        def res(p, jac=True):
            o = C @ p; w = np.maximum(o, WMIN); i_, g_ = bv(eta - p * VF, i0); R = o * A0 - vol - 2 * dt * VF * i_ * wl; wf = 2 / (1 / w[I] + 1 / w[J]); q, dq = flow(wf, p[I] - p[J], dist, edge, size); R += np.bincount(I, dt * q, M) - np.bincount(J, dt * q, M); qm, dm = flow(w, np.where(mouth, p, 0.), .5 * d, d, size); R += dt * qm
            if not jac: return R, None, qm, i_
            Jm = C * A0[:, None]; Jm[r_, r_] += 2 * dt * VF * g_ * VF * wl + dt * dm * mouth + np.bincount(I, dt * dq, M) + np.bincount(J, dt * dq, M); Jm[I, J] -= dt * dq; Jm[J, I] -= dt * dq; return R, Jm, qm, i_
        for it in range(40):
            R, Jm, qm, i_ = res(p); a = p / PS > R / V0; F = np.where(a, R / V0, p / PS); err = abs(F).max()
            if err < 1e-6: break
            dp = -p.copy(); k = np.where(a)[0]; rhs = -R[k] + Jm[np.ix_(k, np.where(~a)[0])] @ p[~a] if (~a).any() else -R[k]; dp[k] = np.linalg.solve(Jm[np.ix_(k, k)], rhs) if len(k) else 0; s = 1.
            for _ in range(6):
                q = np.maximum(p + s * dp, 0); e2 = abs(np.minimum(q / PS, res(q, False)[0] / V0)).max()
                if e2 < err * (1 - .1 * s): break
                s /= 2
            p = q
        R, _, qm, i_ = res(p, False); return p, (C @ p) * A0 - R, err < 1e-4, qm.sum() * dt, 2 * i_ * wl * VF * dt, it
    lastion = 0
    while True:
        w = np.maximum(C @ p, 0); fill = np.where(p > 0, 1., np.clip(vol / np.maximum(w * A0, 1e-30), 0, 1)); near = np.zeros(len(act)); np.maximum.at(near, I, fill[J]); np.maximum.at(near, J, fill[I]); near[mouth] = 1; wl = A0 * np.clip(fill + 1e-3 * near, 0, 1)
        if steps % 5 == 0 or lastion != len(act):
            try: eta = f.update(act, p, wl, i0); lastion = len(act)
            except NoField: why = 'field'; break
        while True:
            pn, vn, good, dx, pl, it = implicit(dt, p, vol, eta, wl)
            if good:
                sn = (Kc @ (Cf[:, ::nd] @ pn)).reshape(-1, nd); r = (sn[:, 0] > 0) * (sn**2).sum(1) * m.get('beta', BETA(d)) * d / EP / m['psi'][cand]; k = int(np.argmax(r)) if len(r) else -1
                if k < 0 or r[k] <= 1.03 or dt < 1e-7: break
                dt *= np.clip(.9 / max(r[k] - .1, .1), .25, .7)
            else: dt *= .3
            if dt < 1e-12: why = 'time step'; break
        if why == 'time step': break
        p, vol = pn, vn; t += dt; ext += dx; plated += pl.sum(); steps += 1; w = np.maximum(C @ p, 0); front = run_end.front(x[act, 2], vol / A0, w, np.c_[I, J], mouth); hist.append((t, front, x[act, 2].max(), len(order), p.max(), w.max(), vol.sum(), ext, plated, dt, (bv(f.phi[f.bot], P.I0_BULK)[0]).mean(), pl.sum() / dt / VF))
        if steps % 8 == 0: snaps.append((t, len(act), (vol / A0).astype('f4'), p.astype('f4')))
        if log and steps % 200 == 0: log('%5d steps %4d patches  t %.0f s  front %.1f um  highest pressure %.0f MPa  thickest Li %.0f nm  %.0f s' % (steps, len(act), t, front * 1e6, p.max() / 1e6, (vol / A0).max() * 1e9, time.time() - t0))
        if k >= 0 and r[k] >= .97:
            go = [k]                                                     # patches far from each other that are also ready open in the same step
            for j in np.argsort(-r)[1:4]:
                if r[j] >= .97 and all(np.linalg.norm(x[cand[j]] - x[cand[q]]) > 4 * d for q in go): go.append(j)
            new = cand[go]; B = -block(act, new); S = -block(new, new); Bt = -block(new, act); CB = Cf @ B; Q = np.linalg.inv(S - Bt @ CB); BC = Bt @ Cf; Cf = np.block([[Cf + CB @ Q @ BC, -CB @ Q], [-Q @ BC, Q]]); C = Cf[::nd, ::nd]; pos[new] = len(act) + np.arange(len(new)); act = np.r_[act, new]; A0 = AA[act]; vol = np.r_[vol, np.zeros(len(new))]; p = np.r_[p, np.zeros(len(new))]; order += list(new); tb += [t] * len(new); I, J, dist, mouth = refresh(new); dt = max(dt * .3, 1e-4)
            if len(act) - n0 >= nmax: break
        else: dt *= (1.6 if it < 10 else 1.) if k < 0 or r[k] < .8 else 1.2
        if stop_top and x[act, 2].max() > m.get('stop', m['H'] - .8 * d): why = 'short'; break
        if wall and time.time() - t0 > wall: why = 'computer time'; break
        if t > tmax or dt > (400 if not order else 1500): why = 'arrested'; break
    snaps.append((t, len(act), (vol / A0).astype('f4'), p.astype('f4'))); return dict(hist=np.array(hist), act=act, order=np.array(order), tb=np.array(tb), n0=n0, why=why, volt=volt, snaps=np.array(snaps, dtype=object), phi=f.phi, secs=time.time() - t0, balance=(vol.sum() + ext - plated) / max(plated, 1e-30))
def penny():
    """check: a round crack of radius a under even pressure p in elastic LLZO: opening 8 p a/(pi E') at the centre, K = 2 p sqrt(a/pi)"""
    d = .4e-6; j, i = np.divmod(np.arange(61 * 61), 61); g = np.c_[(i + .5 * (j % 2)) * d, j * d * np.sqrt(3) / 2]; g -= g[30 * 61 + 30]; X = np.c_[g[:, 0], np.zeros(len(g)), g[:, 1]]; nn = np.tile([0., 1, 0], (len(X), 1)); A0 = np.sqrt(3) / 2 * d * d
    for a in (2e-6, 3e-6, 4e-6, 6e-6):
        r = np.hypot(*g.T); q = r < a; ae = np.sqrt(q.sum() * A0 / np.pi); K = kernel(X[q], nn[q], X[q], nn[q], d) * A0; np.fill_diagonal(K, SELF * EP / d); w = np.linalg.solve(-K, np.full(q.sum(), 1e8)); o = (~q) & (r < a + 1.2 * d); near = np.array([np.hypot(*(g[k] - g[q]).T).min() < 1.05 * d for k in np.where(o)[0]]); o = np.where(o)[0][near]; s = kernel(X[o], nn[o], X[q], nn[q], d) * A0 @ w; print('radius %.1f um: opening / theory %.3f;  K^2 / (stress^2 x spacing) of the next patches: mean %.2f, %.2f to %.2f' % (a * 1e6, w.max() * np.pi * EP / 8 / 1e8 / ae, *[(4e16 * ae / np.pi / d / v**2) for v in (np.sqrt((s**2).mean()), s.max(), s.min())]))
if __name__ == '__main__':
    if sys.argv[1] == 'check': penny(); sys.exit()
    g, sprd, v, sd, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]) / 1e3, int(sys.argv[4]), sys.argv[5]; m = structure(sd, g, sprd, plane='plane' in sys.argv); print(len(m['x']), 'patches on', len(m['polys']), 'boundaries'); o = run(m, v, flaw=4e-6 if m['plane'] else 6e-6, log=print); h = o['hist']; print('Gamma %.2f spread %.1f %g mV seed %d: %s after %.0f s, %d patches, depth %.1f um, thickest Li %.0f nm, squeezed back %.0f %%, Li balance %.0e, %.0f s' % (g, sprd, v * 1e3, sd, o['why'], h[-1, 0], len(o['act']), h[-1, 1] * 1e6, (o['snaps'][-1][2]).max() * 1e9, 100 * h[-1, 7] / h[-1, 8], o['balance'], o['secs'])); np.savez(out, gamma=g, spread=sprd, seed=sd, plane='plane' in sys.argv, **o)
