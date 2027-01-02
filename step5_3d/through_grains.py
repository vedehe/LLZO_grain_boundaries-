"""
Step 5, cracks that choose their own way in 3D: along grain boundaries or straight through grains.
Same physics as net_dendrite.py (plating slowed by pressure, creeping Li, Li conserved, exact 3D elasticity of opened cracks), but the crack is no longer tied to patches
prepared on the boundaries.  At every step each piece of the crack front may go on in its own plane, turn into the grain by up to 60 degrees, or turn onto any grain boundary
it touches.  The way with the largest  (energy released) / (fracture energy)  opens.  Fracture energy: grain 5.3 J/m2, boundary `Gamma` [B20], both +-10 % from place to place.

  energy released   K^2/E' of the turned front, from the tension and shear one patch ahead of the crack; factor KG corrects the coarse patches (cal: `check`)
usage: through_grains.py Gamma voltage(mV) seed out.npz [spacing_um]      or: through_grains.py check
environment: FLAWS=3 starts from several flaws (default 1), WALL=seconds of computer time, WIDTH=um (default 40)
"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, net_dendrite as N, run_end, parameters as P; from scipy.spatial import cKDTree
EP, VF, bv, WMIN = N.EP, N.VF, N.bv, N.WMIN; NU = P.NU_LLZO; GRAIN = P.PSI_T
BETA0 = None                                                        # K^2 = BETA0 x (stress one patch ahead)^2 x spacing; None: the value for the patch size, from beta0
def beta0(d): return float(np.interp(d, [.35e-6, .5e-6, .7e-6], [2.97, 3.13, 3.4]))   # from a growing round crack 5 to 8 um deep (patch_size.py round); with one value, 3.4, cracks of fine patches broke at 4 to 7 % too little pressure
def onto(s1, s2, psi, tw):
    """energy of a front with tension s1 and shear s2 ahead of it that turns by psi (and twists by tw) onto a boundary, in the same units as s1^2"""
    c = np.cos(psi / 2); k1 = c * (s1 * c**2 - 1.5 * s2 * np.sin(psi)); k2 = .5 * c * (s1 * np.sin(psi) + s2 * (3 * np.cos(psi) - 1)); return (k1 > 0) * (k1**2 + k2**2) * ((np.cos(tw)**2 + 2 * NU * np.sin(tw)**2)**2 + ((1 - 2 * NU) * np.sin(tw) * np.cos(tw))**2 / (1 - NU))
strong, extra_flow = N.strong, N.extra_flow                          # size effect and diffusion of Li: LI and DIFF, see net_dendrite.py
def flow(w, dp, dist, edge, top=None):
    """creeping Li in a gap w (as in net_dendrite.flow); above 20 times the reference stress the law goes on as a straight line, so that the solver stays stable (such Li moves within a millisecond anyway)"""
    top = top or SET['top']; M = N.M_CREEP; n = 1 / M; k = 1e6 / np.sqrt(3) * strong(w); q = w / (2 * k * dist); s = abs(dp) * q; c = edge * w**2 / 2 * n / (2 * n + 1) * np.sqrt(3) * N.A_CREEP; b = np.minimum(s, top); sl = M * b**(M - 1); z = extra_flow(w, dist, edge); return c * (b**M + sl * (s - b)) * np.sign(dp) + z * dp, c * sl * q + z
def turn(s1, s2):
    """largest hoop tension: angle by which a front with tension s1 and shear s2 ahead of it turns inside a grain, and the tension it then feels"""
    with np.errstate(all='ignore'): q = np.where(abs(s2) < 1e-3 * abs(s1), 0., 2 * np.arctan((s1 - np.sqrt(s1**2 + 8 * s2**2)) / np.where(s2 == 0, 1, 4 * s2)))
    q = np.clip(q, -1.2, 1.2); return q, np.cos(q / 2) * (s1 * np.cos(q / 2)**2 - 1.5 * s2 * np.sin(q))
# numerical choices, each can be changed: SET="wet=1e-4,top=40" (results of varying them one at a time: README, second outside review)
#   wet     share of an empty patch next to Li that takes part in the reaction, so that Li can enter it        top     above this many times the reference stress the creep law goes on as a straight line
#   link    patches closer than this many spacings exchange Li        accept  a patch opens at this energy released / fracture energy        events  most patches opened in one step
#   every   steps between two solutions of the electric field (always solved again when the crack grows)        grid    cell of the electric field (um)
SET = dict(wet=1e-3, top=20., link=1.35, accept=.97, events=5, every=5, grid=1.25); SET.update({k: float(v) for k, v in (q.split('=') for q in os.environ.get('SET', '').split(',') if q)}); assert len(SET) == 7, 'unknown name in SET'
class Solve:
    """A x = b by a single-precision LU, kept while it is still good, and corrected in double precision to 1e-10; falls back to the ordinary solver.  Only faster, same answer"""
    def __init__(s): s.k = None
    def __call__(s, J, k, b):
        from scipy.linalg import lu_factor, lu_solve
        A = J[np.ix_(k, k)]
        if len(k) < 150: return np.linalg.solve(A, b)
        n0 = np.linalg.norm(b); have = s.k is not None and len(s.k) == len(k) and (s.k == k).all()
        for fresh in ((False, True) if have else (True,)):
            r0 = 1 / np.maximum(abs(A).max(1), 1e-300) if fresh else s.r
            if fresh: s.lu = lu_factor((A * r0[:, None]).astype('f4'), check_finite=False); s.k, s.r = k.copy(), r0
            x = np.zeros(len(b)); r = b; last = n0
            for _ in range(25):
                q = r * s.r; m = abs(q).max() or 1.; x = x + m * lu_solve(s.lu, (q / m).astype('f4'), check_finite=False); r = b - A @ x; e = np.linalg.norm(r)
                if e <= 1e-10 * n0: return x
                if not e < .3 * last: break
                last = e
        return np.linalg.solve(A, b)
Z = (np.array([1, 1, -1.]), np.zeros(3))                            # the electrode face as a mirror plane
class Grains:
    """3D Voronoi grains: which grain a point is in, and the flat boundaries between them
    spread   +- variation from place to place inside every boundary and grain
    between  variation from boundary to boundary: standard deviation / mean.  Every boundary then has its own fracture energy; the mean over the boundary area stays `gamma`
    order    who gets the weak values: 'random';  'upright': the boundaries that lead away from the electrode;  'flat': those that lie across the way of the crack.  The same values are dealt out in all three"""
    def __init__(s, seed, gamma, L=25e-6, H=22e-6, size=4.4e-6, spread=.1, between=0., order='random'):
        m = N.structure(seed, gamma, .058, L=L, H=H, grain=size, d=1.5e-6); s.L, s.H, s.gamma, s.polys = L, H, gamma, m['polys']; s.seeds = m['seeds']; s.tree = cKDTree(s.seeds); rng = np.random.default_rng(seed + 500); s.noise = rng.uniform(1 - spread, 1 + spread, (2, 64, 64, 64)); s.c, s.nf, s.edge = [], [], []
        for q in s.polys:
            c = q.mean(0); a, b, n = np.linalg.svd(q - c)[2]; g = (q - c) @ np.c_[a, b]; q = q[np.argsort(np.arctan2(g[:, 1], g[:, 0]))]; e = np.roll(q, -1, 0) - q; keep = np.linalg.norm(e, axis=1) > 1e-10; q, e = q[keep], e[keep]; o = np.cross(e, n); o /= np.linalg.norm(o, axis=1)[:, None]; o *= np.sign(((q - c) * o).sum(1))[:, None]; s.c.append(c); s.nf.append(n); s.edge.append((o, (o * q).sum(1)))
        s.c, s.nf = np.array(s.c), np.array(s.nf); s.rad = np.array([np.linalg.norm(q - c, axis=1).max() for q, c in zip(s.polys, s.c)])
        s.area = np.array([.5 * np.linalg.norm(np.cross(q - q[0], np.roll(q, -1, 0) - q[0]).sum(0)) for q in (p[np.argsort(np.arctan2(*((p - p.mean(0)) @ np.linalg.svd(p - p.mean(0))[2][:2].T).T[::-1]))] for p in s.polys)]); s.own = np.ones(len(s.polys))
        if between:
            z = np.random.default_rng(seed + 900).normal(0, 1, len(s.polys))
            if order != 'random': up = abs(s.nf[:, 2]); z = np.sort(z)[np.argsort(np.argsort(up if order == 'upright' else -up))]          # weakest value to the most upright (or the flattest) boundary
            s.own = np.exp(np.sqrt(np.log(1 + between**2)) * z); s.own /= np.average(s.own, weights=s.area)
    def fix(s, x, radius, gamma=None):
        """boundaries within `radius` of the points x (the starting flaw) all get the energy gamma (default: the mean), whatever the rest of them has"""
        s.hold_near = cKDTree(x), radius, s.gamma if gamma is None else gamma
    hold_near = None
    def psi(s, x, f):
        q = s.psi0(x, f)
        if s.hold_near is not None: T_, r, G = s.hold_near; k = (f >= 0) & (T_.query(x)[0] < r); q[k] *= G / (s.gamma * s.own[f[k]])
        return q
    def psi0(s, x, f): gb = f >= 0; j = (x / .6e-6).astype(int) % 64; return np.where(gb, s.gamma * s.own[f], GRAIN) * s.noise[gb.astype(int), j[:, 0], j[:, 1], j[:, 2]]
    def inside(s, f, x, tol): o, h = s.edge[f]; return bool((o @ x - h).max() < tol)
DRAG = float(os.environ.get('DRAG', .04)); SLIP = [1, 1 - NU / 2 + DRAG, 1 - NU / 2 + DRAG]; HOLDS = float(os.environ.get('HOLDS', .4))                         # sliding faces drag a little (.04): without it a piece of LLZO cut out all round floats freely and the equations have no solution.  HOLDS: a new patch is refused if what holds it falls below this share of a lone patch (`crack_rule.py` varies both)
HOLD0 = 9.45                                                        # the same sum on a regular lattice
class Crack:
    """open patches, and every way each piece of the front could go on.  Unknowns are opened volumes: stress = -G^-1 volume, volume = G stress"""
    def __init__(s, x, n, u, d, grains=None, face=None, images=(), box=None):
        s.x, s.n, s.u, s.d, s.g, s.im, s.box = x, n, u, d, grains, list(images), box; s.beta = BETA0 or beta0(d); s.face = -np.ones(len(x), int) if face is None else face; s.hex = np.sqrt(3) / 2 * d * d; s.T = cKDTree(x); I = np.arange(len(x)); s.A = s.share(I); s.self = s.hold(I)
        s.G = np.linalg.inv(np.diag(np.repeat(s.self, 3) * np.tile(SLIP, len(x))) - s.block(x, n, x, n, True)); s.cx, s.cn, s.cu, s.cf, s.ct, s.cp, s.cpar, s.cm, s.cdir, s.ctw, s.px, s.pn = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)); s.bad = 0; s.tried = []; s.Kc = np.zeros((0, 3 * len(x))); s.propose(np.arange(len(x)))
    def share(s, I):
        """area of the patches I: up to half way to each neighbour"""
        out = np.empty(len(I)); th = np.linspace(0, 2 * np.pi, 48, endpoint=False); D = np.c_[np.cos(th), np.sin(th)]; hexa = .5 * s.d / np.cos((th + np.pi / 6) % (np.pi / 3) - np.pi / 6)
        for k, (i, l) in enumerate(zip(I, s.T.query_ball_point(s.x[I], 1.5 * s.d))):
            b = np.array([j for j in l if j != i and abs(s.n[j] @ s.n[i]) > .5], int); r = s.x[b] - s.x[i]; R = np.linalg.norm(r, axis=1); q = np.c_[r @ s.u[i], r @ np.cross(s.n[i], s.u[i])]; q /= np.maximum(np.linalg.norm(q, axis=1), 1e-30)[:, None]; c = D @ q.T if len(b) else np.zeros((48, 0)); rho = np.where(c > .1, R / 2 / np.maximum(c, .1), np.inf).min(1, initial=np.inf); out[k] = min((np.where(c.max(1, initial=-1) < .766, hexa, np.minimum(rho, .62 * s.d))**2).mean() * np.pi, 1.1 * s.hex)
        return out
    def hold(s, I):
        """own stiffness of the patches I, set so that evenly opened crack faces carry no stress: the sum over the neighbours within 3.2 spacings, and what lies beyond the edge of that piece of crack.  This also guarantees that every crack resists being opened"""
        out = np.empty(len(I)); th = np.linspace(0, 2 * np.pi, 24, endpoint=False); D = np.c_[np.cos(th), np.sin(th)]
        for k, (i, l) in enumerate(zip(I, s.T.query_ball_point(s.x[I], 3.2 * s.d))):
            l = np.array(l); l = l[l != i]; l = l[abs(s.n[l] @ s.n[i]) > .3]; r = s.x[l] - s.x[i]; R = np.linalg.norm(r, axis=1); q = np.c_[r @ s.u[i], r @ np.cross(s.n[i], s.u[i])]; al = D @ q.T; pe = abs(D[:, :1] * q[:, 1] - D[:, 1:] * q[:, 0]) if len(l) else np.zeros((24, 0)); edge = np.where((al > 0) & (pe < .6 * s.d), al, 0).max(1, initial=0) + .53 * s.d; g = s.A[l] / np.maximum(R, .9 * s.d)**3; m = np.abs(s.n[l] @ s.n[i]) > .6; g[m] = np.maximum(N.kernel(s.x[i][None], s.n[i][None], s.x[l[m]], s.n[l[m]], s.d)[0] * s.A[l[m]] * 8 * np.pi / EP, 0) if m.any() else 0; out[k] = max((g.sum() + (1 / edge).mean() * 2 * np.pi) * s.d / HOLD0, .97)
        return -N.SELF * EP / s.d * out / s.A[I]
    def block(s, x, n, y, m, same=False):
        """stresses at x from unit opened volumes at y, without the patch's own"""
        K = N.kernel3(x, n, y, m, s.d)
        if same:
            i = 3 * np.arange(len(x))
            for a in range(3):
                for b in range(3): K[i + a, i + b] = 0
        for sg, sh in s.im: Kq = N.kernel3(x, n, y * sg + sh, m * sg, s.d); T = np.einsum('jab,jcb->jac', N.axes(m * sg), N.axes(m) * sg); K += np.einsum('ija,jac->ijc', Kq.reshape(3 * len(x), len(y), 3), T).reshape(3 * len(x), 3 * len(y))
        return K
    def free(s, X, Nn):
        """room for a new patch: not on top of an open one, and not a second crack right above or below a nearly parallel one"""
        ok = s.T.query(X)[0] > .7 * s.d
        if s.im: ok &= X[:, 2] > np.where(abs(Nn[:, 2]) > .45, .9, .4) * s.d                      # nor on top of its own mirror image
        for i in np.where(ok)[0]:
            b = np.array(s.T.query_ball_point(X[i], 1.5 * s.d), int); r = X[i] - s.x[b]
            if len(b): ok[i] = not ((abs(s.n[b] @ Nn[i]) > .55) & (abs((r * s.n[b]).sum(1)) > .7 * np.linalg.norm(r, axis=1))).any()
        return ok
    def steps(s, I):
        """a patch that leaves the plane of its neighbours must also tear the step between them: extra area, as a share of the patch"""
        for i in I:
            b = np.array(s.T.query_ball_point(s.px[i], 1.4 * s.d), int); b = b[abs(s.n[b] @ s.pn[i]) > .7]; s.cm[i] = abs((s.px[i] - s.x[b]) @ s.pn[i]).max(initial=0) / s.d
    def drop(s, keep): s.cx, s.cn, s.cu, s.cf, s.ct, s.cp, s.cpar, s.cm, s.cdir, s.ctw, s.px, s.pn = [q[keep] for q in (s.cx, s.cn, s.cu, s.cf, s.ct, s.cp, s.cpar, s.cm, s.cdir, s.ctw, s.px, s.pn)]; s.Kc = s.Kc[np.repeat(keep, 3)]
    def propose(s, new):
        """ways to go on from the new patches; drops the ways that new patches have closed"""
        d = s.d; X, Nn, U, F, Th, Pa, Di, Tw, X0, N0 = [[] for _ in range(10)]
        if len(s.cx):
            l = np.unique(np.concatenate(cKDTree(s.px).query_ball_point(s.x[new], 2.3 * d)).astype(int)); keep = np.ones(len(s.cx), bool); keep[l] = s.free(s.px[l], s.pn[l]) & (s.T.query(s.cx[l])[0] > .7 * d) if len(l) else True; s.drop(keep)
            if len(s.cx): s.steps(np.unique(np.concatenate(cKDTree(s.px).query_ball_point(s.x[new], 1.4 * d)).astype(int)))
        for a in new:
            xa, na, ua = s.x[a], s.n[a], s.u[a]; va = np.cross(na, ua); near = np.where(np.linalg.norm(s.g.c - xa, axis=1) < s.g.rad + 1.1 * d)[0] if s.g is not None else []; near = [f for f in near if abs(s.g.nf[f] @ (xa - s.g.c[f])) < 1.02 * d]; o = [b for b in s.T.query_ball_point(xa, 1.4 * d) if b != a]; D = s.x[o] - xa; D /= np.maximum(np.linalg.norm(D, axis=1), 1e-30)[:, None]
            for k in range(6):
                t = np.cos(k * np.pi / 3) * ua + np.sin(k * np.pi / 3) * va
                if len(o) and (D @ t).max() > .82: continue                       # the crack already goes on there
                ways = [(0., None)]
                for f in near:                                                    # where this direction, turned by th, meets a boundary plane
                    nf = s.g.nf[f]; A, B, h = nf @ t, nf @ na, nf @ (s.g.c[f] - xa) / d; R = np.hypot(A, B)
                    if s.face[a] == f: sol = [0.]
                    elif R < 1e-9 or abs(h) > R: continue
                    else: p0 = np.arctan2(B, A); q = np.arccos(np.clip(h / R, -1, 1)); sol = [(p0 + q + np.pi) % (2 * np.pi) - np.pi, (p0 - q + np.pi) % (2 * np.pi) - np.pi]
                    ways += [(th, f) for th in sol if abs(th) < np.radians(100)]
                for th, f in ways:
                    x = xa + d * (np.cos(th) * t + np.sin(th) * na); n = np.cos(th) * na - np.sin(th) * t
                    if f is not None:
                        if not s.g.inside(f, x, .1 * d): continue
                        nf = s.g.nf[f]; ps = np.arctan2(-(nf @ t), nf @ na); ps = ps - np.pi if ps > np.pi / 2 else ps + np.pi if ps <= -np.pi / 2 else ps; tw = np.arcsin(np.clip(abs(nf @ np.cross(na, t)), 0, 1)); n = nf * (1 if nf @ (np.cos(ps) * na - np.sin(ps) * t) > 0 else -1)
                    if s.box is not None and ((x < [.3 * d, .3 * d, .4 * d]) | (x > s.box - .3 * d)).any(): continue
                    u = np.cos(th) * t + np.sin(th) * na; u = np.cos(k * np.pi / 3) * u - np.sin(k * np.pi / 3) * np.cross(n, u); u -= n * (u @ n); u /= np.linalg.norm(u)
                    X.append(x); Nn.append(n); U.append(u); F.append(-1 if f is None else f); Th.append(0. if f is None else ps); Pa.append(a); Di.append(t); Tw.append(0. if f is None else tw); X0.append(xa + d * t); N0.append(na)
        if X:
            X, Nn, U, F, Th, Pa, Di, Tw, X0, N0 = map(np.array, (X, Nn, U, F, Th, Pa, Di, Tw, X0, N0)); q = s.free(X, Nn) & (s.T.query(X0)[0] > .7 * d)
            if len(s.cx) and q.any():                                              # nearly the same way is already listed
                for i, l in enumerate(cKDTree(s.px).query_ball_point(X, .12 * d)):
                    if any(s.cf[j] == F[i] and abs(s.pn[j] @ Nn[i]) > .99 and np.linalg.norm(s.cx[j] - X0[i]) < .12 * d for j in l): q[i] = False
            X, Nn, U, F, Th, Pa, Di, Tw, X0, N0 = [z[q] for z in (X, Nn, U, F, Th, Pa, Di, Tw, X0, N0)]; n0 = len(s.cx)
            if len(X): s.Kc = np.r_[s.Kc, s.block(X0, N0, s.x, s.n)]; s.cx, s.cn, s.cu, s.px, s.pn, s.ctw = np.r_[s.cx, X0], np.r_[s.cn, N0], np.r_[s.cu, U], np.r_[s.px, X], np.r_[s.pn, Nn], np.r_[s.ctw, Tw]; s.cf, s.ct, s.cpar, s.cdir = np.r_[s.cf, F], np.r_[s.ct, Th], np.r_[s.cpar, Pa], np.r_[s.cdir, Di]; s.cp = np.r_[s.cp, s.g.psi(X, F) if s.g is not None else np.full(len(X), GRAIN)]; s.cm = np.r_[s.cm, np.zeros(len(X))]; s.steps(range(n0, len(s.cx)))
    def shear(s, sn): E = N.axes(s.cn); return sn[:, 1] * (E[:, 1] * s.cdir).sum(1) + sn[:, 2] * (E[:, 2] * s.cdir).sum(1)      # shear along the way the front goes
    def ratio(s, sn):
        """energy released / fracture energy of every way on"""
        q = s.shear(sn); t = np.where(s.cf < 0, np.maximum(turn(sn[:, 0], q)[1], 0)**2, onto(sn[:, 0], q, s.ct, s.ctw)); return (sn[:, 0] > 0) * t * s.beta * s.d / EP / s.cp / (1 + s.cm)
    def open(s, go, sn):
        """open the chosen ways: inside a grain turned to the largest tension; position and direction agreed with the neighbouring front; inverse of the elastic matrix updated"""
        X, Nn, U, F = [], [], [], []; th = np.where(s.cf < 0, turn(sn[:, 0], s.shear(sn))[0], 0.); done = []
        for k in go:
            x, n, u, f = s.px[k], s.pn[k], s.cu[k], s.cf[k]; q = np.where((np.linalg.norm(s.px - x, axis=1) < .5 * s.d) & (s.pn @ n > .85) & (s.cf == f))[0]; q = q[np.unique(s.cpar[q], return_index=True)[1]]
            if f >= 0: xm = s.px[q].mean(0); x2 = xm - s.g.nf[f] * (s.g.nf[f] @ (xm - s.g.c[f])); x = x2 if s.T.query(x2)[0] > .8 * s.d else x
            else:
                q = np.where((np.linalg.norm(s.px - x, axis=1) < 1.05 * s.d) & (s.pn @ n > .7) & (s.cf < 0) & (sn[:, 0] > 0))[0]; ax = np.cross(s.cn[q], s.cdir[q]) * th[q, None]; rot = np.average(ax, axis=0, weights=sn[q, 0]**2)          # the turn is shared by the front within one spacing, so that the crack stays one sheet
                q = np.where((np.linalg.norm(s.px - x, axis=1) < .5 * s.d) & (s.pn @ n > .85) & (s.cf < 0))[0]; q = q[np.unique(s.cpar[q], return_index=True)[1]]
                for part in (1, .5, 0):
                    t, m = s.cdir[q], s.cn[q]; a = part * (np.cross(m, t) * rot).sum(1)[:, None]; x2 = (s.cx[q] - s.d * t + s.d * (np.cos(a) * t + np.sin(a) * m)).mean(0); n2 = (np.cos(a) * m - np.sin(a) * t).mean(0); n2 /= np.linalg.norm(n2)
                    b = np.array(s.T.query_ball_point(x2, 1.5 * s.d), int); b = b[s.n[b] @ n2 > .7]
                    if len(b): x2 = x2 - n2 * (((x2 - s.x[b]) * (s.n[b] + n2)).sum(1) / 2).mean()                          # small steps between neighbours heal
                    if len(b) > 1: r = (s.x[b] - x2) / s.d; n2 = np.linalg.solve(r.T @ r + .5 * np.eye(3), .5 * n2); n2 /= np.linalg.norm(n2)      # normal of the surface through the neighbours
                    if s.free(x2[None], n2[None])[0] and s.T.query(x2)[0] > .8 * s.d: x, n = x2, n2; break
            u = u - n * (u @ n); u /= np.linalg.norm(u); nb = np.array(s.T.query_ball_point(x, 1.6 * s.d), int)      # a patch that the elastic solution cannot hold apart from its neighbours is not opened
            B = -s.block(s.x, s.n, x[None], n[None]); S = -N.SELF * EP / s.d / s.hex * np.diag(SLIP); S0 = S[0, 0]; S = S - s.block(x[None], n[None], x[None], n[None], True); e = np.linalg.eigvalsh(S - B.T @ s.G @ B) / S0
            s.tried.append((*x, *n, f, abs(th[k]) if f < 0 else abs(s.ct[k]), s.ctw[k], s.cm[k], len(nb), e[0]))
            if e[0] < HOLDS: s.bad += 1; done.append(k); continue
            X.append(x); Nn.append(n); U.append(u); F.append(f)
        if not X: keep = np.ones(len(s.cx), bool); keep[done] = False; s.drop(keep); return 0
        if done: s.cp[done] = 1e9
        X, Nn, U = np.array(X), np.array(Nn), np.array(U); a = len(s.x); b = len(X); B = -s.block(s.x, s.n, X, Nn); s.Kc = np.c_[s.Kc, s.block(s.cx, s.cn, X, Nn)]; s.x, s.n, s.u, s.face = np.r_[s.x, X], np.r_[s.n, Nn], np.r_[s.u, U], np.r_[s.face, F]; s.T = cKDTree(s.x); new = np.arange(a, a + b); sl = np.array(SLIP); s.A = np.r_[s.A, np.zeros(b)]; I = np.unique(np.concatenate(s.T.query_ball_point(X, 1.6 * s.d))).astype(int); s.A[I] = s.share(I); Sn = s.hold(new)
        S = np.diag((Sn[:, None] * sl).ravel()) - s.block(X, Nn, X, Nn, True); CB = s.G @ B; Q = np.linalg.inv(S - B.T @ CB); a, b = 3 * a, 3 * b; G = np.empty((a + b, a + b)); G[:a, :a] = s.G + CB @ (Q @ CB.T); G[:a, a:] = -CB @ Q; G[a:, :a] = G[:a, a:].T; G[a:, a:] = Q
        s.self = np.r_[s.self, Sn]; I = np.setdiff1d(np.unique(np.concatenate(s.T.query_ball_point(X, 4 * s.d))).astype(int), new); S2 = s.hold(I); ch = (S2 > 1.003 * s.self[I]) | (S2 < .98 * s.self[I]); I, S2 = I[ch], S2[ch]      # neighbours: their share of the area and what holds them has changed
        if len(I): j = (3 * I[:, None] + np.arange(3)).ravel(); dl = ((S2 - s.self[I])[:, None] * sl).ravel(); W = G[:, j]; G -= W @ np.linalg.solve(np.diag(1 / dl) + W[j], W.T); s.self[I] = S2
        s.G = G; s.propose(new); return len(new)
def lattice(rad, d, nz=None):
    """round piece of triangular lattice in the plane (u, v)"""
    k = int(rad / d) + 3; j, i = np.divmod(np.arange((2 * k + 1)**2), 2 * k + 1); j -= k; i -= k; g = np.c_[(i + .5 * (j % 2)) * d, j * d * np.sqrt(3) / 2]; return g[np.hypot(*g.T) < rad]
def check():
    """1  a round crack grows under even pressure: the pressure it needs against theory, and whether it stays flat   2  a crack tilted by 45 degrees under a pull must turn square to the pull   3  which boundary energy catches a crack that meets a boundary at 30, 60 and 90 degrees"""
    d = .7e-6; g = lattice(2.1e-6, d); X = np.c_[g[:, 0], 0 * g[:, 0], g[:, 1]]; c = Crack(X, np.tile([0., 1, 0], (len(X), 1)), np.tile([1., 0, 0], (len(X), 1)), d); need = []
    while len(c.x) < 420:
        o = np.tile([1., 0, 0], len(c.x)); sn = (c.Kc @ (c.G @ o)).reshape(-1, 3); r = c.ratio(sn); k = int(np.argmax(r)); a = np.sqrt(len(c.x) * c.hex / np.pi); need.append((a, np.sqrt(1 / r[k]) / np.sqrt(np.pi * GRAIN * EP / 4 / a))); c.open([k], sn)
    need = np.array(need); w = (c.G @ np.tile([1., 0, 0], len(c.x)))[::3] / c.A; a = need[-1, 0]; print('round crack: pressure needed / theory  %s for radius 2 to 7.5 um (mean %.3f, sd %.3f); opening / theory %.3f; largest distance from the plane %.2f um; filled area / outline %.2f' % (np.round([q.mean() for q in np.array_split(need[:, 1], 5)], 2), need[:, 1].mean(), need[:, 1].std(), w.max() * np.pi * EP / 8 / a, abs(c.x[:, 1]).max() * 1e6, len(c.x) * c.hex / np.pi / np.hypot(c.x[:, 0], c.x[:, 2]).max()**2), flush=True)
    s2 = np.sqrt(.5); n = np.array([0, s2, s2]); X = g[:, :1] * [1., 0, 0] + g[:, 1:] * [0, s2, -s2]; c = Crack(X, np.tile(n, (len(X), 1)), np.tile([1., 0, 0], (len(X), 1)), d); pull = lambda n: np.einsum('ikj,ij->ik', N.axes(n), n[:, 2:3] * [0, 0, 1.])                      # tension along z
    n0 = len(X)
    while len(c.x) < 200: sn = (c.Kc @ (c.G @ pull(c.n).ravel())).reshape(-1, 3) + pull(c.cn); r = c.ratio(sn); c.open([int(np.argmax(r))], sn)
    q = np.degrees(np.arccos(np.clip(abs(c.n[n0:, 2]), 0, 1))); m = len(q) // 3; print('crack tilted 45 degrees, pulled along z: mean tilt of the new crack %.0f, %.0f, %.0f degrees in the first, middle, last third (0 is square to the pull)' % (q[:m].mean(), q[m:2 * m].mean(), q[2 * m:].mean()), flush=True)
    class One:                                                       # one endless boundary in front of a round crack
        def __init__(s, th, ratio): t = np.radians(th); s.nf = np.array([[0, np.cos(t), -np.sin(t)]]); s.c = np.array([[4e-6, 4e-6, 5.7e-6]]); s.rad = np.array([1.]); s.r = ratio
        def inside(s, f, x, tol): return True
        def psi(s, x, f): return np.where(f >= 0, s.r, 1) * GRAIN
    for th in (30, 60, 90):
        out = []
        for r in (.2, .35, .5, .65, .8):
            c = Crack(np.c_[g[:, 0], 0 * g[:, 0], g[:, 1]] + [4e-6, 4e-6, 2.5e-6], np.tile([0., 1, 0], (len(g), 1)), np.tile([1., 0, 0], (len(g), 1)), d, One(th, r), box=np.array([8e-6, 8e-6, 30e-6])); n0 = len(g)
            while len(c.x) < 130: sn = (c.Kc @ (c.G @ np.tile([1., 0, 0], len(c.x)))).reshape(-1, 3); r_ = c.ratio(sn); c.open([int(np.argmax(r_))], sn)
            t = np.radians(th); past = (c.x - [4e-6, 4e-6, 5.7e-6]) @ [0, np.cos(t), -np.sin(t)]; out.append(((c.face >= 0).sum(), ((past < -.3 * d) & (c.face < 0)).sum()))
        print('boundary met at %d degrees; for boundary / grain energy .2 .35 .5 .65 .8: patches on the boundary, patches that cut through it: %s;  theory for a turn at the front: caught below about %.2f' % (th, out, np.cos(np.radians(th) / 2)**4), flush=True)
def flaw(g, d, size=5e-6, count=1, seed=0, on=None):
    """starting flaws: half discs that follow the boundaries from the electrode upwards (bends up to 50 degrees), put where the boundaries hold most of them; several flaws at least 7 um apart.  on: number of the boundary to use, so that runs with other patch sizes start from the same flaw"""
    out = []; up = [f for f in range(len(g.polys)) if g.polys[f][:, 2].min() < 1e-9 and abs(g.nf[f][2]) < .5 and np.ptp(g.polys[f][:, 2]) > 1e-6]; mid = np.array([g.L / 2] * 2); foot = {f: g.polys[f][g.polys[f][:, 2] < 1e-9].mean(0) for f in up}; lim = 4.5e-6 if count == 1 else 11e-6; up = [f for f in up if (abs(foot[f][:2] - g.L / 2) < lim).all()]; up = sorted(up, key=lambda f: abs(foot[f][:2] / g.L - .5).max())[:8 * count]
    if on is not None: up = [on]
    for f in up:
        n = g.nf[f]; u = np.cross(n, [0, 0, 1.]); u /= np.linalg.norm(u); v = np.cross(n, u); v *= np.sign(v[2]); x = foot[f] + v * .433 * d / v[2]; c = Crack(x[None], n[None], u[None], d, g, np.array([f]), box=np.array([g.L, g.L, g.H]))
        while True:
            q = np.where((c.cf >= 0) & (abs(c.pn @ n) > .7) & (np.linalg.norm(c.px - foot[f], axis=1) < size))[0]
            if not len(q): break
            c.open([q[np.argmin(np.linalg.norm(c.px[q] - foot[f], axis=1) + 1e-6 * abs(c.ct[q]))]], np.zeros((len(c.cx), 3)))
        out.append((c.hex * len(c.x), foot[f], c))
    out.sort(key=lambda q: -q[0]); keep = []
    for q in out:
        if len(keep) < count and all(np.linalg.norm(q[1] - k[1]) > 7e-6 for k in keep): keep.append(q)
    return [np.concatenate([getattr(k[2], a) for k in keep]) for a in ('x', 'n', 'u', 'face')], [np.sqrt(2 * k[0] / np.pi) for k in keep]
def boundary_points(g, h=.3e-6):
    """points spread evenly over all boundaries, with normal and area"""
    X, N_, A = [], [], []; rng = np.random.default_rng(0)
    for q in g.polys:
        x, n, a = N.plane_points(q, h, rng)
        if a > 0: x = x if len(x) else q.mean(0)[None]; X.append(x); N_.append(np.tile(n, (len(x), 1))); A.append(np.full(len(x), a / len(x)))
    return np.vstack(X), np.vstack(N_), np.concatenate(A)
def run(g, volt, start, d, kappa=.03, wall=2400, nmax=3000, tmax=8e3, log=None, stop=None, reaction='own', conduct='own', rgb=None, slow=1., contrast=None, first=False):
    """plating, Li flow, opening and cracking in time (equations as in net_dendrite.run)
    reaction  'own': crack faces on a boundary use the exchange current of the boundary, faces inside a grain that of the grain;  'same': the boundary value everywhere (all runs before 30 Dec 2026)
    conduct   'own': boundaries are 10 nm thick and conduct K_RATIO times as well as grains (as in step 4);  'same': one conductivity
    contrast  boundary faces react this many times faster than grain faces (default: that of the constants, 1.34); the grain keeps its rate
    first     stop at the first break
    slow      waits this many times longer before a crack counts as stopped (needed when a low conductivity makes everything slower)
    rgb       resistance of a boundary in ohm m2, instead of the value that follows from 10 nm and K_RATIO"""
    x, n, u, face = start; c = Crack(x, n, u, d, g, face, images=[Z], box=np.array([g.L, g.L, g.H])); n0 = len(x); edge = d / np.sqrt(3); extra = rgb if rgb is not None else P.GB_THICK / kappa * (1 / P.K_RATIO - 1); f = N.Field(dict(x=x, L=g.L, H=g.H, kappa=kappa, ny=int(round(g.L / SET['grid'] / 1e-6)), sheets=(*boundary_points(g), extra * kappa) if conduct == 'own' else None), volt); react = lambda face: np.where(face >= 0, P.I0_GB if contrast is None else contrast * P.I0_BULK, P.I0_BULK) if reaction == 'own' else np.full(len(face), P.I0_GB); i0 = react(face); PS = 1e8; stop = stop or g.H - .8 * d
    vol, p = np.zeros(n0), np.zeros(n0); hist, tb, snaps = [], [], []; t = ext = plated = 0.; dt = 1e-2; steps = 0; why = 'limit'; t0 = time.time(); fast = Solve(); over = np.zeros(4)      # over: how often and how much Li flows beyond the straight-line limit `top`
    def refresh():
        M = len(c.x); e = c.T.query_pairs(SET['link'] * d, output_type='ndarray'); j = np.minimum((c.x / f.h).astype(int), [f.nx - 1, f.nx - 1, f.nz - 1]); f.cell = (j[:, 0] * f.nx + j[:, 1]) * f.nz + j[:, 2]; return c.G[::3, ::3] / c.A[:, None], c.G[:, ::3].copy(), e[:, 0], e[:, 1], np.linalg.norm(c.x[e[:, 0]] - c.x[e[:, 1]], axis=1), c.x[:, 2] < .75 * d, c.A.copy()
    def implicit(dt, p, vol, eta, wl):
        M = len(p); V0 = C.diagonal().mean() * A0 * PS; r_ = np.arange(M)
        def res(p, jac=True):
            o = C @ p; w = np.maximum(o, WMIN); i_, g_ = bv(eta - p * VF, i0); R = o * A0 - vol - 2 * dt * VF * i_ * wl; wf = 2 / (1 / w[I] + 1 / w[J]); q, dq = flow(wf, p[I] - p[J], dist, edge); R += np.bincount(I, dt * q, M) - np.bincount(J, dt * q, M); qm, dm = flow(w, np.where(mouth, p, 0.), .5 * d, d); R += dt * qm
            if not jac: return R, None, qm, i_
            Jm = C * A0[:, None]; Jm[r_, r_] += 2 * dt * VF * g_ * VF * wl + dt * dm * mouth + np.bincount(I, dt * dq, M) + np.bincount(J, dt * dq, M); Jm[I, J] -= dt * dq; Jm[J, I] -= dt * dq; return R, Jm, qm, i_
        for it in range(40):
            R, Jm, qm, i_ = res(p); a = p / PS > R / V0; F = np.where(a, R / V0, p / PS); err = abs(F).max()
            if err < 1e-6: break
            dp = -p.copy(); k = np.where(a)[0]; rhs = -R[k] + (Jm[np.ix_(k, np.where(~a)[0])] @ p[~a] if (~a).any() else 0); dp[k] = fast(Jm, k, rhs) if len(k) else 0; s = 1.
            for _ in range(8):
                q = np.maximum(p + s * dp, 0); e2 = abs(np.minimum(q / PS, res(q, False)[0] / V0)).max()
                if e2 < err * (1 - .1 * s): break
                s /= 2
            p = q
        R, _, qm, i_ = res(p, False); return p, (C @ p) * A0 - R, err < 1e-4, qm.sum() * dt, 2 * i_ * wl * VF * dt, it, err
    def rest(p, vol):
        """pressure of the lithium when nothing flows: smallest elastic energy with p >= 0 (projected Newton, always converges).  A safe start when the time step fails"""
        H = c.G[::3, ::3]; e = lambda p: .5 * p @ (H @ p) - vol @ p
        for _ in range(200):
            g_ = H @ p - vol; fr = ~((p <= 0) & (g_ > 0)); res_ = abs(np.where(p > 0, g_, np.minimum(g_, 0))).max()
            if res_ < 1e-9 * abs(vol).max(): break
            k = np.where(fr)[0]; dp = np.zeros(len(p)); dp[k] = -np.linalg.solve(H[np.ix_(k, k)], g_[k]); s, e0 = 1., e(p)
            for _ in range(30):
                q = np.maximum(p + s * dp, 0)
                if e(q) < e0 - 1e-4 * abs(g_ @ (q - p)): break
                s /= 2
            p = q
        return p
    C, Gn, I, J, dist, mouth, A0 = refresh(); last = 0; fails = 0
    while True:
        w = np.maximum(C @ p, 0); fill = np.where(p > 0, 1., np.clip(vol / np.maximum(w * A0, 1e-30), 0, 1)); near = np.zeros(len(p)); np.maximum.at(near, I, fill[J]); np.maximum.at(near, J, fill[I]); near[mouth] = 1; wl = A0 * np.clip(fill + SET['wet'] * near, 0, 1)
        if steps % int(SET['every']) == 0 or last != len(p):
            try: eta = f.update(np.arange(len(p)), p, wl, i0); last = len(p)
            except N.NoField as e: why = 'field'; print(e, flush=True); break
        tries = 0
        while True:
            pn, vn, good, dx, pl, it, err = implicit(dt, p, vol, eta, wl)
            if good:
                sn = (c.Kc @ (Gn @ pn)).reshape(-1, 3); r = c.ratio(sn); k = int(np.argmax(r)) if len(r) else -1
                if k < 0 or r[k] <= 1.03 or dt < 1e-7: break
                dt *= np.clip(.9 / max(r[k] - .1, .1), .25, .7)
            else:
                fails += 1; tries += 1
                if tries == 1: p = rest(p, vol)
                else: dt *= .3
            if dt < 1e-12: why = 'time step'; break
        if why == 'time step': break
        p, vol = pn, vn; t += dt; ext += dx; plated += pl.sum(); steps += 1; w = np.maximum(C @ p, 0); wf = 2 / (1 / np.maximum(w[I], WMIN) + 1 / np.maximum(w[J], WMIN)); s_ = wf * abs(p[I] - p[J]) / (2e6 / np.sqrt(3) * strong(wf) * dist); q_ = abs(flow(wf, p[I] - p[J], dist, edge)[0]) * dt; o_ = s_ > SET['top']; over += o_.sum(), len(o_), q_[o_].sum(), q_.sum(); front = run_end.front(c.x[:, 2], vol / A0, w, np.c_[I, J], mouth); hist.append((t, front, c.x[:, 2].max(), len(p) - n0, p.max(), w.max(), vol.sum(), ext, plated, dt, (bv(f.phi[f.bot], P.I0_BULK)[0]).mean(), pl.sum() / dt / VF, r[k] if k >= 0 else 0., (c.face[n0:] >= 0).sum()))
        if steps % 8 == 0: snaps.append((t, len(p), (vol / A0).astype('f4'), p.astype('f4'), w.astype('f4')))
        if log and steps % 200 == 0: log('%5d steps %4d patches  t %.0f s  Li %.1f crack %.1f um  highest pressure %.0f MPa  thickest Li %.0f nm  %d ways  %.0f s' % (steps, len(p), t, front * 1e6, c.x[:, 2].max() * 1e6, p.max() / 1e6, (vol / A0).max() * 1e9, len(c.cx), time.time() - t0))
        if k >= 0 and r[k] >= SET['accept']:
            if first: tb += [t]; why = 'first'; break
            go = [k]
            for j in np.argsort(-r)[1:40]:
                if len(go) < SET['events'] and r[j] >= SET['accept'] and all(np.linalg.norm(c.px[j] - c.px[q]) > 4 * d for q in go): go.append(j)
            m = c.open(go, sn); tb += [t] * m; vol = np.r_[vol, np.zeros(m)]; p = np.r_[p, np.zeros(m)]; C, Gn, I, J, dist, mouth, A0 = refresh(); i0 = react(c.face); dt = max(dt * .3, 1e-4)
            if len(p) - n0 >= nmax: break
        else: dt *= (1.6 if it < 10 else 1.) if k < 0 or r[k] < .8 else 1.2
        if c.x[:, 2].max() > stop: why = 'crossed' if stop >= g.H - .8 * d else 'depth'; break
        if time.time() - t0 > wall: why = 'computer time'; break
        if t > tmax * slow or dt > (400 if not tb else 1500) * slow:      # looks finished: end only if the lithium really stands still (before 1 Jan 2027 the run ended here in any case)
            if t > 50 * tmax * slow or run_end.ended('arrested', np.array(hist[-40:]), len(tb)) != 'unresolved': why = 'arrested'; break
            dt = min(dt, max(t / 5, 400 * slow))
    w = np.maximum(C @ p, 0); snaps.append((t, len(p), (vol / A0).astype('f4'), p.astype('f4'), w.astype('f4'))); new = slice(n0, None); return dict(hist=np.array(hist), x=c.x, n=c.n, u=c.u, face=c.face, area=c.A, tb=np.array(tb), n0=n0, why=why, volt=volt, snaps=np.array(snaps, dtype=object), secs=time.time() - t0, balance=(vol.sum() + ext - plated) / max(plated, 1e-30), share=(c.face[new] >= 0).mean() if len(c.x) > n0 else np.nan, bad=c.bad, tried=np.array(c.tried), fails=fails, d=d, deep=c.x[:, 2].max(), over=over, rounds=f.rounds, charge=f.worst)
if __name__ == '__main__':
    if sys.argv[1] == 'check': check(); sys.exit()
    G_, v, sd, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; d = float(sys.argv[5]) * 1e-6 if len(sys.argv) > 5 else .7e-6; g = Grains(sd, G_, L=float(os.environ.get('WIDTH', 40)) * 1e-6); st, size = flaw(g, d, count=int(os.environ.get('FLAWS', 1))); print('%d boundaries; flaws as large as half discs of radius %s um, %d patches, %.1f um deep' % (len(g.polys), np.round(np.array(size) * 1e6, 1), len(st[0]), st[0][:, 2].max() * 1e6), flush=True)
    o = run(g, v / 1e3, st, d, reaction=os.environ.get('REACTION', 'own'), conduct=os.environ.get('CONDUCT', 'own'), wall=float(os.environ.get('WALL', 2400)), log=lambda s: print(s, flush=True)); h = o['hist']; print('RESULT Gamma %.2f %g mV structure %d spacing %.2f: %s after %.0f s, %d new patches, %.0f %% on boundaries, crack %.1f um, Li %.1f um, highest pressure %.0f MPa, thickest Li %.0f nm, squeezed back %.0f %%, balance %.0e, refused %d, failed steps %d, %.0f s' % (G_, v, sd, d * 1e6, run_end.WORDS[run_end.ended(o['why'], h, len(o['tb']))], h[-1, 0], len(o['tb']), 100 * o['share'], h[-1, 2] * 1e6, h[-1, 1] * 1e6, h[:, 4].max() / 1e6, o['snaps'][-1][2].max() * 1e9, 100 * h[-1, 7] / h[-1, 8], o['balance'], o['bad'], o['fails'], o['secs'])); np.savez(out, gamma=G_, seed=sd, size=size, L=g.L, H=g.H, polys=np.array(g.polys, dtype=object), **o)
