"""The crack of Kazyak et al., Matter 2, 1025 (2020), Fig. 8, with its real shape and in their cell.
Their crack is a sheet that leaves the surface at about 45 degrees and then runs almost flat below it: 53 um deep at 460 um from the line where it meets the surface (their Fig. S7C).  It grows along the surface.  The half discs of large_flaw.py cannot show that.
  shape         taken from their profile, not calculated.  The model finds how far the front goes, not which way the sheet turns
  elasticity    exact for a half space with a free surface: triangular dislocation elements (cutde, Nikkhoo and Walter 2015).  Faces slide freely
  fracture      an element opens when the energy release of the front beside it reaches G.  It is read from the opening and sliding of the last open element: TIP x E' x (opening^2 + sliding^2) / 8 h.  TIP from round cracks of known energy release (`check`): 1.03 deep in the LLZO, less where the sheet is only a few elements below the surface
  current       their cell: two electrodes 0.5 x 1.06 mm side by side on a pellet 1.09 mm thick, total current fixed.  Potential of every element from images (the surface conducts nothing)
  Li            plating slowed by pressure, creep along the crack, out through the surface line: the laws of through_grains.py
usage: surface_crack.py check | cell | out.jsonl mA [name=value ...]
  G=5.3 (J/m2)  rct=5 (ohm cm2)  kappa=.055 (S/m, from their impedance: 16 kohm, Fig. 2F, see `cell`)  h=6 (um, element)  wide=110 long=150 (um, crack seen in their Fig. 8D)  gap=1500 (um between electrodes)  scratch=1 (Li in the scratch carries current)  li=bulk diff=0  go=30 (um of growth)  old=0 (um of Li left in the crack by earlier pulses)  tip=1 (times TIP)
"""
import os, sys, json, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')] + [p for p in os.environ.get('LIB', '').split(':') if p]
KEYS = dict(G=5.3, rct=5., kappa=.055, h=6., wide=110., long=150., gap=1500., scratch=1., li='bulk', diff=0., go=30., old=0., tip=1., wall=900., tmax=600., flat=0.); AREA = 5.3e-7   # m2: 0.0267 mA at 5 mA/cm2 (Fig. 8G)
TIPS = 1.
TIP = [1.2, 2, 4, 10], [.45, .63, .88, 1.03]                                 # depth in elements, factor
import numpy as np
PROFILE = np.array([[0, 0], [14, 14], [24, 20], [37, 27], [63, 33], [95, 40], [143, 46], [177, 47], [233, 51], [336, 57], [444, 59]]) * 1e-6      # distance from the surface line, depth (read off Fig. S7C and S7B)
THICK = 1.09e-3
def elastic(Q):
    """traction on every quadrilateral (two shears, tension) from unit sliding and opening of every other one: (3N, 3N), symmetric for equal areas"""
    import cutde.halfspace as HS, parameters as P; nu = P.NU_LLZO; mu = P.E_LLZO / 2 / (1 + nu); lam = 2 * mu * nu / (1 - 2 * nu); N = len(Q); T = np.ascontiguousarray(np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])); c = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]; s = np.cross([0, 0, 1.], n); z = np.linalg.norm(s, axis=1) < 1e-9; s[z] = np.array([0, 1., 0]) * n[z, 2:3]; s /= np.linalg.norm(s, axis=1)[:, None]; B = np.stack([s, np.cross(n, s), n], 1); K = np.zeros((3 * N, 3 * N))
    for a in range(0, 2 * N, 200):
        i = np.arange(a, min(a + 200, 2 * N)); e = HS.strain_matrix(np.ascontiguousarray(c[i]), T, nu).reshape(len(i), 6, 2, N, 3).sum(2); tr = e[:, :3].sum(1); S = 2 * mu * e; S[:, :3] += lam * tr[:, None]; S = S.reshape(len(i), 6, -1); M = S[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(len(i), 3, 3, -1); t = np.einsum('iabk,ib,ica->ick', M, n[i], B[i]).reshape(len(i), 3, 3 * N)
        for j, k in enumerate(i % N): K[3 * k:3 * k + 3] += .5 * t[j]
    return K
class Sheet:
    """open elements, and the energy that opening each neighbour would set free"""
    def __init__(s, K, nb, act, h, depth): s.K, s.nb = K, nb; s.tip = TIPS * np.interp(depth / h, *TIP) / 8 / h; s.act = np.array(act); s.C = np.linalg.inv(-K[np.ix_(s.dof(s.act), s.dof(s.act))]); s.ways()
    @staticmethod
    def dof(i): return (3 * np.asarray(i)[:, None] + np.arange(3)).ravel()
    def ways(s):
        on = -np.ones(len(s.nb), int); on[s.act] = np.arange(len(s.act)); c = np.unique(s.nb[s.act]); c = c[c >= 0]; s.cand = c[on[c] < 0]; s.by = np.where(s.nb[s.cand] >= 0, on[s.nb[s.cand]], -1); s.D = s.C[:, 2::3]; s.pull = s.K[np.ix_(3 * s.cand + 2, s.dof(s.act))]
    def energy(s, p):
        """energy release (J/m2) at each neighbour of the open elements, for pressures p in these"""
        import net_dendrite as N; D = s.D @ p; w = np.r_[(D.reshape(-1, 3)**2).sum(1), 0.]; return np.where(s.pull @ D > 0, w[s.by].max(1) * N.EP * s.tip[s.cand], 0)
    def open(s, new):
        a, n = s.dof(s.act), s.dof(new); B = -s.K[np.ix_(a, n)]; D = -s.K[np.ix_(n, a)]; CB = s.C @ B; DC = D @ s.C; Q = np.linalg.inv(-s.K[np.ix_(n, n)] - D @ CB); s.C = np.block([[s.C + CB @ Q @ DC, -CB @ Q], [-Q @ DC, Q]]); s.act = np.r_[s.act, new]; s.ways()
def mesh(h, x0, x1, width, flat=0.):
    """squares of side h on the sheet: along the surface (x) and down the sheet.  flat: a flat sheet at this depth instead"""
    nx, ns = int(round((x1 - x0) / h)), int(round(width / h)); q = PROFILE; L = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; s = np.arange(ns + 1) * h; y, z = (s, np.full(ns + 1, flat)) if flat else (np.interp(s, L, q[:, 0]), np.interp(s, L, q[:, 1])); x = x0 + np.arange(nx + 1) * h; I, J = np.meshgrid(np.arange(nx), np.arange(ns), indexing='ij'); I, J = I.ravel(), J.ravel(); Q = np.stack([np.stack([x[I + a], y[J + b], -z[J + b]], 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1); k = I * ns + J
    nb = np.stack([np.where(I > 0, k - ns, -1), np.where(I < nx - 1, k + ns, -1), np.where(J > 0, k - 1, -1), np.where(J < ns - 1, k + 1, -1)], 1); return Q, nb, I, J, nx, ns
def rect(x0, x1, y0, y1, n, m):
    a = lambda u, v, n: .5 * (u + v) - .5 * (v - u) * np.cos(np.pi * np.arange(n + 1) / n); X, Y = a(x0, x1, n), a(y0, y1, m); i, j = np.meshgrid(np.arange(n), np.arange(m), indexing='ij'); i, j = i.ravel(), j.ravel(); return np.c_[.5 * (X[i] + X[i + 1]), .5 * (Y[j] + Y[j + 1]), 0 * i], np.c_[X[i + 1] - X[i], Y[j + 1] - Y[j]]
def green(a, sa, b, sb):
    """potential at elements a from a unit current out of elements b, times conductivity; every source has its images in both faces of the pellet"""
    out = np.zeros((len(a), len(b))); g = (np.arange(4) + .5) / 4 - .5
    for n in range(-4, 5):
        for sg in (1, -1):
            dz = a[:, None, 2] - (sg * b[None, :, 2] + 2 * n * THICK); r2 = (a[:, None, 0] - b[None, :, 0])**2 + (a[:, None, 1] - b[None, :, 1])**2 + dz**2; out += 1 / np.sqrt(np.maximum(r2, 1e-18))
            if n: continue
            i, j = np.where(r2 < (4 * np.maximum(sb.max(1), sa.max(1)[:, None]))**2)                    # close pairs: average over the source, and the exact mean for the element itself
            if len(i):
                u = sb[j, 0][:, None, None] * g[None, :, None]; v = sb[j, 1][:, None, None] * g[None, None]; R2 = (a[i, 0] - b[j, 0])[:, None, None]**2 * 0 + ((a[i, 0] - b[j, 0])[:, None, None] - u)**2 + ((a[i, 1] - b[j, 1])[:, None, None] - v)**2 + dz[i, j][:, None, None]**2; val = (1 / np.sqrt(np.maximum(R2, 1e-18))).mean((1, 2)); me = r2[i, j] < 1e-18
                w, l = sb[j].min(1), sb[j].max(1); val = np.where(me, 2 * (np.arcsinh(l / w) / l + np.arcsinh(w / l) / w) * .843, val); out[i, j] += val - 1 / np.sqrt(np.maximum(r2[i, j], 1e-18))
    return out / 4 / np.pi
class Cell:
    """potential in the LLZO at the crack:  phi = I x base - M @ (current into each crack element)"""
    def __init__(s, x, sx, rct, kappa, gap=1.5e-3, edge=-.66e-3, scratch=True, fine=1):
        W = [rect(edge - .5e-3, edge, -.53e-3, .53e-3, 12 * fine, 20 * fine)]
        if scratch: W.append(rect(edge, -60e-6, -40e-6, 40e-6, 20 * fine, 4 * fine))
        C = rect(edge + gap, edge + gap + .5e-3, -.53e-3, .53e-3, 12 * fine, 20 * fine); e = np.concatenate([q[0] for q in W] + [C[0]]); se = np.concatenate([q[1] for q in W] + [C[1]]); nw = len(e) - len(C[0]); A = se.prod(1); N = len(e); R = np.zeros((N + 2, N + 2)); R[:N, :N] = green(e, se, e, se) / kappa + np.diag(rct / A); w = np.arange(N) < nw
        R[:N, N] = -1.; R[:N, N + 1] = np.where(w, 0., 1.); R[N, :N] = w; R[N + 1, :N] = ~w                         # phi = phi0 - G q;  working side: phi = rct q / A;  other side: phi = V + rct q / A
        Ri = np.linalg.inv(R); rhs = np.zeros(N + 2); rhs[N], rhs[N + 1] = 1, -1; q0 = Ri @ rhs; s.ohm = float(q0[N + 1]); s.q0 = q0[:N]; s.e, s.se, s.w = e, se, w
        if x is None: return
        Gx = green(x, sx, e, se) / kappa; L = np.c_[Gx, -np.ones(len(x)), np.zeros(len(x))]; s.base = -L @ q0          # phi at the crack for 1 A
        F = np.zeros((N + 2, len(x))); F[:N] = -green(e, se, x, sx) / kappa; F[N] = -1; s.M = green(x, sx, x, sx) / kappa + L @ (Ri @ F)
def cached(name, f):
    d = os.environ.get('CACHE', '.'); n = os.path.join(d, name + '.npy')
    if os.path.exists(n): return np.load(n)
    K = f(); np.save(n + '.%d.npy' % os.getpid(), K); os.replace(n + '.%d.npy' % os.getpid(), n); return K
def run(mA, k):
    global TIPS; TIPS = k['tip']; import net_dendrite as N, parameters as P; N.LI, N.DIFF = k['li'], k['diff']; VF, bv, WMIN = N.VF, N.bv, N.WMIN; h = k['h'] * 1e-6; x0, x1, wd = -k['long'] * 1e-6, (k['go'] + 40) * 1e-6, min(k['wide'] + 60, 400) * 1e-6; x0 = -np.ceil(-x0 / h) * h; Q, nb, I, J, nx, ns = mesh(h, x0, x1, wd, k['flat'] * 1e-6); K = cached('sheet_%g_%g_%g_%g_%g' % (k['h'], k['long'], k['go'], k['wide'], k['flat']), lambda: elastic(Q)); c = Q.mean(1); n = len(Q); Ah = h * h
    i0 = P.R * P.T / P.F / (k['rct'] * 1e-4); cell = Cell(c, np.full((n, 2), h), k['rct'] * 1e-4, k['kappa'], k['gap'] * 1e-6, scratch=bool(k['scratch'])); cur = 10 * mA * AREA; sm = (J + .5) * h; back = -(x0 + (I + .5) * h); shape = lambda b: k['wide'] * 1e-6 * np.sqrt(np.clip(1 - (1 - np.clip(b / 1e-4, 0, 1))**2, 0, 1)); act = np.where((back > 0) & (sm < np.maximum(shape(back), 2.01 * h)))[0]; s = Sheet(K, nb, act, h, -c[:, 2]); n0 = len(act); noise = np.random.default_rng(1).uniform(.9, 1.1, n); tip0 = 0.; PS = 1e8; old = k['old'] * 1e-6
    vol = np.zeros(n0); p = np.zeros(n0); phi = cur * cell.base[act]; t = ext = plated = 0.; dt = 1e-3; hist = []; t0 = time.time(); why = ''; steps = 0; t_first = None
    def pairs(): on = -np.ones(n, int); on[s.act] = np.arange(len(s.act)); a = np.repeat(np.arange(len(s.act)), 2); b = on[np.where(nb[s.act][:, [1, 3]] >= 0, nb[s.act][:, [1, 3]], 0).ravel()]; ok = (nb[s.act][:, [1, 3]].ravel() >= 0) & (b >= 0); return a[ok], b[ok], J[s.act] == 0
    a, b, mouth = pairs(); Cn = s.C[2::3, 2::3]; M = cell.M[np.ix_(s.act, s.act)]; r_ = np.arange(n0); rest = np.where(np.arange(n0) < n0, old, 0)
    def flow(w, dp, dist): return N.flow(np.minimum(w, 5e-6), dp, dist, h)
    def solve(dt, p, phi, vol, wl):
        m = len(p); V0 = Cn.diagonal().mean() * Ah * PS; r_ = np.arange(m); base = cur * cell.base[s.act]
        def res(p, phi):
            o = Cn @ p; w = np.maximum(o + rest, WMIN); i_, g_ = bv(phi - p * VF, i0); R = o * Ah - vol - 2 * dt * VF * i_ * wl; wf = 2 / (1 / w[a] + 1 / w[b]); q, dq = flow(wf, p[a] - p[b], h); R += np.bincount(a, dt * q, m) - np.bincount(b, dt * q, m); qm, dm = flow(w, np.where(mouth, p, 0.), .5 * h); R += dt * qm; E = phi - base + M @ (2 * i_ * wl); return R, E, i_, g_, dq, dm, qm
        good = False
        for it in range(40):
            R, E, i_, g_, dq, dm, qm = res(p, phi); z = p / PS > R / V0; err = max(abs(np.where(z, R / V0, p / PS)).max(), abs(E).max() / .01)
            if err < 1e-6: good = True; break
            g2 = 2 * g_ * wl; Y = M * g2; Y[r_, r_] += 1; Yi = np.linalg.solve(Y, np.c_[E, M * (g2 * VF)])                  # d phi = -Yi[:, 0] + Yi[:, 1:] d p
            Jm = Cn * Ah; Jm[r_, r_] += dt * VF * g2 * VF + dt * dm * mouth + np.bincount(a, dt * dq, m) + np.bincount(b, dt * dq, m); Jm[a, b] -= dt * dq; Jm[b, a] -= dt * dq; Jm -= (dt * VF * g2)[:, None] * Yi[:, 1:]; rhs = -R - dt * VF * g2 * Yi[:, 0]; dp = -p.copy(); u, v = np.where(z)[0], np.where(~z)[0]
            if len(u): dp[u] = np.linalg.solve(Jm[np.ix_(u, u)], rhs[u] + (Jm[np.ix_(u, v)] @ p[v] if len(v) else 0))
            f = 1.
            for _ in range(8):
                p2 = np.maximum(p + f * dp, 0); ph2 = phi - f * Yi[:, 0] + Yi[:, 1:] @ (p2 - p); R2, E2 = res(p2, ph2)[:2]; e2 = max(abs(np.where(p2 / PS > R2 / V0, R2 / V0, p2 / PS)).max(), abs(E2).max() / .01)
                if e2 < err * (1 - .1 * f): break
                f /= 2
            p, phi = p2, ph2
        R, E, i_, g_, dq, dm, qm = res(p, phi); return p, phi, (Cn @ p) * Ah - R, good, qm.sum() * dt, 2 * i_ * wl * VF * dt, it
    while True:
        w = np.maximum(Cn @ p, 0) + rest; fill = np.where((p > 0) | (rest > 0), 1., np.clip(vol / np.maximum(w * Ah, 1e-30), 0, 1)); near = np.zeros(len(p)); np.maximum.at(near, a, fill[b]); np.maximum.at(near, b, fill[a]); near[mouth] = 1; wl = Ah * np.clip(fill + 1e-3 * near, 0, 1)
        while True:
            pn, fn, vn, good, dx, pl, it = solve(dt, p, phi, vol, wl)
            if good:
                r = s.energy(pn) / (k['G'] * noise[s.cand]); q = int(np.argmax(r))
                if r[q] <= 1.03 or dt < 1e-8: break
                dt *= np.clip(.9 / max(r[q] - .1, .1), .25, .7)
            else: dt *= .3
            if dt < 1e-12: why = 'time step'; break
        if why: break
        p, phi, vol = pn, fn, vn; t += dt; ext += dx; plated += pl.sum(); steps += 1; thick = vol / Ah + rest; w = np.maximum(Cn @ p, 0) + rest; full = (thick >= .5 * w) & (thick > .3e-9); band = (sm[s.act] > 8e-6) & (sm[s.act] < 45e-6); X = x0 + (I[s.act] + 1) * h; rows = np.unique(J[s.act][band]); tip = float(np.mean([X[band & (J[s.act] == j)].max() for j in rows])); li = float(np.mean([X[band & full & (J[s.act] == j)].max(initial=x0) for j in rows])); hist.append((t, tip, li, len(p) - n0, p.max(), w.max(), vol.sum(), ext, plated, pl.sum() / dt / VF, sm[s.act].max()))
        if r[q] >= .97:
            go = [q]; pos = c[s.cand]
            for j in np.argsort(-r)[1:30]:
                if len(go) < 4 and r[j] >= .97 and all(np.linalg.norm(pos[j] - pos[u]) > 4 * h for u in go): go.append(j)
            new = s.cand[go]; t_first = t if t_first is None else t_first; s.open(new); m = len(new); vol, p = np.r_[vol, np.zeros(m)], np.r_[p, np.zeros(m)]; phi = np.r_[phi, cur * cell.base[new]]; rest = np.r_[rest, np.zeros(m)]; a, b, mouth = pairs(); Cn = s.C[2::3, 2::3]; M = cell.M[np.ix_(s.act, s.act)]; dt = max(dt * .3, 1e-5)
        else: dt *= (1.6 if it < 10 else 1.) if r[q] < .8 else 1.2
        if tip > k['go'] * 1e-6: why = 'grew'; break
        if (I[s.act] == nx - 1).any() or (J[s.act] == ns - 1).any(): why = 'edge of the mesh'; break
        if time.time() - t0 > k['wall']: why = 'computer time'; break
        if t > k['tmax']: why = 'time'; break
    h_ = np.array(hist); at = lambda col, d: float(h_[np.argmax(h_[:, col] >= d * 1e-6), 0]) if (h_[:, col] >= d * 1e-6).any() else None; d1, d2 = k['go'] / 3, k['go'] * .98; v = {}
    for name, col in (('crack', 1), ('li', 2)): u1, u2 = at(col, d1), at(col, d2); v['v_' + name] = (d2 - d1) / (u2 - u1) if u1 is not None and u2 else None
    out = dict(mA=mA, **k, why=why, t_first=t_first, t_end=t, front=h_[-1, 1] * 1e6, li_front=h_[-1, 2] * 1e6, **v, new=int(h_[-1, 3]), n0=n0, pmax=h_[:, 4].max() / 1e6, width=h_[-1, 5] * 1e9, share=h_[-1, 9] / cur, back=h_[-1, 7] / h_[-1, 8], balance=float((vol.sum() + ext - plated) / plated), ohm=cell.ohm, steps=steps, secs=time.time() - t0); return out, dict(hist=h_, act=s.act, I=I, J=J, h=h, x0=x0, n0=n0, vol=vol, p=p)
def check():
    """round cracks grown element by element under even pressure.  Deep: theory (G = 4 p^2 a / pi E').  Close below the surface: against the same crack with finer elements"""
    import net_dendrite as N; EP = N.EP; out = []
    for depth, label in [q for q in ((1e3, 'deep'), (4., 'depth 4 h'), (2., 'depth 2 h'), (1.2, 'depth 1.2 h')) if len(sys.argv) < 3 or q[0] == float(sys.argv[2])]:
        h = 1e-6; g = np.arange(24); X, Y = np.meshgrid(g, g, indexing='ij'); X, Y = X.ravel(), Y.ravel(); Q = np.stack([np.stack([(X + a) * h, (Y + b) * h, np.full(len(X), -depth * h)], 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1); K = elastic(Q); k = X * 24 + Y; nb = np.stack([np.where(X > 0, k - 24, -1), np.where(X < 23, k + 24, -1), np.where(Y > 0, k - 1, -1), np.where(Y < 23, k + 1, -1)], 1); r = np.hypot(X - 11.5, Y - 11.5); s = Sheet(K, nb, np.where(r < 3)[0], h, np.full(len(X), depth * h)); s.tip[:] = 1 / 8 / h; print(label, 'asymmetry %.1e' % (abs(K - K.T).max() / abs(K).max()), end='  ')
        q = []
        while len(s.act) < 320:
            e = s.energy(np.ones(len(s.act))); A = len(s.act) * h * h; U = s.C[2::3, 2::3].sum() * h * h / 2; q.append((A, e.max(), U)); s.open([s.cand[int(np.argmax(e))]])
        q = np.array(q); A, e, U = q.T; a = np.sqrt(A / np.pi); i = np.searchsorted(A, np.array([40, 80, 120, 160, 200, 240, 280]) * h * h); G = np.gradient(np.poly1d(np.polyfit(np.sqrt(A), U, 6))(np.sqrt(A)), A); print('energy release from the compliance / from the opening at the front (gives TIP):', np.round([(G[max(j - 10, 0):j + 10] / e[max(j - 10, 0):j + 10]).mean() for j in i], 3), ' theory / compliance:', np.round(4 * a[i] / np.pi / EP / G[i], 3), flush=True)
if __name__ == '__main__':
    A = sys.argv
    if len(A) < 2: print(__doc__)
    elif A[1] == 'check': check()
    elif A[1] == 'cell':
        for f in (1, 2): print('grid', f, ' resistance x conductivity (1/m), no crack: gap 0.5 mm %.0f, 1.5 mm %.0f' % tuple(Cell(None, None, 1e-12, 1., g, scratch=False, fine=f).ohm for g in (.5e-3, 1.5e-3)), flush=True)
    else: k = dict(KEYS); k.update({q.split('=')[0]: type(KEYS[q.split('=')[0]])(q.split('=')[1]) for q in A[3:]}); o, z = run(float(A[2]), k); open(A[1], 'a').write(json.dumps(o) + '\n'); print('RESULT', json.dumps(o), flush=True); np.savez_compressed(A[1].replace('.jsonl', '') + '_%s.npz' % '_'.join(A[2:]).replace('=', ''), **z)
