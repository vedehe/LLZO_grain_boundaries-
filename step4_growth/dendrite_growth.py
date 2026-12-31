"""
Step 4. A Li dendrite growing through LLZO in real time: how thick the Li is, how it flows, where it breaks the LLZO.
Same grains and spring lattice as before, now at real size: 25 x 22 um, grains about 4.4 um, lattice spacing 0.25 um.  Voltage is held constant.

Every crack element carries a Li volume.  In each time step all of these are solved together:
  (1) charge balance        div(kappa grad phi) = 0                                             [B20] Eq. 1
  (2) plating on both faces i = i0 {exp(F eta/2RT) - exp(-F eta/2RT)},  eta = -phi - p V/F       [B20] Eq. 2, with the pressure term written directly: Li under pressure p plates more slowly
  (3) Li is conserved       d(volume)/dt = (V/F) i (both faces) + flow in - flow out             added
  (4) Li creeps in the slit q = (w^2/2) (n/(2n+1)) g0 (w |dp/ds| / 2k)^(1/n)                     added; creep law measured by LePage et al. 2019.  For n -> 0 this is w dp/ds = 2k, the balance of step 3
  (5) elasticity            opening w = C p; Li can only push (p >= 0) and the crack cannot close further than its Li   [B20] Eq. 5
  (6) fracture              an element breaks when f.du/2 passes its own threshold, corrected for the lattice as in step 3  [B20] Eq. 6
A new crack element starts EMPTY and has to be filled by flow and plating, so an empty (dry) crack ahead of the Li is possible.
usage: dendrite_growth.py Gamma_boundary(J/m2) voltage(mV) structure out.npz
"""
import os, sys, time; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H_, d) for d in ('..', '../step1_structure', '../step2_physics', '../step3_flaw')]
import numpy as np, parameters as P, run_end, microstructure as M, scipy.sparse as sp
from generalized_model import splu
from crack_from_flaw import crosses, flaw_path
def springs():
    """central springs only, with the exact E/(1-nu^2) of LLZO.  The shear springs of steps 2 and 3 also resist plain rotation and kept cracks about 40 % too narrow (checks.py)"""
    k = np.sqrt(3) / 2 * P.E_LLZO / (1 - P.NU_LLZO**2); return k, 1e-4 * k
SCALE = 50.; KAPPA = .03                 # 5 nm -> 250 nm; S/m, ordinary value for cubic LLZO (the 1.1e-5 S/m of [B20] would need more than 2 V across 22 um)
LATTICE = float(os.environ.get("LATTICE", 7.5))                            # see step 3
M_CREEP = 6.6; A_CREEP = .01             # strain rate = 0.01 (stress/MPa)^6.6 per second at 298 K, LePage et al., J. Electrochem. Soc. 166, A89 (2019)
GROW = float(os.environ.get("GROW", 1.6)); WMIN = .3e-9; fRT = P.F / (P.R * P.T); VF = P.V_LI / P.F
def structure(seed, gamma, grain=88e-9, spread=P.PSI_SPREAD):
    m = M.build(grain, seed); s = SCALE; e = m['e']; gbx = m['grain'][e[:, 0]] != m['grain'][e[:, 1]]; rng = np.random.default_rng(seed + 100)
    psi = np.where(gbx, gamma, P.PSI_T) * rng.uniform(1 - spread, 1 + spread, len(e)); q = P.GB_THICK / (M.A * s)       # share of an element's length that is boundary
    out = dict(x=m['x'] * s, e=e, egb=gbx, psi=psi, grain=m['grain'], seeds=m['seeds'] * s, edges=m['edges'] * s, W=m['W'] * s, H=m['H'] * s, a=M.A * s)
    out['stiff'] = np.where(gbx, 1 / (1 - q + q / P.E_RATIO), 1.); out['kappa'] = KAPPA * np.where(gbx, 1 / (1 - q + q / P.K_RATIO), 1.); return out
_wide = {}
def surroundings(m, width=100e-6):
    """stiffness of the LLZO on both sides of the modelled piece, `width` wide each, reduced to the nodes at the side walls.  Without it the walls were held, 25 um apart, and squeezed the crack (corrected 29 Dec 2026, see step5_3d/match_2d.py)"""
    a, x, n = m['a'], m['x'], len(m['x']); key = (n, width)
    if key in _wide: return _wide[key]
    from scipy.spatial import cKDTree
    kn, ks = springs(); no = int(round(width / a)); nx = int(round(m['W'] / a)) + 1; nr = int(round(m['H'] / (a * np.sqrt(3) / 2))) + 1; out = sp.csc_matrix((2 * n, 2 * n))
    for right in (0, 1):
        j, i = np.divmod(np.arange(nr * no), no); y = np.c_[(m['W'] + (i + 1 - .5 * (j % 2)) * a) if right else -(i + 1 - .5 * (j % 2)) * a, j * a * np.sqrt(3) / 2]; rim = np.where(x[:, 0] > m['W'] - 1.1 * a if right else x[:, 0] < 1.1 * a)[0]; X = np.vstack([x[rim], y]); nri = len(rim)
        e = cKDTree(X).query_pairs(1.01 * a, output_type='ndarray'); e = e[(e >= nri).any(1)]; nv = (X[e[:, 1]] - X[e[:, 0]]) / a; tv = np.c_[-nv[:, 1], nv[:, 0]]; ids = np.tile(np.arange(len(e)), 4); col = np.r_[2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1]; mk = lambda v: sp.csr_matrix((np.r_[-v[:, 0], -v[:, 1], v[:, 0], v[:, 1]], (ids, col)), (len(e), 2 * len(X))); G, S = mk(nv), mk(tv); K = (kn * G.T @ G + ks * S.T @ S).tocsc()
        far = np.where(X[:, 0] > m['W'] + (no - 1) * a if right else X[:, 0] < -(no - 1) * a)[0]; far = far[far >= nri]; tp = np.where(X[:, 1] > m['H'] - 1e-9 * SCALE)[0]; o = np.setdiff1d(np.arange(2 * nri, 2 * len(X)), np.r_[2 * far, 2 * tp + 1]); b = np.arange(2 * nri); Kob = K[o][:, b]; Kr = K[b][:, b].toarray() - Kob.T @ splu(K[o][:, o].tocsc()).solve(Kob.toarray()); g = np.c_[2 * rim, 2 * rim + 1].ravel(); r_, c_ = np.meshgrid(g, g, indexing='ij'); out = out + sp.csc_matrix((((Kr + Kr.T) / 2).ravel(), (r_.ravel(), c_.ravel())), (2 * n, 2 * n))
    _wide[key] = out; return out
def triangles(e, n):
    """the two triangles on either side of every element, as pairs of other elements (-1: none)"""
    key = {(min(i, j), max(i, j)): k for k, (i, j) in enumerate(e)}; nb = [set() for _ in range(n)]; out = -np.ones((len(e), 2, 2), int)
    for i, j in e: nb[i].add(j); nb[j].add(i)
    for k, (i, j) in enumerate(e):
        for s, c in enumerate(nb[i] & nb[j]): out[k, s] = key[(min(i, c), max(i, c))], key[(min(j, c), max(j, c))]
    return out
def flow(w, dp, d, size):
    """Li flow through a slit (m2/s per depth) and its derivative; w opening, dp pressure difference, d distance"""
    n = 1 / M_CREEP; g0 = np.sqrt(3) * A_CREEP; k = size * 1e6 / np.sqrt(3); s = w * abs(dp) / (2 * k * d); c = w**2 / 2 * n / (2 * n + 1) * g0; return c * s**M_CREEP * np.sign(dp), c * M_CREEP * s**(M_CREEP - 1) * w / (2 * k * d)
def run(m, volt, flaw=5e-6, size=1., nmax=400, tmax=36000., log=None, path=None, lattice=LATTICE, stop=None):
    a, x, e = m['a'], m['x'], m['e']; n, ne = len(x), len(e); nv = (x[e[:, 1]] - x[e[:, 0]]) / a; tv = np.c_[-nv[:, 1], nv[:, 0]]; kn, ks = springs(); KN, KS = kn * m['stiff'], ks * m['stiff']; face = a / np.sqrt(3); mid = x[e].mean(1); path = flaw_path(m, flaw) if path is None else path
    ids = np.tile(np.arange(ne), 4); col = np.r_[2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1]; mk = lambda v: sp.csr_matrix((np.r_[-v[:, 0], -v[:, 1], v[:, 0], v[:, 1]], (ids, col)), (ne, 2 * n)); G, S = mk(nv), mk(tv)
    alive = np.ones(ne, bool)
    for k in range(len(path) - 1): alive &= ~crosses(path[k], path[k + 1], x[e[:, 0]], x[e[:, 1]])
    top = np.where(x[:, 1] > m['H'] - 1e-9 * SCALE)[0]; bot = np.where(x[:, 1] < 1e-9)[0]; held = os.environ.get('HELD_SIDES') == '1'; side = np.where((x[:, 0] < 1e-9) | (x[:, 0] > m['W'] - 1e-9))[0]; fix = np.unique(np.r_[2 * top + 1, 2 * side]) if held else 2 * top + 1; around = 0 * sp.identity(2 * n) if held else surroundings(m); free = np.setdiff1d(np.arange(2 * n), fix)
    # counter side held, LLZO goes on for 100 um at both sides; the electrode side is free.  HELD_SIDES=1 gives the old, wrong walls (they act like a crack every 25 um in a clamped piece)
    lu = splu((G.T @ sp.diags(np.where(alive, KN, KN * 1e-7)) @ G + S.T @ sp.diags(np.where(alive, KS, KS * 1e-7)) @ S + around).tocsc()[free][:, free].tocsc())
    # breaking one spring changes the stiffness by two rank-one terms: the solution is updated exactly instead of being factorised again
    X, Y = [], []
    def solve(f):
        u = np.zeros((2 * n, f.shape[1])); u[free] = lu.solve(f[free])
        for A_, B_ in zip(X, Y): u += A_ @ (B_.T @ u)
        return u
    def cut(k):
        v = np.c_[G[k].toarray()[0], S[k].toarray()[0]]; z = solve(v); D = np.diag([1 / KN[k], 1 / KS[k]]) * (1 + 1e-7); A_ = z @ np.linalg.inv(D - v.T @ z); X.append(A_); Y.append(v); return A_, v
    D = sp.csr_matrix((np.r_[-np.ones(ne), np.ones(ne)], (np.tile(np.arange(ne), 2), np.r_[e[:, 0], e[:, 1]])), (ne, n)); kap = m['kappa'] / np.sqrt(3); ab = np.full(len(bot), a); ab[[np.argmin(x[bot, 0]), np.argmax(x[bot, 0])]] = a / 2
    gbn = np.zeros(n, bool); gbn[e[m['egb']].ravel()] = True; frac = P.GB_THICK / a; i0f = np.where(m['egb'], P.I0_GB, P.I0_BULK); i0b = P.I0_BULK * (1 - frac * gbn) + P.I0_GB * frac * gbn; phi = np.full(n, -volt); vin = volt
    def bv(eta, i0): s = np.clip(.5 * fRT * eta, -40, 40); return 2 * i0 * np.sinh(s), i0 * fRT * np.cosh(s)
    def ions(phi, p, wetlen):
        """potential in LLZO; electrode potential of Li is 0, counter side held at `volt`.  phi in LLZO is counted so that eta = phi (Li plates where phi > 0)"""
        L = (D.T @ sp.diags(np.where(alive, kap, kap * 1e-7)) @ D).tocsr(); fr = np.setdiff1d(np.arange(n), top); phi[top] = volt
        for _ in range(20):
            r = L @ phi; J = np.zeros(n); i_, g_ = bv(phi[bot], i0b[bot]); r[bot] += i_ * ab; J[bot] += g_ * ab
            for s_ in (0, 1): i_, g_ = bv(phi[e[bk, s_]] - p * VF, i0f[bk]); np.add.at(r, e[bk, s_], i_ * wetlen); np.add.at(J, e[bk, s_], g_ * wetlen)
            d = np.zeros(n); d[fr] = splu((L + sp.diags(J))[fr][:, fr].tocsc()).solve(-r[fr]); phi = phi + np.clip(d, -.05, .05)
            if abs(d).max() < 3e-6: break
        i_, _ = bv(phi[bot], i0b[bot]); return phi, i_, ab
    tri = triangles(e, n)
    def bridges(k):
        """last thread between two crack ends in neighbouring triangles: it lies along the crack and carries no load, so it goes too"""
        out = []
        for pair in tri[k]:
            if pair[0] >= 0 and alive[pair].all():
                for b in pair:
                    for other in tri[b]:
                        if other[0] >= 0 and k not in other and (~alive[other]).sum() == 1: out.append(b)
        return out[:1]
    bk = np.where(~alive)[0]; vol = np.zeros(len(bk)); p = np.zeros(len(bk)); t = 0.; hist, order, tb, snaps = [], [], [], []; ext = plated = lost = 0.; why = 'limit'; t0 = time.time(); U = None; nlo = None; filled0 = False; dt = 1e-3
    def geometry():
        """local crack direction, crack length carried by each element, neighbours"""
        own = sp.csr_matrix((np.ones(2 * len(bk)), (np.tile(np.arange(len(bk)), 2), e[bk].T.ravel())), (len(bk), n)); I, J = sp.triu(own @ own.T, 1).nonzero(); c = mid[bk]; q = c[None] - c[:, None]; W2 = np.hypot(q[..., 0], q[..., 1]) < 2.1 * a; T2 = np.einsum('ij,ijk,ijl->ikl', W2, q, q); tg = np.linalg.eigh(T2)[1][:, :, 1]; nl = np.c_[-tg[:, 1], tg[:, 0]]; cs = (nl * nv[bk]).sum(1); nl *= np.where(cs < 0, -1, 1)[:, None]; cs = np.maximum(abs(cs), .2)
        dist = np.maximum(abs(((c[I] - c[J]) * (tg[I] + tg[J] * np.sign((tg[I] * tg[J]).sum(1))[:, None]) / 2).sum(1)), .2 * a); return I, J, dist, nl, face * cs, x[e[bk]][:, :, 1].min(1) < 1e-9
    def loads(nl, idx): z = np.zeros((2 * n, len(idx))); j = np.arange(len(idx)); k = bk[idx]; z[2 * e[k, 0], j] = -nl[idx, 0]; z[2 * e[k, 0] + 1, j] = -nl[idx, 1]; z[2 * e[k, 1], j] = nl[idx, 0]; z[2 * e[k, 1] + 1, j] = nl[idx, 1]; return z
    I, J, dist, nl, ell, mouth = geometry(); B = loads(nl, np.arange(len(bk))); U = solve(B); C = (B.T @ U) * ell; Gn, Gs = G @ (U * ell), S @ (U * ell); ip = None
    def implicit(dt, p, vol, eta0):
        """fully implicit step: 0 <= p, crack volume >= Li volume, product zero"""
        N = len(p); Ps = 1e8; r_ = np.arange(N)
        def residual(p, jac=True):
            w = np.maximum(C @ p, WMIN); R = (C @ p) * ell - vol; Jm = C * ell[:, None] if jac else None
            for s_ in (0, 1):
                i_, g_ = bv(eta0[s_] - p * VF, i0f[bk]); R -= dt * VF * i_ * wl
                if jac: Jm[r_, r_] += dt * VF * g_ * VF * wl
            wf = 2 / (1 / w[I] + 1 / w[J]); q, dq = flow(wf, p[I] - p[J], dist, size); np.add.at(R, I, dt * q); np.add.at(R, J, -dt * q); qm, dm = flow(w, np.where(mouth, p, 0.), .5 * a, size); R += dt * qm
            if jac: np.add.at(Jm, (I, I), dt * dq); np.add.at(Jm, (J, J), dt * dq); np.add.at(Jm, (I, J), -dt * dq); np.add.at(Jm, (J, I), -dt * dq); Jm[r_, r_] += dt * dm * mouth
            return R, Jm, qm
        V0 = np.diag(C).mean() * ell.mean() * Ps
        for it in range(60):
            R, Jm, qm = residual(p); act = p / Ps > R / V0; F = np.where(act, R / V0, p / Ps); err = abs(F).max()
            if err < 1e-7: break
            A_ = np.where(act[:, None], Jm * Ps / V0, np.eye(N))
            try: d = np.linalg.solve(A_, -F) * Ps
            except np.linalg.LinAlgError: return p, vol, False, 0., np.zeros(N), 60          # a piece of LLZO has come loose; the run ends there
            s = 1.
            for _ in range(8):
                q = np.maximum(p + s * d, 0); Rq = residual(q, False)[0]; eq = abs(np.minimum(q / Ps, Rq / V0)).max()
                if eq < err * (1 - .1 * s) or s < .02: break
                s /= 2
            p = q
        R, _, qm = residual(p, False); vnew = (C @ p) * ell - R; pl = sum(bv(eta0[s_] - p * VF, i0f[bk])[0] * wl for s_ in (0, 1)) * VF * dt; return p, vnew, err < 1e-5, qm.sum() * dt, pl, it
    def state(): w = C @ p; r = np.where(alive, .5 * (KN * np.maximum(Gn @ p, 0)**2 + KS * (Gs @ p)**2 * (Gn @ p > 0)) / (m['psi'] * a / lattice), 0); return w, r
    steps = 0; lastsnap = -1; first = np.nan
    while True:
        # an element plates on the part of its faces that Li touches; Li enters from filled neighbours
        w = np.maximum(C @ p, 0); fill = np.where(p > 0, 1., np.clip(vol / np.maximum(w * ell, 1e-30), 0, 1)); near = np.zeros(len(bk)); np.maximum.at(near, I, fill[J]); np.maximum.at(near, J, fill[I]); near[mouth] = 1; wl = ell * np.clip(np.maximum(fill, 0) + 1e-3 * near, 0, 1)
        phi, ib, _ = ions(phi, p, wl); eta0 = phi[e[bk]].T
        while True:
            pn, vn, good, dx, pl, it = implicit(dt, p, vol, eta0)
            if good:
                old = p; p = pn; w, r = state(); p = old; k = int(np.argmax(r))
                if r[k] <= 1.02 or dt < 1e-9: break
                dt *= np.clip(.9 / max(r[k] - .1, .1), .2, .7) if r[k] < 4 else .25
            else: dt *= .3
            if dt < 1e-13: why = 'time step'; break
        if why == 'time step': break
        p, vol = pn, vn; t += dt; ext += dx; plated += pl.sum(); steps += 1; li = vol.sum(); front = run_end.front(x[e[bk]][:, :, 1].max(1), vol / ell, np.maximum(C @ p, 0), np.c_[I, J], mouth); tipc = x[e[bk]][:, :, 1].max(); it_el = (ib * ab).sum(); it_cr = pl.sum() / dt / VF
        hist.append((t, front, tipc, len(order), p.max(), w.max(), li, ext, plated, it_el, it_cr, r[k], dt))
        if steps % 10 == 0 or r[k] >= .98 and len(order) % 4 == 0: snaps.append((t, bk.copy(), vol / ell, w.copy(), p.copy(), pl / dt / VF / np.maximum(2 * wl, 1e-30)))
        if log and steps % 100 == 0: log('%5d steps %3d breaks  t %.1f s  front %.1f um  tip pressure %.0f MPa  thickest Li %.0f nm  %.0f s' % (steps, len(order), t, front * 1e6, p.max() / 1e6, w.max() * 1e9, time.time() - t0))
        if r[k] >= .98:
            o1 = nl
            for k in [k] + bridges(k): order.append(k); tb.append(t); A_, v = cut(k); U += A_ @ (v.T @ U); alive[k] = False; bk = np.r_[bk, k]; vol = np.r_[vol, 0.]; p = np.r_[p, 0.]
            new = len(bk) - len(o1); I, J, dist, nl, ell, mouth = geometry(); ch = np.where(np.r_[abs(nl[:-new] - o1).max(1) > 1e-9, np.ones(new, bool)])[0]; B = np.c_[B, np.zeros((2 * n, new))]; U = np.c_[U, np.zeros((2 * n, new))]; B[:, ch] = loads(nl, ch); U[:, ch] = solve(B[:, ch]); C = (B.T @ U) * ell; Gn, Gs = G @ (U * ell), S @ (U * ell); dt = max(dt * .2, 1e-6)
            if len(order) >= nmax: break
            c = mid[k]
            if min(c[0], m['W'] - c[0]) < 1.5 * a: why = 'side'; break
            if stop and tipc > stop: why = 'front'; break
        else: dt = dt * (GROW if it < 12 else 1.) if r[k] < .8 else dt * 1.15
        if tipc > m['H'] - 2.2 * a: why = 'short'; break           # the last two lattice rows touch the counter side; the held edge there would disturb the stress
        if t > tmax: why = 'arrested'; break
        if not order and dt > 600 or order and dt > 3000: why = 'arrested'; break
    snaps.append((t, bk.copy(), vol / ell, np.maximum(C @ p, 0), p.copy(), np.zeros(len(bk)) if len(pl) != len(bk) else pl / dt / VF / np.maximum(2 * wl, 1e-30)))
    return dict(hist=np.array(hist), order=np.array(order), tb=np.array(tb), why=why, n0=int((~alive).sum() - len(order)), snaps=np.array(snaps, dtype=object), bk=bk, phi=phi, secs=time.time() - t0, volt=volt, u=U @ (p * ell), balance=(vol.sum() + ext - plated) / max(plated, 1e-30))
if __name__ == '__main__':
    g, v, s, out = float(sys.argv[1]), float(sys.argv[2]) / 1e3, int(sys.argv[3]), sys.argv[4]; size = float(sys.argv[5]) if len(sys.argv) > 5 else 1.; m = structure(s, g); o = run(m, v, size=size, log=print); h = o['hist']
    print('Gamma %.2f, %.0f mV, structure %d: %s after %.0f s, %d breaks, %.0f %% in boundaries, thickest Li %.0f nm, highest pressure %.0f MPa, %.0f %% of the Li plated in the crack was squeezed back out; Li balance error %.0e; %.0f s, %d steps' % (g, v * 1e3, s, run_end.WORDS[run_end.ended(o['why'], h, len(o['order']))], h[-1, 0], len(o['order']), 100 * m['egb'][o['order']].mean() if len(o['order']) else 0, h[:, 5].max() * 1e9, h[:, 4].max() / 1e6, 100 * h[-1, 7] / h[-1, 8], o['balance'], o['secs'], len(h))); np.savez(out, gamma=g, seed=s, **o)
