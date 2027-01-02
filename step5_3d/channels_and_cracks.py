"""Step 5, one model for both: lithium fills open channels AND cracks the closed boundary between them.
Until now channel_growth.py had channels that could not crack, and through_grains.py had cracks without channels.  Here every boundary of the 3D grains is covered with patches.
  open channel    a patch with a gap of its own (about 120 nm) before any pressure acts
  closed patch    no gap; it opens when the energy released reaches its own fracture energy (2.65 J/m2 on average, spread 40 %)
  both            lithium plates on them (slower under pressure), creeps along them, and presses them open; every open patch feels the pressure in all others (3D elasticity, normal opening; SLIDE=1 adds sliding)
  current         as in front_at_depth.py: a local box around a front deep inside a thick pellet, constant current, measured contact resistance RI [W21]
Left out: cracks through grains, channels beyond the reach of the lithium (they would make the LLZO a little softer), residual stress.
usage:  channels_and_cracks.py depth(um) S(um) current(mA/cm2) structure seconds [Gamma=2.65] [cracks=1] [out.npz]      LI=indent DIFF=1: strong thin Li      cracks=0: the same model with boundaries that hold"""
import os, sys, time; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, os.path.join(H_, '..')]
import numpy as np, scipy.sparse as sp, net_dendrite as N, channel_growth as C, run_end; from scipy.sparse.linalg import splu, gmres, LinearOperator
VF, EP, KAPPA = N.VF, N.EP, C.KAPPA; SLIDE = bool(int(os.environ.get('SLIDE', 0))); ND = 3 if SLIDE else 1
def block(m, i, j):
    """stress on patches i from unit opening of patches j (and from sliding)"""
    x, n, d, A = m['x'], m['n'], m['d'], m['area']
    K = (N.kernel3 if SLIDE else N.kernel)(x[i], n[i], x[j], n[j], d) * A; a, b = np.where(i[:, None] == j[None])
    for c in range(ND):
        for e in range(ND): K[ND * a + c, ND * b + e] = (c == e) * N.SELF * EP / d * (1. if c == 0 else 1 - N.P.NU_LLZO / 2)
    return K
K_S, K_P = 1.13, 1.03                                                # K / sqrt(d) = K_S x stress of the next patch + K_P x pressure at the crack tip.  Two terms, because a crack of a few patches is narrow: its stress one patch ahead is the singular part minus the pressure.  See rule()
OVER, EVENTS = float(os.environ.get('OVER', 1.15)), int(os.environ.get('EVENTS', 12))      # numerical: how far a place may pass its limit in one step, and most patches that open in one step
def rule(d):
    """the two numbers of the crack rule, from cracks for which K is known: long straight strips 1 to 8 patches wide (K^2 = pi p^2 a) and round cracks (K^2 = 4 p^2 a / pi); then a round crack that grows, and the pressure it needs against theory"""
    j, i = np.divmod(np.arange(81 * 41), 81); g = np.c_[(i + .5 * (j % 2)) * d, j * d * np.sqrt(3) / 2]; g -= g[20 * 81 + 40]; A = np.sqrt(3) / 2 * d * d; X = np.c_[g[:, 0], 0 * g[:, 0], g[:, 1]]; nn = np.tile([0., 1, 0], (len(X), 1))
    def ahead(q):
        K = N.kernel(X[q], nn[q], X[q], nn[q], d) * A; np.fill_diagonal(K, N.SELF * EP / d); w = np.linalg.solve(-K, np.ones(q.sum())); near = np.array([np.linalg.norm(g[q] - y, axis=1).min() < 1.05 * d for y in g]) & ~q; return w, near, N.kernel(X[near], nn[near], X[q], nn[q], d) * A @ w
    for kind, k in [('strip', v) for v in (1, 2, 3, 5, 8)] + [('round', v) for v in (2.5, 4, 6, 9)]:
        q = (abs(g[:, 0]) < 30 * d) & (g[:, 1] > -.1 * d) & (g[:, 1] < (k - .5) * d * np.sqrt(3) / 2) if kind == 'strip' else np.hypot(*g.T) < k * d; a = k * d * np.sqrt(3) / 4 if kind == 'strip' else np.sqrt(q.sum() * A / np.pi); K = np.sqrt((np.pi if kind == 'strip' else 4 / np.pi) * a / d); w, near, s = ahead(q); s = s[(abs(g[near, 0]) < 10 * d) | (kind == 'round')]; s = np.sqrt((s**2).mean())
        print('%s %g patches: stress ahead / pressure %.2f, exact K %.2f, rule %.2f; opening / theory %.2f' % (kind, k, s, K, K_S * s + K_P, w.max() * EP / 4 / a if kind == 'strip' else w.max() * np.pi * EP / 8 / a))
    q = np.hypot(*g.T) < 2.1 * d; out = []
    while q.sum() < 400: w, near, s = ahead(q); a = np.sqrt(q.sum() * A / np.pi); out.append((np.sqrt(4 * a / np.pi / d), s.max())); q[np.where(near)[0][np.argsort(-s)[:max(1, len(s) // 12)]]] = True
    k, s = np.array(out).T; f = np.linalg.lstsq(np.c_[s, np.ones(len(s))], k, rcond=None)[0]; print('growing round crack, radius 2 to 10 patches: pressure needed / theory', np.round([v.mean() for v in np.array_split(k / (K_S * s + K_P), 6)], 2), '; best fit K_S %.2f, K_P %.2f' % tuple(f))
def run(m, i_app, S, z0, wall=600, cracks=True, stop=None, tmax=1e6, log=None, nmax=6000, save=None):
    x, d, A0, W0, ch = m['x'], m['d'], m['area'], m['w0'], m['ch']; n = len(x); below, thick = (12e-6, 12e-6 + m['H'] + 18e-6) if S > 16e-6 else (6e-6, 12e-6 + m['H']); RB = 15e-4 / 15 * C.RI + max(z0 - below, 0) / KAPPA; stop = stop or m['H'] - 1.5 * d; I0 = C.I0
    # ion potential in the box (as in channel_growth.py)
    nx = int(round(S / 1.5e-6)); h = S / nx; nz = int(round(thick / h)); id_ = np.arange(nx * nx * nz).reshape(nx, nx, nz); NG = id_.size; r, c = [], []
    for a, b in ((id_[1:], id_[:-1]), (id_[:, 1:], id_[:, :-1]), (id_[:, :, 1:], id_[:, :, :-1])): r.append(a.ravel()); c.append(b.ravel())
    r, c = np.concatenate(r), np.concatenate(c); W = sp.csr_matrix((np.full(len(r), KAPPA * h), (r, c)), (NG, NG)); W = W + W.T; Lg = sp.diags(np.asarray(W.sum(1)).ravel()) - W; bot, top = id_[:, :, 0].ravel(), id_[:, :, -1].ravel(); b0 = np.zeros(NG); b0[top] = i_app * h * h; j = np.minimum(((x + np.array([(S - m['L']) / 2, (S - m['L']) / 2, below])) / h).astype(int), [nx - 1, nx - 1, nz - 1]); cu, cell = np.unique(id_[j[:, 0], j[:, 1], j[:, 2]], return_inverse=True); lu0 = splu((Lg + sp.diags(np.bincount(bot, np.full(len(bot), h * h / RB), NG))).tocsc()); NC = len(cu)
    E_ = np.zeros((NG, NC)); E_[cu, np.arange(NC)] = 1; Gr = lu0.solve(E_); del E_; G_top = Gr[top].mean(0); Gr = Gr[cu]; ph0 = lu0.solve(b0); top0 = ph0[top].mean(); ph0 = ph0[cu]; phi = ph0.copy()          # the grid is linear, so the potential in the cells that hold patches follows from the currents they take (exact, and much faster)
    I, J = m['pairs'].T; nb = sp.csr_matrix((np.ones(2 * len(I)), (np.r_[I, J], np.r_[J, I])), (n, n)); edge = d / np.sqrt(3)
    # start: Li fills the lower end of the channels that lead upwards (as in channel_growth.py)
    from scipy.sparse.csgraph import connected_components; ci = np.where(ch)[0]; lab = -np.ones(n, int); lab[ci] = connected_components(nb[ci][:, ci])[1]; reach = np.zeros(lab.max() + 1); np.maximum.at(reach, lab[ci], x[ci, 2]); big = np.unique(lab[ci][(x[ci, 2] < .8 * d)]); big = big[reach[big] > .8 * m['H']]
    if not len(big): raise SystemExit('no such channel in this structure')
    act = np.where(np.isin(lab, big) & (x[:, 2] < 2 * d))[0]; pos = -np.ones(n, int); pos[act] = np.arange(len(act)); vol = np.where(x[act, 2] < 1.2 * d, .99 * W0[act] * A0, 0.); root = vol > 0; p = np.zeros(len(act)); Cf = np.linalg.inv(-block(m, act, act)); cand = np.zeros(0, int); Kc = np.zeros((0, ND * len(act))); crack = np.zeros(len(act), bool); tip = None
    def refresh(new):
        nonlocal cand, Kc, tip
        s = nb[act][:, act].tocoo(); k = s.row < s.col; a, b = s.row[k], s.col[k]; keep = pos[cand] < 0; cand = cand[keep]; Kc = Kc[np.repeat(keep, ND)]
        if Kc.shape[1] < ND * len(act): Kc = np.c_[Kc, block(m, cand, new)] if len(cand) else np.zeros((0, ND * len(act)))
        if cracks: q = np.setdiff1d(np.where((np.asarray(nb[:, new].sum(1)).ravel() > 0) & (pos < 0) & ~ch)[0], cand); cand = np.r_[cand, q]; Kc = np.r_[Kc, block(m, q, act)]
        tip = nb[cand][:, act]; tip = sp.diags(1 / np.maximum(np.asarray(tip.sum(1)).ravel(), 1)) @ tip
        return a, b, np.linalg.norm(x[act[a]] - x[act[b]], axis=1)
    def add(new, broke):
        """open more patches: inverse of the elastic matrix updated"""
        nonlocal act, Cf, vol, p, crack, root
        B = -block(m, act, new); S_ = -block(m, new, new); Bt = -block(m, new, act); CB = Cf @ B; Q = np.linalg.inv(S_ - Bt @ CB); BC = Bt @ Cf; a, b = len(Cf), len(Q); G = np.empty((a + b, a + b)); G[:a, :a] = Cf + CB @ (Q @ BC); G[:a, a:] = -CB @ Q; G[a:, :a] = -Q @ BC; G[a:, a:] = Q; Cf = G
        pos[new] = len(act) + np.arange(len(new)); act = np.r_[act, new]; z = np.zeros(len(new)); vol, p, crack, root = np.r_[vol, z], np.r_[p, z], np.r_[crack, np.full(len(new), broke)], np.r_[root, np.zeros(len(new), bool)]; return refresh(new)
    Ia, Ja, da = refresh(act); t = plated = 0.; dt = 1.; hist, tb = [], []; steps = 0; why = 'limit'; t0 = time.time(); last = 0; PS = 1e7; psi = m['psi']
    while True:
        M = len(act); Cn = Cf[::ND, ::ND]; w0 = W0[act]; w = np.maximum(w0 + Cn @ p, N.WMIN); full = np.clip(vol / (w * A0), 0, 1); near = np.zeros(M); np.maximum.at(near, Ia, full[Ja]); np.maximum.at(near, Ja, full[Ia]); wl = A0 * np.maximum(full, np.where(crack, 1e-3, C.WET) * near); ce = cell[act]
        if steps % 3 == 0 or last != M:
            for k_ in range(200):
                ic, gc = N.bv(phi[ce] - p * VF, I0); S_ = np.bincount(ce, 2 * ic * wl, NC); r_ = ph0 - Gr @ S_ - phi
                if abs(r_).max() < 1e-7: break
                phi = phi + np.clip(np.linalg.solve(np.eye(NC) + Gr * np.bincount(ce, 2 * gc * wl, NC), r_), -.1, .1)
            else: raise N.NoField('the electric field does not converge')
            last = M
        eta = phi[ce]; V0 = Cn.diagonal() * PS * A0; near_C = Cn[Ia, Ja], Cn[Ja, Ia]; dg0 = Cn.diagonal()
        def res(q, jac=True):
            u = w0 + Cn @ q; wd = np.maximum(u, N.WMIN); i_, g_ = N.bv(eta - q * VF, I0); R = u * A0 - vol - 2 * dt * VF * i_ * wl; wf = 2 / (1 / wd[Ia] + 1 / wd[Ja]); fl, df = N.flow(wf, q[Ia] - q[Ja], da, edge); R += np.bincount(Ia, dt * fl, M) - np.bincount(Ja, dt * fl, M)
            return (R, i_, u) if not jac else (R, i_, u, 2 * dt * VF * g_ * VF * wl + np.bincount(Ia, dt * df, M) + np.bincount(Ja, dt * df, M), dt * df)
        def newton(q):
            for it in range(30):
                R, i_, u, D, df = res(q); a = q / PS > R / V0; err = abs(np.where(a, R / V0, q / PS)).max()
                if err < 1e-5: return q, True, it
                dq = -q.copy(); ka = np.where(a)[0]
                if len(ka):
                    def mul(v): f = np.zeros(M); f[ka] = v; g = A0 * (Cn @ f) + D * f; g -= np.bincount(Ia, df * f[Ja], M) + np.bincount(Ja, df * f[Ia], M); return g[ka]
                    rhs = -R[ka] + (A0 * (Cn @ np.where(a, 0, q)) - np.bincount(Ia, df * np.where(a, 0, q)[Ja], M) - np.bincount(Ja, df * np.where(a, 0, q)[Ia], M))[ka]; P_ = sp.csc_matrix((np.r_[A0 * dg0 + D, A0 * near_C[0] - df, A0 * near_C[1] - df], (np.r_[np.arange(M), Ia, Ja], np.r_[np.arange(M), Ja, Ia])), (M, M))[ka][:, ka].tocsc(); lu = splu(P_); k = len(ka); dq[ka] = gmres(LinearOperator((k, k), mul), rhs, rtol=1e-4, atol=0, restart=60, maxiter=5, M=LinearOperator((k, k), lu.solve))[0]
                s = 1.
                for _ in range(7):
                    q2 = np.maximum(q + s * dq, 0); e2 = abs(np.minimum(q2 / PS, res(q2, False)[0] / V0)).max()
                    if e2 < err * (1 - .1 * s): break
                    s /= 2
                q = q2
            return q, False, 30
        while True:
            q, good, it = newton(p.copy())
            if good:
                R, i_, u = res(q, False); vn = u * A0 - R; dfill = (vn - vol)[~crack] / (w[~crack] * A0); rel = np.zeros(0)
                if len(cand): sn = (Kc @ (Cf[:, ::ND] @ q)).reshape(-1, ND); rel = (sn[:, 0] > 0) * ((K_S * sn[:, 0] + K_P * (tip @ q))**2 + K_S**2 * (sn[:, 1:]**2).sum(1)) * d / EP / psi[cand]
                k = rel.max() if len(rel) else 0.
                if (dfill.max() < .95 or dt < 1e-3) and (k <= OVER or dt < 1e-5): break
                dt *= .5 if k <= OVER else np.clip(.9 / max(k - .1, .1), .25, .7)
            else: dt *= .4
            if dt < 1e-9: why = 'time step'; break
        if why == 'time step': break
        p, vol = q, vn; t += dt; plated += (2 * i_ * wl).sum() * VF * dt; steps += 1; w = np.maximum(w0 + Cn @ p, N.WMIN); fl = vol / (w * A0); front = run_end.front(x[act, 2], vol / A0, w, np.c_[Ia, Ja], root)
        hist.append((t, front, M, int(crack.sum()), p.max(), top0 - G_top @ np.bincount(ce, 2 * i_ * wl, NC), vol.sum(), plated, (2 * i_ * wl).sum(), w[crack].max() if crack.any() else 0, x[act[crack], 2].max() if crack.any() else 0, vol[crack].sum(), dt))
        if save and steps % 100 == 0: np.savez(save, hist=np.array(hist), why='running')                 # progress, in case the computer stops
        if log and steps % 50 == 0: log('%4d steps t %.1f s dt %.2g front %.1f um, %d patches, %d cracked, %.0f MPa, widest %.0f nm, %.0f s' % (steps, t, dt, front * 1e6, M, crack.sum(), p.max() / 1e6, hist[-1][9] * 1e9, time.time() - t0))
        go = []
        if len(rel) and rel.max() >= .97:
            for j in np.argsort(-rel)[:5 * EVENTS]:
                if rel[j] < .97 or len(go) >= EVENTS: break
                if all(np.linalg.norm(x[cand[j]] - x[cand[g]]) > 4 * d for g in go): go.append(j)
        hit = np.zeros(n); hit[act[fl > .9]] = 1; fresh = np.where((nb @ hit > 0) & (pos < 0) & ch)[0]
        if go: new = cand[go]; tb += [t] * len(new); Ia, Ja, da = add(new, True)
        if len(fresh): Ia, Ja, da = add(fresh, False)
        if go: dt = max(.4 * dt, 1e-5)
        else: dt *= (1.5 if it < 9 and dfill.max() < .6 else 1. if it < 15 else .7) if k < .8 else 1.1
        if front > stop: why = 'short'; break
        if t > tmax: why = 'time limit'; break
        if len(act) > nmax: why = 'size'; break
        if dt > tmax / 20: why = 'arrested'; break
        if time.time() - t0 > wall: why = 'computer time'; break
    return dict(hist=np.array(hist), act=act, crack=crack, vol=vol / A0, p=p, w=w, tb=np.array(tb), why=why, secs=time.time() - t0, balance=(vol.sum() - .99 * (W0[act][root] * A0).sum() - plated) / max(plated, 1e-30))
def speeds(h, tall):
    """speed (nm/s) of the front between heights of 3 um each"""
    z = h[:, 1]; out = []
    for a in np.arange(3e-6, tall - 3e-6, 3e-6):
        if z.max() >= a + 3e-6: ka, kb = np.argmax(z >= a), np.argmax(z >= a + 3e-6); out.append(3e3 / max(h[kb, 0] - h[ka, 0], 1e-9))
    return out
if __name__ == '__main__':
    if sys.argv[1:] == ['rule']: rule(.3e-6); sys.exit()
    if len(sys.argv) < 6: sys.exit(__doc__)
    z0, S, i, s, wall = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); k = dict(Gamma='2.65', cracks='1'); k.update(q.split('=') for q in sys.argv[6:] if '=' in q); m = C.structure(s, L=15e-6, H=20e-6, full=True); m['psi'] = m['psi'] * float(k['Gamma']) / 2.65
    o = run(m, i * 10, S * 1e-6, z0 * 1e-6, wall, bool(int(k['cracks'])), log=lambda q: print(q, flush=True), save=next((q for q in sys.argv[6:] if q.endswith('.npz')), None)); h = o['hist']; print('RESULT %g %g %g %d Gamma %s cracks %s Li %s+D%g RI %g: %s, front %.1f um after %.0f s, %d patches, %d cracked, highest pressure %.0f MPa, widest crack %.0f nm, Li in cracks %.0f %%, speeds %s nm/s, balance %.0e, %.0f s' % (z0, S, i, s, k['Gamma'], k['cracks'], N.LI, N.DIFF, C.RI, o['why'], h[-1, 1] * 1e6, h[-1, 0], h[-1, 2], h[-1, 3], h[:, 4].max() / 1e6, h[:, 9].max() * 1e9, 100 * h[-1, 11] / h[-1, 6], np.round(speeds(h, m['H']), 1), o['balance'], o['secs']), flush=True)
    for q in sys.argv[6:]:
        if q.endswith('.npz'): np.savez(q, depth=z0, S=S, mA=i, seed=s, **o)
