"""
Step 5b. Li growing through the open channels of real grain boundaries at constant current: the net-like dendrite of Wang et al. 2021 [W21].
[W21] saw a net of Li inside boundary planes (Fig. 2), in LLZO that was 92 % dense, at 0.1 to 0.4 mA/cm2.  Here every boundary of the 3D grains can hold such channels.

  taken from [W21]   grains 5 to 10 um, conductivity 0.028 S/m, 30 ohm cm2 for two interfaces (exchange current RT/FR = 17 A/m2), the currents, and the LOOK of the net: cells about 1 um wide, channels about 0.1 to 0.2 um thick
  assumed            how many boundaries hold channels (`open_`) and how many links of the net are missing (`miss`)
  calculated         which way Li goes and when, how full the channels are, pressure, creep of Li, plating current, current focusing, flow back to the electrode
Equations: charge balance on a grid, constant total current; plating slowed by pressure; Li conserved; Li creeps (LePage 2019); boundary faces give elastically.  The faces do NOT crack here: the stress is reported so this can be checked.
usage: channel_growth.py current(mA/cm2) seed out.npz [open] [miss] [thickness_nm]      environment: ENTER=any or ENTER=dead starts from any channel or from a dead end
"""
import os, sys, time; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, os.path.join(H_, '..')]
import numpy as np, scipy.sparse as sp, parameters as P, net_dendrite as N, run_end; from scipy.sparse.linalg import splu; from scipy.spatial import cKDTree
WET = float(os.environ.get('CHANNEL_WET', .05))                       # share of an empty channel patch next to Li that takes part in the reaction, so that Li can enter it
KAPPA = .028; RI = float(os.environ.get('RI', 15)); I0 = P.R * P.T / P.F / (RI * 1e-4);  # RI: ohm cm2 of one Li interface
VF, fRT, EP = N.VF, N.fRT, N.EP
def structure(seed=0, open_=.7, miss=.25, w0=120e-9, L=22e-6, H=20e-6, d=.3e-6, cell=1.1e-6, width=.34e-6, full=False):
    """full: also return the closed part of every boundary (gap 0), with its fracture energy and a mark `ch` on the channels: for channels_and_cracks.py"""
    m = N.structure(seed, 2.65, .4, L=L, H=H, d=d); rng = np.random.default_rng(seed + 50); x, f, nr = m['x'], m['face'], m['n']; ch = np.zeros(len(x), bool); nf = len(m['polys']); isopen = rng.random(nf) < open_
    for k in range(nf):
        q = np.where(f == k)[0]
        if not len(q) or not isopen[k]: continue
        A = len(q) * m['area'][0]; s = x[q][rng.permutation(len(q))]; keep = []                            # cells of the net: random points at least 0.75 cell apart
        for c in s:
            if all(np.linalg.norm(c - t) > .75 * cell for t in keep): keep.append(c)
        keep = np.array(keep); D, j = cKDTree(keep).query(x[q], k=min(3, len(keep))) if len(keep) > 1 else (None, None)
        if D is None: continue
        j2 = np.sort(j[:, :2], 1); link = j2[:, 0] * 10007 + j2[:, 1]; gone = {v: rng.random() < miss for v in np.unique(link)}; ch[q] = (D[:, 1] - D[:, 0] < width) & ~np.array([gone[v] for v in link])
    # grain edges, where three grains meet: pores stay longest there, so these are channels too when a neighbouring boundary is open
    for k, q in enumerate(m['polys']):
        if not isopen[k]: continue
        i = np.where(f == k)[0]; e = N_segdist(x[i], q); ch[i] |= e < .5 * d * 1.1
    i = np.where(ch)[0]; pos = -np.ones(len(x), int); pos[i] = np.arange(len(i)); pr = pos[m['pairs']]; pr = pr[(pr >= 0).all(1)]; w = w0 * np.exp(.35 * rng.normal(0, 1, nf))[f[i]] * np.exp(.2 * rng.normal(0, 1, len(i)))
    if full: g = np.zeros(len(x)); g[i] = w; return dict(x=x, n=nr, face=f, w0=g, ch=ch, psi=m['psi'], pairs=m['pairs'], area=m['area'][0], d=d, L=L, H=H, polys=m['polys'])
    return dict(x=x[i], n=nr[i], face=f[i], w0=w, pairs=pr, area=m['area'][0], d=d, L=L, H=H, polys=m['polys'], open_=isopen, solid=len(x) - len(i), plane=False)
def N_segdist(x, q):
    b = np.full(len(x), np.inf)
    for a, c in zip(q, np.roll(q, -1, 0)): t = c - a; s = np.clip((x - a) @ t / (t @ t), 0, 1); b = np.minimum(b, np.linalg.norm(x - a - s[:, None] * t, axis=1))
    return b
def run(m, i_app, roots=1, tmax=1e6, nmax=200000, log=None, size=1., wall=3000, enter='through', pellet=None):
    """enter   where Li starts, looking from the middle of the electrode outwards.  'through': the first channel whose net reaches 80 % of the thickness (all runs before 31 Dec 2026);  'any': the first channel, dead end or not;  'dead': the first dead end at least 3 um deep
    pellet  None, or dict(width, thick, below, R): a LOCAL model of a front deep inside a pellet.  The net sits in a box of LLZO `width` x `width` x `thick`, `below` above its lower face; everything between the box and the electrode is replaced by one resistance R (ohm m2).  The net starts filled at its lower end, and no Li flows back out there"""
    x, d, A0, W0 = m['x'], m['d'], m['area'], m['w0']; n = len(x); q = pellet or dict(width=m['L'], thick=m['H'], below=0., R=None); nx = int(round(q['width'] / 1.5e-6)) if pellet else 20; h = q['width'] / nx; nz = int(round(q['thick'] / h)); RB = q['R']; shift = np.array([(q['width'] - m['L']) / 2] * 2 + [q['below']]); id_ = np.arange(nx * nx * nz).reshape(nx, nx, nz); NG = id_.size; r, c = [], []
    for a, b in ((id_[1:], id_[:-1]), (id_[:, 1:], id_[:, :-1]), (id_[:, :, 1:], id_[:, :, :-1])): r.append(a.ravel()); c.append(b.ravel())
    r, c = np.concatenate(r), np.concatenate(c); W = sp.csr_matrix((np.full(len(r), KAPPA * h), (r, c)), (NG, NG)); W = W + W.T; Lg = sp.diags(np.asarray(W.sum(1)).ravel()) - W; bot, top = id_[:, :, 0].ravel(), id_[:, :, -1].ravel(); b0 = np.zeros(NG); b0[top] = i_app * h * h; j = np.minimum(((x + shift) / h).astype(int), [nx - 1, nx - 1, nz - 1]); cell = id_[j[:, 0], j[:, 1], j[:, 2]]; phi = np.full(NG, i_app * RB if pellet else 2 / fRT * np.arcsinh(i_app / 2 / I0))
    I, J = m['pairs'].T; dist = np.linalg.norm(x[I] - x[J], axis=1); nb = sp.csr_matrix((np.ones(2 * len(I)), (np.r_[I, J], np.r_[J, I])), (n, n)); comp = d / (.38 * EP); edge = d / np.sqrt(3); mouth0 = x[:, 2] < .8 * d
    # start: the open channels that touch the Li electrode near the middle (roots = how many places)
    q = np.where(mouth0)[0]; q = q[np.argsort(np.hypot(*(x[q, :2] / m['L'] - .5).T))]; starts = []; from scipy.sparse.csgraph import connected_components; lab = connected_components(nb)[1]; reach = [x[lab == lab[k], 2].max() for k in q]; big = [k for k, z in zip(q, reach) if enter == 'any' or (z > .8 * m['H'] if enter == 'through' else 3e-6 < z <= .8 * m['H'])] or ([q[int(np.argmax(reach))]] if enter == 'through' else [])
    if not big: raise SystemExit('no such channel in this structure')
    for k in big:
        if len(starts) < roots and all(np.linalg.norm(x[k] - x[s]) > 6e-6 for s in starts): starts.append(k)
    on = np.zeros(n, bool)
    for s in starts: on |= (np.linalg.norm(x - x[s], axis=1) < 1.6 * d) & ((enter == 'through') | (lab == lab[s]))
    vol = np.zeros(n); p = np.zeros(n); t = ext = plated = 0.; dt = 1.; hist, snaps, tfill = [], [], np.full(n, np.nan); steps = 0; why = 'limit'; t0 = time.time(); act = np.where(on)[0]; mth = mouth0 & on; lastsnap = 0; rounds = 0
    if pellet: on = np.isin(lab, lab[np.array(big)]) & (x[:, 2] < 2 * d); vol = np.where(on & (x[:, 2] < 1.2 * d), .99 * W0 * A0, 0.); mth = np.zeros(n, bool); act = np.where(on)[0]
    root = mouth0 & on if pellet is None else vol > 0
    while True:
        act = np.where(on)[0]; M = len(act); pos = -np.ones(n, int); pos[act] = np.arange(M); k = on[I] & on[J]; Ia, Ja, da = pos[I[k]], pos[J[k]], dist[k]; w0 = W0[act]; ps, vo, mo = p[act], vol[act], mth[act]; full = np.clip(vo / (w0 * A0), 0, 1); near = np.zeros(M); np.maximum.at(near, Ia, full[Ja]); np.maximum.at(near, Ja, full[Ia]); near[mo] = 1; wl = A0 * np.maximum(full, WET * near)
        if steps % 3 == 0:
            for k_ in range(200):                                       # until the currents balance (always two rounds before 1 Jan 2027)
                ib, gb = N.bv(phi[bot], I0) if pellet is None else (phi[bot] / RB, np.full(len(bot), 1 / RB)); ic, gc = N.bv(phi[cell[act]] - ps * VF, I0); S = np.bincount(bot, ib * h * h, NG) + np.bincount(cell[act], 2 * ic * wl, NG); Jg = np.bincount(bot, gb * h * h, NG) + np.bincount(cell[act], 2 * gc * wl, NG); r_ = b0 - Lg @ phi - S
                if abs(r_).sum() < N.TOL * b0.sum(): rounds = max(rounds, k_); break
                phi = phi + np.clip(N.linear(Lg + sp.diags(Jg), r_), -.1, .1)
            else: raise N.NoField('the electric field does not converge')
        eta = phi[cell[act]]; PS = 1e7; V0 = comp * PS * A0
        def res(q, jac=True):
            wd = w0 + comp * q; i_, g_ = N.bv(eta - q * VF, I0); R = wd * A0 - vo - 2 * dt * VF * i_ * wl; wf = 2 / (1 / wd[Ia] + 1 / wd[Ja]); fl, df = N.flow(wf, q[Ia] - q[Ja], da, edge, size); R += np.bincount(Ia, dt * fl, M) - np.bincount(Ja, dt * fl, M); fm, dm = N.flow(wd, np.where(mo, q, 0.), .5 * d, d, size); R += dt * fm
            if not jac: return R, fm, i_
            dg = comp * A0 + 2 * dt * VF * g_ * VF * wl + dt * dm * mo + np.bincount(Ia, dt * df, M) + np.bincount(Ja, dt * df, M); return R, fm, i_, sp.csc_matrix((np.r_[dg, -dt * df, -dt * df], (np.r_[np.arange(M), Ia, Ja], np.r_[np.arange(M), Ja, Ia])), (M, M))
        q = ps.copy(); good = False
        for it in range(40):
            R, fm, i_, Jm = res(q); a = q / PS > R / V0; err = abs(np.where(a, R / V0, q / PS)).max()
            if err < 1e-5: good = True; break
            dq = -q.copy(); ka = np.where(a)[0]; kb = np.where(~a)[0]
            if len(ka): Ja_ = Jm[ka]; dq[ka] = splu(Ja_[:, ka].tocsc()).solve(-R[ka] + (Ja_[:, kb] @ q[kb] if len(kb) else 0))
            s = 1.
            for _ in range(7):
                q2 = np.maximum(q + s * dq, 0); e2 = abs(np.minimum(q2 / PS, res(q2, False)[0] / V0)).max()
                if e2 < err * (1 - .1 * s): break
                s /= 2
            q = q2
        if not good:
            dt *= .4
            if dt < 1e-6: why = 'time step'; break
            continue
        R, fm, i_ = res(q, False); vn = (w0 + comp * q) * A0 - R; dfill = (vn - vo) / (w0 * A0)
        if dfill.max() > .95 and dt > 1e-2: dt *= .5; continue
        p[act] = q; vol[act] = vn; t += dt; ext += fm.sum() * dt; plated += (2 * i_ * wl).sum() * VF * dt; steps += 1; fl = vn / (w0 * A0); nf = act[(fl > .97) & np.isnan(tfill[act])]; tfill[nf] = t; hit = np.zeros(n); hit[act[fl > .9]] = 1; on |= (nb @ hit) > 0; wet = act[fl > .5]; front = run_end.front(x[act, 2], vn / A0, w0, np.c_[Ia, Ja], root[act])
        hist.append((t, front, len(wet), q.max(), phi[top].mean(), vol.sum(), ext, plated, (2 * i_ * wl).sum(), i_.max()))
        if len(wet) > lastsnap * 1.03 + 4: snaps.append((t, act.astype('i4'), (vn / A0).astype('f4'), q.astype('f4'), i_.astype('f4'))); lastsnap = len(wet)
        if log and steps % 200 == 0: log('%5d steps  t %.0f s  front %.1f um  %5d patches with Li  highest pressure %.0f MPa  cell voltage %.1f mV  %.0f s' % (steps, t, front * 1e6, len(wet), q.max() / 1e6, 1e3 * phi[top].mean(), time.time() - t0))
        dt *= 1.5 if it < 9 and dfill.max() < .6 else 1. if it < 15 else .7
        if front > m['H'] - 1.5 * d: why = 'short'; break
        if t > tmax or len(wet) > nmax: why = 'time limit'; break
        if dt > tmax / 20: why = 'arrested'; break
        if time.time() - t0 > wall: why = 'computer time'; break
    snaps.append((t, act.astype('i4'), (vol[act] / A0).astype('f4'), p[act].astype('f4'), np.zeros(len(act), 'f4'))); return dict(hist=np.array(hist), snaps=np.array(snaps, dtype=object), tfill=tfill, why=why, i_app=i_app, secs=time.time() - t0, phi=phi, rounds=rounds, balance=(vol.sum() + ext - plated) / max(plated, 1e-30))
if __name__ == '__main__':
    i, s, out = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; op = float(sys.argv[4]) if len(sys.argv) > 4 else .7; ms = float(sys.argv[5]) if len(sys.argv) > 5 else .25; w0 = float(sys.argv[6]) * 1e-9 if len(sys.argv) > 6 else 120e-9
    m = structure(s, op, ms, w0); print(len(m['x']), 'channel patches,', m['solid'], 'solid patches'); o = run(m, i * 10, log=print, wall=float(os.environ.get('WALL', 3000)), enter=os.environ.get('ENTER', 'through')); h = o['hist']; f = h[:, 1] * 1e6; z = m['H'] * 1e6; a, b = [h[np.argmax(f >= q * z), 0] if f.max() >= q * z else np.nan for q in (.25, .85)]
    print('%.2f mA/cm2 seed %d open %.2f missing %.2f %.0f nm: %s, front %.1f um after %.0f s, speed %.1f nm/s, highest pressure %.0f MPa, squeezed back %.0f %%, balance %.0e, %d steps, %.0f s' % (i, s, op, ms, w0 * 1e9, o['why'], f[-1], h[-1, 0], .6 * z * 1e3 / (b - a), h[:, 3].max() / 1e6, 100 * h[-1, 6] / h[-1, 7], o['balance'], len(h), o['secs'])); np.savez(out, seed=s, open_=op, miss=ms, w0=w0, **o)
