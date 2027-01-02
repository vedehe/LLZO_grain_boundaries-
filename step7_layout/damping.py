"""Lithium effect against mechanical effect, ln(ratio), in every variation that has a control.  Only structures that have both.  usage: damping.py folder"""
import sys, numpy as np, vary as V; V.H = sys.argv[1] + '/'; rng = np.random.default_rng(1); P = {}
for name, f, r, mf, mr, sp in (('spread 25 %', 'spread', 'main', 'mechs', 'mech', .25), ('spread 50 %', 'main', 'main', 'mech', 'mech', .5), ('spread 100 %', 'spread', 'main', 'mechs', 'mech', 1.), ('also at the flaw', 'near0', 'main', 'mech0', 'mech', .5), ('weak 1.06', 'weak', 'weak', 'mechw', 'mechw', .5), ('soft lithium', 'bulk', 'bulk', 'mech', 'mech', .5), ('grains 7.5 um', 'grain', 'grain', 'grainm', 'grainm', .5)):
    for e in ('4', '6'):
        A, B, D, R, M, N = [], [], V.get(f), V.get(r), V.get(mf), V.get(mr)
        for l in ('random', 'path', 'upright', 'flat'):
            a, b = V.ratio(D, R, e, l, sp)[0], V.ratio(M, N, e, l, sp, 1)[0]; s = [q for q in a if q in b]
            if len(s) > 3: A.append([a.get(q, np.nan) if q in b else np.nan for q in range(16)]); B.append([b.get(q, np.nan) if q in a else np.nan for q in range(16)])
        A, B = np.array(A), np.array(B); use = np.where(np.isfinite(A).any(0))[0]
        def k(i): x, z = np.nanmean(B[:, i], 1), np.nanmean(A[:, i], 1); return x @ z / (x @ x)
        q = [k(rng.choice(use, len(use))) for _ in range(1000)]; print('%-18s %s um  lithium/mechanics %.2f (%.2f to %.2f)   scatter of ln between structures: %.2f / %.2f' % (name, e, k(use), *np.nanpercentile(q, [2.5, 97.5]), np.nanmean(np.nanstd(A, 1)), np.nanmean(np.nanstd(B, 1))))
