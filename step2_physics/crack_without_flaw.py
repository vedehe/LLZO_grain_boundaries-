"""Can lithium plating a little faster at a boundary break LLZO that has no flaw yet?   Localized Model (step 2a) with ever more extra lithium on the boundary: the largest pull it causes in the LLZO.
The atomic boundary of [M22] holds about 9 GPa.  usage: crack_without_flaw.py      (about 3 minutes; output saved in results/crack_without_flaw.txt)"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np, parameters as P, localized_model as L
strong = max(P.cohesive(np.linspace(0, 80e-10, 20001)))
for sy in (.7e6, 100e6):
    m = L.Mech(sy, P.E_RATIO); eig = np.zeros((len(m.el), 4)); row = m.li & (m.c[:, 1] > L.HLI - L.h) & (abs(m.c[:, 0] - L.W / 2) < 5); last = 0; best = 0
    for hd in (.003, .01, .03, .1, .3, 1., 3., 10.):
        eig[row, 1] = (hd - last) / L.h; last = hd; m.solve(eig, 6 if hd < 1 else 12); uy = m.u[2 * m.g[L.HLI] + 1]; pull = m.sig[~m.li][:, :, 0].max(); best = max(best, pull); print('Li yield %5.1f MPa, extra Li %6.3f nm: share that lifts the LLZO %.4f, largest pull in the LLZO %.1f MPa' % (sy / 1e6, hd, (uy[L.W // 2] - uy[0]) / hd, pull / 1e6), flush=True)
    print('Li yield %5.1f MPa: largest pull %.1f MPa, %.0f times below the %.1f GPa the boundary holds' % (sy / 1e6, best / 1e6, strong / best, strong / 1e9), flush=True)
