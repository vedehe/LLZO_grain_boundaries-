"""Checks of the lattice used in step 4: a straight crack under even pressure, compared with the handbook (edge crack in a strip; Tada).  Also shows why the shear springs of steps 2 and 3 were dropped."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, dendrite_growth as D, parameters as P, scipy.sparse as sp
from generalized_model import springs as old, splu
from crack_from_flaw import crosses
EP = P.E_LLZO / (1 - P.NU_LLZO**2); G0, p = 2.65, 1e8
def one(m, L, kn, ks, off=.1):
    a, x, e = m['a'], m['x'], m['e']; n, ne = len(x), len(e); nv = (x[e[:, 1]] - x[e[:, 0]]) / a; tv = np.c_[-nv[:, 1], nv[:, 0]]; ids = np.tile(np.arange(ne), 4); col = np.r_[2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1]; mk = lambda v: sp.csr_matrix((np.r_[-v[:, 0], -v[:, 1], v[:, 0], v[:, 1]], (ids, col)), (ne, 2 * n)); G, S = mk(nv), mk(tv)
    X = m['W'] / 2 + off * a; al = ~crosses(np.array([X, -1e-9]), np.array([X, L]), x[e[:, 0]], x[e[:, 1]]); bk = np.where(~al)[0]; top = np.where(x[:, 1] > m['H'] - 5e-8)[0]; free = np.setdiff1d(np.arange(2 * n), np.r_[2 * top + 1, 2 * top[50]]); K = (G.T @ sp.diags(np.where(al, kn, kn * 1e-7)) @ G + S.T @ sp.diags(np.where(al, ks, ks * 1e-7)) @ S).tocsc()[free][:, free]
    f = np.zeros(2 * n); q = p * a / np.sqrt(3) * nv[bk, 0]; np.add.at(f, 2 * e[bk, 0], -q); np.add.at(f, 2 * e[bk, 1], q); u = np.zeros(2 * n); u[free] = splu(K.tocsc()).solve(f[free]); g, t = G @ u, S @ u; r = (np.where(al & (g > 0), .5 * (kn * g * g + ks * t * t), 0) / (G0 * a)).max()
    z = L / m['W']; F = 1.12 - .231 * z + 10.55 * z**2 - 21.72 * z**3 + 30.39 * z**4; V1 = (1.46 + 3.42 * (1 - np.cos(np.pi * z / 2))) / np.cos(np.pi * z / 2)**2; return abs(u[2 * e[bk, 1]] - u[2 * e[bk, 0]]).max() / (4 * p * L / EP * V1), F**2 * p**2 * np.pi * L / EP / G0 / r
if __name__ == '__main__':
    m = D.structure(0, G0, spread=0.); print('lattice / handbook (should be 1 for the opening); lattice factor = how much tougher the lattice is than its elements')
    for name, k in (('steps 2 and 3, with shear springs', old()), ('step 4, central springs', D.springs())):
        r = np.array([one(m, L, *k, off) for L in np.arange(2.5e-6, 6.3e-6, .25e-6) for off in (.1, .3)]); print('%-36s opening %.2f to %.2f   lattice factor mean %.1f, range %.1f to %.1f' % (name, r[:, 0].min(), r[:, 0].max(), r[:, 1].mean(), r[:, 1].min(), r[:, 1].max()))
