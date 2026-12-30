"""
Step 1b. Grain and grain-boundary microstructure of LLZO, 500 x 437 nm, as in Barai et al. 2020 (Figs. 6, 7 and 10).
Triangular lattice of 5 nm spacing; grains are Voronoi cells; lattice points within 5 nm of a cell edge belong to the 10 nm thick boundary.
Every lattice element carries its own stiffness, ion conductivity and fracture threshold.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, parameters as P
from scipy.spatial import Voronoi, cKDTree
A = 5e-9; NX = 101; NY = 102
def segment_distance(p, a, b): t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1); return np.hypot(*(p - a - t[:, None] * (b - a)).T)
def build(grain_size=197e-9, seed=0, e_ratio=P.E_RATIO, psi_ratio=P.PSI_GB_RATIO, k_ratio=P.K_RATIO):
    rng = np.random.default_rng(seed); W, H = (NX - 1) * A, (NY - 1) * A * np.sqrt(3) / 2; n = max(2, round(W * H / (np.pi / 4 * grain_size**2))); s = []; r = .7 * grain_size; bad = 0
    while len(s) < n:
        q = rng.uniform([0, 0], [W, H])
        if all(np.hypot(*(q - t)) > r for t in s): s.append(q); bad = 0
        else:
            bad += 1
            if bad > 500: r *= .9; bad = 0
    s = np.array(s); m = np.vstack([s, s * [-1, 1], s * [-1, 1] + [2 * W, 0], s * [1, -1], s * [1, -1] + [0, 2 * H]]); v = Voronoi(m)
    edges = [v.vertices[r] for p, r in zip(v.ridge_points, v.ridge_vertices) if max(p) < n]
    j, i = np.divmod(np.arange(NX * NY), NX); x = np.c_[(i + .5 * (j % 2)) * A, j * A * np.sqrt(3) / 2]; x = x[x[:, 0] <= W + 1e-12]
    e = cKDTree(x).query_pairs(1.01 * A, output_type='ndarray'); d = np.min([segment_distance(x, *g) for g in edges], axis=0); gb = d <= P.GB_THICK / 2; grain = cKDTree(s).query(x)[1]
    egb = np.minimum(segment_min(x[e].mean(1), edges), 1) <= P.GB_THICK / 2; f = lambda q: np.where(egb, q, 1.)
    psi = P.PSI_T * f(psi_ratio) * rng.uniform(1 - P.PSI_SPREAD, 1 + P.PSI_SPREAD, len(e))
    return dict(x=x, e=e, gb=gb, egb=egb, grain=grain, seeds=s, edges=np.array(edges), stiff=f(e_ratio), kappa=P.K_BULK * f(k_ratio), psi=psi, W=W, H=H, size=np.sqrt(4 * W * H / n / np.pi))
def segment_min(p, edges): return np.min([segment_distance(p, *g) for g in edges], axis=0)
def draw(ax, m, title=''):
    from matplotlib.collections import LineCollection
    x = m['x'] * 1e9; ax.scatter(*x[~m['gb']].T, s=3, c='#cde2fb', lw=0); ax.scatter(*x[m['gb']].T, s=3, c='#f47230', lw=0); ax.set(aspect='equal', xlim=(0, 500), ylim=(0, 437), xlabel='x (nm)', ylabel='y (nm)'); ax.set_title(title, loc='left', fontsize=10)
if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9))
    for a, g in zip(ax, P.GRAIN_SIZES): m = build(g); draw(a, m, 'Grain size %.0f nm: %d grains, %.0f %% of elements in boundaries' % (m['size'] * 1e9, len(m['seeds']), 100 * m['egb'].mean())); print(len(m['x']), 'points', len(m['e']), 'elements')
    fig.tight_layout(); fig.savefig('microstructure.png', dpi=130)
