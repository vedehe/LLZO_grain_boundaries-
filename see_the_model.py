"""
Run one crack and watch it grow through the LLZO grains.   In VS Code: open this file and press Run.   In a terminal: python see_the_model.py
Change the three numbers below, or give them on the command line:   python see_the_model.py 5.9 1 88
Needs only numpy, scipy and matplotlib.  Takes about half a minute, then opens a window and saves a .gif and a .png in results/my_runs/.
"""
BOUNDARY_ENERGY = 2.65      # J/m2, fracture energy of the grain boundaries (grains: 5.3).  Try 2.65 and 5.9
STRUCTURE = 1               # 0, 1, 2, ... each number is a different grain structure
GRAIN_SIZE = 88             # nm
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H] + [os.path.join(H, d) for d in ('step1_structure', 'step2_physics', 'step3_flaw')]
import numpy as np, matplotlib
SHOW = '--no-window' not in sys.argv; args = [q for q in sys.argv[1:] if not q.startswith('--')]
if not SHOW: matplotlib.use('Agg')
import matplotlib.pyplot as plt; from matplotlib.animation import FuncAnimation, PillowWriter
import parameters as P, microstructure as M, crack_from_flaw as C
def main():
    gam = float(args[0]) if args else BOUNDARY_ENERGY; s = int(args[1]) if len(args) > 1 else STRUCTURE; g = float(args[2]) if len(args) > 2 else GRAIN_SIZE
    print('Building grain structure %d, grain size %.0f nm ...' % (s, g)); m = M.build(g * 1e-9, s, psi_ratio=gam / P.PSI_T); print('%d grains, %d points, %d elements. Growing the crack ...' % (len(m['seeds']), len(m['x']), len(m['e'])))
    o = C.run(m, C.flaw_path(m, 50e-9), log=print); order, n = o['order'], len(o['order']); mid = m['x'][m['e']].mean(1) * 1e9; start = ~o['alive']; start[order] = False; share = 100 * m['egb'][order].mean()
    fig, ax = plt.subplots(figsize=(8, 7.4)); M.draw(ax, m); ax.scatter(*mid[start].T, s=9, c='black', lw=0, label='starting flaw, 50 nm'); crack = ax.scatter([], [], s=9, c='#1c5cab', lw=0, label='crack filled with Li'); tip = ax.scatter([], [], s=45, c='#e34948', lw=0, label='newest break')
    ax.plot([], [], 's', color='#f47230', label='grain boundary'); ax.plot([], [], 's', color='#cde2fb', label='grain'); ax.legend(loc='upper left', fontsize=8, framealpha=.95)
    def frame(k): crack.set_offsets(mid[order[:k]] if k else np.empty((0, 2))); tip.set_offsets(mid[order[k - 1:k]] if k else np.empty((0, 2))); ax.set_title('Boundary energy %.2f J/m²: %d of %d breaks, %.0f %% of the crack in boundaries' % (gam, k, n, 100 * m['egb'][order[:k]].mean() if k else 0), loc='left', fontsize=10); return crack, tip
    ani = FuncAnimation(fig, frame, frames=list(range(0, n + 1, 2)) + [n] * 15, interval=80, repeat=True); out = os.path.join(H, 'results', 'my_runs'); os.makedirs(out, exist_ok=True); f = os.path.join(out, 'crack_%g_structure%d_%gnm' % (gam, s, g)); print('Saving the animation ...'); ani.save(f + '.gif', writer=PillowWriter(fps=12), dpi=80); frame(n); fig.savefig(f + '.png', dpi=130)
    print('\nDone: %.0f %% of the crack runs along grain boundaries.\nSaved %s.gif and .png' % (share, f))
    if SHOW: plt.show()
if __name__ == '__main__': main()
