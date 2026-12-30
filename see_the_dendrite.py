"""
Watch a Li dendrite grow through LLZO.   In VS Code: open this file and press Run.   In a terminal: python see_the_dendrite.py
Change the three numbers below, or give them on the command line:   python see_the_dendrite.py 5.3 100 1
Shows a saved run at once if there is one in results/growth_wide; otherwise it calculates it first (3 to 5 minutes).  Needs numpy, scipy, matplotlib.
What is calculated: Li thickness, Li pressure, current, stress in the LLZO, where and when it breaks, the time.
What is only display: the Li is drawn WIDTH times thicker than it is (it is under 0.1 um thick in a 25 um picture), and the zigzag of the lattice is smoothed.
"""
BOUNDARY_ENERGY = 2.65      # J/m2, fracture energy of the grain boundaries (grains: 5.3)
VOLTAGE = 100               # mV, held constant
STRUCTURE = 1               # 0, 1, 2, ... each number is a different grain structure
WIDTH = 15                  # drawn thickness / real thickness
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H] + [os.path.join(H, d) for d in ('step1_structure', 'step2_physics', 'step3_flaw', 'step4_growth')]
import numpy as np, matplotlib
SHOW = '--no-window' not in sys.argv; args = [q for q in sys.argv[1:] if not q.startswith('--')]
if not SHOW: matplotlib.use('Agg')
import matplotlib.pyplot as plt, scipy.sparse as sp; from matplotlib.animation import FuncAnimation, PillowWriter; from matplotlib.tri import Triangulation; from matplotlib.collections import LineCollection; from matplotlib.colors import LinearSegmentedColormap
import parameters as P, dendrite_growth as D
LI, DRY, INK, GB = '#1c5cab', '#0b0b0b', '#52514e', '#b9b7ae'; HEAT = LinearSegmentedColormap.from_list('t', ['#fcfcfb', '#fbd9c5', '#f3a27a', '#e0612f', '#a8321a'])
def get(g, v, s):
    zf = os.path.join(H, 'results', 'growth_wide.zip'); d = os.path.join(H, 'results', 'growth_wide'); f = os.path.join(d, 'g%g_v%g_s%d_y1.npz' % (g, v, s)); m = D.structure(s, g)
    if os.path.exists(zf) and not os.path.isdir(d): import zipfile; zipfile.ZipFile(zf).extractall(os.path.join(H, 'results'))
    if not os.path.exists(f): print('No saved run for these numbers. Calculating it, this takes a few minutes ...'); os.makedirs(d, exist_ok=True); np.savez(f, gamma=g, seed=s, **D.run(m, v / 1e3, log=print))
    return m, np.load(f, allow_pickle=True), f
class Fields:
    """largest tension in the LLZO for a saved crack and Li pressure (elastic solution on the same lattice)"""
    def __init__(self, m):
        self.m = m; x, e, a = m['x'], m['e'], m['a']; n, ne = len(x), len(e); self.nv = nv = (x[e[:, 1]] - x[e[:, 0]]) / a; ids = np.tile(np.arange(ne), 4); col = np.r_[2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1]; tv = np.c_[-nv[:, 1], nv[:, 0]]
        mk = lambda v: sp.csr_matrix((np.r_[-v[:, 0], -v[:, 1], v[:, 0], v[:, 1]], (ids, col)), (ne, 2 * n)); self.G, self.S = mk(nv), mk(tv); kn, ks = D.springs(); self.KN, self.KS = kn * m['stiff'], ks * m['stiff']; top = x[:, 1] > m['H'] - 1e-9 * D.SCALE; self.free = np.setdiff1d(np.arange(2 * n), 2 * np.where(top)[0] + 1); self.around = D.surroundings(m); T = D.triangles(e, n)
        t = []
        for k in range(ne):
            for q in T[k]:
                if q[0] > k and q[1] > k: t.append((k, q[0], q[1]))
        self.t = np.array(t); self.nodes = np.array([np.unique(e[list(q)]) for q in self.t]); self.tri = Triangulation(x[:, 0] * 1e6, x[:, 1] * 1e6, self.nodes)
    def direction(self, bk):
        c = self.m['x'][self.m['e'][bk]].mean(1); q = c[None] - c[:, None]; W = np.hypot(q[..., 0], q[..., 1]) < 2.1 * self.m['a']; tg = np.linalg.eigh(np.einsum('ij,ijk,ijl->ikl', W, q, q))[1][:, :, 1]; nl = np.c_[-tg[:, 1], tg[:, 0]]; cs = (nl * self.nv[bk]).sum(1); return c, nl * np.where(cs < 0, -1, 1)[:, None], self.m['a'] / np.sqrt(3) * np.maximum(abs(cs), .2), (W @ c) / W.sum(1)[:, None]
    def tension(self, bk, p):
        m, e = self.m, self.m['e']; al = np.ones(len(e), bool); al[bk] = False; c, nl, ell, _ = self.direction(bk); f = np.zeros(2 * len(m['x']))
        for d in (0, 1): np.add.at(f, 2 * e[bk, 0] + d, -nl[:, d] * p * ell); np.add.at(f, 2 * e[bk, 1] + d, nl[:, d] * p * ell)
        K = (self.G.T @ sp.diags(np.where(al, self.KN, self.KN * 1e-7)) @ self.G + self.S.T @ sp.diags(np.where(al, self.KS, self.KS * 1e-7)) @ self.S + self.around).tocsc()[self.free][:, self.free]; u = np.zeros(len(f)); u[self.free] = D.splu(K.tocsc()).solve(f[self.free])
        force = self.KN * (self.G @ u) * al; s = np.zeros((len(self.t), 3))      # stress of a triangle from its three springs, each shared by two triangles
        for j in range(3): k = self.t[:, j]; w = force[k] / (np.sqrt(3) / 2 * m['a']); s += np.c_[w * self.nv[k, 0]**2, w * self.nv[k, 1]**2, w * self.nv[k, 0] * self.nv[k, 1]] 
        s = np.where(al[self.t].all(1)[:, None], s, 0); return (s[:, 0] + s[:, 1]) / 2 + np.hypot((s[:, 0] - s[:, 1]) / 2, s[:, 2])
def links(e, bk): own = {}; [own.setdefault(int(n), []).append(i) for i, k in enumerate(bk) for n in e[k]]; return np.array(sorted({(min(i, j), max(i, j)) for q in own.values() for i in q for j in q if i != j}))
def animate(m, o, frames=70, width=WIDTH):
    F = Fields(m); S = o['snaps']; T = np.array([q[0] for q in S]); h = o['hist']; keep = [int(np.argmin(abs(T - t))) for t in np.linspace(0, T[-1], frames)]; keep = [k for i, k in enumerate(keep) if i == 0 or k != keep[i - 1]]; bk0 = S[-1][1]
    fig = plt.figure(figsize=(12, 7.2)); gs = fig.add_gridspec(3, 2, width_ratios=[1.75, 1], hspace=.62, wspace=.2, left=.055, right=.98, top=.9, bottom=.085); ax = fig.add_subplot(gs[:, 0]); a1, a2, a3 = [fig.add_subplot(gs[i, 1]) for i in range(3)]; ax.set(aspect='equal', xlim=(0, m['W'] * 1e6), ylim=(0, m['H'] * 1e6), xlabel='x (µm)', ylabel='depth into the LLZO (µm)')
    field = ax.tripcolor(F.tri, np.zeros(len(F.nodes)), cmap=HEAT, vmin=0, vmax=300, rasterized=True); ax.add_collection(LineCollection(m['edges'] * 1e6, colors=GB, lw=1)); cb = fig.colorbar(field, ax=ax, fraction=.035, pad=.02); cb.set_label('tension in the LLZO (MPa)', color=INK); dry = LineCollection([], colors=DRY, lw=1.1, capstyle='round'); lith = LineCollection([], colors=LI, capstyle='round'); ax.add_collection(dry); ax.add_collection(lith); head = fig.suptitle('', x=.055, ha='left', fontsize=12.5, fontweight='bold'); fig.canvas.draw(); pt = ax.get_window_extent().width / fig.dpi * 72 / (m['W'] * 1e6)
    ax.plot([], [], color=LI, lw=5, label='lithium (drawn %g x thicker)' % width); ax.plot([], [], color=DRY, lw=1.1, label='empty crack'); ax.plot([], [], color=GB, lw=1, label='grain boundary'); ax.legend(loc='upper left', fontsize=8.5, framealpha=.95)
    for a, t in ((a1, 'Lithium thickness (nm)'), (a2, 'Current on the crack faces (A/m²)'), (a3, 'Dendrite length (µm)')): a.set_title(t, loc='left', fontsize=10); a.spines[['top', 'right']].set_visible(False); a.grid(alpha=.25)
    X = m['H'] * 1e6; a1.set(xlim=(0, X), ylim=(0, 1.1 * max(q[2].max() for q in S) * 1e9)); a2.set(xlim=(0, X), ylim=(0, 1.1 * max(np.percentile(q[5], 98) for q in S[len(S) // 8:])), xlabel='depth (µm)'); a3.set(xlim=(0, T[-1]), ylim=(0, X), xlabel='time (s)'); d1, = a1.plot([], [], '.', color=LI, ms=4); d2, = a2.plot([], [], '.', color=LI, ms=4); l3, = a3.plot([], [], color=LI, lw=2); a3.axhline(X, color=INK, lw=1, ls='--'); a3.text(T[-1] * .02, X * .97, 'other side', va='top', fontsize=8.5, color=INK); cache = {}
    def frame(i):
        t, bk, th, w, p, cur = S[keep[i]]; bk = bk.astype(int); th, w, p, cur = [np.asarray(q, float) for q in (th, w, p, cur)]; cur = np.r_[cur, np.zeros(len(bk) - len(cur))]
        if i not in cache: cache[i] = F.tension(bk, p) / 1e6
        field.set_array(cache[i]); c, nl, ell, sm = F.direction(bk); L = links(m['e'], bk); seg = sm[L] * 1e6; hl = th[L].mean(1); dry.set_segments(seg); lith.set_segments(seg); lith.set_linewidths(np.maximum(hl * 1e6 * width * pt, 0)); j = th > 0; d1.set_data(c[j, 1] * 1e6, th[j] * 1e9); j = p > 0; d2.set_data(c[j, 1] * 1e6, cur[j]); q = h[:, 0] <= t; l3.set_data(h[q, 0], np.maximum.accumulate(h[q, 1]) * 1e6 if q.any() else [])
        head.set_text('%.0f s    boundary %.2f J/m², grain %.1f J/m², %.0f mV    lithium up to %.0f nm thick' % (t, float(o['gamma']), P.PSI_T, 1e3 * float(o['volt']), th.max() * 1e9)); return ()
    return fig, frame, len(keep)
def main():
    g = float(args[0]) if args else BOUNDARY_ENERGY; v = float(args[1]) if len(args) > 1 else VOLTAGE; s = int(args[2]) if len(args) > 2 else STRUCTURE; m, o, f = get(g, v, s); print('Drawing ...'); fig, frame, n = animate(m, o); out = os.path.join(H, 'results', 'my_runs'); os.makedirs(out, exist_ok=True); name = os.path.join(out, 'dendrite_%g_%gmV_structure%d' % (g, v, s))
    ani = FuncAnimation(fig, frame, frames=list(range(n)) + [n - 1] * 15, interval=90); ani.save(name + '.gif', writer=PillowWriter(fps=11), dpi=80); frame(n - 1); fig.savefig(name + '.png', dpi=130); end = {'short': 'the crack crossed the LLZO', 'arrested': 'the dendrite stopped growing', 'side': 'the crack reached the side of the picture'}.get(str(o['why']), 'calculation stopped: a piece of LLZO came loose'); print('Ended after %.0f s: %s.\nSaved %s.gif and .png' % (o['hist'][-1, 0], end, name))
    if SHOW: plt.show()
if __name__ == '__main__': main()
