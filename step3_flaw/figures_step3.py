import os, sys, glob; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..'), os.path.join(H, '..', 'step1_structure')]
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, parameters as P, microstructure as M; from flaw_pressure import solve
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}); R = os.path.join(H, '..', 'results'); INK = '#52514e'
if not os.path.isdir(R + '/flaw_runs'): import zipfile; zipfile.ZipFile(R + '/step3_runs.zip').extractall(R)      # first use: unpack the saved runs
G = [2.65, 3.0, 3.5, 4.0, 4.5, 5.3, 5.9]; share = np.full((6, 7), np.nan); first = share.copy(); far = np.zeros((6, 7), bool)
for s in range(6):
    m = M.build(88e-9, s)
    for k, g in enumerate(G): z = np.load(R + '/flaw_runs/f_88_%d_%s.npz' % (s, g)); share[s, k] = m['egb'][z['order']].mean(); first[s, k] = z['need'][0] / 1e6; far[s, k] = str(z['why']) == 'front'
fig, ax = plt.subplots(2, 2, figsize=(11.5, 10.4)); a = ax[0, 0]; cK = solve()[3]; g = np.linspace(2.65, 5.9, 50)
for sy, c in ((.7, '#eb6834'), (2.6, '#1baf7a'), (10, '#2a78d6')): y = g / cK**2 / sy; a.semilogy(g, y, lw=2, color=c); a.text(2.7, y[0] * 1.33, 'Li yield %s MPa' % sy)
a.set(xlabel='boundary fracture energy (J/m²)', ylabel='flaw depth that starts a crack (µm)', ylim=(.15, 15)); a.set_title('a  Tougher boundaries tolerate deeper flaws', loc='left', fontweight='bold', fontsize=11)
a = ax[0, 1]; a.plot(np.array(G) + np.linspace(-.05, .05, 6)[:, None], 100 * share, 'o', color='#86b6ef', ms=6, mec='white'); a.plot(G, 100 * share.mean(0), '-o', color='#184f95', lw=2, ms=6); a.axvline(P.PSI_T, color=INK, ls='--', lw=1); a.text(P.PSI_T - .05, 97, 'grain interior: 5.3', ha='right', color=INK)
a.set(xlabel='boundary fracture energy (J/m²)', ylabel='crack elements lying in boundaries (%)', ylim=(0, 102)); a.set_title('b  Tough boundaries stop guiding the crack', loc='left', fontweight='bold', fontsize=11); a.text(2.62, 4, 'light: 6 structures, dark: mean', color=INK)
m = M.build(88e-9, 1); c = m['x'][m['e']].mean(1) * 1e9
for a, k, n in ((ax[1, 0], '2.65', 'c  2.65 J/m² (2020 paper): follows boundaries'), (ax[1, 1], '5.9', 'd  5.9 J/m² (2022 paper): cuts through grains')): z = np.load(R + '/flaw_runs/f_88_1_%s.npz' % k); M.draw(a, m); a.scatter(*c[~z['alive']].T, s=7, c='#1c5cab', lw=0); a.plot(*(z['path'] * 1e9).T, color='k', lw=2.5); a.set_title(n, loc='left', fontweight='bold', fontsize=11)
fig.tight_layout(); fig.savefig(R + '/step3_flaw_and_boundary_energy.png', dpi=130); print('mean share', np.round(share.mean(0), 2)); print('min', share.min(0).round(2), 'max', share.max(0).round(2)); print('first yield MPa', first.mean(0).round()); print('ran straight to 250 nm:', far.sum(0))
