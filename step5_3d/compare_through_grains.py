"""Cracks that may cut through grains (through_grains.py): table and results/step5_through_grains.png.  Reads results/through_runs/*.npz (unpacked from through_runs.zip on first use)"""
import os, sys, glob, zipfile; H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); sys.path.insert(0, os.path.join(H, '..')); import run_end as E
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
if not os.path.isdir(R + '/through_runs'): zipfile.ZipFile(R + '/through_runs.zip').extractall(R)
plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); rows = []
for f in sorted(glob.glob(R + '/through_runs/*.npz')):
    o = np.load(f, allow_pickle=True); h = o['hist']; n = int(o['n0']); x = o['x']; new = slice(n, None); d0 = x[:n, 2].max(); deep = x[:, 2].max()
    rows.append(dict(g=float(o['gamma']), v=float(o['volt']) * 1e3, s=int(o['seed']), why=str(o['why']), crack=deep * 1e6, li=E.front3d(o, len(o['snaps']) - 1)[1] * 1e6, t=h[-1, 0], share=100 * float(o['area'][new][o['face'][new] >= 0].sum() / max(o['area'][new].sum(), 1e-30)) if len(x) > n else np.nan, new=len(x) - n, flaws=len(np.atleast_1d(o['size'])), res={'crossed': 'crosses', 'none': 'stays', 'stopped': 'stays' if deep - d0 < 2e-6 else 'stops', 'side': 'grows', 'cut': 'grows'}.get(E.ended(o['why'], h, len(o['tb'])), 'unclear'), h=h))
if __name__ == '__main__':
    rows.sort(key=lambda r: (r['flaws'], r['g'], r['s'], r['v']))
    for r in rows: print('Gamma %.2f  %4.0f mV  structure %d  %d flaw(s): %-8s crack %4.1f um, Li %4.1f um after %5.0f s, %4d new patches, %3.0f %% of the new crack on boundaries (%s)' % (r['g'], r['v'], r['s'], r['flaws'], r['res'], r['crack'], r['li'], r['t'], r['new'], r['share'], r['why']))
    S = {'stays': ('x', '#8a8880', 'does not grow'), 'stops': ('s', '#c2694a', 'grows, then stops'), 'grows': ('^', '#eda100', 'still growing when the run ended'), 'crosses': ('o', '#1c5cab', 'crosses 22 µm'), 'unclear': ('1', '#0b0b0b', 'unclear')}; fig, ax = plt.subplots(1, 3, figsize=(15, 4.1), gridspec_kw=dict(width_ratios=[1.15, 1, .9])); a = ax[0]; one = [r for r in rows if r['flaws'] == 1]; two = [r for r in one if r['g'] in (2.65, 5.3)]; st = sorted({r['s'] for r in one})
    for r in two: m = S[r['res']]; a.plot(r['v'], (0 if r['g'] < 3 else 1) + (st.index(r['s']) - (len(st) - 1) / 2) * .2, m[0], color=m[1], ms=8, mew=2 if m[0] == 'x' else 0)
    for k in [S[q] for q in S if any(r['res'] == q for r in two)]: a.plot([], [], k[0], color=k[1], ms=8, mew=2 if k[0] == 'x' else 0, label=k[2])
    a.set(yticks=[0, 1], yticklabels=['2.65 J/m²', '5.3 J/m²'], ylim=(1.55, -.5), xlabel='voltage (mV)'); a.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, -.17), ncol=2, columnspacing=1, handletextpad=.3); a.set_title('a  Outcome (rows: grain structures)', loc='left', fontweight='bold', fontsize=11); a.grid(axis='x', color='#e6e5df', lw=.8); a.set_axisbelow(True)
    a = ax[1]; big = [r for r in two if r['crack'] > 14]
    for r in big:
        c = '#eda100' if r['g'] < 3 else '#1c5cab'; h = r['h']; a.plot(h[:, 0] / 60, h[:, 2] * 1e6, color=c, lw=2); a.plot(h[:, 0] / 60, h[:, 1] * 1e6, color=c, lw=1.3, ls=':')
    a.plot([], [], color='#eda100', lw=2, label='2.65 J/m²'); a.plot([], [], color='#1c5cab', lw=2, label='5.3 J/m²'); a.plot([], [], color='#52514e', lw=2, label='crack'); a.plot([], [], color='#52514e', lw=1.3, ls=':', label='lithium'); a.axhline(22, color='#52514e', lw=.8, ls='--'); a.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, -.17), ncol=4); a.set(xlabel='time (min)', ylabel='depth (µm)', ylim=(0, 23)); a.set_title('b  Depth against time', loc='left', fontweight='bold', fontsize=11); a = ax[2]; far = [r for r in one if r['new'] >= 100]; g = sorted({r['g'] for r in far}); M = {0: 'o', 1: 's', 2: '^'}
    for r in far: a.plot(r['g'] + (r['s'] - 1) * .04, r['share'], M[r['s']], color='#1c5cab', ms=7, alpha=.75, mew=0)
    a.plot(g, [np.mean([r['share'] for r in far if r['g'] == q]) for q in g], color='#52514e', lw=1.5)
    for k in M: a.plot([], [], M[k], color='#1c5cab', ms=7, mew=0, label='grains %d' % (k + 1))
    a.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, -.17), ncol=3, columnspacing=1, handletextpad=.3); a.set(xlabel='boundary fracture energy (J/m²)', ylabel='new crack along boundaries (%)', ylim=(0, 100), xlim=(2.4, 5.55)); a.set_title('c  Path of the crack', loc='left', fontweight='bold', fontsize=11); a.grid(axis='y', color='#e6e5df', lw=.8); a.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(R + '/step5_through_grains.png', dpi=130)
