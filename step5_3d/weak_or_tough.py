"""Do tough boundaries slow a dendrite down, or only delay its start?   Tables and results/step5_weak_or_tough.png from the runs in results/own_property_runs.zip
Every run: one 5 um flaw, 0.7 um patches, the same grains and the same flaw for all boundary energies, stopped when the crack is 10.5 um deep.
Starting voltages were also found with 0.5 um patches (results/starting_voltages.txt, panel a).  These are the first values; patch_size.py has the corrected ones.
Case A: one conductivity and one reaction rate everywhere.  B: boundaries conduct less (0.45 of the grain, 10 nm thick).  C: crack faces inside grains react slower than those on boundaries (1 to 1.34).  D: both.
Case R: as D, but boundaries so resistive that they halve the conductivity of the whole piece"""
import os, sys, glob, zipfile; H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); sys.path.insert(0, os.path.join(H, '..'))
import numpy as np, run_end as E
if not os.path.isdir(R + '/own_property_runs'): zipfile.ZipFile(R + '/own_property_runs.zip').extractall(R)
def reach(h, col, z): y = h[:, col]; return h[np.argmax(y >= z), 0] if y.max() >= z else np.nan
def one(f):
    """times to reach a depth, mean speeds between 6 and 9 um, and what happens to the lithium in that stretch"""
    o = np.load(f, allow_pickle=True); h = o['hist']; r = dict(end=E.ended(o['why'], h, len(o['tb'])), deep=h[-1, 2] * 1e6, share=100 * float(o['share']), first=o['tb'][0] if len(o['tb']) else np.nan); r['six'], r['nine'] = reach(h, 2, 6e-6), reach(h, 2, 9e-6); a, b = reach(h, 1, 6e-6), reach(h, 1, 9e-6)
    r['crack speed'] = 3e3 / (r['nine'] - r['six']); r['Li speed'] = 3e3 / (b - a); at = lambda t, c: np.interp(t, h[:, 0], h[:, c]); r['kept'] = (at(r['nine'], 6) - at(r['six'], 6)) / (r['nine'] - r['six']) * 1e18; r['grows'] = r['deep'] > 9; r['share'] = r['share'] if r['grows'] else np.nan; return r
D = {}
for f in glob.glob(R + '/own_property_runs/*.npz'): q = os.path.basename(f)[:-4].split('_'); D[q[0], float(q[1][1:]), float(q[2][1:]), int(q[3][1:])] = one(f)
val = lambda c, g, v, k: np.array([D[q][k] for q in sorted(D) if q[:3] == (c, g, v)], float)
def pairs(c, v, k, g=5.3, g0=2.65):
    """ratio of tough to weak in the same grains, only where both grew: geometric mean, 95 % range of the mean (t), number"""
    from scipy.stats import t; r = np.log([D[c, g, v, s][k] / D[c, g0, v, s][k] for s in range(99) if (c, g, v, s) in D and (c, g0, v, s) in D]); r = r[np.isfinite(r)]; n = len(r)
    if n < 3: return np.nan, np.nan, np.nan, n
    e = t.ppf(.975, n - 1) * r.std(ddof=1) / np.sqrt(n); return np.exp(r.mean()), np.exp(r.mean() - e), np.exp(r.mean() + e), n
if __name__ == '__main__':
    keys = sorted({q[:3] for q in D}, key=lambda q: (q[0], q[2], q[1])); print('mean over the runs that passed 9 um')
    for c, g, v in keys:
        m = lambda k: np.nanmean(val(c, g, v, k)) if np.isfinite(val(c, g, v, k)).any() else np.nan; ends = [D[q]['end'] for q in D if q[:3] == (c, g, v)]; print('case %s  %.2f J/m2  %3.0f mV: %2d of %2d grew past 9 um, %d stopped, %d other | crack at 6 um after %4.0f s, 6 to 9 um: crack %4.1f, Li %4.1f nm/s, Li kept %.4f um3/s | %3.0f %% on boundaries' % (c, g, v, val(c, g, v, 'grows').sum(), len(ends), sum(e in ('stopped', 'none') for e in ends), len(ends) - int(val(c, g, v, 'grows').sum()) - sum(e in ('stopped', 'none') for e in ends), m('six'), m('crack speed'), m('Li speed'), m('kept'), m('share')))
    print('tough (5.3) divided by weak (2.65), same grains: mean ratio, 95 % range, pairs')
    for c, v in sorted({(q[0], q[2]) for q in D}): print('case %s %3.0f mV  ' % (c, v) + '   '.join('%s %.2f (%.2f to %.2f, %d)' % (k, *pairs(c, v, k)) for k in ('six', 'crack speed', 'Li speed', 'kept')))
    print('effect of the cases on the same run, 90 mV (Li speed, relative to case A):')
    for g in (2.65, 5.3):
        for c in 'BCDR': r = [D[c, g, 90., s]['Li speed'] / D['A', g, 90., s]['Li speed'] for s in range(99) if (c, g, 90., s) in D and ('A', g, 90., s) in D]; r = np.array(r)[np.isfinite(r)]; print('  %.2f J/m2 case %s: %.3f (%.3f to %.3f, %d runs)' % (g, c, r.mean(), r.min(), r.max(), len(r)))
    start = {}
    for g in (2.65, 5.3):
        for s in range(99):
            v = {q[2]: D[q]['grows'] for q in D if q[0] == 'D' and q[1] == g and q[3] == s}
            if any(v.values()) and not all(v.values()): start[g, s] = (max(k for k in v if not v[k] and k < min(j for j in v if v[j])), min(j for j in v if v[j]))
    S = [s for s in range(99) if (2.65, s) in start and (5.3, s) in start]
    if S:
        mid = np.array([[np.mean(start[g, s]) for g in (2.65, 5.3)] for s in S]); r = mid[:, 1] / mid[:, 0]; print('voltage at which the flaw starts to grow past 9 um (between the two tested values), case D')
        for s in S: print('  grains %d: %.0f to %.0f mV with 2.65, %.0f to %.0f mV with 5.3 J/m2' % (s, *start[2.65, s], *start[5.3, s]))
        from scipy.stats import t; q = np.log(r); e = t.ppf(.975, len(q) - 1) * q.std(ddof=1) / np.sqrt(len(q)); print('  mean %.0f and %.0f mV; ratio %.2f, 95 %% range %.2f to %.2f (single pairs %.2f to %.2f); simple theory 1.41' % (*mid.mean(0), np.exp(q.mean()), np.exp(q.mean() - e), np.exp(q.mean() + e), r.min(), r.max()))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK, BLUE, LIGHT = '#52514e', '#1c5cab', '#86b6ef'; fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[.8, 1.1, 1])); a = ax[0]
    B = np.loadtxt(R + '/starting_voltages.txt')      # both patch sizes: patch (um), boundary energy, structure, highest voltage that stops, lowest that grows
    for d, c in ((.7, BLUE), (.5, '#eda100')):
        m = np.array([[B[(B[:, 0] == d) & (B[:, 1] == g) & (B[:, 2] == k), 3:].mean() for g in (2.65, 5.3)] for k in np.unique(B[B[:, 0] == d, 2])])
        for q in m: a.plot([0, 1], q, '-o', color=c, lw=1, ms=4, alpha=.25)      # pale: single structures
        a.plot([0, 1], m.mean(0), '-o', color=c, lw=2.5, ms=8); a.text(1.06, m[:, 1].mean(), '%.1f µm\npatches' % d, color=INK, va='center')
    a.set(xticks=[0, 1], xticklabels=['2.65', '5.3'], xlim=(-.3, 1.6), xlabel='boundary fracture energy (J/m²)', ylabel='starting voltage (mV)', ylim=(40, None)); a.set_title('a  Voltage at which a 5 µm flaw starts to grow', loc='left', fontweight='bold', fontsize=11); a = ax[1]
    for v, c in ((90., LIGHT), (105., BLUE)):
        G = sorted({q[1] for q in D if q[0] == 'D' and q[2] == v}); m = [np.nanmean(val('D', g, v, 'Li speed')) for g in G]; a.plot(G, m, '-o', color=c, lw=2.2, ms=7); a.text(G[-1] + .12, m[-1], '%.0f mV' % v, color=INK, va='center')
        for g in G: y = val('D', g, v, 'Li speed'); a.plot(np.full(len(y), g), y, 'o', color=c, ms=4, alpha=.45, mew=0)
    a.set(xlabel='boundary fracture energy (J/m²)', ylabel='lithium speed, 6 to 9 µm (nm/s)', ylim=(0, None), xlim=(1, 6.1)); a.set_title('b  Speed once it grows (dots: single structures)', loc='left', fontweight='bold', fontsize=11); a = ax[2]
    names = dict(A='same for both', B='own conductivity', C='own reaction rate', D='both own', R='both own, very\nresistive boundaries')
    for i, c in enumerate(names): m, lo, hi, n = pairs(c, 90., 'Li speed'); a.plot([lo, hi], [i, i], color=BLUE, lw=2); a.plot(m, i, 'o', color=BLUE, ms=8); a.text(m, i - .16, '%.2f' % m, ha='center', va='bottom', color=INK)
    a.axvline(1, color=INK, lw=1, ls='--'); a.set(yticks=range(5), yticklabels=names.values(), ylim=(4.5, -.6), xlim=(.6, 1.3), xlabel='speed with tough / with weak boundaries'); a.set_title('c  What makes the speeds differ (90 mV)', loc='left', fontweight='bold', fontsize=11); fig.tight_layout(); fig.savefig(R + '/step5_weak_or_tough.png', dpi=130)
