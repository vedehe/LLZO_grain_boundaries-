"""Tables and figures from the voltage searches of thresholds.py (outside review of 1 Jan 2027).   results/thresholds/*.jsonl hold every single run with the way it ended.
  main          ten grain structures, 5 um flaw, bulk Li and thin strong Li: first break, and growth by 1, 2 and 4 um
  flaw_fixed    the flaw keeps its strength and only the surroundings change (random, weak upright, weak flat, a connected weak path), and the reverse
  contrast      reaction rate of boundary faces / grain faces from 0.5 to 2, at 90 mV
  depth         flaws of 3 to 8 um, all with 0.5 um patches and the same demand for growth
  lowk          LLZO of 1.1e-5 S/m
  choices       numerical choices, one at a time, three structures
usage: threshold_tables.py            all tables, results/step5_thresholds.png and results/step5_surroundings.png"""
import os, sys, json, collections; H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results')
import numpy as np; TWO = (2.65, 5.3)
KEY = ('structure', 'gamma', 'depth', 'patch', 'li', 'diff', 'kappa', 'spread', 'order', 'near', 'hold', 'contrast', 'set', 'wmin')
def load(name):
    """searches {case: result} and their single runs {case: [run]}"""
    S, Q = {}, collections.defaultdict(list); f = os.environ.get('THRESHOLDS', R + '/thresholds') + '/%s.jsonl' % name
    if not os.path.exists(f): return S, Q
    for l in open(f):
        q = json.loads(l)
        if isinstance(q['li'], dict): q['t_li'], q['li'] = q['li'], 'indent' if q['diff'] else 'bulk'      # first runs: the name of the Li law was overwritten
        k = tuple(q[a] for a in KEY)
        if 'START' in q: S[k] = q
        else: Q[k].append(q)
    return S, Q
def ci(x):
    """geometric mean and its 95 % range"""
    from scipy.stats import t; x = np.log(np.asarray(x, float)); e = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan; return tuple(np.exp([x.mean(), x.mean() - e, x.mean() + e]))
mid = lambda b: (b[0] + b[1]) / 2 if np.isfinite(b[1]) else np.nan
def change(k, **w): return tuple(w.get(a, v) for a, v in zip(KEY, k))
def at(Q, k, mV):
    """the full run at this voltage"""
    r = [q for q in Q.get(k, []) if q['mV'] == mV and not q['first']]; return r[-1] if r else None
def pairs(S, Q=None, **want):
    """{structure: (weak, tough)} of all searches with these settings"""
    base = dict(depth=5., patch=.7, li='bulk', diff=0., kappa=.03, spread=0., order='random', near=0., hold=0., contrast=0., set='', wmin=''); base.update(want); out = {}
    for s in range(10):
        k = [tuple({**base, 'structure': s, 'gamma': g}[a] for a in KEY) for g in TWO]
        if all(q in S for q in k): out[s] = tuple(S[q] for q in k)
    return out
def ratio(P, e):
    P = {s: q for s, q in P.items() if np.isfinite(mid(q[0][e])) and np.isfinite(mid(q[1][e]))}; w, t = (np.array([mid(q[i][e]) for q in P.values()]) for i in (0, 1)); lo, hi = (np.exp(np.mean([np.log(q[1][e][i] / q[0][e][1 - i]) for q in P.values()])) for i in (0, 1)); return len(P), w, t, ci(t / w), lo, hi
def ends(Q):
    c = collections.Counter(r['end'] for k in Q for r in Q[k]); return ', '.join('%s %d' % z for z in c.most_common())
NAMES = {'V0': 'first break', 'V1': 'grows 1 um', 'V2': 'grows 2 um', 'V4': 'grows 4 um'}
def main_table():
    S, Q = load('main'); print('MAIN  (single runs: %s)' % ends(Q))
    for li, d in (('bulk', 0.), ('indent', 1.)):
        P = pairs(S, li=li, diff=d)
        for e in NAMES:
            if len(P) > 1: n, w, t, c, lo, hi = ratio(P, e); print('  %-6s %-12s %2d structures: weak %.1f mV (%.0f to %.0f), tough %.1f mV (%.0f to %.0f), tough / weak %.2f (%.2f to %.2f); from the width of the brackets alone %.2f to %.2f' % (li, NAMES[e], n, w.mean(), w.min(), w.max(), t.mean(), t.min(), t.max(), *c, lo, hi))
    return S, Q
FIX = [('all alike', dict()), ('random', dict(spread=.5, order='random', near=1.)), ('weak ones upright', dict(spread=.5, order='upright', near=1.)), ('weak ones flat', dict(spread=.5, order='flat', near=1.)), ('connected weak path', dict(spread=.5, order='path', near=1.)), ('only the flaw weaker, 2.0', dict(near=1., hold=2.)), ('only the flaw tougher, 3.2', dict(near=1., hold=3.2))]
def fixed_table(S0, Q0):
    S, Q = load('flaw_fixed'); S = {**S0, **S}; Q = {**Q0, **Q}; out = {}; print('\nFLAW FIXED, SURROUNDINGS CHANGED  (single runs: %s)' % ends({k: v for k, v in Q.items() if k not in Q0}))
    base = dict(gamma=2.65, depth=5., patch=.7, li='bulk', diff=0., kappa=.03, spread=0., order='random', near=0., hold=0., contrast=0., set='', wmin=''); key = lambda s, w: tuple({**base, **w, 'structure': s}[a] for a in KEY)
    for name, w in FIX:
        s_ = [s for s in range(10) if key(s, w) in S and key(s, {}) in S]
        if len(s_) < 2: continue
        o = {'S': s_}
        for e in NAMES: o[e] = np.array([mid(S[key(s, w)][e]) / mid(S[key(s, {})][e]) for s in s_]); o[e + 'mV'] = np.array([mid(S[key(s, w)][e]) for s in s_])
        a, b = [at(Q, key(s, w), 90.) for s in s_], [at(Q, key(s, {}), 90.) for s in s_]
        for n, f in (('t4', lambda r: r['t']['4.0']), ('t1', lambda r: r['t']['1.0']), ('new', lambda r: r['new']), ('broken', lambda r: r['broken']), ('t14', lambda r: r['t']['4.0'] - r['t']['1.0'] if r['t']['4.0'] else None)):
            v = [(f(x), f(y)) for x, y in zip(a, b) if x and y and f(x) and f(y)]; o[n] = np.array([x / y for x, y in v])
        out[name] = o; one = w == {}
        print('  %-26s %2d structures: ' % (name, len(s_)) + ';  '.join('%s %.0f mV%s' % (NAMES[e], np.nanmean(o[e + 'mV']), '' if one else ' x %.2f (%.2f to %.2f)' % ci(o[e][np.isfinite(o[e])])) for e in ('V0', 'V1', 'V4')) + ('' if one else ';  at 90 mV (%d): time to +4 um x %.2f (%.2f to %.2f), from +1 to +4 um x %.2f (%.2f to %.2f), new patches x %.2f, energy of broken boundaries x %.2f' % (len(o['t4']), *ci(o['t4']), *ci(o['t14']), ci(o['new'])[0], ci(o['broken'])[0])))
    return out
def contrast_table():
    S, Q = load('contrast'); out = {}; print('\nREACTION RATE OF BOUNDARY FACES / GRAIN FACES, 90 mV, bulk Li')
    for c in sorted({k[KEY.index('contrast')] for k in Q}):
        v = []
        for k in Q:
            if k[KEY.index('contrast')] == c and k[1] == 2.65:
                a, b = at(Q, k, 90.), at(Q, change(k, gamma=5.3), 90.)
                if a and b and a['t']['4.0'] and b['t']['4.0'] and a['t_li']['3.0'] and b['t_li']['3.0']: f = lambda r, w, e, z: (float(z) - float(e)) / (r[w][z] - r[w][e]); v.append((k[0], b['t']['4.0'] / a['t']['4.0'], f(a, 't', '1.0', '4.0') / f(b, 't', '1.0', '4.0'), f(a, 't_li', '1.0', '3.0') / f(b, 't_li', '1.0', '3.0'), b['t_first'] / a['t_first']))
        if len(v) > 1: v = np.array(v); out[c] = v; print('  x %-5g %d structures: time to first break, tough / weak %.2f;  time to +4 um, tough / weak %.2f (%.2f to %.2f);  crack speed +1 to +4 um, weak / tough %.2f (%.2f to %.2f);  Li speed +1 to +3 um, weak / tough %.2f (%.2f to %.2f)' % (c, len(v), ci(v[:, 4])[0], *ci(v[:, 1]), *ci(v[:, 2]), *ci(v[:, 3])))
    return out
def depth_table():
    S, Q = load('depth'); out = {}; print('\nFLAW DEPTH, 0.5 um patches, bulk Li  (single runs: %s)' % ends(Q))
    for a in sorted({k[KEY.index('depth')] for k in S}):
        P = pairs(S, depth=a, patch=.5)
        if len(P) < 2: continue
        real = [q[0]['flaw'] for q in P.values()]; out[a] = P
        for e in ('V0', 'V1', 'V2'): n, w, t, c, lo, hi = ratio(P, e); print('  asked %.1f um, real %.1f to %.1f  %-12s %d structures: weak %.0f mV (%.0f to %.0f), tough %.0f mV (%.0f to %.0f), tough / weak %.2f (%.2f to %.2f), brackets alone %.2f to %.2f' % (a, min(real), max(real), NAMES[e], n, w.mean(), w.min(), w.max(), t.mean(), t.min(), t.max(), *c, lo, hi))
        if a in (3., 5.): print('      structure by structure, grows 2 um:', {s: '%g-%g / %g-%g' % (*q[0]['V2'], *q[1]['V2']) for s, q in P.items()})
    return out
def low_table():
    S, Q = load('lowk'); print('\nLLZO OF 1.1e-5 S/m  (single runs: %s)' % ends(Q))
    for k in sorted(S): print('  structure %d, %.2f J/m2: first break %g to %g mV, grows 1 um %g to %g, 4 um %g to %g' % (*k[:2], *S[k]['V0'], *S[k]['V1'], *S[k]['V4']))
    P = pairs(S, kappa=1.1e-5)
    if len(P) > 1: print('  tough / weak, grows 4 um: %.2f (%.2f to %.2f)' % ratio(P, 'V4')[3])
CHOICE = {'wet': 'wetted share of empty crack next to Li (0.001)', 'link': 'neighbours joined up to (1.35 patches)', 'accept': 'breaks at this share of the energy (0.97)', 'events': 'breaks per step (5)', 'every': 'steps between field updates (5)', 'grid': 'electric grid, um (1.25)', 'wmin': 'smallest opening for flow, nm (0.3)'}
def choice_table(S0, Q0):
    S, Q = load('choices'); out = {}; print('\nNUMERICAL CHOICES, one at a time  (single runs: %s)' % ends(Q)); cases = sorted({(k[KEY.index('set')], k[KEY.index('wmin')]) for k in S})
    for st, w in cases:
        n, v = ('wmin', w) if w else st.split('='); ks = [k for k in S if k[KEY.index('set')] == st and k[KEY.index('wmin')] == w]; b = {k: change(k, set='', wmin='') for k in ks}; ks = [k for k in ks if b[k] in S0]; row = {}
        for e in ('V0', 'V4'): row[e] = np.array([mid(S[k][e]) - mid(S0[b[k]][e]) for k in ks])
        P, P0 = pairs(S, set=st, wmin=w), pairs(S0); P0 = {s: P0[s] for s in P if s in P0}; row['ratio'] = (ratio(P, 'V4')[3][0], ratio(P0, 'V4')[3][0]) if len(P) > 1 else (np.nan, np.nan); f = lambda fn: np.array([fn(at(Q, k, 90.)) / fn(at(Q0, b[k], 90.)) for k in ks if at(Q, k, 90.) and at(Q0, b[k], 90.) and at(Q, k, 90.)['t']['4.0'] and at(Q0, b[k], 90.)['t']['4.0']]); row['t'] = f(lambda r: r['t']['4.0']); row['pmax'] = f(lambda r: r['pmax']); row['lag'] = f(lambda r: r['lag']); row['kept'] = f(lambda r: r['kept'] / r['new'])
        out[n, float(v)] = row; print('  %-48s %-6s %d searches: grows 4 um %+.1f mV (%+.1f to %+.1f), first break %+.1f mV; tough / weak %.2f instead of %.2f; at 90 mV: time to +4 um x %.2f, Li behind crack tip x %.2f, highest pressure x %.2f, Li held per new patch x %.2f' % (CHOICE[n], v, len(ks), row['V4'].mean(), row['V4'].min(), row['V4'].max(), row['V0'].mean(), *row['ratio'], ci(row['t'])[0], ci(row['lag'])[0], ci(row['pmax'])[0], ci(row['kept'])[0]))
    return out
INK, WEAK, TOUGH = '#52514e', '#1c5cab', '#eda100'
def look():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); return plt
def dots(a, y, v, c, text='%.2f', rng=np.random.default_rng(0)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; m, lo, hi = ci(v); a.plot(v, y + rng.uniform(-.13, .13, len(v)), 'o', color=c, ms=4, alpha=.35, mew=0); a.plot([lo, hi], [y, y], color=c, lw=2.5); a.plot(m, y, 'o', color=c, ms=9, mec='white', mew=1.2); a.text(m, y - .22, text % m, ha='center', va='bottom', color=INK, bbox=dict(fc='white', ec='none', pad=.8))
def figure_thresholds(S, D):
    plt = look(); fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=(1.15, 1, 1)), layout='constrained'); a = ax[0]; P = pairs(S); order = sorted(P, key=lambda s: mid(P[s][0]['V4']))
    for i, s in enumerate(order):
        for j, c in enumerate((WEAK, TOUGH)): q = P[s][j]; y = i + .17 * (2 * j - 1); a.plot([mid(q['V0']), mid(q['V4'])], [y, y], color=c, lw=1.5, alpha=.5); a.plot(mid(q['V0']), y, 'o', color='white', mec=c, mew=1.8, ms=7); a.plot(mid(q['V4']), y, 'o', color=c, ms=8, mec='white')
    h = [plt.Line2D([], [], marker='o', ls='', color='white', mec=INK, mew=1.8, ms=7, label='first break'), plt.Line2D([], [], marker='o', ls='', color=INK, ms=8, label='keeps growing (4 µm)'), plt.Line2D([], [], color=WEAK, lw=3, label='weak, 2.65 J/m²'), plt.Line2D([], [], color=TOUGH, lw=3, label='tough, 5.3 J/m²')]; a.legend(handles=h, frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2); a.set(yticks=range(len(order)), yticklabels=order, ylabel='grain structure', xlabel='voltage (mV)', xlim=(0, None)); a.set_title('a  Small breaks come long before growth', loc='left', fontweight='bold', fontsize=11); a = ax[1]; y = 0; lab = []
    for li, d, n in (('bulk', 0., 'bulk Li'), ('indent', 1., 'strong thin Li')):
        P = pairs(S, li=li, diff=d)
        if len(P) < 2: continue
        for e in ('V1', 'V4'): dots(a, y, [mid(q[1][e]) / mid(q[0][e]) for q in P.values()], WEAK); lab.append('%s,\n%s' % (n, {'V1': 'grows 1 µm', 'V4': 'grows 4 µm'}[e])); y += 1
    a.axvline(1, color=INK, lw=1, ls='--'); a.set(yticks=range(len(lab)), yticklabels=lab, ylim=(len(lab) - .5, -.7), xlabel='voltage, tough / weak boundaries'); a.tick_params(axis='y', length=0); a.set_title('b  Gain from tough boundaries', loc='left', fontweight='bold', fontsize=11); a = ax[2]
    for j, (c, n) in enumerate(((WEAK, 'weak'), (TOUGH, 'tough'))):
        x = [np.mean([q[j]['flaw'] for q in D[k].values()]) for k in D]; v = [[mid(q[j]['V2']) for q in D[k].values()] for k in D]; a.plot(x, [np.nanmean(q) for q in v], '-o', color=c, lw=2.3, ms=8, mec='white'); [a.plot([q[j]['flaw'] for q in D[k].values()], [mid(q[j]['V2']) for q in D[k].values()], 'o', color=c, ms=4, alpha=.4, mew=0) for k in D]
        if len(x): a.annotate(n, (x[0], np.nanmean(v[0])), (8, 4) if j else (-4, -18), textcoords='offset points', color=INK)
    a.set(xlabel='real depth of the flaw (µm)', ylabel='voltage at which it keeps growing (mV)', ylim=(0, None)); a.set_title('c  Flaw depth, one criterion for all', loc='left', fontweight='bold', fontsize=11); fig.savefig(R + '/step5_thresholds.png', dpi=130)
def figure_surroundings(F, C, N):
    plt = look(); fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.9), gridspec_kw=dict(width_ratios=(1, 1, 1.05)), layout='constrained'); names = [n for n, _ in FIX if n in F and n != 'all alike']
    for a, e, t in ((ax[0], 'V4', 'a  Voltage at which it keeps growing'), (ax[1], 't4', 'b  Time to grow 4 µm at 90 mV')):
        for i, n in enumerate(names): dots(a, i, F[n][e], WEAK)
        a.axvline(1, color=INK, lw=1, ls='--'); a.set(yticks=range(len(names)), ylim=(len(names) - .5, -.7), xlabel='relative to the same flaw with all boundaries alike'); a.set_yticklabels(names if a is ax[0] else []); a.tick_params(axis='y', length=0); a.set_title(t, loc='left', fontweight='bold', fontsize=11); len(names) > 4 and a.axhline(3.5, color='#d9d8d3', lw=1)
    a = ax[2]; x = np.array(sorted(C))
    for i, c, n, dy in ((2, WEAK, 'crack', 6), (3, '#eb6834', 'lithium', -14)):
        if len(x): v = np.array([ci(C[k][:, i]) for k in x]); a.fill_between(x, v[:, 1], v[:, 2], color=c, alpha=.13, lw=0); a.plot(x, v[:, 0], '-o', color=c, lw=2.2, ms=7, mec='white'); a.annotate(n, (x[-1], v[-1, 0]), (8, dy / 3), textcoords='offset points', color=INK, va='center')
    a.axhline(1, color=INK, lw=1, ls='--'); a.set(xlabel='reaction rate, boundary faces / grain faces', ylabel='speed, weak / tough boundaries', xlim=(.4, 2.35)); a.set_title('c  Speed at 90 mV against reaction rate', loc='left', fontweight='bold', fontsize=11); fig.savefig(R + '/step5_surroundings.png', dpi=130)
if __name__ == '__main__':
    S0, Q0 = main_table(); F = fixed_table(S0, Q0); C = contrast_table(); D = depth_table(); low_table(); N = choice_table(S0, Q0); figure_thresholds(S0, D); figure_surroundings(F, C, N)
