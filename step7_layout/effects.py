"""Effect of the layout: every run is divided by the run of the same grain structure and flaw with all boundaries alike.  usage: effects.py main.jsonl [mech.jsonl]
Mean over structures with its 95 % range (t distribution); several dealings of one structure are averaged first.  `sd`: spread of ln(ratio) from one structure to the next"""
import sys, json, collections, numpy as np; from scipy.stats import t as student
KEY = ('mA', 'rct', 'kappa', 'li', 'mean', 'patch', 'near')
def load(f, **w): return [d for l in open(f) for d in [json.loads(l)] if all(d[a] == b for a, b in w.items())]
GET = {'crack 1 um': lambda d: d['t']['1'], 'crack 4 um': lambda d: d['t']['4'], 'crack 6 um': lambda d: d['t']['6'], 'Li 4 um': lambda d: d['t_li']['4'], '1 to 6 um': lambda d: d['t']['6'] - d['t']['1'] if d['t']['6'] and d['t']['1'] else None, 'area': lambda d: d['n']['6']}
MECH = {'volume 1 um': lambda d: d['V']['1'], 'volume 4 um': lambda d: d['V']['4'], 'volume 6 um': lambda d: d['V']['6'], 'pressure 1 um': lambda d: d['p']['1'], 'pressure 6 um': lambda d: d['p']['6'], 'area': lambda d: d['n']['6']}
def ratios(D, get):
    """{(layout, spread): {structure: mean ln(ratio)}}"""
    ref = {d['structure']: get(d) for d in D if d['layout'] == 'same'}; R = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in D:
        v = get(d); s = d['structure']
        if d['layout'] != 'same' and v and ref.get(s): R[d['layout'], d['spread']][s].append(np.log(v / ref[s]))
    return {k: {s: float(np.mean(v)) for s, v in q.items()} for k, q in R.items()}
def summary(x):
    x = np.array(x); n = len(x)
    if n < 3: return None
    m, sd = x.mean(), x.std(ddof=1); h = student.ppf(.975, n - 1) * sd / np.sqrt(n); return np.exp([m, m - h, m + h]), sd, n
def table(D, G, title):
    print('\n' + title); T = {g: ratios(D, f) for g, f in G.items()}; print('%-14s' % 'layout' + ''.join('%-28s' % g for g in G))
    for k in sorted({k for q in T.values() for k in q}, key=str):
        row = '%-8s %-5g' % k
        for g in G: q = summary(list(T[g].get(k, {}).values())); row += '%-28s' % ('%.2f (%.2f-%.2f) sd%.2f n%d' % (*q[0], q[1], q[2]) if q else '-')
        print(row)
    return T
if __name__ == '__main__':
    D = load(sys.argv[1]); print('not grown to 6 um:', collections.Counter((d['layout'], d['spread'], d['end']) for d in D if not d['t']['6'])); A = table([d for d in D], GET, 'with lithium: time')
    if len(sys.argv) > 2:
        M = load(sys.argv[2]); B = table(M, MECH, 'without lithium'); print('\nsame run with and without lithium, correlation of ln(ratio) over structures:')
        for k in A['crack 6 um']: a, b = A['crack 6 um'][k], B['volume 6 um'].get(k, {}); s = [q for q in a if q in b]; print('%-8s %-5g' % k, 'r = %.2f, n %d' % (np.corrcoef([a[q] for q in s], [b[q] for q in s])[0, 1], len(s)) if len(s) > 3 else '-')
