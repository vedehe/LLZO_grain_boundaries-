"""All variations in one table: crack time to 4 um (and 6 um) against the same structure with all boundaries alike.  usage: vary.py folder-with-results
A run that was cut by computer time before 4 or 6 um counts with its last time if that is already later than the reference (a lower limit), otherwise it is left out"""
import sys, os, json, numpy as np, effects as E; H = sys.argv[1] + '/'
def get(f):
    D = {}
    if os.path.exists(H + f + '.jsonl'):
        for l in open(H + f + '.jsonl'): d = json.loads(l); D[d['structure'], d['layout'], d['spread'], d['draw']] = d
    return list(D.values())
def ratio(D, ref, e, lay, spread=None, mech=0):
    c = 'V' if mech else 't'; R = {d['structure']: d[c][e] for d in ref if d['layout'] == 'same'}; out, low = {}, 0
    for d in D:
        s = d['structure']
        if d['layout'] != lay or (spread is not None and d['spread'] != spread) or not R.get(s): continue
        v = d[c][e]
        if v is None and not mech and d['t_end'] > R[s] and d['end'] == 'cut': v = d['t_end']; low += 1
        if v: out.setdefault(s, []).append(np.log(v / R[s]))
    return {s: np.mean(v) for s, v in out.items()}, low
def show(x, low=0): q = E.summary(list(x.values())); return '%.2f (%.2f-%.2f) n%d%s' % (*q[0], q[2], '*%d' % low if low else '') if q else '-'
SETS = [('main, spread 50 %', 'main', 'main', .5, 0), ('spread 25 %', 'spread', 'main', .25, 0), ('spread 100 %', 'spread', 'main', 1., 0), ('also next to the flaw', 'near0', 'main', .5, 0), ('soft lithium', 'bulk', 'bulk', .5, 0), ('weak boundaries 1.06', 'weak', 'weak', .5, 0), ('14 mA/cm2', 'cur14', 'cur14', .5, 0), ('contact 5 ohm cm2', 'rct5', 'rct5', .5, 0), ('patches 0.5 um', 'fine', 'fine', .5, 0), ('runs to 10 um', 'far10', 'far10', .5, 0), ('grains 7.5 um', 'grain', 'grain', .5, 0), ('no lithium, 50 %', 'mech', 'mech', .5, 1), ('no lithium, 25 %', 'mechs', 'mech', .25, 1), ('no lithium, 100 %', 'mechs', 'mech', 1., 1), ('no lithium, near flaw', 'mech0', 'mech', .5, 1), ('no lithium, 1.06', 'mechw', 'mechw', .5, 1), ('no lithium, 7.5 um', 'grainm', 'grainm', .5, 1)]
if __name__ == '__main__':
    for e in ('4', '6', '10'):
        print('\nto %s um%-18s' % (e, '') + ''.join('%-27s' % l for l in ('random', 'path', 'upright', 'flat')))
        for name, f, r, sp, m in SETS:
            D, R = get(f), get(r); row = [show(*ratio(D, R, e, l, sp, m)) for l in ('random', 'path', 'upright', 'flat')]
            if any(q != '-' for q in row): print('%-25s' % name + ''.join('%-27s' % q for q in row))
    L = {}
    if os.path.exists(H + 'limit.jsonl'):
        for d in map(json.loads, open(H + 'limit.jsonl')):
            if d['lo'] and d['hi']: L.setdefault(d['layout'], {})[d['structure']] = np.log(d['lo'] * d['hi']) / 2
        print('\nlowest current that grows, mA/cm2: all alike %.2f' % np.exp(np.mean(list(L.get('same', {0: np.nan}).values()))))
        for l in L: l != 'same' and print('  %-8s x %s' % (l, show({s: L[l][s] - L['same'][s] for s in L[l] if s in L.get('same', {})})))
    if os.path.exists(H + 'limit0.jsonl'):
        Q = {}
        for d in map(json.loads, open(H + 'limit0.jsonl')):
            if d['lo'] and d['hi'] and d['structure'] in L.get('same', {}): Q.setdefault(d['layout'], {})[d['structure']] = np.log(d['lo'] * d['hi']) / 2 - L['same'][d['structure']]
        print('the same, with the boundaries at the flaw varied too:'); [print('  %-8s x %s' % (l, show(q)), {s: round(float(np.exp(v)), 2) for s, v in q.items()}) for l, q in Q.items()]
