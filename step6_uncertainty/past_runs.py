"""Table of the saved runs that still count, brought to the same definitions as the new runs: growth = 1.6 um past the real flaw depth, a stop = a physical stop (run_end.py).
Kept: runs of through_grains.py with 0.7 um patches and own properties of grains and boundaries (own_property_runs case D, same_flaw_runs, middle_energy_runs).
Left out: older crack rule, held walls, one reaction rate for all (through_runs, cases A to C and R), finer patches, and the tables without saved runs (flaw depth, conductivity, own toughness, Li strength): there the growth distance was another one and the end of each run is not on record.
usage: past_runs.py folder_with_results(unpacked) out.jsonl"""
import sys, json, glob; from solver import T; import numpy as np, cut_through_count as CT, run_end as E
R, out = sys.argv[1:3]; BASE = dict(chi=.5, Gg=5.3, a0=5., li=1., diff=0., kap=.03, i0=1., size=4.4, drag=.04, spread=0., wet=1e-3); B = {}; full = {}; GR = {}
for f in sorted(glob.glob(R + '/own_property_runs/D_*.npz') + glob.glob(R + '/middle_energy_runs/D_*.npz') + glob.glob(R + '/same_flaw_runs/*d0.70.npz')):
    o = np.load(f, allow_pickle=True); s = int(o['seed']); G = float(o['gamma']); h = o['hist']; n0 = int(o['n0']); t = float(h[0, 2]); fl = 'same' if 'same_flaw' in f else 'own'; v = float(o['volt']); v *= 1e3 if v < 5 else 1; e = E.ended(o['why'], h, len(o['tb'])); b = B.setdefault((s, round(G, 2), fl), dict(lo=0., hi=np.inf, depth=t * 1e6))
    if h[-1, 2] - t > 1.6e-6: b['hi'] = min(b['hi'], v)
    elif e in ('stopped', 'none'): b['lo'] = max(b['lo'], v)
    at = lambda z, c=2: float(h[np.argmax(h[:, c] >= t + z), 0]) if (h[:, c] >= t + z).any() else None
    if at(4e-6) is None or fl == 'same': continue
    k = o['face'][n0:]; g = GR.setdefault(s, T.Grains(s, 2.65, L=40e-6)) if s not in GR else GR[s]; c, a = CT.count(g, o['x'], o['face'], np.arange(len(o['x'])) >= n0, CT.spacing(o)); full.setdefault((s, round(G, 2), fl), []).append(dict(mV=v, end='grew', c1=at(1e-6), c4=at(4e-6), l1=at(1e-6, 1), l3=at(3e-6, 1), share=float((k >= 0).mean()), cut=int(c), along=int(a)))
L = []
for key, b in B.items():
    q = dict(BASE, id='p%d_%g_%s' % key, seed=key[0], chi=key[1] / 5.3, depth=b['depth'], lo=b['lo'] if b['lo'] < b['hi'] else 0., hi=b['hi'] if np.isfinite(b['hi']) else None); L.append(q)
    for r in full.get(key, []): L.append(dict(q, full=r, more=True))
open(out, 'w').write(''.join(json.dumps(r) + '\n' for r in L)); tight = [q for q in L if not q.get('more') and q['lo'] and q['hi']]; print(len([q for q in L if not q.get('more')]), 'settings,', len(tight), 'with both ends of the starting voltage,', sum('full' in q for q in L), 'full runs')
