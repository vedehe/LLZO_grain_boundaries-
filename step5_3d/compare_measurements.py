"""Critical current, time to the first crack and growth speed from a flaw, next to published measurements.  Nothing is fitted; the only thing the papers do not give is the depth of the flaws.
Reads results/large_flaw.jsonl (runs of large_flaw.py).     usage: compare_measurements.py [figure.png]"""
import os, sys, json, collections, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results')
FLAT = [(13, .28), (56, .24), (116, .20), (253, .12), (797, .06), (2335, .04)]          # Flatscher et al. 2020: contact resistance (ohm cm2), critical current (mA/cm2); 1 to 1.3 mS/cm, 20 C, no stack pressure
KAZ = [(.5, .09), (.5, .36), (1, 1.95), (2, 6.77), (5, 16.87), (2, 6.1), (2, 4.6), (5, 14.), (5, 12.5)]   # Kazyak et al. 2020, Fig. 8: current (mA/cm2), growth rate of one crack (um/s).  The first five are printed in the figure, the others read off Fig. 8G.  It is a sheet that runs almost flat below the surface, 53 um deep at 0.46 mm from the line where it meets the surface (Figs S7, S12); surface_crack.py has that shape, the half discs here do not
def load(f=os.path.join(R, 'large_flaw.jsonl')): D = [json.loads(l) for l in open(f)]; return [d for d in D if 'FOUND' in d], [d for d in D if 'FOUND' not in d]
def critical(F, **k):
    """{depth: (highest current that stops, lowest that grows)} for the runs with these inputs"""
    base = dict(G=2.65, kappa=.03, li='bulk', n=7., cells=32, box=8., hours=10., rin=0.); base.update(k); return {round(d['depth'], 1): (d['lo'], d['hi']) for d in F if d['hi'] and d['lo'] and all(d[q] == v for q, v in base.items())}
def implied(C, i):
    """flaw depth whose critical current is i"""
    a = np.array(sorted(C)); m = np.array([np.sqrt(C[q][0] * C[q][1]) for q in a]); return float(np.exp(np.interp(-np.log(i), -np.log(m), np.log(a), left=np.nan, right=np.nan)))
def crossing(D, i, rct, a0, far, **k):
    """time (s) from a flaw a0 to the depth `far`: (until the flaw starts to grow, then growth) from single runs at current i; the speed between two depths is a power law.  Beyond the deepest run there are two limits: the speed stays as it is, or it goes on rising in proportion to the depth, as between the runs"""
    S = {round(d['depth']): d for d in D if d['mA'] == i and d['rct'] == rct and d['end'] == 'grew' and all(d[q] == v for q, v in k.items())}; a = np.array(sorted(S)); v = np.array([.5 * q / max(S[q]['t_end'] - S[q]['t_first'], 1e-9) for q in a])
    if not len(a) or a0 < a[0]: return None
    x = np.geomspace(a0, far, 400); w = np.exp(np.interp(np.log(x), np.log(a), np.log(v))); w2 = w * np.maximum(x / a[-1], 1); return S[a0]['t_first'] if a0 in S else np.nan, float(np.trapezoid(1 / w2, x)), float(np.trapezoid(1 / w, x)), dict(zip(a.tolist(), np.round(v, 3).tolist()))
def net(i):
    """mean speed (nm/s) of lithium in open channels deep in a pellet, strong Li, cracks allowed, from results/channels_and_cracks.txt"""
    v = [float(x) for l in open(os.path.join(R, 'channels_and_cracks.txt')) if l.startswith('RESULT 300 45 %g ' % i) and 'cracks 1 Li indent' in l for x in l.split('speeds [')[1].split(']')[0].split()]; return float(np.mean(v)) if v else None
if __name__ == '__main__':
    F, D = load(); M = critical(F, rct=5.); print('Critical current (mA/cm2) against flaw depth (um), 2.65 J/m2')
    for r in (.08, 5., 15., 170.): C = critical(F, rct=r); C2 = critical(F, rct=r, G=5.3); print('  %5g ohm cm2: %s\n        5.3 J/m2: %s' % (r, {a: float('%.2g' % np.sqrt(np.prod(C[a]))) for a in sorted(C)}, {a: float('%.2g' % np.sqrt(np.prod(C2[a]))) for a in sorted(C2)}))
    print('Kazyak, 13 cells, highest safe current 2 to 37 mA/cm2 (Fig. S6, read off): 2, 5, 7.5 mA/cm2 at 5 ohm cm2 means flaws of', [round(implied(M, i)) for i in (2, 5, 7.5)], 'um; above 7.7 mA/cm2 less than 5 um'); print('Gopal 4.5, 3.5, 2.5 mA/cm2 for 0.5, 1, 2 mm means flaws of', [round(implied(M, i), 1) for i in (4.5, 3.5, 2.5)], 'um')
    for r, i in FLAT: C = critical(F, rct=float(r), kappa=.115); print('Flatscher %d ohm cm2, measured %.2f: model %s, implied flaw %.0f um' % (r, i, {a: float('%.2g' % np.sqrt(np.prod(C[a]))) for a in sorted(C)}, implied(C, i) if C else np.nan))
    W = [d for d in D if d['kappa'] == .028 and d['rct'] == 15 and d['li'] == 'bulk' and d['G'] == 2.65 and d['n'] == 7 and d['cells'] == 32]; print('Growth at the currents of Wang et al. (measured 15, 56, 82, 131 nm/s at 0.1, 0.2, 0.3, 0.4 mA/cm2)')
    for d in sorted(W, key=lambda d: (d['depth'], d['mA'])): print('  flaw %3.0f um, %.1f mA/cm2: %s' % (d['depth'], d['mA'], 'first crack after %.0f s, then %.0f nm/s' % (d['t_first'], .5e3 * d['depth'] / (d['t_end'] - d['t_first'])) if d['end'] == 'grew' else 'does not grow'))
    S = [d for d in D if d['kappa'] == .02]; print('Swamy: 2 mm crossed in 37 to 68 s at 10 mA/cm2, about 300 s at 5 mA/cm2')
    for i in (10., 5.):
        for r in (5., .5):
            for a0 in (20, 50, 100): q = crossing(S, i, r, a0, 2e3, kappa=.02); print('  %g mA/cm2, %g ohm cm2, flaw %d um: %s' % (i, r, a0, 'starts after %.1f s, crosses in %.0f to %.0f s; speeds (um/s) by depth %s' % q if q else '-'))
    print('Kazyak, one crack, a sheet almost flat below the surface, 53 um deep (half discs here; real shape: surface_crack.py): 0.09 to 0.36, 1.95, 4.6 to 6.8, 12.5 to 16.9 um/s at 0.5, 1, 2, 5 mA/cm2')
    for a in (53, 100, 150, 175, 200, 250, 400): print('  flaw %d um: %s' % (a, {d['mA']: float('%.2g' % (.5 * d['depth'] / (d['t_end'] - d['t_first']))) for d in sorted(D, key=lambda d: d['mA']) if d['kappa'] == .03 and d['rct'] == 5 and d['far'] == .6 and d['n'] == 7 and d['cells'] == 32 and round(d['depth']) == a and d['end'] == 'grew'}))
    print('Porz: LLZTO crystals, 0.02 S/m, flaws of 30 to 50 um (ground) or 0.4 to 1 um (polished), both estimated; all 13 cells shorted in the 1 or 5 mA/cm2 steps of 15 minutes')
    for r in (5., 15.): C = critical(F, rct=r, kappa=.02); print('  %g ohm cm2: critical current %s' % (r, {a: float('%.2g' % np.sqrt(np.prod(C[a]))) for a in sorted(C)}))
