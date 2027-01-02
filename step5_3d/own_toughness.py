"""Every grain boundary with its own fracture energy (review section 2.4): does the spread between boundaries matter, or only the mean?
Mean over all boundary area 2.65 J/m2, except in one case for comparison: all boundaries alike at 1.8 J/m2.  `spread` = standard deviation / mean from boundary to boundary (log-normal, so a few boundaries are tougher than the grain, 5.3), on top of the +-10 % from place to place.
  random    any boundary may be weak          upright   the same values, the weakest for the boundaries that lead away from the electrode          flat   the same values, the weakest for those that lie across the way
usage:  own_toughness.py                          table and results/step5_own_toughness.png from results/own_toughness.txt
        own_toughness.py find 1 0.5 random        starting voltage of one grain structure, in 5 mV steps, and its run at 90 mV (some minutes)
The spread is an assumption: nobody has measured it for LLZO."""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np; R = os.path.join(H, '..', 'results'); FILE = R + '/own_toughness.txt'; CASES = {(0., 'random', 2.65): 'all boundaries alike', (.25, 'random', 2.65): 'spread 25 %, random', (.5, 'random', 2.65): 'spread 50 %, random', (.5, 'upright', 2.65): 'spread 50 %, weak ones upright', (.5, 'flat', 2.65): 'spread 50 %, weak ones flat', (0., 'random', 1.8): 'all alike, but 1.8 J/m²'}
def one(g, volt, flaw, wall=900):
    """one run: did it grow past 9 um; time (s) at 6 and 8.5 um; share of the new crack on boundaries; mean energy of the boundaries it broke; new patches at 8.5 um"""
    import through_grains as T, run_end as E; o = T.run(g, volt / 1e3, flaw, .7e-6, stop=9.1e-6, wall=wall); h = o['hist']; f = o['face'][o['n0']:]; b = f[f >= 0]; t = [h[np.argmax(h[:, 2] >= z), 0] if (h[:, 2] >= z).any() else np.nan for z in (6e-6, 8.5e-6)]
    return E.outcome(o['why'], h, len(f), o['deep'], 8.95e-6), *t, (f >= 0).mean() if len(f) else np.nan, (g.gamma * g.own[b]).mean() if len(b) else np.nan, h[np.argmax(h[:, 2] >= 8.5e-6), 3] if (h[:, 2] >= 8.5e-6).any() else np.nan
def find(seed, spread, order, volt=65., gamma=2.65):
    import through_grains as T, patch_size as S; flaw = S.common_flaw(T.Grains(seed, 2.65, L=40e-6))[.7]; g = T.Grains(seed, gamma, L=40e-6, between=spread, order=order); lo, hi = bracket(lambda v: one(g, v, flaw)[0], volt); q = one(g, 90., flaw); print('structure spread order gamma  stops grows  at 90 mV: t(6 um) t(8.5 um) share_on_boundaries energy_broken patches\n%d %g %s %g  %g %g  %.1f %.1f %.3f %.3f %.0f' % (seed, spread, order, gamma, lo, hi, *q[1:]))
def bracket(f, volt, st=5.):
    """highest voltage that stopped and lowest that grew.  An open run (cut off, not converged) sets neither: the search goes round it and the bracket stays wider"""
    lo, hi, seen = 0., np.inf, {}
    while 5 < volt < 300 and hi - lo > st + 1e-9:
        seen[volt] = f(volt)
        if seen[volt] == 'open': print('%g mV is open and sets no limit' % volt)
        if seen[volt] == 'grew': hi = min(hi, volt)
        if seen[volt] == 'stopped': lo = max(lo, volt)
        up = hi < np.inf and lo == 0; volt = (min(seen) - st if up else max(seen) + st) if not (lo and hi < np.inf) else next((v for v in np.arange(lo + st, hi, st) if v not in seen), np.nan)
    return lo, hi
def ci(x):
    from scipy.stats import t; x = np.asarray(x, float); e = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), x.mean() - e, x.mean() + e
def table():
    out = {}
    for l in open(FILE):
        if not l.startswith('#'): q = l.split(); out.setdefault((float(q[1]), q[2], float(q[3])), {})[int(q[0])] = np.array([(float(q[4]) + float(q[5])) / 2, *map(float, q[6:11])])
    base = out[0., 'random', 2.65]
    for c, name in CASES.items():
        S = sorted(set(out[c]) & set(base)); a = np.array([out[c][s] for s in S]); b = np.array([base[s] for s in S]); r = ci(np.log(a[:, 0] / b[:, 0])) if a is not b and c != (0., 'random', 2.65) else (0, 0, 0); v = 2.5e3 / (a[:, 2] - a[:, 1]); vb = 2.5e3 / (b[:, 2] - b[:, 1]); k = np.isfinite(v) & np.isfinite(vb); rv = ci(np.log(v[k] / vb[k])) if a is not b and c != (0., 'random', 2.65) else (0, 0, 0)
        print('%-32s %2d structures: starts at %.0f mV (%.0f to %.0f), x %.2f (%.2f to %.2f); at 90 mV: 6 um after %.0f s, crack speed 6 to 8.5 um %.0f nm/s, x %.2f (%.2f to %.2f), %.0f %% on boundaries, mean energy of the boundaries broken %.2f J/m2, %.0f new patches at 8.5 um depth' % (name, len(S), a[:, 0].mean(), a[:, 0].min(), a[:, 0].max(), *np.exp(r), np.nanmean(a[:, 1]), v[k].mean(), *np.exp(rv), 100 * np.nanmean(a[:, 3]), np.nanmean(a[:, 4]), np.nanmean(a[:, 5])))
    return out
def figure(out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK, C = '#52514e', '#1c5cab'; fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True); rng = np.random.default_rng(0)
    for i, c in enumerate(CASES):
        S = sorted(out[c]); a = np.array([out[c][s] for s in S])
        for x, q, f in ((ax[0], a[:, 0], '%.0f'), (ax[1], a[np.isfinite(a[:, 4]), 4], '%.2f')): m, lo, hi = ci(q); x.plot(q, i + rng.uniform(-.13, .13, len(q)), 'o', color=C, ms=4.5, alpha=.35, mew=0); x.plot([lo, hi], [i, i], color=C, lw=2.5); x.plot(m, i, 'o', color=C, ms=9, mec='white', mew=1.2); x.text(m, i - .24, f % m, ha='center', va='bottom', color=INK)
    ax[1].axvline(2.65, color=INK, ls='--', lw=1); ax[1].text(2.62, 5.45, 'mean of all\nboundaries', color=INK, va='bottom', ha='right', fontsize=9.5); ax[0].set(yticks=range(len(CASES)), yticklabels=list(CASES.values()), ylim=(5.5, -.6), xlabel='starting voltage (mV)'); ax[1].set(xlabel='mean energy of the boundaries broken at 90 mV (J/m²)'); ax[0].set_title('a  Voltage at which a 5 µm flaw grows', loc='left', fontweight='bold', fontsize=11); ax[1].set_title('b  The crack finds the weak boundaries', loc='left', fontweight='bold', fontsize=11)
    for x in ax: x.grid(axis='x', color='#e8e7e3', lw=.8); x.set_axisbelow(True); x.tick_params(axis='y', length=0)
    fig.tight_layout(); fig.savefig(R + '/step5_own_toughness.png', dpi=130)
if __name__ == '__main__':
    q = sys.argv[1:]
    if q and q[0] == 'find': find(int(q[1]), float(q[2]), q[3])
    else: figure(table())
