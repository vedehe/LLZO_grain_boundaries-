"""Li is much stronger when it is very thin.  Does that change the results?  (outside review, row 8 of its problem table: size and rate dependence of Li)
Li in the cracks of this model is 20 to 50 nm thick.  The creep law used so far was measured on foil 0.75 mm thick (LePage et al. 2019).  Here Li is made `S` times stronger at the same flow rate (LI in net_dendrite.py):
  layers   Li squeezed between plates it sticks to, 15 to 600 um thick (Stallard et al.), carried on to nanometres: about 9 times bulk at 30 nm
  indent   hardness from 10 um down to 0.25 um depth (Fincher et al. 2020), carried on: about 40 times bulk at 30 nm
  numbers  the same factor at every thickness, from half of bulk to 100 times
  +D1      Li atoms also diffuse along the crack, away from high pressure (DIFF=1).  In a gap this thin that matters as much as the flow itself, and it works against the higher strength.  indent+D1 is the most complete case
usage:  lithium_strength.py                       tables and results/step5_lithium_strength.png from results/lithium_strength.txt  (about a minute)
        lithium_strength.py find 1 2.65 indent+D1 starting voltage of one grain structure, in 5 mV steps, and its run at 90 mV (some minutes)
Carrying the two laws on from micrometres to nanometres is an assumption.  Left out: Li that slides along LLZO."""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..'), os.path.join(H, '..', 'step3_flaw')]
import numpy as np, parameters as P; R = os.path.join(H, '..', 'results'); FILE = R + '/lithium_strength.txt'; ORDER = ('0.5', 'bulk', '2', '4', '100', 'layers', 'indent', 'bulk+D1', 'layers+D1', 'indent+D1', 'indent+D4.5'); NAME = {'0.5': 'half of bulk', 'bulk': 'bulk (used so far)', '2': '2 times bulk', '4': '4 times bulk', 'layers': 'size law from layers', 'indent': 'size law from indentation', '100': '100 times bulk', 'bulk+D1': 'bulk + diffusion', 'layers+D1': 'layers law + diffusion', 'indent+D1': 'indentation law + diffusion', 'indent+D4.5': 'the same, 4.5 times faster diffusion'}; SHOWN = ('0.5', 'bulk', '2', '4', '100', 'layers', 'indent', 'layers+D1', 'indent+D1')
def ci(x):
    from scipy.stats import t; x = np.asarray(x, float); e = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), x.mean() - e, x.mean() + e
def one(g, volt, flaw, wall=900):
    """one run: did it grow past 9 um; time (s) of the crack at 6 and 8.5 um; share of the new crack on boundaries; share of the plated Li that is squeezed back out"""
    import through_grains as T; o = T.run(g, volt / 1e3, flaw, .7e-6, stop=9.1e-6, wall=wall); h = o['hist']; f = o['face'][o['n0']:]; t = [h[np.argmax(h[:, 2] >= z), 0] if (h[:, 2] >= z).any() else np.nan for z in (6e-6, 8.5e-6)]; return o['why'] == 'depth' or h[-1, 2] >= 8.95e-6, *t, (f >= 0).mean() if len(f) else np.nan, h[-1, 7] / h[-1, 8]
def find(seed, gamma, li):
    os.environ['LI'], os.environ['DIFF'] = (li + '+D0').split('+D')[:2]; import through_grains as T, patch_size as S; flaw = S.common_flaw(T.Grains(seed, 2.65, L=40e-6))[.7]; g = T.Grains(seed, gamma, L=40e-6); volt = 65.; up = one(g, volt, flaw)[0]; st = -5 if up else 5
    while one(g, volt + st, flaw)[0] == up and 5 < volt < 300: volt += st
    lo, hi = (volt + st, volt) if up else (volt, volt + st); q = one(g, 90., flaw); print('Li structure J/m2  stops grows  at 90 mV: t(6 um) t(8.5 um) share_on_boundaries share_squeezed_back\n%s %d %g  %g %g  %.1f %.1f %.3f %.3f' % (li, seed, gamma, lo, hi, *q[1:]))
def table():
    D = {}
    for l in open(FILE):
        if not l.startswith('#'): q = l.split(); D[q[0], int(q[1]), float(q[2])] = np.array([(float(q[3]) + float(q[4])) / 2, *map(float, q[5:9])])
    out = {}
    for li in ORDER:
        S = [s for s in range(10) if (li, s, 2.65) in D and (li, s, 5.3) in D]; w, t = (np.array([D[li, s, g] for s in S]) for g in (2.65, 5.3)); r = np.exp(ci(np.log(t[:, 0] / w[:, 0]))); out[li] = w[:, 0], t[:, 0]; print('%-26s %2d structures: weak starts at %.0f mV, tough at %.0f mV, tough / weak %.2f (%.2f to %.2f)' % (NAME[li], len(S), w[:, 0].mean(), t[:, 0].mean(), *r), end='')
        for n, q in (('weak', w), ('tough', t)):
            v = 2.5e3 / (q[:, 2] - q[:, 1])
            if np.isfinite(v).sum() > 4: print('; %s at 90 mV: %.0f nm/s, %.0f %% on boundaries, %.0f %% of the Li squeezed back' % (n, np.nanmean(v), 100 * np.nanmean(q[:, 3]), 100 * np.nanmean(q[:, 4])), end='')
        print()
    return out
def flaw_depth(eta, li, gamma=2.65, sy=.7e6, ops=None, D=0., E=1.):
    """critical flaw depth (m) of step 3 at overvoltage eta (V).  Li has the strength sy in bulk and is stronger where the crack is thin (li).  D > 0: Li also diffuses out to the electrode (times D_LI), while more of it plates; the pressure is what this balance gives, and never more than Li of that strength can hold.  E: stiffness of LLZO, times 141 GPa"""
    import flaw_pressure as Q, through_grains as T; x, xe, C, Kv = ops; dx = np.diff(xe); V = P.V_LI / P.F; cap = eta / V; lo, hi = 1e-8, 1e-3; old, T.N.LI = T.N.LI, li; Ep = Q.EP * E; c0 = D * T.N.D_LI * P.V_LI / (P.R * P.T)
    for _ in range(22):
        a = np.sqrt(lo * hi); p = np.full(len(x), cap / 2)
        for it in range(4000):
            w = np.maximum(a / Ep * (C @ p), 1e-11); g = 2 / np.sqrt(3) * sy * T.strong(w) * dx * a / w; new = np.minimum(np.cumsum(g) - g / 2, cap)
            if D: c = c0 * np.r_[w[0] / x[0], 2 / (1 / w[1:] + 1 / w[:-1]) / np.diff(x)] / a; i, di = T.bv(eta - p * V, P.I0_GB); s = 2 * V * dx * a; new = np.minimum(new, np.linalg.solve(np.diag(c + np.r_[c[1:], 0] + s * di * V) - np.diag(c[1:], 1) - np.diag(c[1:], -1), s * (i + di * V * p)))
            e = abs(new - p).max(); p = p + .25 * (new - p)
            if e < 1e4: break
        lo, hi = (lo, a) if a * (Kv @ p)**2 > gamma * Ep else (a, hi)
    T.N.LI = old; return hi
def figure(out, flaws):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import through_grains as T; plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); INK, BLUE, ORANGE = '#52514e', '#1c5cab', '#eda100'; fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=(1, 1.1, 1)), layout='constrained'); a = ax[0]
    a.axvspan(.02, .05, color='#e8e7e3', lw=0); a.text(.056, .62, 'Li in our cracks', va='center', color=INK, fontsize=9.5); [a.text(x, y, t, color=INK, fontsize=9.5, va='center', ha=h) for x, y, t, h in ((1.9, 105, 'pillars', 'left'), (.95, 50, 'coated particles', 'left'), (.4, 310, 'whiskers', 'center'), (.55, 14, 'indentation', 'left'), (60, 2.6, 'layers between\nplates', 'left'))]; w = np.geomspace(.015, 1000, 200)
    for li, c, m0 in (('layers', '#2a78d6', .72), ('indent', '#eb6834', .97)): T.N.LI = li; a.plot(w, m0 * T.strong(w * 1e-6), color=c, lw=2)
    T.N.LI = 'bulk'; a.plot([15, 24, 200, 600], [2, 1.3, 1, 1], 'o', color='#2a78d6', ms=7, mec='white'); a.plot([.25, 10], [43 / 3, 7.5 / 3], 's', color='#eb6834', ms=7, mec='white'); a.plot([1.39, 9.45], [105, 15], '^', color=INK, ms=7, mec='white'); a.plot([.574, .7], [55, 49], 'D', color=INK, ms=6, mec='white'); a.plot([.4, .4], [12.2, 244], color=INK, lw=2)
    a.set(xscale='log', yscale='log', xlim=(.015, 1000), ylim=(.5, 500), xlabel='thickness, diameter or depth (µm)', ylabel='strength of Li (MPa)'); a.set_title('a  Thin Li is stronger', loc='left', fontweight='bold', fontsize=11); a = ax[1]
    for j, (c, n) in enumerate(((BLUE, 'weak, 2.65 J/m²'), (ORANGE, 'tough, 5.3 J/m²'))):
        for i, li in enumerate(SHOWN): m, lo, hi = ci(out[li][j]); a.plot([lo, hi], [i + .12 * (2 * j - 1)] * 2, color=c, lw=2.5); a.plot(m, i + .12 * (2 * j - 1), 'o', color=c, ms=8, mec='white', label=n if i == 0 else None)
    a.set(yticks=range(len(SHOWN)), yticklabels=[NAME[k] for k in SHOWN], ylim=(len(SHOWN) - .4, -.6), xlabel='starting voltage of a 5 µm flaw (mV)'); a.tick_params(axis='y', length=0); a.grid(axis='x', color='#e8e7e3', lw=.8); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9, loc='center right'); a.set_title('b  Stronger Li hardly changes the starting voltage', loc='left', fontweight='bold', fontsize=11); a = ax[2]; eta, F = flaws
    for li, c in (('bulk', INK), ('indent', '#eb6834'), ('indent+D1', '#1baf7a')): a.plot(eta * 1e3, F[li] * 1e6, '-o', color=c, lw=2, ms=5, label=NAME[li])
    a.set(xscale='log', yscale='log', xlabel='overvoltage at the flaw (mV)', ylabel='flaw depth that starts a crack (µm)', xticks=[10, 20, 50, 100, 200], yticks=[.1, 1, 10]); a.set_xticklabels(['10', '20', '50', '100', '200']); a.set_yticklabels(['0.1', '1', '10']); a.minorticks_off(); a.grid(axis='y', color='#e8e7e3', lw=.8); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9); a.set_title('c  Shallower flaws become dangerous', loc='left', fontweight='bold', fontsize=11); fig.savefig(R + '/step5_lithium_strength.png', dpi=130)
if __name__ == '__main__':
    q = sys.argv[1:]
    if q and q[0] == 'find': find(int(q[1]), float(q[2]), q[3])
    else:
        import flaw_pressure as Q; out = table(); o = Q.operators(80); eta = np.array([10, 20, 30, 43, 60, 100, 150, 200]) * 1e-3; F = {li: np.array([flaw_depth(e, li.split('+')[0], ops=o, D=float('+' in li)) for e in eta]) for li in ('bulk', 'layers', 'indent', 'layers+D1', 'indent+D1')}; print('\nflaw depth that starts a crack (um), boundary 2.65 J/m2\novervoltage at the flaw (mV)' + ''.join('%8.0f' % (e * 1e3) for e in eta)); [print('%-28s' % NAME[k] + ''.join('%8.2f' % (v * 1e6) for v in F[k])) for k in F]; figure(out, (eta, F))
