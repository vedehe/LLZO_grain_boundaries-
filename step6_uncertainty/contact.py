"""Do the results of step 6 hold for a measured Li/LLZO contact?  The exchange current was one of the varied inputs: 0.1 to 10 times [B20] is a contact resistance of 1700 to 17 ohm cm2.  The measured 15 ohm cm2 (Wang et al. 2021) lies just outside, 5 or less (Kazyak et al. 2020) far outside.
1  starting voltage from the surrogate at 170 and 17 ohm cm2 against runs of the 3D model that the surrogate has not seen (thresholds.py, 15 ohm cm2)      2  Bayesian fit with the contact resistance kept between 17 and 34 ohm cm2
usage: contact.py past i_out a_out r_out t_out"""
import sys, json, numpy as np, data as D, infer; from design import unit; from run_point import NAMES
M = D.models(D.read(*sys.argv[1:])); base = dict(chi=.5, i0=1., Gg=5.3, a0=4.7, kap=.03, size=4.4, spread=0., diff=0., li=1., wet=1e-3, drag=.04)
for chi, real15 in ((.5, '87 (82 to 90, three structures)'), (1., '108 (100 to 112, three structures)')):
    for m in (1., 10.): q = {**base, 'chi': chi, 'i0': m}; v, e = M['start'].predict(unit(np.array([[q[n] for n in NAMES]], float)), True); print('boundary / grain %.1f, %3.0f ohm cm2: surrogate %.0f mV (%.0f to %.0f for one structure)%s' % (chi, 170 / m, np.exp(v[0]), *np.exp(v[0] + np.array([-1.96, 1.96]) * e[0]), '   3D model at 15 ohm cm2: ' + real15 if m > 1 else ''))
P = infer.Prior(M, 65536); i0 = P.X[:, infer.J['i0']]; P.n = len(i0); keep = i0 > 5
for a in ('U', 'X', 'vs', 've', 'lg'): setattr(P, a, getattr(P, a)[keep])
P.par = {k: (x[keep], f) for k, (x, f) in P.par.items()}; P.n = int(keep.sum()); print('\ncontact resistance 17 to 34 ohm cm2, %d draws' % P.n); infer.real(P)
