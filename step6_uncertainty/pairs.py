"""Direct check of two results of the surrogate, without it: the same grains, flaw and voltage (90 mV), only the wetted share or the exchange current changed.  usage: pairs.py [out.txt]"""
import numpy as np, sys; from multiprocessing import Pool
def one(q):
    from solver import T, P, FIELD; seed, wet, i0 = q; r = 1.52, P.I0_GB if P.I0_BULK == 1.52 else 1.52 * (P.C_GB / P.C_BULK)**.5; P.I0_BULK, P.I0_GB = r[0] * i0, r[1] * i0; T.WET = wet; g = T.Grains(seed, 2.65, L=40e-6); st, _ = T.flaw(g, .7e-6); o = T.run(g, .09, st, .7e-6, wall=100, stop=st[0][:, 2].max() + 3.7e-6); h = o['hist']; t = h[0, 2]; at = lambda z, c: h[np.argmax(h[:, c] >= t + z), 0] if (h[:, c] >= t + z).any() else np.nan; return seed, wet, i0, 2e3 / (at(3e-6, 1) - at(1e-6, 1)), at(1e-6, 2), (h[:, 2] - h[:, 1])[h[:, 2] > t + 1e-6].mean() * 1e6
if __name__ == '__main__':
    D = [(s, w, i) for s in (1, 2, 5) for w, i in ((1e-3, 1), (1e-5, 1), (1e-1, 1), (1e-3, .3), (1e-3, 3))]
    with Pool(4, maxtasksperchild=1) as p: R = p.map(one, D, chunksize=1)
    print('structure  wetted share  exchange current x  Li speed 1 to 3 um past the flaw (nm/s)  crack 1 um past the flaw (s)  mean distance crack to Li (um)'); [print('%d  %g  %g  %.1f  %.1f  %.2f' % r) for r in R]
