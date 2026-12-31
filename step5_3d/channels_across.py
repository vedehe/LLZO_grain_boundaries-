"""How many boundaries must hold open channels before a channel leads from the electrode to the other side?   Structures of channel_growth.py (22 x 22 x 20 um, 25 % of the links missing).  No lithium is calculated here.
usage: channels_across.py            table from results/channels_across.txt        channels_across.py count 0      makes the lines for one grain structure"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
import numpy as np; F = os.path.join(H, '..', 'results', 'channels_across.txt')
if len(sys.argv) > 2:
    import channel_growth as C, scipy.sparse as sp; from scipy.sparse.csgraph import connected_components
    for op in (.3, .4, .5, .6, .7, .85, 1.):
        m = C.structure(int(sys.argv[2]), op, .25); x = m['x']; I, J = m['pairs'].T; lab = connected_components(sp.coo_matrix((np.ones(len(I)), (I, J)), (len(x),) * 2), directed=False)[1]; top = np.zeros(lab.max() + 1); np.maximum.at(top, lab, x[:, 2]); q = top[lab[x[:, 2] < .8 * m['d']]] / m['H']; print(sys.argv[2], op, '%.3f' % (q > .92).mean(), flush=True)
else:
    B = np.loadtxt(F); print('open boundaries: share of the channel mouths on the electrode that lead across, structures with a way across')
    for op in np.unique(B[:, 1]): q = B[B[:, 1] == op, 2]; print('%3.0f %%: %2.0f %% (%.0f to %.0f), %d of %d' % (100 * op, 100 * q.mean(), 100 * q.min(), 100 * q.max(), (q > 0).sum(), len(q)))
